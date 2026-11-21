"""Bounded source-only adapters; no compiler references or security labels.

On-demand traversal uses an independent breadth-first inheritance walk with
the same lexical/import-binding primitives as selected. It has no mandatory
whole-import pre-read. BM25 uses deterministic identifier tokens, k1=1.2,b=.75;
its complete corpus read/index setup is charged, including warm first use.
"""
from collections import Counter, deque
from dataclasses import replace
import hashlib
import math
from pathlib import Path
import re
import time

from .solidity_modifier_resolution import (
    SourceRepository, _resolve_with_repository, _resolve_contract,
    _enclosing_contract, _answered, _unknown,
)


class SourceChanged(RuntimeError):
    pass


class TracedRepository(SourceRepository):
    def __init__(self, root, remappings, source_hashes, *, max_files=250, max_bytes=25*1024*1024):
        super().__init__(root, remappings)
        self.source_hashes = dict(source_hashes)
        self.active = set(source_hashes)
        self.max_files, self.max_bytes = max_files, max_bytes
        self.trace, self.physical_bytes = set(), 0

    def begin(self):
        self.trace = set()

    def _safe_path(self, relative):
        path = super()._safe_path(relative)
        key = path.relative_to(self.root).as_posix()
        if key not in self.source_hashes or key not in self.active:
            raise FileNotFoundError('Source outside permitted current view')
        return path

    def read(self, relative):
        self._safe_path(relative)  # Enforce active view even for warm cached data.
        if relative not in self.trace:
            size = len(self._raw[relative]) if relative in self._raw else self._safe_path(relative).stat().st_size
            used = sum(len(self._raw[x]) for x in self.trace)
            if len(self.trace)+1 > self.max_files or used+size > self.max_bytes:
                raise ValueError('Declared source budget exhausted')
        fresh = relative not in self._raw
        text = super().read(relative)
        if fresh:
            raw = self._raw[relative]
            self.physical_bytes += len(raw)
            if hashlib.sha256(raw).hexdigest() != self.source_hashes[relative]:
                raise SourceChanged('Source differs from qualified build')
        self.trace.add(relative)
        return text

    def parse(self, relative):
        self.read(relative)
        return super().parse(relative)

    def evidence(self):
        paths = tuple(sorted(self.trace))
        return (paths, sum(len(self._raw[x]) for x in paths),
                tuple((x,hashlib.sha256(self._raw[x]).hexdigest()) for x in paths))


def traverse_on_demand(repository, query):
    q = query.question
    try:
        parsed = repository.parse(q.source_unit)
        at = repository.byte_to_character(q.source_unit, q.start)
        root = _enclosing_contract(parsed, at)
        if root is None:
            return _unknown(repository, 'query_contract_not_unique')
        own = [m for m in root.modifiers if m.name == q.modifier_name]
        if own:
            return (_answered(repository,q.source_unit,own[0]) if len(own)==1
                    else _unknown(repository,'ambiguous_own_declaration'))
        queue = deque([(q.source_unit,root,frozenset())])
        visited, found = set(), {}
        while queue:
            unit, contract, ancestors = queue.popleft()
            key = (unit,contract.name,contract.start)
            if key in ancestors:
                return _unknown(repository,'inheritance_cycle')
            if key in visited:
                continue
            visited.add(key)
            if key != (q.source_unit,root.name,root.start):
                for modifier in contract.modifiers:
                    if modifier.name == q.modifier_name:
                        found[(unit,modifier.start,modifier.end)] = (unit,modifier)
            for base in contract.bases:
                target = _resolve_contract(repository,unit,base)
                if target is None:
                    return _unknown(repository,'inheritance_context_incomplete')
                queue.append((*target,ancestors|{key}))
        if len(found)==1:
            unit, modifier = next(iter(found.values()))
            return _answered(repository,unit,modifier)
        return _unknown(repository,'missing_or_distinct_inherited_declaration')
    except (FileNotFoundError,ValueError,UnicodeError):
        return _unknown(repository,'context_unavailable_or_budget')


class DevelopmentMethod:
    def __init__(self, name, projects, *, warm):
        if name not in ('file_only','selected','on_demand_traversal','bm25'):
            raise ValueError('Unknown fixed method')
        self.name, self.projects, self.warm = name, projects, warm
        self.repositories, self.indices = {}, {}
        self.last_metrics = None

    def _index(self, repository):
        frequencies, lengths, df = {}, {}, Counter()
        for unit in sorted(repository.source_hashes):
            tokens = re.findall(r'[A-Za-z_$][A-Za-z0-9_$]*',repository.read(unit).lower())
            counts = Counter(tokens)
            frequencies[unit], lengths[unit] = counts, len(tokens)
            df.update(counts.keys())
        return frequencies,lengths,df

    def __call__(self, query):
        p = self.projects[query.project_id]
        if p['role'] != 'development':
            raise ValueError('Non-development context prohibited')
        fresh = not self.warm or query.project_id not in self.repositories
        if fresh:
            repository = TracedRepository(Path(p['root']),p['remappings'],p['source_hashes'])
            if self.warm:
                self.repositories[query.project_id] = repository
        else:
            repository = self.repositories[query.project_id]
        repository.active = set(repository.source_hashes)
        repository.begin()
        before = repository.physical_bytes
        setup_wall, setup_cpu = time.perf_counter_ns(),time.process_time_ns()
        index_bytes = 0
        if self.name == 'bm25':
            if fresh:
                index = self._index(repository)
                index_bytes = repository.physical_bytes-before
                if self.warm:
                    self.indices[query.project_id] = index
            else:
                index = self.indices[query.project_id]
        setup = {'wall_ns':time.perf_counter_ns()-setup_wall,
                 'cpu_ns':time.process_time_ns()-setup_cpu,
                 'index_source_bytes_read':index_bytes}
        repository.begin()
        q = query.question
        try:
            if self.name == 'file_only':
                repository.active = {q.source_unit}
                answer = _resolve_with_repository(repository,q.source_unit,q.start,q.modifier_name)
            elif self.name == 'on_demand_traversal':
                answer = traverse_on_demand(repository,query)
            elif self.name == 'selected':
                answer = _resolve_with_repository(repository,q.source_unit,q.start,q.modifier_name)
            else:
                counts,lengths,df = index
                count, average = len(counts), sum(lengths.values())/len(lengths)
                token = q.modifier_name.lower()
                idf = math.log(1+(count-df[token]+.5)/(df[token]+.5))
                def score(unit):
                    tf = counts[unit][token]
                    return idf*(tf*2.2)/(tf+1.2*(.25+.75*lengths[unit]/max(average,1)))
                ordered = sorted(counts,key=lambda x:(-score(x),x))
                repository.active = {q.source_unit}
                answer = _resolve_with_repository(repository,q.source_unit,q.start,q.modifier_name)
                for unit in ordered:
                    if answer.status == 'answered':
                        break
                    repository.active.add(unit)
                    answer = _resolve_with_repository(repository,q.source_unit,q.start,q.modifier_name)
        except (FileNotFoundError,ValueError,UnicodeError):
            answer = _unknown(repository,'context_unavailable_or_budget')
        self.last_metrics = {'mode':'warm' if self.warm else 'cold',
            'application_cache_fresh':fresh,'setup':setup,
            'physical_source_bytes_read':repository.physical_bytes-before,
            'logical_evidence_bytes':answer.bytes_read,'logical_evidence_files':len(answer.files_read),
            'max_files':repository.max_files,'max_bytes':repository.max_bytes,
            'OS_page_cache':'not controlled or flushed',
            'shared_primitives':'lexical parsing/import-name binding; traversal graph walk is independent'}
        return answer
