"""Development-only prediction/reference boundary.

Call only under the normal research leases, after external source admission.
This module neither admits projects nor establishes compiler trust. Trusted
query/build registries must be frozen separately; submitted certificates cannot
provide those pins. Method adapters and their cold/warm budgets stay external.
No compiler/reference loader is invoked until every prediction is persisted.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Callable, Mapping, Sequence

from src.evidence.compiler_bound_certificate import (
    AnswerCertificate, CompilerPins, Question, question_digest,
    verify_answer_certificate, _reference,
)
from src.evidence.solidity_modifier_resolution import Resolution

MAX_QUERIES = 1000
MAX_SEAL_BYTES = 32 * 1024 * 1024
REQUIRED_METHODS = frozenset({'file_only', 'selected', 'on_demand_traversal', 'bm25'})


@dataclass(frozen=True)
class DevelopmentQuery:
    query_id: str
    project_id: str
    build_id: str
    role: str
    question: Question


@dataclass(frozen=True)
class TrustedBuild:
    """Caller-frozen trusted execution receipt, not a producer certificate."""
    pins: CompilerPins
    input_raw: bytes
    output_raw: bytes


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def _write_once(path: Path, raw: bytes) -> None:
    # Explicit new outputs; never overwrite a prior run or follow a leaf link.
    with path.open('xb') as stream:
        stream.write(raw)


def _timed(function: Callable[[], object]) -> tuple[object, dict[str, int]]:
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    value = function()
    return value, {'wall_ns': time.perf_counter_ns()-wall,
                   'cpu_ns': time.process_time_ns()-cpu}


def run_development_batch(
    queries: Sequence[DevelopmentQuery],
    methods: Mapping[str, Callable[[DevelopmentQuery], Resolution]],
    trusted_registry_sha256: str,
    load_build: Callable[[str], TrustedBuild],
    source_fragment: Callable[[DevelopmentQuery, Resolution], bytes],
    output_dir: Path,
) -> dict:
    """Seal all source-only predictions before independent reference audit.

    A method receives only a target-free query. Its adapter must separately
    account for setup/indexing, source reads, budgets and cache state. This
    boundary reports retrieval, certificate construction, receipt loading and
    full checker costs; none may be omitted from a later end-to-end claim.
    """
    if not 0 < len(queries) <= MAX_QUERIES:
        raise ValueError('Bounded nonempty development cohort required')
    if set(methods) != REQUIRED_METHODS:
        raise ValueError('Explicit paired methods required; no silent missing arm')
    if (len(trusted_registry_sha256) != 64
            or any(c not in '0123456789abcdef' for c in trusted_registry_sha256)):
        raise ValueError('Require separately trusted frozen registry commitment')
    identities = set()
    for query in queries:
        if query.role != 'development':
            raise ValueError('Confirmation and unassigned roles prohibited')
        if (not query.query_id or query.query_id in identities
                or not query.project_id or not query.build_id):
            raise ValueError('Missing or duplicate query/project/build identity')
        identities.add(query.query_id)
        question_digest(query.question)
    destination = output_dir.resolve(strict=True)
    if not destination.is_dir():
        raise ValueError('Existing fresh run directory required')
    seal_path = destination/'predictions.json'
    audit_path = destination/'audits.json'
    if seal_path.exists() or seal_path.is_symlink() or audit_path.exists() or audit_path.is_symlink():
        raise FileExistsError('Run output already exists')
    rows, retained = [], []
    for query in queries:
        predictions = {}
        for name in sorted(methods):
            resolution, retrieval = _timed(lambda: methods[name](query))
            if not isinstance(resolution, Resolution):
                raise ValueError('Method did not return a declared resolution')
            if resolution.status not in ('answered', 'unknown'):
                raise ValueError('Invalid resolution status')
            fragment_hash, construction = None, {'wall_ns': 0, 'cpu_ns': 0}
            if resolution.status == 'answered':
                if (not isinstance(resolution.source_path, str)
                        or type(resolution.declaration_start) is not int
                        or type(resolution.declaration_end) is not int
                        or not 0 <= resolution.declaration_start < resolution.declaration_end):
                    raise ValueError('Unbound answered declaration')
                def construct():
                    fragment = source_fragment(query, resolution)
                    if (not isinstance(fragment, bytes)
                            or len(fragment) != resolution.declaration_end-resolution.declaration_start):
                        raise ValueError('Answer fragment length mismatch')
                    return _sha(fragment)
                fragment_hash, construction = _timed(construct)
            predictions[name] = {'resolution': asdict(resolution),
                                  'declaration_fragment_sha256': fragment_hash,
                                  'retrieval': retrieval,
                                  'certificate_construction': construction,
                                  'adapter_accounting': getattr(methods[name], 'last_metrics', None),
                                  'certificate_source_read_bytes': (
                                      getattr(source_fragment, 'last_read_bytes', None)
                                      if resolution.status == 'answered' else 0)}
            retained.append((query, name, resolution, fragment_hash))
        rows.append({'query': {**asdict(query),
                               'question_sha256': question_digest(query.question)},
                     'methods': predictions})
    envelope = {'schema': 'scafe.sealed_development.v1',
                'trusted_registry_sha256': trusted_registry_sha256,
                'rows': rows}
    raw = _canonical(envelope)
    if len(raw) > MAX_SEAL_BYTES:
        raise ValueError('Prediction seal exceeds work bound')
    _write_once(seal_path, raw)
    seal_sha256 = _sha(raw)
    if seal_path.read_bytes() != raw:
        raise ValueError('Persisted prediction seal changed')
    # This is the first access to compiler inputs/outputs in the entire batch.
    # The retrievers never receive load_build, pins, ASTs, targets or audits.
    builds, preparation, audited, qualification = {}, {}, [], {}
    for query, name, resolution, fragment_hash in retained:
        if query.build_id not in builds:
            build, timing = _timed(lambda: load_build(query.build_id))
            if not isinstance(build, TrustedBuild):
                raise ValueError('Build loader did not return trusted execution bytes')
            if (_sha(build.input_raw) != build.pins.standard_input_sha256
                    or _sha(build.output_raw) != build.pins.standard_output_sha256):
                raise ValueError('Execution receipt does not bind raw compiler artifacts')
            builds[query.build_id] = build
            preparation[query.build_id] = {
                **timing, 'input_bytes': len(build.input_raw),
                'output_bytes': len(build.output_raw)}
        build = builds[query.build_id]
        if query.query_id not in qualification:
            def qualify():
                try:
                    _reference(query.question, build.pins, build.input_raw, build.output_raw)
                    return True
                except (ValueError, TypeError, KeyError, UnicodeError, RecursionError, OverflowError):
                    return False
            observed, cost = _timed(qualify)
            qualification[query.query_id] = {'reference_observed': observed, **cost}
        certificate = None
        if resolution.status == 'answered':
            certificate = AnswerCertificate(
                question_digest(query.question), build.pins,
                resolution.source_path, resolution.declaration_start,
                resolution.declaration_end-resolution.declaration_start,
                fragment_hash)
        check, timing = _timed(lambda: verify_answer_certificate(
            query.question, build.pins, build.input_raw, build.output_raw, certificate))
        # Preserve every answered/unanswered row, including rejected envelopes
        # and unavailable references. Never turn an audit failure into abstention.
        outcome = ('unknown' if resolution.status == 'unknown' else
                   'correct' if check.state == 'verified_relation' else
                   'wrong' if check.reason == 'answer_relation_mismatch' else
                   'unverified_answer')
        audited.append({'query_id': query.query_id, 'project_id': query.project_id,
                        'build_id': query.build_id, 'method': name,
                        'prediction_status': resolution.status,
                        'outcome': outcome, 'check': asdict(check), 'audit': timing})
    if seal_path.read_bytes() != raw:
        raise ValueError('Prediction seal changed during audit')
    result = {'schema': 'scafe.development_audit.v1',
              'prediction_sha256': seal_sha256,
              'trusted_registry_sha256': trusted_registry_sha256,
              'receipt_preparation': preparation, 'reference_qualification': qualification,
              'all_references_qualified': all(x['reference_observed'] for x in qualification.values()),
              'rows': audited,
              'all_answered_relations_verified': all(
                  r['outcome'] in ('correct', 'unknown') for r in audited),
              'claim_limit': 'Reference audit, not operational proof/security truth. '
                             'No speed/coverage claim without matched adapter budgets, '
                             'complete prep costs and the full paired denominator.'}
    _write_once(audit_path, _canonical(result))
    return result
