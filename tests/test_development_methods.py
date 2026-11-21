from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest

from src.evidence.compiler_bound_certificate import Question
from src.evidence.sealed_development_batch import DevelopmentQuery
from src.evidence.development_methods import DevelopmentMethod,SourceChanged,TracedRepository
from test_compiler_bound_certificate import context_switch_fixture


class DevelopmentMethods(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='development-method-')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        item=context_switch_fixture('A')
        self.hashes={}
        for name,value in item[6]['sources'].items():
            path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True)
            raw=value['content'].encode();path.write_bytes(raw)
            self.hashes[name]=hashlib.sha256(raw).hexdigest()
        self.project={'role':'development','root':str(self.root),
                      'source_hashes':self.hashes,'remappings':[('base/','implA/')]}
        self.query=DevelopmentQuery('q','p','p','development',item[0])

    def adapter(self,name,warm=False):
        return DevelopmentMethod(name,{'p':self.project},warm=warm)

    def test_independent_traversal_matches_selected_without_import_preread(self):
        selected=self.adapter('selected')(self.query)
        traversal=self.adapter('on_demand_traversal')(self.query)
        self.assertEqual(selected.status,'answered')
        self.assertEqual((selected.source_path,selected.declaration_start),
                         (traversal.source_path,traversal.declaration_start))
        self.assertEqual(selected.bytes_read,traversal.bytes_read)

    def test_warm_cache_preserves_logical_evidence_but_counts_physical_reads(self):
        method=self.adapter('selected',warm=True)
        first=method(self.query);cold=method.last_metrics
        second=method(self.query);warm=method.last_metrics
        self.assertEqual(first,second)
        self.assertGreater(cold['physical_source_bytes_read'],0)
        self.assertEqual(warm['physical_source_bytes_read'],0)
        self.assertGreater(warm['logical_evidence_bytes'],0)

    def test_file_only_abstains_without_cross_source_context(self):
        self.assertEqual(self.adapter('file_only')(self.query).status,'unknown')

    def test_bm25_full_index_is_charged_and_warm_index_reused(self):
        method=self.adapter('bm25',warm=True)
        self.assertEqual(method(self.query).status,'answered')
        first=method.last_metrics
        self.assertEqual(first['setup']['index_source_bytes_read'],sum((self.root/p).stat().st_size for p in self.hashes))
        method(self.query)
        self.assertEqual(method.last_metrics['setup']['index_source_bytes_read'],0)
        self.assertEqual(method.last_metrics['physical_source_bytes_read'],0)

    def test_active_view_blocks_already_cached_source(self):
        repo=TracedRepository(self.root,[('base/','implA/')],self.hashes)
        repo.read('defs.sol')
        repo.active={'query.sol'}
        with self.assertRaises(FileNotFoundError):
            repo.parse('defs.sol')

    def test_source_integrity_failure_is_not_reported_as_abstention(self):
        (self.root/'query.sol').write_text('changed')
        with self.assertRaises(SourceChanged):
            self.adapter('selected')(self.query)

    def test_logical_budget_applies_to_warm_sources(self):
        repo=TracedRepository(self.root,[],self.hashes,max_files=1,max_bytes=10000)
        repo.read('query.sol')
        with self.assertRaises(ValueError):
            repo.read('defs.sol')
        repo.begin();repo.read('defs.sol')
        with self.assertRaises(ValueError):
            repo.read('query.sol')

    def test_non_development_project_refused(self):
        self.project['role']='confirmation'
        with self.assertRaises(ValueError):
            self.adapter('selected')(self.query)


if __name__=='__main__':
    unittest.main()
