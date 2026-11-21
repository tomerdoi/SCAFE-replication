"""Simulated boundary controls, not research observations."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from src.evidence.sealed_development_batch import (
    DevelopmentQuery, TrustedBuild, run_development_batch,
)
from src.evidence.solidity_modifier_resolution import Resolution
from test_compiler_bound_certificate import fixture


class SealedDevelopmentControls(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='sealed-development-')
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.item = fixture()
        question, pins, input_raw, output_raw, certificate, *_ = self.item
        self.query = DevelopmentQuery('q1', 'project', 'build', 'development', question)
        self.build = TrustedBuild(pins, input_raw, output_raw)
        self.events = []
        self.answer = Resolution(
            'answered', 'control', certificate.declaration_source_unit,
            certificate.declaration_start,
            certificate.declaration_start+certificate.declaration_length,
            (certificate.declaration_source_unit,), certificate.declaration_length, ())
        self.names = ('file_only', 'selected', 'on_demand_traversal', 'bm25')

    def method(self, query):
        self.events.append(('prediction', query.query_id))
        return self.answer

    def fragment(self, query, resolution):
        raw = self.item[6]['sources'][resolution.source_path]['content'].encode()
        return raw[resolution.declaration_start:resolution.declaration_end]

    def loader(self, build_id):
        self.assertTrue((self.output/'predictions.json').is_file())
        self.assertEqual(len(self.events), 4)
        self.events.append(('reference', build_id))
        return self.build

    def run_batch(self, *, query=None, methods=None, loader=None, fragment=None):
        return run_development_batch(
            [self.query if query is None else query],
            {name: self.method for name in self.names} if methods is None else methods,
            'a'*64, self.loader if loader is None else loader,
            self.fragment if fragment is None else fragment, self.output)

    def test_every_prediction_persisted_before_first_reference_load(self):
        result = self.run_batch()
        self.assertEqual([row['outcome'] for row in result['rows']], ['correct']*4)
        self.assertEqual(len([e for e in self.events if e[0]=='reference']), 1)
        self.assertIn('build', result['receipt_preparation'])
        self.assertTrue(result['all_references_qualified'])
        self.assertEqual(len(json.loads((self.output/'predictions.json').read_bytes())['rows']), 1)

    def test_confirmation_role_fails_before_method_or_reference(self):
        with self.assertRaises(ValueError):
            self.run_batch(query=replace(self.query, role='confirmation'))
        self.assertEqual(self.events, [])
        self.assertFalse((self.output/'predictions.json').exists())

    def test_missing_paired_arm_fails_before_any_prediction(self):
        with self.assertRaises(ValueError):
            self.run_batch(methods={'selected': self.method})
        self.assertEqual(self.events, [])

    def test_corrupt_raw_receipt_rejected_without_erasing_prediction_seal(self):
        def load(_):
            return replace(self.build, input_raw=b'{}')
        with self.assertRaises(ValueError):
            self.run_batch(loader=load)
        self.assertTrue((self.output/'predictions.json').is_file())
        self.assertFalse((self.output/'audits.json').exists())

    def test_unrelated_valid_span_remains_answered_wrong(self):
        start, length = self.item[5]
        wrong = replace(self.answer, declaration_start=start, declaration_end=start+length)
        def method(query):
            self.events.append(('prediction', query.query_id))
            return wrong
        result = self.run_batch(methods={name: method for name in self.names})
        self.assertEqual([r['outcome'] for r in result['rows']], ['wrong']*4)
        self.assertTrue(all(r['prediction_status']=='answered' for r in result['rows']))
        self.assertFalse(result['all_answered_relations_verified'])

    def test_abstentions_retained_in_full_paired_denominator(self):
        unknown = Resolution('unknown', 'missing_context', None, None, None, (), 0, ())
        def method(query):
            self.events.append(('prediction', query.query_id))
            return unknown
        result = self.run_batch(methods={name: method for name in self.names})
        self.assertEqual(len(result['rows']), 4)
        self.assertEqual([r['outcome'] for r in result['rows']], ['unknown']*4)

    def test_changed_persisted_predictions_fail_before_audit_commit(self):
        def load(_):
            (self.output/'predictions.json').write_bytes(b'changed fixture')
            return self.build
        with self.assertRaises(ValueError):
            self.run_batch(loader=load)
        self.assertFalse((self.output/'audits.json').exists())

    def test_unknown_reference_for_answer_is_never_reclassified_abstention(self):
        question = replace(self.query.question, start=self.query.question.start+1)
        result = self.run_batch(query=replace(self.query, question=question))
        self.assertFalse(result['all_references_qualified'])
        self.assertEqual([r['outcome'] for r in result['rows']], ['unverified_answer']*4)
        self.assertTrue(all(r['prediction_status']=='answered' for r in result['rows']))

    def test_abstention_does_not_reuse_prior_fragment_io_counter(self):
        unknown = Resolution('unknown', 'missing_context', None, None, None, (), 0, ())
        class Reader:
            last_read_bytes = 999
            def __call__(self, query, resolution):
                raise AssertionError('No fragment read for abstention')
        def method(query):
            self.events.append(('prediction', query.query_id))
            return unknown
        self.run_batch(methods={name: method for name in self.names}, fragment=Reader())
        saved = json.loads((self.output/'predictions.json').read_bytes())
        self.assertTrue(all(p['certificate_source_read_bytes'] == 0
                            for row in saved['rows'] for p in row['methods'].values()))


if __name__ == '__main__':
    unittest.main()
