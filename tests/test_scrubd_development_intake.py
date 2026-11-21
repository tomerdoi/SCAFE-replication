from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qualify_scrubd_development_intake as intake


REVISION = "a" * 40
LABEL_HASH = "b" * 64


def candidate(record_id: str) -> dict[str, object]:
    return {
        "record_id": record_id,
        "source_revision": REVISION,
        "raw_sha256": "c" * 64,
        "model_code_sha256": "d" * 64,
        "source_recorded_address": "0x1",
    }


def re_target(record_id: str, *, observed: bool, overlap: bool) -> dict[str, object]:
    return {
        "record_id": record_id,
        "source_revision": REVISION,
        "label_observation_mask": {
            "reentrancy": observed,
            "unchecked_external_call": False,
            "authorization": False,
        },
        "labels": {
            "reentrancy": True if observed else None,
            "unchecked_external_call": None,
            "authorization": None,
        },
        "native_source_assessments": {"RE": True, "UX": False},
        "model_code_sha256": "d" * 64,
        "group_constraints": {"direct_verified_context_corpus_overlap": overlap},
    }


def lowlevel_target(
    record_id: str, *, observed: bool, overlap: bool
) -> dict[str, object]:
    return {
        "record_id": record_id,
        "source_revision": REVISION,
        "source_proxy_observation_mask": {
            "reentrancy": False,
            "unchecked_external_call": observed,
            "authorization": False,
        },
        "source_proxy_labels": {
            "reentrancy": None,
            "unchecked_external_call": True if observed else None,
            "authorization": None,
        },
        "model_code_sha256": "d" * 64,
        "group_constraints": {"direct_verified_context_corpus_overlap": overlap},
    }


def review_link(record_id: str) -> dict[str, object]:
    return {
        "record_id": record_id,
        "source_revision_claim": REVISION,
        "raw_function_sha256": "c" * 64,
        "retained_model_code_sha256": "d" * 64,
        "upstream_annotation_artifact_claim": {
            "sha256": LABEL_HASH,
            "exact_upstream_bytes_verified_this_run": False,
        },
    }


class ScrubdDevelopmentIntakeTests(unittest.TestCase):
    def source_release(self) -> dict[str, object]:
        return {
            "revision": REVISION,
            "annotation_path": "SCRUBD-CD/data/labels.csv",
            "annotation_sha256": LABEL_HASH,
            "annotation_bytes": 1,
            "annotation_bytes_verified_locally": False,
            "rights_evidence_paths": [],
        }

    def test_reserved_overlap_blocks_observed_proxy_without_creating_negatives(self):
        candidates = {"a": candidate("a"), "b": candidate("b")}
        result, rows = intake.assess(
            candidates,
            {
                "a": re_target("a", observed=True, overlap=True),
                "b": re_target("b", observed=False, overlap=False),
            },
            {
                "a": lowlevel_target("a", observed=True, overlap=True),
                "b": lowlevel_target("b", observed=False, overlap=False),
            },
            {"a": review_link("a"), "b": review_link("b")},
            self.source_release(),
        )
        self.assertEqual(result["by_category"]["reentrancy"]["qualified_rows"], 0)
        self.assertEqual(
            result["by_category"]["reentrancy"]["rejected_reserved_overlap_rows"], 1
        )
        self.assertEqual(
            result["by_category"]["reentrancy"]["missing_evidence_rows"], 1
        )
        self.assertEqual(
            result["by_category"]["authorization"]["missing_evidence_rows"], 2
        )
        self.assertFalse(result["hard_gates"]["applicable_reuse_rights_verified"])
        self.assertFalse(
            result["go_no_go"]["paired_static_smartbert_cascade_comparison_authorized"]
        )
        self.assertEqual(len(rows), 2)

    def test_refuses_revision_or_function_binding_mismatch(self):
        candidates = {"a": candidate("a")}
        link = review_link("a")
        link["raw_function_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "Function source binding"):
            intake.assess(
                candidates,
                {"a": re_target("a", observed=True, overlap=True)},
                {"a": lowlevel_target("a", observed=True, overlap=True)},
                {"a": link},
                self.source_release(),
            )

    def test_refuses_unpinned_annotation_hash(self):
        candidates = {"a": candidate("a")}
        link = review_link("a")
        link["upstream_annotation_artifact_claim"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "pinned label-release hash"):
            intake.assess(
                candidates,
                {"a": re_target("a", observed=True, overlap=True)},
                {"a": lowlevel_target("a", observed=True, overlap=True)},
                {"a": link},
                self.source_release(),
            )


if __name__ == "__main__":
    unittest.main()
