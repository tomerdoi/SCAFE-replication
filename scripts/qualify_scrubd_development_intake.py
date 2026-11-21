#!/usr/bin/env python3
"""Qualify or fail-close the recovered SCRUBD function development intake.

This exporter is intentionally an intake decision, not a training loader.  It
preserves source-label states and source/function bindings while refusing to
convert missing labels, missing rights evidence, or reserved overlap into
negatives or eligibility.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_function_pilot_handoff import jsonl_rows, sha256, verify_delivery


SOURCE = "sujeetc/SCRUBD"
RE_TARGET = "scrubd-source-assessed-reentrancy-susceptibility-proxy-v1"
LOWLEVEL_TARGET = (
    "source-UX-supported-local-native-result-discard-with-strong-checked-contrast-v3"
)
PROTOCOL = "scrubd-development-intake-v1"
CATEGORIES = ("reentrancy", "unchecked_external_call", "authorization")


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _rows_by_id(path: Path, *, source: str = SOURCE) -> dict[str, dict[str, Any]]:
    rows = {
        str(row["record_id"]): row
        for row in jsonl_rows(path)
        if row.get("source") == source
    }
    if not rows:
        raise ValueError(f"No {source} rows in {path}")
    if len(rows) != sum(1 for row in jsonl_rows(path) if row.get("source") == source):
        raise ValueError(f"Duplicate {source} record ID in {path}")
    return rows


def _required_manifest_paths(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("Source manifest lacks file records")
    return [item for item in files if isinstance(item, dict)]


def _source_release(manifest: dict[str, Any]) -> dict[str, Any]:
    source = manifest.get("sources", {}).get(SOURCE)
    if not isinstance(source, dict) or not isinstance(source.get("revision"), str):
        raise ValueError("Pinned SCRUBD source revision is absent")
    labels = [
        item
        for item in _required_manifest_paths(manifest)
        if item.get("source") == SOURCE
        and item.get("path") == "SCRUBD-CD/data/labels.csv"
    ]
    if len(labels) != 1 or not isinstance(labels[0].get("sha256"), str):
        raise ValueError("Pinned SCRUBD-CD label release is absent or ambiguous")
    return {
        "revision": source["revision"],
        "annotation_path": labels[0]["path"],
        "annotation_sha256": labels[0]["sha256"],
        "annotation_bytes": labels[0].get("bytes"),
        # The artifact records a hash claim but no local labels.csv bytes.
        "annotation_bytes_verified_locally": False,
        "rights_evidence_paths": sorted(
            str(item["path"])
            for item in _required_manifest_paths(manifest)
            if item.get("source") == SOURCE
            and "license" in str(item.get("path", "")).lower()
        ),
    }


def _require_same_ids(*collections: dict[str, dict[str, Any]]) -> set[str]:
    ids = set(collections[0])
    if any(set(rows) != ids for rows in collections[1:]):
        raise ValueError("SCRUBD input releases have incompatible record IDs")
    return ids


def _native_counts(rows: Iterable[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(
        Counter(
            str(row.get("native_source_assessments", {}).get(key))
            for row in rows
        )
    )


def _target_disposition(
    *,
    target_rows: Iterable[dict[str, Any]],
    category: str,
    observation_key: str,
    label_key: str,
) -> dict[str, Any]:
    rows = list(target_rows)
    observed = [
        row
        for row in rows
        if row.get(observation_key, {}).get(category) is True
    ]
    rejected = [
        row
        for row in observed
        if row.get("group_constraints", {}).get("direct_verified_context_corpus_overlap")
        is True
    ]
    unsupported = len(rows) - len(observed)
    labels = Counter(
        str(row.get(label_key, {}).get(category)) for row in observed
    )
    return {
        "rows": len(rows),
        "observed_source_proxy_rows": len(observed),
        "source_proxy_label_counts": dict(labels),
        "qualified_rows": 0,
        "missing_evidence_rows": unsupported,
        "rejected_reserved_overlap_rows": len(rejected),
        "unexpected_nonoverlap_observed_rows": len(observed) - len(rejected),
        "all_observed_rows_also_blocked_by_unverified_label_bytes_rights_and_family": bool(
            observed
        ),
    }


def assess(
    candidates: dict[str, dict[str, Any]],
    re_targets: dict[str, dict[str, Any]],
    lowlevel_targets: dict[str, dict[str, Any]],
    review_links: dict[str, dict[str, Any]],
    source_release: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ids = _require_same_ids(candidates, re_targets, lowlevel_targets, review_links)
    revision = source_release["revision"]
    link_annotation_hashes = {
        link.get("upstream_annotation_artifact_claim", {}).get("sha256")
        for link in review_links.values()
    }
    link_annotation_verified = {
        link.get("upstream_annotation_artifact_claim", {}).get(
            "exact_upstream_bytes_verified_this_run"
        )
        for link in review_links.values()
    }
    if link_annotation_hashes != {source_release["annotation_sha256"]}:
        raise ValueError("Review links do not bind the pinned label-release hash")
    if link_annotation_verified != {False}:
        raise ValueError("Unexpected label-release verification state")

    rows: list[dict[str, Any]] = []
    recorded_addresses: set[str] = set()
    for record_id in sorted(ids):
        candidate = candidates[record_id]
        re_target = re_targets[record_id]
        lowlevel_target = lowlevel_targets[record_id]
        link = review_links[record_id]
        revisions = {
            candidate.get("source_revision"),
            re_target.get("source_revision"),
            lowlevel_target.get("source_revision"),
            link.get("source_revision_claim"),
        }
        if revisions != {revision}:
            raise ValueError(f"Revision mismatch for {record_id}")
        if candidate.get("raw_sha256") != link.get("raw_function_sha256"):
            raise ValueError(f"Function source binding mismatch for {record_id}")
        model_hashes = {
            re_target.get("model_code_sha256"),
            lowlevel_target.get("model_code_sha256"),
            link.get("retained_model_code_sha256"),
        }
        if len(model_hashes) != 1 or None in model_hashes:
            raise ValueError(f"Model-code binding mismatch for {record_id}")
        address = candidate.get("source_recorded_address") or candidate.get(
            "contract_address"
        )
        if isinstance(address, str) and address:
            recorded_addresses.add(address)
        rows.append(
            {
                "record_id": record_id,
                "source_revision": revision,
                "raw_function_sha256": candidate["raw_sha256"],
                "model_code_sha256": re_target["model_code_sha256"],
                "annotation_release_sha256": source_release["annotation_sha256"],
                "reentrancy_proxy_observed": re_target[
                    "label_observation_mask"
                ]["reentrancy"],
                "unchecked_external_call_proxy_observed": lowlevel_target[
                    "source_proxy_observation_mask"
                ]["unchecked_external_call"],
                "source_project_family_status": "missing; recorded address is not a project-family proof",
                "reserved_overlap_reentrancy": re_target["group_constraints"][
                    "direct_verified_context_corpus_overlap"
                ],
                "reserved_overlap_unchecked_external_call": lowlevel_target[
                    "group_constraints"
                ]["direct_verified_context_corpus_overlap"],
                "training_eligible": False,
                "evaluation_eligible": False,
            }
        )

    re_disposition = _target_disposition(
        target_rows=re_targets.values(),
        category="reentrancy",
        observation_key="label_observation_mask",
        label_key="labels",
    )
    unchecked_disposition = _target_disposition(
        target_rows=lowlevel_targets.values(),
        category="unchecked_external_call",
        observation_key="source_proxy_observation_mask",
        label_key="source_proxy_labels",
    )
    authorization = {
        "rows": len(ids),
        "observed_source_proxy_rows": 0,
        "source_proxy_label_counts": {},
        "qualified_rows": 0,
        "missing_evidence_rows": len(ids),
        "rejected_reserved_overlap_rows": 0,
        "unexpected_nonoverlap_observed_rows": 0,
        "all_observed_rows_also_blocked_by_unverified_label_bytes_rights_and_family": False,
    }
    release_complete = (
        source_release["annotation_bytes_verified_locally"]
        and bool(source_release["rights_evidence_paths"])
    )
    result = {
        "protocol": PROTOCOL,
        "decision": "no_go_intake_not_qualified_for_development_training",
        "candidate_rows": len(ids),
        "source_release": source_release,
        "source_binding": {
            "all_rows_match_exact_pinned_revision": True,
            "all_rows_match_function_and_model_hash_bindings": True,
            "review_links_cover_all_candidates": True,
            "record_level_review_coverage_at_retained_revision": "unverified",
        },
        "source_label_counts": {
            "reentrancy_native_RE": _native_counts(re_targets.values(), "RE"),
            "unchecked_external_call_native_UX": _native_counts(
                re_targets.values(), "UX"
            ),
        },
        "by_category": {
            "reentrancy": re_disposition,
            "unchecked_external_call": unchecked_disposition,
            "authorization": authorization,
        },
        "independent_project_family": {
            "qualified_families": 0,
            "candidate_rows_with_verified_project_family": 0,
            "candidate_rows_missing_project_family_evidence": len(ids),
            "distinct_recorded_address_proxies_not_family_proof": len(
                recorded_addresses
            ),
        },
        "hard_gates": {
            "exact_label_release_hash_pinned": True,
            "exact_label_release_bytes_locally_verified": source_release[
                "annotation_bytes_verified_locally"
            ],
            "applicable_reuse_rights_verified": bool(
                source_release["rights_evidence_paths"]
            ),
            "record_level_review_coverage_verified": False,
            "independent_project_family_verified": False,
            "reserved_training_overlap_clear": False,
            "all_training_eligibility_flags_false": all(
                row.get("training_eligible") is False
                and row.get("evaluation_eligible") is False
                for row in rows
            ),
        },
        "go_no_go": {
            "cohort_created": False,
            "paired_static_smartbert_cascade_comparison_authorized": False,
            "reason": (
                "No category has any source-proxy row clear of reserved overlap, "
                "and the pinned label bytes, reuse rights, record-level review "
                "coverage, and independent project-family mapping are unverified."
            ),
            "smallest_unblocking_evidence": [
                "the exact pinned SCRUBD-CD labels.csv bytes matching the recorded SHA-256",
                "an applicable reuse-rights record for the source and label release",
                "record-level review/adjudication coverage at the retained revision",
                "project-family bindings and a reserved-overlap screen for candidate training rows",
            ],
        },
        "release_complete": release_complete,
    }
    return result, rows


def run(
    pilot_dir: Path,
    re_layer_dir: Path,
    lowlevel_layer_dir: Path,
    review_links_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    roots = [
        path.resolve()
        for path in (
            pilot_dir,
            re_layer_dir,
            lowlevel_layer_dir,
            review_links_dir,
            output_dir,
        )
    ]
    pilot, re_layer, lowlevel_layer, review_links, output = roots
    if output.exists():
        raise FileExistsError(output)
    if not output.is_relative_to(pilot / "derivatives"):
        raise ValueError("Output must be a new versioned derivative under pilot/derivatives")
    delivered = verify_delivery(pilot)
    source_manifest = _load_json(pilot / "source_manifest.json")
    source_release = _source_release(source_manifest)
    if _load_json(re_layer / "manifest.json").get("target_definition_id") != RE_TARGET:
        raise ValueError("Wrong reentrancy parent release")
    if _load_json(lowlevel_layer / "manifest.json").get("protocol") != (
        "scrubd-source-local-native-result-binary-proxy-v3"
    ):
        raise ValueError("Wrong low-level parent release")
    if _load_json(review_links / "manifest.json").get("protocol") != (
        "retained-scrubd-review-provenance-v1"
    ):
        raise ValueError("Wrong review-link release")

    candidates = _rows_by_id(pilot / "public_output/function_candidates.jsonl")
    re_targets = _rows_by_id(re_layer / "source_targets.jsonl")
    lowlevel_targets = _rows_by_id(lowlevel_layer / "source_proxy_targets.jsonl")
    review_rows = _rows_by_id(review_links / "review_provenance_links.jsonl")
    result, rows = assess(
        candidates, re_targets, lowlevel_targets, review_rows, source_release
    )
    if verify_delivery(pilot) != delivered:
        raise ValueError("Delivered pilot changed during intake")

    output.mkdir(parents=True)
    (output / "intake_rows.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    manifest = {
        "protocol": PROTOCOL,
        "generator_sha256": sha256(Path(__file__)),
        "input_sha256": {
            "delivery_manifest": sha256(pilot / "DELIVERY_SHA256.json"),
            "source_manifest": sha256(pilot / "source_manifest.json"),
            "function_candidates": sha256(
                pilot / "public_output/function_candidates.jsonl"
            ),
            "reentrancy_manifest": sha256(re_layer / "manifest.json"),
            "reentrancy_targets": sha256(re_layer / "source_targets.jsonl"),
            "lowlevel_manifest": sha256(lowlevel_layer / "manifest.json"),
            "lowlevel_targets": sha256(lowlevel_layer / "source_proxy_targets.jsonl"),
            "review_links_manifest": sha256(review_links / "manifest.json"),
            "review_links": sha256(review_links / "review_provenance_links.jsonl"),
        },
        "artifact_sha256": {
            "intake_rows.jsonl": sha256(output / "intake_rows.jsonl"),
            "summary.json": sha256(output / "summary.json"),
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--reentrancy-layer-dir", type=Path, required=True)
    parser.add_argument("--lowlevel-layer-dir", type=Path, required=True)
    parser.add_argument("--review-links-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(
        args.pilot_dir,
        args.reentrancy_layer_dir,
        args.lowlevel_layer_dir,
        args.review_links_dir,
        args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
