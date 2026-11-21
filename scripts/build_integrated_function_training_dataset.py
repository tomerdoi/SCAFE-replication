#!/usr/bin/env python3
"""Create a single provenance-preserving SCAFE function-level CSV.

The release joins three local inputs without pretending that their labels have
the same meaning:

* AST-injected synthetic functions: target-positive training candidates only;
* CVE-localized functions: traceable provisional source claims; and
* the existing SCAFE unified function inventory: preserved inspection/source
  assertions, with its original eligibility blockers unchanged.

The exporter deliberately leaves all rows training/evaluation-ineligible.  A
future admission process must first resolve reserved-family overlap, source-code
rights, clone/fork grouping, target alignment, and frozen grouped splits.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
from itertools import chain
import json
from pathlib import Path
import sys
from typing import Any, Iterator

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from function_reserved_overlap import named_function_fragments


VERSION = "scafe-integrated-function-training-inventory-v1"
CATEGORIES = ("reentrancy", "unchecked_external_call", "authorization")
SYNTHETIC_TYPES = {
    "reentrancy": ("reentrancy", "narrow_positive: synthetic AST-injected reentrancy"),
    "unchecked_send": (
        "unchecked_external_call",
        "narrow_positive: synthetic AST-injected unchecked send; not all unchecked external calls",
    ),
}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def code_point_at_utf8_offset(code: str, offset: int) -> int:
    raw = code.encode()
    if offset < 0 or offset > len(raw):
        raise ValueError("Injected-region UTF-8 byte offset is outside code")
    return len(raw[:offset].decode("utf-8", errors="strict"))


def empty_categories() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    return (
        {category: "" for category in CATEGORIES},
        {category: "false" for category in CATEGORIES},
        {category: "" for category in CATEGORIES},
    )


def blocker_list(value: str) -> list[str]:
    """Accept a prior JSON list or the older semicolon-separated inventory field."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [item for item in value.split(";") if item]
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError("Eligibility blockers must be a JSON list or semicolon-separated strings")
    return parsed


def standard_row(
    *,
    record_id: str,
    source_collection: str,
    source_release: str,
    code_origin: str,
    provenance_tier: str,
    code: str,
    family: str,
    family_status: str,
    rights_status: str,
    reserved_status: str,
    labels: dict[str, str],
    masks: dict[str, str],
    scopes: dict[str, str],
    source_metadata: dict[str, Any],
    non_model_evidence: dict[str, Any],
    blockers: list[str],
) -> dict[str, str]:
    return {
        "record_id": record_id,
        "source_collection": source_collection,
        "source_release": source_release,
        "code_origin": code_origin,
        "label_provenance_tier": provenance_tier,
        "function_code": code,
        "function_sha256": sha256_text(code),
        "project_clone_family": family,
        "family_status": family_status,
        "reuse_rights_status": rights_status,
        "reserved_exclusion_status": reserved_status,
        "reentrancy_label": labels["reentrancy"],
        "reentrancy_observed": masks["reentrancy"],
        "reentrancy_label_scope": scopes["reentrancy"],
        "unchecked_external_call_label": labels["unchecked_external_call"],
        "unchecked_external_call_observed": masks["unchecked_external_call"],
        "unchecked_external_call_label_scope": scopes["unchecked_external_call"],
        "authorization_label": labels["authorization"],
        "authorization_observed": masks["authorization"],
        "authorization_label_scope": scopes["authorization"],
        "synthetic_training_only": str(code_origin == "synthetic").lower(),
        "training_eligible": "false",
        "evaluation_eligible": "false",
        "split": "",
        "training_eligibility_blockers_json": json_cell(blockers),
        "source_metadata_json": json_cell(source_metadata),
        "non_model_evidence_json": json_cell(non_model_evidence),
    }


def synthetic_rows(root: Path, max_records: int | None) -> tuple[Iterator[dict[str, str]], dict[str, Any]]:
    parquet_files = sorted(root.glob("part-*.parquet"))
    if len(parquet_files) != 23:
        raise ValueError(f"Expected 23 synthetic Parquet shards, found {len(parquet_files)}")
    root_hashes = {path.name: sha256_file(path) for path in parquet_files}
    stats: dict[str, Any] = {
        "parquet_sha256": root_hashes,
        "source_rows_seen": 0,
        "target_relevant_source_rows": 0,
        "emitted_function_rows": 0,
        "skipped": Counter(),
        "source_type_counts": Counter(),
    }

    def iterate() -> Iterator[dict[str, str]]:
        emitted = 0
        for parquet_path in parquet_files:
            reader = pq.ParquetFile(parquet_path)
            for batch in reader.iter_batches(
                batch_size=512,
                columns=[
                    "filename",
                    "code",
                    "source_contract",
                    "vulnerability_type",
                    "injection_mode",
                    "template_name",
                    "solidity_version",
                    "injected_regions",
                    "subset",
                ],
            ):
                for item in batch.to_pylist():
                    stats["source_rows_seen"] += 1
                    vulnerability_type = str(item["vulnerability_type"])
                    stats["source_type_counts"][vulnerability_type] += 1
                    mapping = SYNTHETIC_TYPES.get(vulnerability_type)
                    if mapping is None:
                        continue
                    stats["target_relevant_source_rows"] += 1
                    code = item["code"]
                    try:
                        regions = json.loads(item["injected_regions"])
                        vulnerable = [
                            region
                            for region in regions
                            if isinstance(region, dict) and region.get("component") == "vulnerable_code"
                        ]
                        spans = [
                            (
                                code_point_at_utf8_offset(code, int(region["start_byte"])),
                                code_point_at_utf8_offset(code, int(region["end_byte"])),
                                region,
                            )
                            for region in vulnerable
                        ]
                        if not spans:
                            stats["skipped"]["no_vulnerable_code_region"] += 1
                            continue
                        functions = list(named_function_fragments(code))
                    except (KeyError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                        stats["skipped"][f"parse:{type(exc).__name__}"] += 1
                        continue
                    owners = []
                    for start, end, region in spans:
                        matches = [
                            function
                            for function in functions
                            if function["start_character"] <= start < end <= function["end_character"]
                        ]
                        if len(matches) != 1:
                            stats["skipped"]["injection_not_in_one_named_implemented_function"] += 1
                            owners = []
                            break
                        owners.append((matches[0], region))
                    if not owners:
                        continue
                    category, scope = mapping
                    labels, masks, scopes = empty_categories()
                    labels[category] = "1"
                    masks[category] = "true"
                    scopes[category] = scope
                    # Coupled rows can contain several vulnerable regions.  Emit
                    # each distinct enclosing function once, preserving all
                    # matching injected spans in non-model metadata.
                    by_function: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
                    for function, region in owners:
                        digest = sha256_text(function["code"])
                        by_function.setdefault(digest, (function, []))[1].append(region)
                    for digest, (function, contained_regions) in sorted(by_function.items()):
                        source_contract = str(item["source_contract"])
                        record_id = (
                            f"sc-ast-injected:{item['filename']}:{function['owner']}:{function['name']}:{digest}"
                        )
                        yield standard_row(
                            record_id=record_id,
                            source_collection="nguyenlab/sc-ast-injected",
                            source_release="8263fdecd75ae0fbd2700b5a4e12c3495633f2c7",
                            code_origin="synthetic",
                            provenance_tier="synthetic_injection_ground_truth_with_lexical_function_mapping",
                            code=function["code"],
                            family=f"synthetic_base_contract:{source_contract}",
                            family_status="all generated variants of source_contract must remain grouped",
                            rights_status="dataset card declares MIT; underlying base-contract terms and redistribution status remain separate",
                            reserved_status="not_screened; never eligible until reserved-family screen passes",
                            labels=labels,
                            masks=masks,
                            scopes=scopes,
                            source_metadata={
                                "filename": item["filename"],
                                "source_contract": source_contract,
                                "vulnerability_type": vulnerability_type,
                                "injection_mode": item["injection_mode"],
                                "template_name": item["template_name"],
                                "solidity_version": item["solidity_version"],
                                "subset": item["subset"],
                                "synthetic_dataset_shard": parquet_path.name,
                                "function_binding_method": (
                                    "conservative_lexical_named_implemented_function_containment; "
                                    "not compiler-AST verified"
                                ),
                            },
                            non_model_evidence={
                                "all_injected_regions": regions,
                                "function_owner": function["owner"],
                                "function_name": function["name"],
                                "function_span_characters": [
                                    function["start_character"],
                                    function["end_character"],
                                ],
                                "contained_vulnerable_regions": contained_regions,
                            },
                            blockers=[
                                "reserved_DAppSCAN_project_clone_exclusion_not_screened",
                                "underlying_base_contract_rights_not_qualified",
                                "clone_family_closure_pending",
                                "frozen_grouped_split_pending",
                            ],
                        )
                        emitted += 1
                        stats["emitted_function_rows"] += 1
                        if max_records is not None and emitted >= max_records:
                            return

    return iterate(), stats


def cve_rows(csv_path: Path) -> Iterator[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with csv_path.open(encoding="utf-8", newline="") as stream:
        for item in csv.DictReader(stream):
            labels, masks, scopes = empty_categories()
            for category in CATEGORIES:
                labels[category] = item[f"{category}_label"]
                masks[category] = item[f"{category}_observed"]
                scopes[category] = item[f"{category}_label_scope"]
            yield standard_row(
                record_id=f"cve:{item['record_id']}",
                source_collection="CVE-Smart-Contracts",
                source_release=item["source_dataset_version"],
                code_origin="real_public_onchain_or_project_artifact",
                provenance_tier=item["label_provenance_tier"],
                code=item["function_code"],
                family=item["project_clone_family"],
                family_status=item["family_status"],
                rights_status=item["reuse_rights_status"],
                reserved_status=item["reserved_exclusion_status"],
                labels=labels,
                masks=masks,
                scopes=scopes,
                source_metadata={
                    "source_archive_sha256": item["source_archive_sha256"],
                    "source_claim_ids": json.loads(item["source_claim_ids_json"]),
                    "source_taxonomy_claims": json.loads(item["source_taxonomy_claims_json"]),
                },
                non_model_evidence={
                    "localizations": json.loads(item["localizations_json"]),
                    "source_context_reference": item["source_context_reference"],
                },
                blockers=blocker_list(item["training_eligibility_blockers"]),
            )


def pilot_rows(unified_path: Path) -> Iterator[dict[str, str]]:
    with unified_path.open(encoding="utf-8") as stream:
        for raw in stream:
            item = json.loads(raw)
            model = item["model_input"]
            labels, masks, scopes = empty_categories()
            # Preserve only the canonical view here. Distinct source assertions
            # are retained in metadata rather than silently pooled.
            for category in CATEGORIES:
                label = item["canonical_labels"][category]
                observed = item["canonical_observation_mask"][category]
                if observed:
                    labels[category] = "1" if label else "0"
                    masks[category] = "true"
                    scopes[category] = "canonical label as retained by unified source release"
            provenance = item["provenance"]
            yield standard_row(
                record_id=f"pilot:{item['record_id']}",
                source_collection=str(provenance["source"]),
                source_release=str(provenance["source_revision"]),
                code_origin="real_public_or_source_claim_pending_per_artifact_rights",
                provenance_tier="source_claim_or_unknown",
                code=model["model_code"],
                family=(
                    str(provenance.get("project_id"))
                    if provenance.get("project_id")
                    else f"source_identity:{provenance['source_identity']}"
                ),
                family_status="existing pilot grouping and reserved controls retained; not an independence proof",
                rights_status=str(provenance["license_status"]),
                reserved_status=str(item["reserved_evaluation_overlap"]),
                labels=labels,
                masks=masks,
                scopes=scopes,
                source_metadata={
                    "schema_version": item["schema_version"],
                    "source_identity": provenance["source_identity"],
                    "original_source_claim": item.get("original_source_claim"),
                    "source_label_assertions": item.get("source_label_assertions", []),
                    "ai_assessments": item.get("ai_assessments", {}),
                },
                non_model_evidence={
                    "group_constraints_by_release": item.get("group_constraints_by_release", []),
                    "eligibility_blockers": item.get("eligibility_blockers", []),
                },
                blockers=item.get("eligibility_blockers", ["existing_release_eligibility_not_qualified"]),
            )


def build(
    synthetic_root: Path,
    cve_csv: Path,
    pilot_unified: Path,
    output_dir: Path,
    max_synthetic_records: int | None,
) -> dict[str, Any]:
    synthetic_root, cve_csv, pilot_unified, output_dir = (
        path.resolve() for path in (synthetic_root, cve_csv, pilot_unified, output_dir)
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output_dir}")
    if not cve_csv.is_file() or not pilot_unified.is_file():
        raise FileNotFoundError("CVE inventory or pilot unified release is missing")
    synthetic_iter, synthetic_stats = synthetic_rows(synthetic_root, max_synthetic_records)
    output_dir.mkdir(parents=True)
    output_csv = output_dir / "scafe_integrated_function_dataset.csv"
    fields: list[str] | None = None
    total = Counter()
    category_observed = Counter()
    source_counts = Counter()
    seen_record_ids: set[str] = set()
    seen_body_by_source: set[tuple[str, str]] = set()
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer: csv.DictWriter[str] | None = None
        for row in chain(synthetic_iter, cve_rows(cve_csv), pilot_rows(pilot_unified)):
            if row["record_id"] in seen_record_ids:
                raise ValueError(f"Duplicate integrated record ID: {row['record_id']}")
            seen_record_ids.add(row["record_id"])
            body_key = (row["source_collection"], row["function_sha256"])
            if body_key in seen_body_by_source:
                total["same_source_duplicate_function_body_retained_as_distinct_variant"] += 1
            seen_body_by_source.add(body_key)
            if fields is None:
                fields = list(row)
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
            assert writer is not None
            if set(row) != set(fields):
                raise ValueError("Integrated row schema changed")
            writer.writerow(row)
            total["rows"] += 1
            source_counts[row["source_collection"]] += 1
            for category in CATEGORIES:
                if row[f"{category}_observed"] == "true":
                    category_observed[category] += 1
    if fields is None:
        raise ValueError("No rows emitted")
    manifest = {
        "protocol": VERSION,
        "inputs": {
            "synthetic_root": str(synthetic_root),
            "cve_csv": str(cve_csv),
            "cve_csv_sha256": sha256_file(cve_csv),
            "pilot_unified": str(pilot_unified),
            "pilot_unified_sha256": sha256_file(pilot_unified),
        },
        "synthetic": {
            **synthetic_stats,
            "skipped": dict(sorted(synthetic_stats["skipped"].items())),
            "source_type_counts": dict(sorted(synthetic_stats["source_type_counts"].items())),
        },
        "rows": total["rows"],
        "source_row_counts": dict(sorted(source_counts.items())),
        "observed_positive_cells_by_category": dict(sorted(category_observed.items())),
        "local_archives_not_imported_as_rows": {
            "Bastet-main.zip": (
                "Apache-2.0 tooling archive only; its labeled dataset/report/code payload is not embedded"
            ),
            "smart-contract-vuln-dataset-master.zip": (
                "advertised data archives are Git-LFS pointer files and documented sources include reserved DAppSCAN"
            ),
        },
        "training_eligible_rows": 0,
        "evaluation_eligible_rows": 0,
        "frozen_splits": 0,
        "csv_sha256": sha256_file(output_csv),
        "limitations": [
            "Synthetic rows are training-only candidates and are never final evaluation.",
            "Synthetic injection-to-function containment is conservative lexical mapping, not compiler-AST verification.",
            "Only synthetic reentrancy and unchecked_send map to the three requested targets; access remains unmapped to authorization.",
            "No absent label becomes negative.",
            "No source has passed reserved DAppSCAN/family screening in this integrated release.",
            "Source-specific assertions remain metadata and are not silently pooled with canonical labels.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (output_dir / "DATASET_CARD.md").write_text(
        "\n".join(
            [
                "# Integrated SCAFE function dataset",
                "",
                "This CSV is an intake/integration release. `function_code` is the only model-input",
                "field; `source_metadata_json` and `non_model_evidence_json` must never be fed to a model.",
                "",
                "Synthetic AST-injection labels are limited to reentrancy and the narrower unchecked-send",
                "subcategory. Access injections, CVE generic access-control labels, missing source claims,",
                "and unmarked functions are not converted into authorization or negative labels.",
                "",
                "Synthetic byte regions are contained in one named implemented function using a conservative",
                "lexical parser. This is not compiler-AST verification and remains an admission blocker.",
                "",
                "No record is currently eligible for training/evaluation: reserved overlap, original",
                "source-code rights, clone-family closure, target alignment, and grouped split gates remain.",
                "",
            ]
        )
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-root", type=Path, required=True)
    parser.add_argument("--cve-csv", type=Path, required=True)
    parser.add_argument("--pilot-unified", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-synthetic-records", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                args.synthetic_root,
                args.cve_csv,
                args.pilot_unified,
                args.output_dir,
                args.max_synthetic_records,
            ),
            indent=2,
            sort_keys=True,
            default=dict,
        )
    )


if __name__ == "__main__":
    main()
