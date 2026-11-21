#!/usr/bin/env python3
"""Build a provenance-bound function inventory from a CVE Smart Contracts zip.

This is an intake/export utility, not a training-data admission shortcut.  It
preserves function-localized CVE claims and maps only deliberately narrow target
definitions:

* reentrancy: SWC-107 or Iuliano-DiNucci 1A1;
* unchecked external call: SWC-104 only (not broader failed-call labels); and
* authorization: CWE-862 or CWE-863 only (not generic access-control labels).

All other target cells remain unknown.  The exporter never creates a negative
label from an unmentioned category and marks third-party source-code reuse as
unverified, so every output row is training-ineligible until a separate rights,
reserved-family, and grouping admission process qualifies it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
from collections import Counter
from typing import Any


VERSION = "scafe-cve-function-inventory-v1"
CATEGORIES = ("reentrancy", "unchecked_external_call", "authorization")
CVE_ROOT = "CVE-Smart-Contracts-2026-08-14/"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def source_text(artifact: dict[str, Any], source_path: str) -> str:
    """Extract the compiler source string without running or trusting artifact code."""
    value = artifact.get("SourceCode")
    if not isinstance(value, str) or not value:
        raise ValueError("Artifact has no nonempty SourceCode string")
    # Etherscan sometimes wraps a standard-json object in an extra pair of braces.
    candidate = value[1:-1] if value.startswith("{{") and value.endswith("}}") else value
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return value.replace("\r\n", "\n").replace("\r", "\n")
    sources = parsed.get("sources") if isinstance(parsed, dict) else None
    if not isinstance(sources, dict):
        return value.replace("\r\n", "\n").replace("\r", "\n")
    unit = sources.get(source_path)
    if not isinstance(unit, dict) or not isinstance(unit.get("content"), str):
        raise ValueError(f"Standard-json source unit missing: {source_path}")
    return unit["content"].replace("\r\n", "\n").replace("\r", "\n")


def category_cells(label_sets: dict[str, set[str]]) -> tuple[dict[str, int | None], dict[str, bool], dict[str, str | None]]:
    labels: dict[str, int | None] = dict.fromkeys(CATEGORIES)
    masks: dict[str, bool] = dict.fromkeys(CATEGORIES, False)
    scopes: dict[str, str | None] = dict.fromkeys(CATEGORIES)
    if "SWC-107" in label_sets["SWC"] or "1A1" in label_sets["IulianoDiNucci2026"]:
        labels["reentrancy"] = 1
        masks["reentrancy"] = True
        scopes["reentrancy"] = "narrow_positive: SWC-107 or IulianoDiNucci2026 1A1"
    if "SWC-104" in label_sets["SWC"]:
        labels["unchecked_external_call"] = 1
        masks["unchecked_external_call"] = True
        scopes["unchecked_external_call"] = "narrow_positive: SWC-104 unchecked call return value"
    if {"CWE-862", "CWE-863"} & label_sets["CWE"]:
        labels["authorization"] = 1
        masks["authorization"] = True
        scopes["authorization"] = "narrow_positive: CWE-862 missing authorization or CWE-863 incorrect authorization"
    return labels, masks, scopes


def labels_for(record: dict[str, Any]) -> tuple[dict[str, set[str]], dict[str, Any]]:
    labels = record.get("labels")
    if not isinstance(labels, dict):
        raise ValueError("CVE label record has no taxonomy labels")
    values: dict[str, set[str]] = {}
    compact: dict[str, Any] = {}
    for taxonomy, value in labels.items():
        primary = value.get("primary") if isinstance(value, dict) else None
        secondary = value.get("secondary") if isinstance(value, dict) else None
        identifiers = {
            entry["id"]
            for entry in [primary, *(secondary or [])]
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        }
        values[taxonomy] = identifiers
        compact[taxonomy] = {
            "ids": sorted(identifiers),
            "primary": primary if isinstance(primary, dict) else None,
        }
    for taxonomy in ("SWC", "CWE", "IulianoDiNucci2026"):
        values.setdefault(taxonomy, set())
    return values, compact


def build(cve_zip: Path, bastet_zip: Path, unified_zip: Path, output_dir: Path) -> dict[str, Any]:
    cve_zip, bastet_zip, unified_zip, output_dir = (
        path.resolve() for path in (cve_zip, bastet_zip, unified_zip, output_dir)
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output_dir}")
    for path in (cve_zip, bastet_zip, unified_zip):
        if not path.is_file():
            raise FileNotFoundError(path)

    input_hashes = {path.name: sha256_file(path) for path in (cve_zip, bastet_zip, unified_zip)}
    with zipfile.ZipFile(cve_zip) as archive:
        needed = {
            CVE_ROOT + "metadata.json",
            CVE_ROOT + "data/index.csv",
            CVE_ROOT + "labeling/labels.json",
            CVE_ROOT + "localization/locations.json",
        }
        names = set(archive.namelist())
        missing = sorted(needed - names)
        if missing:
            raise ValueError(f"CVE archive lacks required members: {missing}")
        metadata = json.load(archive.open(CVE_ROOT + "metadata.json"))
        label_records = json.load(archive.open(CVE_ROOT + "labeling/labels.json"))["records"]
        locations = json.load(archive.open(CVE_ROOT + "localization/locations.json"))
        index_rows = {
            row["cve_id"]: row
            for row in csv.DictReader(io.TextIOWrapper(archive.open(CVE_ROOT + "data/index.csv"), encoding="utf-8"))
        }
        rows: list[dict[str, str]] = []
        skipped = Counter()
        for cve_id in sorted(locations):
            index = index_rows.get(cve_id)
            label_record = label_records.get(cve_id)
            if index is None or label_record is None:
                skipped["missing_index_or_label"] += 1
                continue
            if index.get("refuted") != "f":
                skipped["refuted"] += 1
                continue
            label_sets, source_taxonomies = labels_for(label_record)
            category_labels, category_masks, category_scopes = category_cells(label_sets)
            claim_source = label_record.get("source", {})
            for position, location in enumerate(locations[cve_id].get("locations", [])):
                artifact_path = location.get("artifact")
                source_path = location.get("source_path")
                function = location.get("function")
                if not isinstance(artifact_path, str) or not isinstance(source_path, str) or not isinstance(function, dict):
                    skipped["malformed_location"] += 1
                    continue
                member = CVE_ROOT + artifact_path
                if member not in names:
                    skipped["missing_artifact"] += 1
                    continue
                try:
                    artifact_bytes = archive.read(member)
                    artifact = json.loads(artifact_bytes)
                    code = source_text(artifact, source_path)
                    start = int(function["start_line"])
                    end = int(function["end_line"])
                    if start < 1 or end < start:
                        raise ValueError("invalid function line span")
                    source_lines = code.splitlines(keepends=True)
                    if end > len(source_lines):
                        raise ValueError("function span outside source")
                    fragment = "".join(source_lines[start - 1 : end])
                    signature = str(function["signature"])
                    function_name = signature.split("(", 1)[0]
                    if not re.search(rf"\b(?:function|constructor)\s+{re.escape(function_name)}\b", fragment):
                        raise ValueError("declared function name not found in localized fragment")
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    skipped[f"unextractable:{type(exc).__name__}"] += 1
                    continue
                address = index.get("addr") or index.get("src_addr") or ""
                family = f"{index.get('chain') or 'unknown'}:{address.lower()}" if address else f"cve:{cve_id}"
                record_id = f"cve-smart-contracts:{cve_id}:{position}"
                rows.append(
                    {
                        "record_id": record_id,
                        "source_dataset": "CVE-Smart-Contracts",
                        "source_dataset_version": str(metadata["dataset"]["version"]),
                        "source_archive_sha256": input_hashes[cve_zip.name],
                        "source_claim_id": cve_id,
                        "source_claim_kind": "CVE claim with reviewed function localization; claim itself is not independently verified",
                        "cve_label_classification": str(label_record.get("classification", "")),
                        "source_label_origin": str(claim_source.get("kind", "unknown")),
                        "source_label_decision_json": json_cell(claim_source),
                        "source_taxonomy_labels_json": json_cell(source_taxonomies),
                        "non_model_localization_summary": str(locations[cve_id].get("summary", "")),
                        "artifact_path": artifact_path,
                        "artifact_sha256": sha256_bytes(artifact_bytes),
                        "source_path": source_path,
                        "chain": index.get("chain", ""),
                        "contract_name": location.get("contract", ""),
                        "function_signature": signature,
                        "function_kind": str(function.get("kind", "")),
                        "function_visibility": str(function.get("visibility", "")),
                        "function_start_line": str(start),
                        "function_end_line": str(end),
                        "non_model_localized_statements_json": json_cell(location.get("statements", [])),
                        "non_model_entry_points_json": json_cell(location.get("entry_points", [])),
                        "function_sha256": sha256_bytes(fragment.encode()),
                        "function_code": fragment,
                        "source_context_sha256": sha256_bytes(code.encode()),
                        "source_context_reference": f"{artifact_path}:{source_path}",
                        "etherscan_license_type": str(artifact.get("LicenseType", "")),
                        "code_origin": "real_public_onchain_or_project_artifact",
                        "label_provenance_tier": "traceable_provisional",
                        "reuse_rights_status": "third_party_source_terms_unverified; CVE dataset CC-BY does not relicense source code",
                        "project_clone_family": family,
                        "family_status": "address_bound_only; clone/fork closure pending",
                        "reserved_exclusion_status": "not_screened; never eligible until reserved-family screen passes",
                        "reentrancy_label": "" if category_labels["reentrancy"] is None else str(category_labels["reentrancy"]),
                        "reentrancy_observed": str(category_masks["reentrancy"]).lower(),
                        "reentrancy_label_scope": category_scopes["reentrancy"] or "",
                        "unchecked_external_call_label": "" if category_labels["unchecked_external_call"] is None else str(category_labels["unchecked_external_call"]),
                        "unchecked_external_call_observed": str(category_masks["unchecked_external_call"]).lower(),
                        "unchecked_external_call_label_scope": category_scopes["unchecked_external_call"] or "",
                        "authorization_label": "" if category_labels["authorization"] is None else str(category_labels["authorization"]),
                        "authorization_observed": str(category_masks["authorization"]).lower(),
                        "authorization_label_scope": category_scopes["authorization"] or "",
                        "training_eligible": "false",
                        "training_eligibility_blockers": "third_party_code_rights_unverified;reserved_exclusion_not_screened;clone_family_not_closed;no_frozen_group_split",
                        "evaluation_eligible": "false",
                        "split": "",
                    }
                )
    if not rows:
        raise ValueError("No localized CVE functions could be extracted")
    # A function may be localized by several CVE claims (and may occur at more
    # than one deployment address).  Preserve every claim in metadata but emit
    # each exact code body once so a learner cannot upweight a function merely
    # because it has duplicate claim records.
    by_hash: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_hash.setdefault(row["function_sha256"], []).append(row)
    deduplicated_rows: list[dict[str, str]] = []
    for function_hash, claims in sorted(by_hash.items()):
        base = dict(claims[0])
        base["record_id"] = f"cve-smart-contracts:function:{function_hash}"
        base["source_claim_id"] = ""
        base["source_taxonomy_labels_json"] = ""
        base["source_label_decision_json"] = ""
        base["non_model_localization_summary"] = ""
        base["artifact_path"] = ""
        base["artifact_sha256"] = ""
        base["source_path"] = ""
        base["chain"] = ""
        base["contract_name"] = ""
        base["function_signature"] = ""
        base["function_kind"] = ""
        base["function_visibility"] = ""
        base["function_start_line"] = ""
        base["function_end_line"] = ""
        base["non_model_localized_statements_json"] = ""
        base["non_model_entry_points_json"] = ""
        base["source_context_sha256"] = ""
        base["source_context_reference"] = ""
        base["etherscan_license_type"] = ""
        base["project_clone_family"] = ""
        base["source_claim_ids_json"] = json_cell(sorted({claim["source_claim_id"] for claim in claims}))
        base["localizations_json"] = json_cell(
            [
                {
                    "artifact_path": claim["artifact_path"],
                    "artifact_sha256": claim["artifact_sha256"],
                    "claim_id": claim["source_claim_id"],
                    "claim_classification": claim["cve_label_classification"],
                    "contract_name": claim["contract_name"],
                    "context_reference": claim["source_context_reference"],
                    "context_sha256": claim["source_context_sha256"],
                    "end_line": claim["function_end_line"],
                    "etherscan_license_type": claim["etherscan_license_type"],
                    "function_kind": claim["function_kind"],
                    "function_signature": claim["function_signature"],
                    "function_visibility": claim["function_visibility"],
                    "source_path": claim["source_path"],
                    "start_line": claim["function_start_line"],
                    "entry_points": json.loads(claim["non_model_entry_points_json"]),
                    "localized_statements": json.loads(claim["non_model_localized_statements_json"]),
                    "localization_summary": claim["non_model_localization_summary"],
                    "label_decision": json.loads(claim["source_label_decision_json"]),
                }
                for claim in claims
            ]
        )
        base["source_taxonomy_claims_json"] = json_cell(
            {
                claim["source_claim_id"]: json.loads(claim["source_taxonomy_labels_json"])
                for claim in claims
            }
        )
        family_ids = sorted({claim["project_clone_family"] for claim in claims})
        base["project_clone_family_ids_json"] = json_cell(family_ids)
        base["project_clone_family"] = f"exact_function_body:{function_hash}"
        base["family_status"] = (
            "exact-body group frozen within this release; address/fork/clone closure pending"
        )
        for category in CATEGORIES:
            observed = any(claim[f"{category}_observed"] == "true" for claim in claims)
            base[f"{category}_observed"] = str(observed).lower()
            base[f"{category}_label"] = "1" if observed else ""
            scopes = sorted(
                {
                    claim[f"{category}_label_scope"]
                    for claim in claims
                    if claim[f"{category}_label_scope"]
                }
            )
            base[f"{category}_label_scope"] = " | ".join(scopes)
        deduplicated_rows.append(base)
    rows = deduplicated_rows
    rows.sort(key=lambda row: row["record_id"])
    output_dir.mkdir(parents=True)
    fieldnames = list(rows[0])
    csv_path = output_dir / "scafe_function_training_inventory.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    source_status = {
        "CVE-Smart-Contracts-2026-08-14.zip": {
            "status": "extracted_traceable_provisional_function_claims",
            "note": "Only narrow positive mappings are observed; all source-code reuse and reserved/family checks remain pending.",
        },
        "Bastet-main.zip": {
            "status": "not_extracted_no_labeled_dataset_artifact",
            "note": "The archive contains software and a pointer to a separately hosted refactored dataset, not the labeled data itself.",
        },
        "smart-contract-vuln-dataset-master.zip": {
            "status": "not_extracted_payloads_are_git_lfs_pointers",
            "note": "The bundled benchmark payloads are Git-LFS pointer files. Its documented sources include reserved DAppSCAN, so no rows are imported.",
        },
    }
    observed = {
        category: sum(row[f"{category}_observed"] == "true" for row in rows)
        for category in CATEGORIES
    }
    positive = {
        category: sum(row[f"{category}_label"] == "1" for row in rows)
        for category in CATEGORIES
    }
    summary = {
        "protocol": VERSION,
        "input_archives_sha256": input_hashes,
        "source_status": source_status,
        "function_location_claims_before_exact_body_deduplication": sum(len(claims) for claims in by_hash.values()),
        "rows": len(rows),
        "unique_function_hashes": len({row["function_sha256"] for row in rows}),
        "unique_address_bound_families": len(
            {
                family
                for row in rows
                for family in json.loads(row["project_clone_family_ids_json"])
            }
        ),
        "observed_cells_by_category": observed,
        "positive_cells_by_category": positive,
        "negative_cells_by_category": {category: 0 for category in CATEGORIES},
        "skipped_locations": dict(sorted(skipped.items())),
        "training_eligible_rows": 0,
        "evaluation_eligible_rows": 0,
        "splits": 0,
        "csv_sha256": sha256_file(csv_path),
    }
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "DATASET_CARD.md").write_text(
        "\n".join(
            [
                "# SCAFE function training inventory",
                "",
                "This is a provenance-rich local intake CSV, not an admitted training or evaluation cohort.",
                "Each row is a CVE claim localized to one function. Only narrow source-positive mappings are",
                "observed; unmentioned target categories are masked as unknown, never negative.",
                "",
                "- `reentrancy`: SWC-107 or Iuliano-DiNucci 1A1 only.",
                "- `unchecked_external_call`: SWC-104 only.",
                "- `authorization`: CWE-862 or CWE-863 only.",
                "",
                "The CVE release states that it does not independently verify CVE claims. Its CC-BY grant",
                "does not relicense third-party source code. No row is training/evaluation eligible until",
                "source-code rights, DAppSCAN/reserved-family exclusion, clone/fork grouping, and frozen",
                "development splits are separately qualified.",
                "",
                "The `localizations_json` column intentionally preserves all duplicate-claim provenance and",
                "can exceed Python's default `csv` field-size limit. Consumers using `csv.DictReader` must",
                "call `csv.field_size_limit(sys.maxsize)` before reading it.",
                "",
                f"Rows: {len(rows)}; observed category cells: {json.dumps(observed, sort_keys=True)}.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cve-zip", type=Path, required=True)
    parser.add_argument("--bastet-zip", type=Path, required=True)
    parser.add_argument("--unified-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.cve_zip, args.bastet_zip, args.unified_zip, args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
