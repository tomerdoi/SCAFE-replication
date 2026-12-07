"""Leakage-resistant reader for the BCCC-SCsVul-2024 source archive."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import hashlib
from pathlib import Path, PurePosixPath
import re
from typing import Iterable
from zipfile import BadZipFile, ZipFile, ZipInfo

import pandas as pd

from src.ml.tree_sitter_structural import (
    MAX_BYTES,
    PREDICTIVE_FIELDS,
    observe_tree_sitter_structure,
)


LABEL_COLUMNS = (
    "Class01:ExternalBug",
    "Class02:GasException",
    "Class03:MishandledException",
    "Class04:Timestamp",
    "Class05:TransactionOrderDependence",
    "Class06:UnusedReturn",
    "Class07:WeakAccessMod",
    "Class08:CallToUnknown",
    "Class09:DenialOfService",
    "Class10:IntegerUO",
    "Class11:Reentrancy",
    "Class12:NonVulnerable",
)
VULNERABILITY_COLUMNS = LABEL_COLUMNS[:-1]
NON_VULNERABLE_COLUMN = LABEL_COLUMNS[-1]
ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
TOKEN_PATTERN = re.compile(r"[a-zA-Z_]\w*")
MAX_NESTED_ARCHIVE_BYTES = 128 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 200_000


def normalized_source_identity(source: str) -> str:
    """Match SCAFE's comment/whitespace-insensitive source identity."""

    if not source:
        return ""
    normalized = re.sub(r"/\*.*?\*/", " ", source, flags=re.DOTALL)
    normalized = re.sub(r"//.*?$", " ", normalized, flags=re.MULTILINE)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def source_nuisance_features(source: str) -> dict[str, float]:
    """Recompute the six frozen nuisance fields from source text."""

    lines = source.splitlines()
    comment_lines = sum(
        1
        for line in lines
        if line.strip().startswith(("//", "*", "/*"))
    )
    tokens = TOKEN_PATTERN.findall(source)
    meaningful = [line.strip() for line in lines if len(line.strip()) > 20]
    counts: dict[str, int] = {}
    for line in meaningful:
        counts[line] = counts.get(line, 0) + 1
    return {
        "n_files": 1.0,
        "loc": float(len(lines)),
        "comment_ratio": float(comment_lines) / max(1, len(lines)),
        "n_total_tokens": float(max(1, len(tokens))),
        "n_unique_tokens": float(len(set(tokens))),
        "n_duplicated_lines": float(
            sum(count - 1 for count in counts.values() if count > 1)
        ),
    }


def load_labels(path: Path) -> pd.DataFrame:
    """Load only IDs and label columns; supplied BCCC features stay unread."""

    frame = pd.read_csv(path, usecols=["ID", *LABEL_COLUMNS], low_memory=False)
    frame["ID"] = frame["ID"].fillna("").astype(str).str.lower()
    invalid = ~frame["ID"].str.fullmatch(ID_PATTERN)
    if invalid.any():
        raise ValueError(f"BCCC metadata contains {int(invalid.sum())} invalid IDs")
    for column in LABEL_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype(int)
        if not frame[column].isin((0, 1)).all():
            raise ValueError(f"BCCC label {column!r} is not binary")
    original_rows = len(frame)
    frame = frame.groupby("ID", as_index=False, sort=False)[list(LABEL_COLUMNS)].max()
    frame["vulnerable_status"] = frame[list(VULNERABILITY_COLUMNS)].max(axis=1)
    frame["non_vulnerable_status"] = frame[NON_VULNERABLE_COLUMN]
    frame["binary_conflict"] = (
        (frame["vulnerable_status"] == 1)
        & (frame["non_vulnerable_status"] == 1)
    )
    frame["binary_unlabelled"] = (
        (frame["vulnerable_status"] == 0)
        & (frame["non_vulnerable_status"] == 0)
    )
    frame["y"] = frame["vulnerable_status"].astype(int)
    frame.attrs["original_metadata_rows"] = original_rows
    frame.attrs["long_form_rows_aggregated"] = int(original_rows - len(frame))
    return frame


def _safe_solidity_member(info: ZipInfo) -> bool:
    path = PurePosixPath(info.filename)
    return (
        not info.is_dir()
        and path.suffix.casefold() == ".sol"
        and not path.is_absolute()
        and ".." not in path.parts
        and 0 < info.file_size <= MAX_BYTES
        and not (info.flag_bits & 0x1)
    )


def _observe_source(task: tuple[str, bytes]) -> dict[str, object]:
    source_id, raw = task
    source = raw.decode("utf-8", errors="replace")
    identity = normalized_source_identity(source)
    result = observe_tree_sitter_structure(source)
    provenance = result["provenance"]
    return {
        "ID": source_id,
        "source_identity": identity,
        **source_nuisance_features(source),
        **result["values"],
        "ts_status": provenance["status"],
        "ts_source_bytes": provenance["source_bytes"],
        "ts_error_nodes": provenance["error_nodes"],
        "ts_missing_nodes": provenance["missing_nodes"],
    }


def iter_archive_batches(
    source_archive: Path,
    *,
    seen_ids: dict[str, str],
    source_id_conflicts: set[str],
) -> Iterable[list[tuple[str, bytes]]]:
    """Yield one bounded batch per nested archive without extracting sources."""

    with ZipFile(source_archive) as outer:
        nested_infos = sorted(
            (info for info in outer.infolist() if info.filename.casefold().endswith(".zip")),
            key=lambda info: info.filename,
        )
        if not nested_infos or len(nested_infos) > 100:
            raise ValueError("Unexpected BCCC nested-archive count")
        for nested_info in nested_infos:
            if (
                nested_info.file_size <= 0
                or nested_info.file_size > MAX_NESTED_ARCHIVE_BYTES
                or nested_info.flag_bits & 0x1
            ):
                raise ValueError(f"Unsafe nested archive: {nested_info.filename}")
            nested_bytes = outer.read(nested_info)
            try:
                with ZipFile(BytesIO(nested_bytes)) as nested:
                    members = nested.infolist()
                    if len(members) > MAX_ARCHIVE_MEMBERS:
                        raise ValueError("BCCC nested archive has too many members")
                    batch: list[tuple[str, bytes]] = []
                    for info in members:
                        if not _safe_solidity_member(info):
                            continue
                        source_id = PurePosixPath(info.filename).stem.casefold()
                        if not ID_PATTERN.fullmatch(source_id):
                            continue
                        raw = nested.read(info)
                        raw_hash = hashlib.sha256(raw).hexdigest()
                        previous = seen_ids.get(source_id)
                        if previous is not None:
                            if previous != raw_hash:
                                source_id_conflicts.add(source_id)
                            continue
                        seen_ids[source_id] = raw_hash
                        batch.append((source_id, raw))
                    yield batch
            except BadZipFile as error:
                raise ValueError(f"Invalid nested BCCC archive: {nested_info.filename}") from error


def extract_archive_features(
    source_archive: Path,
    *,
    workers: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Extract model-safe raw-source features and aggregate archive diagnostics."""

    seen_ids: dict[str, str] = {}
    source_id_conflicts: set[str] = set()
    records: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        for batch in iter_archive_batches(
            source_archive,
            seen_ids=seen_ids,
            source_id_conflicts=source_id_conflicts,
        ):
            records.extend(executor.map(_observe_source, batch, chunksize=20))
    frame = pd.DataFrame(records)
    if not frame.empty and source_id_conflicts:
        frame = frame.loc[~frame["ID"].isin(source_id_conflicts)].copy()
    expected = {
        "ID", "source_identity", "n_files", "loc", "comment_ratio",
        "n_total_tokens", "n_unique_tokens", "n_duplicated_lines",
        *PREDICTIVE_FIELDS,
    }
    missing = expected.difference(frame.columns)
    if missing:
        raise ValueError(f"BCCC extraction is missing fields: {sorted(missing)}")
    return frame, {
        "unique_archive_ids": len(seen_ids),
        "source_id_content_conflicts": len(source_id_conflicts),
        "extracted_ids": len(frame),
    }


def admit_binary_cohort(
    labels: pd.DataFrame,
    features: pd.DataFrame,
    *,
    scafe_source_identities: set[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the frozen binary/conflict/duplicate/overlap admission policy."""

    merged = labels.merge(features, on="ID", how="inner", validate="one_to_one")
    eligible = merged.loc[
        ~merged["binary_conflict"] & ~merged["binary_unlabelled"]
    ].copy()
    identity_counts = eligible.groupby("source_identity", sort=False)["y"].nunique()
    conflict_identities = set(identity_counts.loc[lambda values: values > 1].index)
    conflict_mask = eligible["source_identity"].isin(conflict_identities)
    without_conflicts = eligible.loc[~conflict_mask].sort_values("ID").copy()
    duplicate_mask = without_conflicts.duplicated("source_identity", keep="first")
    canonical = without_conflicts.loc[~duplicate_mask].copy()
    overlap_mask = canonical["source_identity"].isin(scafe_source_identities)
    admitted = canonical.loc[~overlap_mask].reset_index(drop=True)
    audit = {
        "metadata_rows": int(labels.attrs.get("original_metadata_rows", len(labels))),
        "metadata_unique_admissible_ids": len(labels),
        "long_form_rows_aggregated": int(labels.attrs.get("long_form_rows_aggregated", 0)),
        "source_rows": len(features),
        "missing_source": int(len(labels) - len(merged)),
        "binary_conflict_rows": int(merged["binary_conflict"].sum()),
        "binary_unlabelled_rows": int(merged["binary_unlabelled"].sum()),
        "duplicate_label_conflict_rows": int(conflict_mask.sum()),
        "same_label_duplicate_rows": int(duplicate_mask.sum()),
        "scafe_overlap_rows": int(overlap_mask.sum()),
        "admitted_rows": len(admitted),
        "admitted_positive": int(admitted["y"].sum()),
        "admitted_negative": int((admitted["y"] == 0).sum()),
    }
    return admitted, audit
