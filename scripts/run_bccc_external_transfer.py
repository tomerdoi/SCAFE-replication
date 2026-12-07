#!/usr/bin/env python3
"""Run the frozen one-way SCAFE-to-BCCC external agreement experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.datasets.bccc import (  # noqa: E402
    LABEL_COLUMNS,
    VULNERABILITY_COLUMNS,
    admit_binary_cohort,
    extract_archive_features,
    load_labels,
)
from src.ml.baseline_comparison import (  # noqa: E402
    DatasetSpec,
    _fit,
    _metrics,
    canonicalize_training_sources,
    load_scored_frame,
    select_dataset,
    source_identity_hash,
    summarize_repeated_lodo,
)
from src.ml.tree_sitter_structural import PREDICTIVE_FIELDS, VERSION  # noqa: E402


DEFAULT_BCCC_ROOT = Path(
    "/Users/tomer.doitshman/Desktop/D_local/SC_Datasets/BCCC-SCsVul-2024"
)
DEFAULT_SCAFE_INPUT = REPO / "data/derived/sanitized_v1/unified_contract_eval_scored.csv"
DEFAULT_SCAFE_TS = REPO / "data/derived/tree_sitter_pivot/tree_sitter_features.csv.gz"
DEFAULT_OUTPUT = REPO / "data/derived/tree_sitter_pivot/bccc_external"
PROTOCOL = REPO / "docs/SCAFE_TREE_SITTER_PIVOT_PROTOCOL_20261207.md"
SEEDS = (42, 43, 44, 45, 46)
NUISANCE_FEATURES = (
    "n_files", "loc", "comment_ratio", "n_total_tokens",
    "n_unique_tokens", "n_duplicated_lines",
)
SPECS = (
    DatasetSpec("DAppSCAN", group_by_project=True),
    DatasetSpec("DIVE"),
    DatasetSpec("Empirical-Analysis"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_key(path: object, dataset: object) -> str:
    return hashlib.sha256(f"{dataset}\0{path}".encode("utf-8")).hexdigest()


def _load_or_extract_bccc(
    metadata_path: Path,
    archive_path: Path,
    output: Path,
    workers: int,
    reuse: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    labels = load_labels(metadata_path)
    cache = output / "bccc_tree_sitter_features.csv.gz"
    cache_manifest = output / "bccc_tree_sitter_features_manifest.json"
    input_hashes = {
        "metadata_sha256": _sha256(metadata_path),
        "source_archive_sha256": _sha256(archive_path),
    }
    if reuse and cache.exists() and cache_manifest.exists():
        prior = json.loads(cache_manifest.read_text(encoding="utf-8"))
        if prior.get("tree_sitter_version") == VERSION and all(
            prior.get(key) == value for key, value in input_hashes.items()
        ):
            features = pd.read_csv(cache, low_memory=False)
            archive_audit = dict(prior["archive_audit"])
            return labels, features, archive_audit
    features, archive_audit = extract_archive_features(archive_path, workers=workers)
    features.to_csv(cache, index=False, compression="gzip")
    cache_manifest.write_text(
        json.dumps(
            {
                **input_hashes,
                "tree_sitter_version": VERSION,
                "archive_audit": archive_audit,
                "contains_source_text_or_archive_paths": False,
                "bccc_supplied_features_used": False,
                "parser_diagnostics_used_as_predictors": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return labels, features, archive_audit


def _prepare_scafe(scored_path: Path, feature_path: Path) -> tuple[pd.DataFrame, set[str]]:
    frame = load_scored_frame(str(scored_path))
    frame["source_key"] = [
        _source_key(path, dataset)
        for path, dataset in zip(frame["local_source_path"], frame["source_dataset"])
    ]
    ts = pd.read_csv(feature_path, low_memory=False)
    keep = ["source_key", *PREDICTIVE_FIELDS]
    augmented = frame.merge(ts[keep], on="source_key", how="left", validate="many_to_one")
    selected = [select_dataset(augmented, spec) for spec in SPECS]
    train = pd.concat(selected, ignore_index=True)
    train, duplicate_count, conflict_count = canonicalize_training_sources(train)
    train.attrs["same_label_duplicates_removed"] = duplicate_count
    train.attrs["cross_corpus_conflicts_removed"] = conflict_count
    if train[list(PREDICTIVE_FIELDS)].isna().any().any():
        raise ValueError("SCAFE Tree-sitter cache does not cover the training cohort")
    identities = {
        source_identity_hash(path)
        for path in frame["local_source_path"].fillna("").astype(str)
    }
    identities.discard("")
    return train, identities


def _run_transfer(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    views = {
        "tree_sitter": list(PREDICTIVE_FIELDS),
        "nuisance_plus_tree_sitter": list(NUISANCE_FEATURES) + list(PREDICTIVE_FIELDS),
    }
    metrics: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    for view, columns in views.items():
        for seed in SEEDS:
            fitted = _fit(train, columns, "et", random_state=seed)
            probabilities = fitted.predict_probability(test)
            result = _metrics(
                test["y"].to_numpy(dtype=int),
                probabilities,
                dataset="BCCC-SCsVul-2024",
                model="et",
                experiment="one_way_external_agreement",
            )
            result.update(
                feature_view=view,
                random_state=seed,
                n_train=len(train),
                interpretation="agreement_with_automated_labels",
            )
            metrics.append(result)
            prediction = test[["ID", "y", *LABEL_COLUMNS]].copy()
            prediction["y_prob"] = probabilities
            prediction["y_pred"] = (probabilities >= 0.5).astype(int)
            prediction["feature_view"] = view
            prediction["random_state"] = seed
            predictions.append(prediction)
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True)


def _per_class_recall(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (view, seed), group in predictions.groupby(["feature_view", "random_state"]):
        for column in VULNERABILITY_COLUMNS:
            positive = group[column] == 1
            rows.append(
                {
                    "feature_view": view,
                    "random_state": int(seed),
                    "bccc_class": column,
                    "n": int(positive.sum()),
                    "recall_at_0_5": float(group.loc[positive, "y_pred"].mean())
                    if positive.any()
                    else float("nan"),
                    "mean_score": float(group.loc[positive, "y_prob"].mean())
                    if positive.any()
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_BCCC_ROOT / "BCCC-SCsVul-2024.csv")
    parser.add_argument("--sources", type=Path, default=DEFAULT_BCCC_ROOT / "SourceCodes.zip")
    parser.add_argument("--scafe-input", type=Path, default=DEFAULT_SCAFE_INPUT)
    parser.add_argument("--scafe-tree-sitter", type=Path, default=DEFAULT_SCAFE_TS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse-features", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels, features, archive_audit = _load_or_extract_bccc(
        args.metadata,
        args.sources,
        args.output_dir,
        args.workers,
        args.reuse_features,
    )
    train, scafe_identities = _prepare_scafe(args.scafe_input, args.scafe_tree_sitter)
    test, admission_audit = admit_binary_cohort(
        labels,
        features,
        scafe_source_identities=scafe_identities,
    )
    if test["y"].nunique() != 2:
        raise ValueError("Admitted BCCC cohort must contain both binary classes")
    metrics, predictions = _run_transfer(train, test)
    summary_parts = []
    for view, group in metrics.groupby("feature_view"):
        summary_parts.append(summarize_repeated_lodo(group).assign(feature_view=view))
    summary = pd.concat(summary_parts, ignore_index=True)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    predictions.to_csv(args.output_dir / "predictions.csv.gz", index=False, compression="gzip")
    _per_class_recall(predictions).to_csv(args.output_dir / "per_class_recall.csv", index=False)
    parser_summary = (
        test.groupby("ts_status").size().rename("n").reset_index()
    )
    parser_summary.to_csv(args.output_dir / "parser_status.csv", index=False)
    manifest = {
        "profile": "scafe-bccc-external-agreement-v1",
        "protocol_sha256": _sha256(PROTOCOL),
        "inputs": {
            "metadata_sha256": _sha256(args.metadata),
            "source_archive_sha256": _sha256(args.sources),
            "scafe_input_sha256": _sha256(args.scafe_input),
            "scafe_tree_sitter_sha256": _sha256(args.scafe_tree_sitter),
        },
        "archive_audit": archive_audit,
        "admission_audit": admission_audit,
        "training_audit": {
            "n": len(train),
            "positive": int(train["y"].sum()),
            "negative": int((train["y"] == 0).sum()),
            "same_label_duplicates_removed": train.attrs.get("same_label_duplicates_removed", 0),
            "cross_corpus_conflicts_removed": train.attrs.get("cross_corpus_conflicts_removed", 0),
        },
        "seeds": list(SEEDS),
        "model": "Extra Trees",
        "bccc_supplied_features_used": False,
        "archive_paths_used_as_predictors": False,
        "parser_diagnostics_used_as_predictors": False,
        "interpretation": "Agreement with BCCC automated labels; not independently verified security truth.",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"admission_audit": admission_audit}, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
