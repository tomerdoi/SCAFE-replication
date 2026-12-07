#!/usr/bin/env python3
"""Run the prespecified Tree-sitter structural SCAFE pivot experiment."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ml.baseline_comparison import (  # noqa: E402
    DatasetSpec,
    load_scored_frame,
    run_repeated_leave_one_dataset_out,
    source_feature_columns,
    summarize_repeated_lodo,
)
from src.ml.tree_sitter_structural import (  # noqa: E402
    PREDICTIVE_FIELDS,
    VERSION,
    observe_tree_sitter_structure,
)
from src.source_sanitization import read_source_record  # noqa: E402


DEFAULT_INPUT = REPO / "data/derived/sanitized_v1/unified_contract_eval_scored.csv"
DEFAULT_OUTPUT = REPO / "data/derived/tree_sitter_pivot"
PROTOCOL = REPO / "docs/SCAFE_TREE_SITTER_PRIMARY_FROZEN_20261207.md"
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


def _source_key(path: str, dataset: str) -> str:
    return hashlib.sha256(f"{dataset}\0{path}".encode("utf-8")).hexdigest()


def _extract_one(args: tuple[str, str, str]) -> dict[str, object]:
    key, path, dataset = args
    started = time.perf_counter()
    try:
        source = read_source_record(path, dataset, errors="replace")
        if not source.strip():
            raise ValueError("EmptyOrUnreadableSource")
        result = observe_tree_sitter_structure(source)
        row: dict[str, object] = {"source_key": key, **result["values"]}
        provenance = result["provenance"]
        row.update(
            ts_status=provenance["status"],
            ts_source_bytes=provenance["source_bytes"],
            ts_error_nodes=provenance["error_nodes"],
            ts_missing_nodes=provenance["missing_nodes"],
            ts_named_nodes=provenance["named_nodes"],
            ts_max_cst_depth=provenance["max_cst_depth"],
            ts_exception_class="",
        )
    except Exception as error:
        row = {
            "source_key": key,
            **dict.fromkeys(PREDICTIVE_FIELDS, 0.0),
            "ts_status": "exception",
            "ts_source_bytes": 0,
            "ts_error_nodes": 0,
            "ts_missing_nodes": 0,
            "ts_named_nodes": 0,
            "ts_max_cst_depth": 0,
            "ts_exception_class": type(error).__name__,
        }
    row["ts_elapsed_ms"] = (time.perf_counter() - started) * 1000.0
    return row


def _sample_frame(frame: pd.DataFrame, per_dataset: int) -> pd.DataFrame:
    if per_dataset <= 0:
        return frame
    parts = []
    for offset, spec in enumerate(SPECS):
        group = frame[frame["source_dataset"] == spec.name]
        parts.append(group.sample(min(per_dataset, len(group)), random_state=9000 + offset))
    return pd.concat(parts, ignore_index=True)


def _extract(frame: pd.DataFrame, output: Path, workers: int, reuse: bool) -> pd.DataFrame:
    cache = output / "tree_sitter_features.csv.gz"
    cache_meta = output / "tree_sitter_features_manifest.json"
    frame = frame.copy()
    frame["source_key"] = [
        _source_key(str(path or ""), str(dataset or ""))
        for path, dataset in zip(frame["local_source_path"], frame["source_dataset"])
    ]
    unique = frame[["source_key", "local_source_path", "source_dataset"]].drop_duplicates("source_key")
    if reuse and cache.exists() and cache_meta.exists():
        metadata = json.loads(cache_meta.read_text(encoding="utf-8"))
        if metadata.get("version") == VERSION and metadata.get("source_keys_sha256") == hashlib.sha256(
            "\n".join(sorted(unique["source_key"])).encode("utf-8")
        ).hexdigest():
            features = pd.read_csv(cache, low_memory=False)
            return frame.merge(features, on="source_key", how="left", validate="many_to_one")

    work = [
        (str(row.source_key), str(row.local_source_path or ""), str(row.source_dataset or ""))
        for row in unique.itertuples(index=False)
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        records = list(executor.map(_extract_one, work, chunksize=20))
    features = pd.DataFrame(records)
    features.to_csv(cache, index=False, compression="gzip")
    cache_meta.write_text(
        json.dumps(
            {
                "version": VERSION,
                "n_unique_sources": len(unique),
                "source_keys_sha256": hashlib.sha256(
                    "\n".join(sorted(unique["source_key"])).encode("utf-8")
                ).hexdigest(),
                "contains_source_text_or_paths": False,
                "predictive_fields": list(PREDICTIVE_FIELDS),
                "diagnostic_fields_are_predictors": False,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return frame.merge(features, on="source_key", how="left", validate="many_to_one")


def _paired_delta(left: pd.DataFrame, right: pd.DataFrame, repetitions: int = 1000) -> list[dict[str, object]]:
    results = []
    keys = ["dataset", "contract_id", "y_true"]
    left_mean = left.groupby(keys, as_index=False)["y_prob"].mean().rename(columns={"y_prob": "left"})
    right_mean = right.groupby(keys, as_index=False)["y_prob"].mean().rename(columns={"y_prob": "right"})
    paired = left_mean.merge(right_mean, on=keys, how="inner", validate="one_to_one")
    for dataset, group in paired.groupby("dataset", sort=False):
        if dataset not in {"DIVE", "Empirical-Analysis"}:
            continue
        y = group["y_true"].to_numpy(dtype=int)
        a = group["left"].to_numpy(dtype=float)
        b = group["right"].to_numpy(dtype=float)
        point = np.array([roc_auc_score(y, a) - roc_auc_score(y, b), average_precision_score(y, a) - average_precision_score(y, b)])
        rng = np.random.default_rng(20261207)
        samples = []
        while len(samples) < repetitions:
            index = rng.integers(0, len(y), len(y))
            if np.unique(y[index]).size < 2:
                continue
            samples.append([
                roc_auc_score(y[index], a[index]) - roc_auc_score(y[index], b[index]),
                average_precision_score(y[index], a[index]) - average_precision_score(y[index], b[index]),
            ])
        samples_array = np.asarray(samples)
        results.append(
            {
                "dataset": dataset,
                "n": len(group),
                "roc_auc_delta": point[0],
                "roc_auc_low": np.percentile(samples_array[:, 0], 2.5),
                "roc_auc_high": np.percentile(samples_array[:, 0], 97.5),
                "average_precision_delta": point[1],
                "average_precision_low": np.percentile(samples_array[:, 1], 2.5),
                "average_precision_high": np.percentile(samples_array[:, 1], 97.5),
            }
        )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sample-per-dataset", type=int, default=0)
    parser.add_argument("--reuse-features", action="store_true")
    parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = _sample_frame(load_scored_frame(str(args.input)), args.sample_per_dataset)
    frozen_features = source_feature_columns(frame)
    missing_nuisance = sorted(set(NUISANCE_FEATURES) - set(frame.columns))
    if missing_nuisance:
        raise ValueError(f"Missing nuisance fields: {missing_nuisance}")
    augmented = _extract(frame, args.output_dir, args.workers, args.reuse_features)
    if augmented[list(PREDICTIVE_FIELDS)].isna().any().any():
        raise ValueError("Tree-sitter feature merge produced missing values")

    reliability = (
        augmented.groupby(["source_dataset", "ts_status"], dropna=False)
        .size().rename("n").reset_index()
    )
    reliability.to_csv(args.output_dir / "parser_reliability.csv", index=False)
    diagnostic_summary = augmented.groupby("source_dataset", as_index=False).agg(
        n=("source_key", "size"),
        clean=("ts_status", lambda values: int((values == "clean").sum())),
        recovered=("ts_status", lambda values: int((values == "recovered_with_errors").sum())),
        exceptions=("ts_status", lambda values: int((values == "exception").sum())),
        median_elapsed_ms=("ts_elapsed_ms", "median"),
        p95_elapsed_ms=("ts_elapsed_ms", lambda values: float(np.percentile(values, 95))),
    )
    diagnostic_summary.to_csv(args.output_dir / "parser_reliability_summary.csv", index=False)

    views = {
        "nuisance": list(NUISANCE_FEATURES),
        "tree_sitter": list(PREDICTIVE_FIELDS),
        "frozen_scafe": frozen_features,
        "nuisance_plus_tree_sitter": list(NUISANCE_FEATURES) + list(PREDICTIVE_FIELDS),
        "frozen_scafe_plus_tree_sitter": frozen_features + list(PREDICTIVE_FIELDS),
    }
    all_metrics = []
    all_summaries = []
    predictions_by_view: dict[str, pd.DataFrame] = {}
    for view, columns in views.items():
        metrics, predictions = run_repeated_leave_one_dataset_out(
            augmented,
            SPECS,
            columns,
            seeds=SEEDS,
            model_names=["et"],
            calibrate_threshold=False,
        )
        metrics_frame = pd.DataFrame(metrics).assign(feature_view=view)
        summary = summarize_repeated_lodo(metrics_frame).assign(feature_view=view)
        predictions = predictions.assign(feature_view=view)
        all_metrics.append(metrics_frame)
        all_summaries.append(summary)
        predictions_by_view[view] = predictions
        predictions.to_csv(args.output_dir / f"predictions_{view}.csv.gz", index=False, compression="gzip")

    metrics_out = pd.concat(all_metrics, ignore_index=True)
    summary_out = pd.concat(all_summaries, ignore_index=True)
    metrics_out.to_csv(args.output_dir / "metrics.csv", index=False)
    summary_out.to_csv(args.output_dir / "summary.csv", index=False)
    paired = []
    for left, right in (
        ("frozen_scafe_plus_tree_sitter", "frozen_scafe"),
        ("nuisance_plus_tree_sitter", "nuisance"),
    ):
        for row in _paired_delta(
            predictions_by_view[left], predictions_by_view[right], args.bootstrap_repetitions
        ):
            row.update(left=left, right=right)
            paired.append(row)
    pd.DataFrame(paired).to_csv(args.output_dir / "paired_deltas.csv", index=False)

    pivot = summary_out.pivot(index="dataset", columns="feature_view", values="roc_auc_mean")
    target_deltas = {
        target: float(pivot.loc[target, "frozen_scafe_plus_tree_sitter"] - pivot.loc[target, "frozen_scafe"])
        for target in ("DIVE", "Empirical-Analysis")
    }
    stable = (
        all(value > 0 for value in target_deltas.values())
        or (np.mean(list(target_deltas.values())) > 0 and min(target_deltas.values()) >= -0.005)
    )
    manifest = {
        "profile": "scafe-tree-sitter-pivot-v1",
        "protocol": str(PROTOCOL.relative_to(REPO)),
        "protocol_sha256": _sha256(PROTOCOL),
        "input": str(args.input.resolve()),
        "input_sha256": _sha256(args.input),
        "tree_sitter_version": VERSION,
        "seeds": list(SEEDS),
        "model": "et",
        "sample_per_dataset": args.sample_per_dataset,
        "feature_views": views,
        "diagnostics_used_as_predictors": False,
        "target_roc_auc_deltas": target_deltas,
        "prespecified_stable_increment": bool(stable),
        "limitations": [
            "CFG measurements are compiler-free structural proxies.",
            "Record bootstrap intervals omit project, corpus, annotation, training and temporal uncertainty.",
            "Retrospective targets are not fresh confirmation cohorts.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "target_roc_auc_deltas": target_deltas,
                "stable_increment": bool(stable),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
