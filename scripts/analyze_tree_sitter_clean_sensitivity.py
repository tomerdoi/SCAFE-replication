#!/usr/bin/env python3
"""Compute parser-clean fixed-score sensitivity metrics without model refitting."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ml.baseline_comparison import DatasetSpec, load_scored_frame, select_dataset  # noqa: E402


SPECS = (
    DatasetSpec("DAppSCAN", group_by_project=True),
    DatasetSpec("DIVE"),
    DatasetSpec("Empirical-Analysis"),
)


def _source_key(path: object, dataset: object) -> str:
    return hashlib.sha256(f"{dataset}\0{path}".encode("utf-8")).hexdigest()


def _metrics(frame: pd.DataFrame, *, cohort: str, view: str, seed: int) -> dict[str, object]:
    if frame["y_true"].nunique() != 2:
        raise ValueError(f"Clean subset lacks both classes: {cohort}, {view}, {seed}")
    return {
        "cohort": cohort,
        "feature_view": view,
        "random_state": int(seed),
        "n": len(frame),
        "n_positive": int(frame["y_true"].sum()),
        "prevalence": float(frame["y_true"].mean()),
        "roc_auc": float(roc_auc_score(frame["y_true"], frame["y_prob"])),
        "average_precision": float(
            average_precision_score(frame["y_true"], frame["y_prob"])
        ),
        "scope": "parser_clean_test_records_only_fixed_scores",
    }


def primary_sensitivity(root: Path) -> pd.DataFrame:
    input_path = root / "data/derived/sanitized_v1/unified_contract_eval_scored.csv"
    result_root = root / "data/derived/tree_sitter_pivot"
    frame = load_scored_frame(str(input_path))
    frame["source_key"] = [
        _source_key(path, dataset)
        for path, dataset in zip(frame["local_source_path"], frame["source_dataset"])
    ]
    statuses = pd.read_csv(
        result_root / "tree_sitter_features.csv.gz",
        usecols=["source_key", "ts_status"],
    )
    augmented = frame.merge(statuses, on="source_key", how="left", validate="many_to_one")
    mappings = []
    for spec in SPECS:
        selected = select_dataset(augmented, spec)
        mappings.append(
            selected[["contract_id", "source_dataset", "ts_status"]].drop_duplicates()
        )
    mapping = pd.concat(mappings, ignore_index=True)
    if mapping.duplicated(["source_dataset", "contract_id"]).any():
        raise ValueError("Contract identifiers do not uniquely map to parser status")

    rows: list[dict[str, object]] = []
    for prediction_path in sorted(result_root.glob("predictions_*.csv.gz")):
        view = prediction_path.name.removeprefix("predictions_").removesuffix(".csv.gz")
        predictions = pd.read_csv(prediction_path, low_memory=False)
        predictions = predictions.merge(
            mapping,
            left_on=["dataset", "contract_id"],
            right_on=["source_dataset", "contract_id"],
            how="left",
            validate="many_to_one",
        )
        if predictions["ts_status"].isna().any():
            raise ValueError(f"Missing parser status for {prediction_path.name}")
        clean = predictions.loc[
            (predictions["ts_status"] == "clean")
            & predictions["dataset"].isin(("DIVE", "Empirical-Analysis"))
        ]
        for (cohort, seed), group in clean.groupby(["dataset", "random_state"]):
            rows.append(_metrics(group, cohort=cohort, view=view, seed=int(seed)))
    output = pd.DataFrame(rows)
    output.to_csv(result_root / "clean_subset_sensitivity.csv", index=False)
    return output


def bccc_sensitivity(root: Path) -> pd.DataFrame:
    result_root = root / "data/derived/tree_sitter_pivot/bccc_external"
    predictions = pd.read_csv(result_root / "predictions.csv.gz", low_memory=False)
    predictions = predictions.rename(columns={"y": "y_true"})
    statuses = pd.read_csv(
        result_root / "bccc_tree_sitter_features.csv.gz",
        usecols=["ID", "ts_status"],
    )
    predictions = predictions.merge(statuses, on="ID", how="left", validate="many_to_one")
    if predictions["ts_status"].isna().any():
        raise ValueError("Missing BCCC parser status")
    rows = []
    clean = predictions.loc[predictions["ts_status"] == "clean"]
    for (view, seed), group in clean.groupby(["feature_view", "random_state"]):
        rows.append(
            _metrics(
                group,
                cohort="BCCC-SCsVul-2024",
                view=view,
                seed=int(seed),
            )
        )
    output = pd.DataFrame(rows)
    output.to_csv(result_root / "clean_subset_sensitivity.csv", index=False)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    combined = pd.concat(
        [primary_sensitivity(args.root), bccc_sensitivity(args.root)],
        ignore_index=True,
    )
    summary = combined.groupby(["cohort", "feature_view"], as_index=False).agg(
        n=("n", "first"),
        roc_auc_mean=("roc_auc", "mean"),
        average_precision_mean=("average_precision", "mean"),
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
