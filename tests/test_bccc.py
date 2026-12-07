from __future__ import annotations

import pandas as pd

from src.datasets.bccc import (
    LABEL_COLUMNS,
    admit_binary_cohort,
    load_labels,
    normalized_source_identity,
)


def test_normalized_source_identity_ignores_comments_and_whitespace() -> None:
    left = "contract A { // comment\n function f() external {} }"
    right = "contract A {\nfunction f() external {} /* comment */\n}"
    assert normalized_source_identity(left) == normalized_source_identity(right)


def test_admission_excludes_binary_conflicts_duplicates_and_overlap() -> None:
    labels = pd.DataFrame(
        {
            "ID": ["a", "b", "c", "d", "e", "f"],
            "binary_conflict": [False, True, False, False, False, False],
            "binary_unlabelled": [False, False, True, False, False, False],
            "y": [1, 1, 0, 1, 1, 0],
        }
    )
    features = pd.DataFrame(
        {
            "ID": ["a", "b", "c", "d", "e", "f"],
            "source_identity": ["overlap", "b", "c", "same", "same", "same"],
        }
    )
    admitted, audit = admit_binary_cohort(
        labels,
        features,
        scafe_source_identities={"overlap"},
    )
    assert admitted.empty
    assert audit["binary_conflict_rows"] == 1
    assert audit["binary_unlabelled_rows"] == 1
    assert audit["duplicate_label_conflict_rows"] == 3
    assert audit["scafe_overlap_rows"] == 1


def test_load_labels_or_aggregates_long_form_rows(tmp_path) -> None:
    source_id = "a" * 64
    rows = []
    for active in (LABEL_COLUMNS[0], LABEL_COLUMNS[10]):
        row = {"ID": source_id, **dict.fromkeys(LABEL_COLUMNS, 0)}
        row[active] = 1
        rows.append(row)
    path = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    labels = load_labels(path)
    assert len(labels) == 1
    assert labels.loc[0, LABEL_COLUMNS[0]] == 1
    assert labels.loc[0, LABEL_COLUMNS[10]] == 1
    assert labels.attrs["long_form_rows_aggregated"] == 1
