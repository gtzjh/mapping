from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_loader  # noqa: E402
from data_loader import (  # noqa: E402
    BACKGROUND_LABEL,
    FEATURE_COLUMNS,
    GENUS_COLUMN,
    LABEL_COLUMN,
    SPECIES_COLUMN,
)


def _multiclass_source_df(labels: list[str] | None = None) -> pd.DataFrame:
    labels = labels or ["A", "A", "B", "B", "C", "A", "B", "C", "D"]
    row_count = len(labels)
    columns: dict[str, list[Any]] = {
        "id": list(range(row_count)),
        "decimalLatitude": [10.0] * row_count,
        "decimalLongitude": [20.0] * row_count,
        "family": [f"Family {label}" for label in labels],
        "genus": [f"Genus {label}" for label in labels],
        "species": labels,
    }
    for feature_column in FEATURE_COLUMNS:
        columns[feature_column] = [float(index) for index in range(row_count)]
    return pd.DataFrame(columns).set_index("id")


def test_create_multiclass_y_label_uses_selected_level_directly() -> None:
    source = _multiclass_source_df()

    labeled = data_loader.create_multiclass_y_label(source, "genus")

    assert labeled[LABEL_COLUMN].tolist() == source[GENUS_COLUMN].tolist()
    assert BACKGROUND_LABEL not in set(labeled[LABEL_COLUMN])
    assert LABEL_COLUMN not in source.columns


def test_create_multiclass_labels_without_targets_matches_create_multiclass_y_label() -> (
    None
):
    source = _multiclass_source_df()

    expected = data_loader.create_multiclass_y_label(source, "species")
    actual = data_loader._create_multiclass_labels(source, "species", None)

    pd.testing.assert_frame_equal(actual, expected)
    assert LABEL_COLUMN not in source.columns


def test_create_multiclass_labels_with_targets_keeps_targets_and_backgrounds_rest() -> (
    None
):
    source = _multiclass_source_df(["A", "A", "B", "B", "C", "D"])

    labeled = data_loader._create_multiclass_labels(source, "species", ("A", "C"))

    assert labeled[LABEL_COLUMN].tolist() == [
        "A",
        "A",
        BACKGROUND_LABEL,
        BACKGROUND_LABEL,
        "C",
        BACKGROUND_LABEL,
    ]
    assert set(labeled[LABEL_COLUMN]) == {"A", "C", BACKGROUND_LABEL}


def test_create_multiclass_labels_does_not_mutate_input_dataset() -> None:
    source = _multiclass_source_df(["A", "A", "B", "B"])
    original_columns = list(source.columns)

    data_loader._create_multiclass_labels(source, "species", None)
    data_loader._create_multiclass_labels(source, "species", ("A",))

    assert list(source.columns) == original_columns
    assert LABEL_COLUMN not in source.columns


def test_validate_multiclass_labels_accepts_background_when_allowed() -> None:
    dataset = pd.DataFrame(
        {LABEL_COLUMN: ["A", "A", BACKGROUND_LABEL, BACKGROUND_LABEL]}
    )

    classes = data_loader._validate_multiclass_labels(dataset, allow_background=True)

    assert set(classes) == {"A", BACKGROUND_LABEL}


@pytest.mark.parametrize(
    ("labels", "match"),
    [
        (["A", None], "missing"),
        (["A", "  "], "blank"),
        (["A", "A"], "at least two classes"),
    ],
)
def test_validate_multiclass_labels_still_rejects_other_violations_when_allowed(
    labels: list[str | None],
    match: str,
) -> None:
    dataset = pd.DataFrame({LABEL_COLUMN: labels})

    with pytest.raises(ValueError, match=match):
        data_loader._validate_multiclass_labels(dataset, allow_background=True)


@pytest.mark.parametrize(
    ("labels", "match"),
    [
        (["A", None], "missing"),
        (["A", "  "], "blank"),
        (["A", BACKGROUND_LABEL], "background"),
        (["A", "A"], "at least two classes"),
    ],
)
def test_load_multiclass_dataset_rejects_invalid_labels_before_spatial_work(
    labels: list[str | None],
    match: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _multiclass_source_df(["A", "B"])
    source.loc[:, SPECIES_COLUMN] = labels

    class FailOnConstruction:
        def __init__(self, **kwargs: object) -> None:
            raise AssertionError("spatial work must not start for invalid labels")

    monkeypatch.setattr(data_loader, "SpatialSplitter", FailOnConstruction)

    with pytest.raises(ValueError, match=match):
        data_loader.load_multiclass_dataset(source, target_level="species")


def test_load_multiclass_dataset_splits_once_aligns_and_filters_synchronously(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _multiclass_source_df()
    labeled = data_loader.create_multiclass_y_label(source, "species")
    calls: list[tuple[str, object]] = []

    class FakeSpatialSplitter:
        def __init__(self, **kwargs: object) -> None:
            calls.append(("init", kwargs))

        def split(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            calls.append(("split", kwargs))
            return labeled.loc[:4].copy(), labeled.loc[5:].copy()

        def assign_folds(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> pd.Series:
            calls.append(("folds", kwargs))
            return pd.Series([2, 0, 2, 1, 1], index=[3, 0, 4, 2, 1])

    monkeypatch.setattr(data_loader, "SpatialSplitter", FakeSpatialSplitter)

    with caplog.at_level(logging.WARNING, logger=data_loader.__name__):
        bundle = data_loader.load_multiclass_dataset(
            source,
            target_level="species",
            train_fold_count=3,
        )

    assert [name for name, _ in calls] == ["init", "split", "folds"]
    assert calls[1][1]["test_size"] == data_loader.DEFAULT_TEST_SIZE
    assert calls[2][1]["n_splits"] == 3
    assert set(bundle) == {"train", "test"}
    assert bundle["train"].index.tolist() == [3, 0, 2, 1]
    assert bundle["test"].index.tolist() == [5, 6]
    assert list(bundle["train"].columns) == [*FEATURE_COLUMNS, LABEL_COLUMN]
    assert list(bundle["test"].columns) == [*FEATURE_COLUMNS, LABEL_COLUMN]
    assert set(bundle["train"][LABEL_COLUMN]) == {"A", "B"}
    assert set(bundle["test"][LABEL_COLUMN]) == {"A", "B"}
    assert caplog.messages == [
        "Removed multiclass labels with fewer than two training folds: "
        "'C' (folds=1, train_rows=1, test_rows=1); "
        "'D' (folds=0, train_rows=0, test_rows=1)."
    ]


def test_load_multiclass_dataset_with_target_taxa_labels_targets_and_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _multiclass_source_df(["A", "A", "B", "B", "C", "C", "D", "D"])
    labeled = data_loader._create_multiclass_labels(source, "species", ("A", "C"))
    calls: list[tuple[str, object]] = []

    class FakeSpatialSplitter:
        def __init__(self, **kwargs: object) -> None:
            calls.append(("init", kwargs))

        def split(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            calls.append(("split", kwargs))
            return labeled.loc[:5].copy(), labeled.loc[6:].copy()

        def assign_folds(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> pd.Series:
            calls.append(("folds", kwargs))
            return pd.Series([0, 1, 0, 1, 0, 1], index=[0, 1, 2, 3, 4, 5])

    monkeypatch.setattr(data_loader, "SpatialSplitter", FakeSpatialSplitter)

    bundle = data_loader.load_multiclass_dataset(
        source,
        target_level="species",
        target_taxa=("A", "C"),
        train_fold_count=2,
    )

    assert [name for name, _ in calls] == ["init", "split", "folds"]
    assert set(bundle["train"][LABEL_COLUMN]).issubset({"A", "C", BACKGROUND_LABEL})
    assert set(bundle["test"][LABEL_COLUMN]).issubset({"A", "C", BACKGROUND_LABEL})
    assert BACKGROUND_LABEL in set(bundle["train"][LABEL_COLUMN])


def test_load_multiclass_dataset_target_taxa_is_keyword_only_with_none_default() -> (
    None
):
    signature = inspect.signature(data_loader.load_multiclass_dataset)
    target_taxa_param = signature.parameters["target_taxa"]

    assert target_taxa_param.kind == inspect.Parameter.KEYWORD_ONLY
    assert target_taxa_param.default is None


def test_load_multiclass_dataset_adds_group_column_only_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _multiclass_source_df(["A", "A", "B", "B", "A"])
    labeled = data_loader.create_multiclass_y_label(source, "species")

    class FakeSpatialSplitter:
        def __init__(self, **kwargs: object) -> None:
            pass

        def split(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            return labeled.loc[:3].copy(), labeled.loc[[4]].copy()

        def assign_folds(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> pd.Series:
            return pd.Series([0.0, 1.0, 0.0, 1.0], index=df.index)

    monkeypatch.setattr(data_loader, "SpatialSplitter", FakeSpatialSplitter)

    bundle = data_loader.load_multiclass_dataset(
        source,
        target_level="species",
        train_fold_count=2,
        train_group_col="fold",
    )

    assert list(bundle["train"].columns) == [
        *FEATURE_COLUMNS,
        LABEL_COLUMN,
        "fold",
    ]
    assert bundle["train"]["fold"].tolist() == [0, 1, 0, 1]
    assert str(bundle["train"]["fold"].dtype) == "int64"
    assert "fold" not in bundle["test"].columns


def test_load_multiclass_dataset_allows_test_to_omit_retained_train_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _multiclass_source_df(["A", "A", "B", "B", "A"])
    labeled = data_loader.create_multiclass_y_label(source, "species")

    class FakeSpatialSplitter:
        def __init__(self, **kwargs: object) -> None:
            pass

        def split(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            return labeled.loc[:3].copy(), labeled.loc[[4]].copy()

        def assign_folds(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> pd.Series:
            return pd.Series([0, 1, 0, 1], index=df.index)

    monkeypatch.setattr(data_loader, "SpatialSplitter", FakeSpatialSplitter)

    bundle = data_loader.load_multiclass_dataset(
        source,
        target_level="species",
        train_fold_count=2,
    )

    assert set(bundle["train"][LABEL_COLUMN]) == {"A", "B"}
    assert set(bundle["test"][LABEL_COLUMN]) == {"A"}


def test_load_multiclass_dataset_uses_ten_folds_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = ["A", "B"] * 10 + ["A"]
    source = _multiclass_source_df(labels)
    labeled = data_loader.create_multiclass_y_label(source, "species")
    requested_fold_counts: list[int] = []

    class FakeSpatialSplitter:
        def __init__(self, **kwargs: object) -> None:
            pass

        def split(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            return labeled.iloc[:20].copy(), labeled.iloc[20:].copy()

        def assign_folds(
            self,
            df: pd.DataFrame,
            *args: object,
            n_splits: int,
            **kwargs: object,
        ) -> pd.Series:
            requested_fold_counts.append(n_splits)
            return pd.Series(list(range(10)) * 2, index=df.index)

    monkeypatch.setattr(data_loader, "SpatialSplitter", FakeSpatialSplitter)

    bundle = data_loader.load_multiclass_dataset(source, target_level="species")

    assert requested_fold_counts == [10]
    assert len(bundle["train"]) == 20


def test_load_multiclass_dataset_fails_if_filtering_reduces_fold_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _multiclass_source_df(["A", "A", "B", "B", "C", "A"])
    labeled = data_loader.create_multiclass_y_label(source, "species")

    class FakeSpatialSplitter:
        def __init__(self, **kwargs: object) -> None:
            pass

        def split(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            return labeled.loc[:4].copy(), labeled.loc[[5]].copy()

        def assign_folds(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> pd.Series:
            return pd.Series([0, 1, 0, 1, 2], index=df.index)

    monkeypatch.setattr(data_loader, "SpatialSplitter", FakeSpatialSplitter)

    with pytest.raises(ValueError, match="retain exactly 3 nonempty folds.*found 2"):
        data_loader.load_multiclass_dataset(
            source,
            target_level="species",
            train_fold_count=3,
        )


def test_assign_train_folds_rejects_missing_training_indices() -> None:
    train = pd.DataFrame(
        {
            "decimalLatitude": [10.0, 10.0, 10.0],
            "decimalLongitude": [20.0, 20.0, 20.0],
            LABEL_COLUMN: ["A", "A", "B"],
        },
        index=[0, 1, 2],
    )

    class IncompleteSpatialSplitter:
        def assign_folds(self, *args: object, **kwargs: object) -> pd.Series:
            return pd.Series([0, 1], index=[0, 2])

    with pytest.raises(ValueError, match="missing rows from training data"):
        data_loader._assign_train_folds(
            IncompleteSpatialSplitter(),
            train,
            train_fold_count=2,
            random_state=42,
        )


def test_load_multiclass_dataset_fails_if_synchronized_filter_empties_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _multiclass_source_df(["A", "A", "B", "B", "C"])
    labeled = data_loader.create_multiclass_y_label(source, "species")

    class FakeSpatialSplitter:
        def __init__(self, **kwargs: object) -> None:
            pass

        def split(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
            return labeled.loc[:3].copy(), labeled.loc[[4]].copy()

        def assign_folds(
            self, df: pd.DataFrame, *args: object, **kwargs: object
        ) -> pd.Series:
            return pd.Series([0, 1, 0, 1], index=df.index)

    monkeypatch.setattr(data_loader, "SpatialSplitter", FakeSpatialSplitter)

    with pytest.raises(ValueError, match="test data must not be empty"):
        data_loader.load_multiclass_dataset(
            source,
            target_level="species",
            train_fold_count=2,
        )


@pytest.mark.parametrize(
    ("train", "test", "folds", "match"),
    [
        (
            pd.DataFrame({LABEL_COLUMN: ["A", "A"]}, index=[0, 1]),
            pd.DataFrame({LABEL_COLUMN: ["A"]}, index=[2]),
            pd.Series([0, 1], index=[0, 1]),
            "retain at least two classes",
        ),
        (
            pd.DataFrame({LABEL_COLUMN: ["A", "A", "B", "B"]}, index=range(4)),
            pd.DataFrame({LABEL_COLUMN: ["C"]}, index=[4]),
            pd.Series([0, 1, 0, 1], index=range(4)),
            "subset of training labels",
        ),
        (
            pd.DataFrame({LABEL_COLUMN: ["A", "A", "B", "B"]}, index=range(4)),
            pd.DataFrame({LABEL_COLUMN: ["A"]}, index=[4]),
            pd.Series([0, 1, 0, 1], index=[1, 0, 2, 3]),
            "identical aligned indices",
        ),
        (
            pd.DataFrame({LABEL_COLUMN: ["A", "A", "B", "B"]}, index=range(4)),
            pd.DataFrame({LABEL_COLUMN: ["A"]}, index=[4]),
            pd.Series([0, 0, 0, 1], index=range(4)),
            "at least two training folds",
        ),
    ],
)
def test_validate_multiclass_splits_rejects_final_invariant_violations(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: pd.Series,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        data_loader._validate_multiclass_splits(
            train,
            test,
            folds,
            train_fold_count=2,
        )
