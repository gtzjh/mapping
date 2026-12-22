"""Restore model inputs and audit rows from a prepared Parquet pair."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

FEATURE_COLUMNS = tuple(f"A{i:02d}" for i in range(64))
_MIN_CLASSES = 2
_MIN_TEACHER_FOLDS = 2
_METADATA_COLUMNS = [
    "year",
    "decimalLatitude",
    "decimalLongitude",
    "family",
    "genus",
    "species",
    "lifeform",
    "ECO_NAME",
    "BIOME_NAME",
    "REALM",
    "target",
]


def load(data_dir: Path) -> dict[str, Any]:
    """Load a prepared pair and isolate model inputs from metadata."""
    train = _read_table(data_dir / "train.parquet")
    test = _read_table(data_dir / "test.parquet")
    if not train.index.intersection(test.index).empty:
        message = "train and test id values overlap"
        raise ValueError(message)
    folds = train["spatial_fold"]
    validation_fold = _validation_fold(folds)
    held_out = folds.eq(validation_fold)
    columns = [*FEATURE_COLUMNS, "target"]
    teacher = train.loc[~held_out, [*columns, "spatial_fold"]]
    validation = train.loc[held_out, columns]
    metadata = pd.concat([train[_METADATA_COLUMNS], test[_METADATA_COLUMNS]])
    _check_coverage(teacher, metadata["target"])
    roles = {
        "teacher_train": teacher.index,
        "student_validation": validation.index,
        "test": test.index,
    }
    manifest = pd.concat(
        [
            _split_rows(metadata.loc[ids, ["target", "year"]], role, folds)
            for role, ids in roles.items()
        ],
        ignore_index=True,
    )
    return {
        "train": teacher,
        "validation": validation,
        "test": test[columns],
        "metadata": metadata,
        "manifest": manifest,
        "validation_fold": validation_fold,
    }


def _read_table(path: Path) -> pd.DataFrame:
    """Validate required columns and preserve IDs as stored strings."""
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    required = {"id", *FEATURE_COLUMNS, *_METADATA_COLUMNS}
    if path.name == "train.parquet":
        required.add("spatial_fold")
    elif "spatial_fold" in frame:
        message = f"{path} must not contain spatial_fold"
        raise ValueError(message)
    if missing := required.difference(frame.columns):
        message = f"{path} missing columns: {sorted(missing)}"
        raise ValueError(message)
    if frame.empty:
        message = f"{path} is empty"
        raise ValueError(message)
    _validate_rows(frame, path)
    return frame.set_index("id")


def _validate_rows(frame: pd.DataFrame, path: Path) -> None:
    """Reject missing or unusable sample identifiers and labels."""
    for name in ("id", "target"):
        values = frame[name]
        if (
            values.isna().any()
            or not pd.api.types.is_string_dtype(values)
            or values.str.strip().eq("").any()
        ):
            message = f"{path} requires nonblank strings in {name}"
            raise ValueError(message)
    if not frame["id"].is_unique:
        message = f"{path} contains duplicate id values"
        raise ValueError(message)
    years = frame["year"]
    if (
        years.isna().any()
        or not pd.api.types.is_integer_dtype(years)
        or years.le(0).any()
    ):
        message = f"{path} requires positive integers in year"
        raise ValueError(message)


def _validation_fold(folds: pd.Series) -> int:
    """Require consecutive integer folds starting at zero."""
    if folds.isna().any() or not pd.api.types.is_integer_dtype(folds):
        message = "spatial_fold must contain nonmissing integers"
        raise ValueError(message)
    last = int(folds.max())
    if folds.min() != 0 or last != folds.nunique() - 1:
        message = "spatial_fold must be consecutive from zero"
        raise ValueError(message)
    return last


def _check_coverage(teacher: pd.DataFrame, targets: pd.Series) -> None:
    """Require two teacher folds for every observed target."""
    classes = targets.unique()
    if len(classes) < _MIN_CLASSES:
        message = "At least two target classes are required"
        raise ValueError(message)
    grouped = teacher.groupby("target", observed=True)
    coverage = grouped["spatial_fold"].nunique()
    counts = coverage.reindex(classes, fill_value=0)
    if missing := counts[counts < _MIN_TEACHER_FOLDS].index.tolist():
        message = f"Fewer than two teacher folds for targets: {missing}"
        raise ValueError(message)


def _split_rows(
    frame: pd.DataFrame, role: str, folds: pd.Series
) -> pd.DataFrame:
    """Preserve audit column names and original string IDs."""
    return pd.DataFrame(
        {
            "id": frame.index,
            "split": role,
            "spatial_fold": folds.reindex(frame.index),
            "label": frame["target"],
            "year": frame["year"],
        }
    )
