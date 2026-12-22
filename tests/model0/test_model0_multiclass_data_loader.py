"""Verify the training boundary with real prepared Parquet pairs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model0 import data_loader

FEATURES = [f"A{i:02d}" for i in range(64)]
Pair = tuple[pd.DataFrame, pd.DataFrame]


@pytest.fixture(name="pair")
def _pair() -> Pair:
    """Include an unknown column that would leak every target."""
    rows = pd.DataFrame(
        {
            "id": [f"{i:04d}" for i in range(1, 30)],
            "year": [2019] * 24 + [2020] * 3 + [2021] * 2,
            "decimalLatitude": 45.0,
            "decimalLongitude": 10.0,
            "family": (["Poaceae", "Asteraceae", "Rosaceae"] * 10)[:29],
            "genus": (["Poa", "Artemisia", "Rosa"] * 10)[:29],
            "species": (
                ["Poa annua", "Artemisia vulgaris", "Rosa canina"] * 10
            )[:29],
            "lifeform": "herb",
            **{name: np.arange(29) + i for i, name in enumerate(FEATURES)},
            "ECO_NAME": "region",
            "BIOME_NAME": "biome",
            "REALM": "realm",
            "target": (["Poaceae", "Artemisia", "background"] * 10)[:29],
        }
    )
    rows["leak"] = rows["target"]
    rows = rows.iloc[:, ::-1]
    return rows.iloc[:27].assign(
        spatial_fold=np.repeat(np.arange(9), 3)
    ), rows.iloc[27:].copy()


def test_load_pair(tmp_path: Path, pair: Pair) -> None:
    """Keep stored rows and isolate features in each split."""
    raw_train, raw_test = pair
    raw_train = raw_train.astype({"year": "int16"})
    raw_train.to_parquet(tmp_path / "train.parquet", index=False)
    raw_test.to_parquet(tmp_path / "test.parquet", index=False)
    bundle = data_loader.load(tmp_path)
    np.testing.assert_equal(
        [len(bundle[k]) for k in ("train", "validation", "test")], [24, 3, 2]
    )
    np.testing.assert_equal(bundle["validation_fold"], 8)
    for part, raw in (
        ("train", raw_train.iloc[:24]),
        ("validation", raw_train.iloc[24:]),
        ("test", raw_test),
    ):
        columns = [*FEATURES, "target"]
        if part == "train":
            columns.append("spatial_fold")
        pd.testing.assert_frame_equal(
            bundle[part], raw.set_index("id")[columns]
        )
    np.testing.assert_equal(
        bundle["metadata"].loc["0001", "target"], "Poaceae"
    )
    np.testing.assert_array_equal(
        bundle["validation"].index,
        raw_train.loc[raw_train.spatial_fold == 8, "id"],
    )
    raw = pd.concat([raw_train, raw_test]).set_index("id")
    metadata = raw.drop(columns=[*FEATURES, "spatial_fold", "leak"])
    pd.testing.assert_frame_equal(
        bundle["metadata"].loc[metadata.index, metadata.columns], metadata
    )
    expected = pd.DataFrame(
        {
            "split": ["teacher_train"] * 24
            + ["student_validation"] * 3
            + ["test"] * 2,
            "spatial_fold": raw["spatial_fold"],
            "label": raw["target"],
            "year": raw["year"],
        },
        index=raw.index,
    )
    pd.testing.assert_frame_equal(
        bundle["manifest"].set_index("id").sort_index(),
        expected,
        check_dtype=False,
    )


@pytest.mark.parametrize(
    ("table", "damage", "reason"),
    [
        ("train", lambda df: df.iloc[:0], "train"),
        ("test", lambda df: df.iloc[:0], "test"),
        ("train", lambda df: df.assign(id="0001"), "id"),
        ("test", lambda df: df.assign(id=["0001", "0029"]), "id"),
        ("test", lambda df: df.assign(id=[" ", "0029"]), "id"),
        ("test", lambda df: df.assign(id=[None, "0029"]), "id"),
        ("train", lambda df: df.astype({"id": int}), "id"),
        ("train", lambda df: df.drop(columns="A63"), "A63"),
        ("test", lambda df: df.drop(columns="family"), "family"),
        ("test", lambda df: df.assign(target=[" ", "Poaceae"]), "target"),
        ("test", lambda df: df.assign(target=[None, "Poaceae"]), "target"),
        ("test", lambda df: df.assign(target="Alnus"), "Alnus"),
        ("train", lambda df: df.assign(year=None), "year"),
        ("train", lambda df: df.astype({"year": float}), "year"),
        ("test", lambda df: df.assign(year=[2021, 0]), "year"),
        ("test", lambda df: df.assign(year=[-1, 2021]), "year"),
        ("test", lambda df: df.assign(spatial_fold=3), "fold"),
        ("train", lambda df: df.drop(columns="spatial_fold"), "fold"),
        ("train", lambda df: df.assign(spatial_fold=None), "fold"),
        ("train", lambda df: df.assign(spatial_fold=0.5), "fold"),
        ("train", lambda df: df.loc[df.spatial_fold != 3], "fold"),
        ("train", lambda df: df.loc[df.spatial_fold != 0], "fold"),
        (
            "train",
            lambda df: df.loc[
                (df.target != "Artemisia") | df.spatial_fold.isin([0, 8])
            ],
            "Artemisia",
        ),
    ],
)
def test_reject_broken_pair(
    tmp_path: Path,
    pair: Pair,
    table: str,
    damage: Callable[[pd.DataFrame], pd.DataFrame],
    reason: str,
) -> None:
    """Reject a broken pair without filtering or reassigning samples."""
    for name, frame in zip(("train", "test"), pair, strict=True):
        rows = damage(frame) if name == table else frame
        rows.to_parquet(tmp_path / f"{name}.parquet", index=False)
    with pytest.raises(ValueError, match=reason):
        data_loader.load(tmp_path)


def test_missing_file(tmp_path: Path, pair: Pair) -> None:
    """Report the exact path of a missing file."""
    pair[0].to_parquet(tmp_path / "train.parquet", index=False)
    with pytest.raises(FileNotFoundError) as exc:
        data_loader.load(tmp_path)
    np.testing.assert_equal(
        str(tmp_path / "test.parquet") in str(exc.value), True
    )


def test_load_pair_reversed_folds(tmp_path: Path, pair: Pair) -> None:
    """Reserve the largest stored fold even when it comes first."""
    train, test = pair
    train.iloc[17::-1].to_parquet(tmp_path / "train.parquet", index=False)
    test.to_parquet(tmp_path / "test.parquet", index=False)
    bundle = data_loader.load(tmp_path)
    np.testing.assert_equal(bundle["validation_fold"], 5)
    np.testing.assert_equal(
        bundle["validation"].index.tolist(), ["0018", "0017", "0016"]
    )
    np.testing.assert_equal(
        bundle["train"]["spatial_fold"].unique().tolist(), [4, 3, 2, 1, 0]
    )


def test_reject_single_class(tmp_path: Path, pair: Pair) -> None:
    """A single surviving class cannot train a classifier."""
    for name, frame in zip(("train", "test"), pair, strict=True):
        frame.assign(target="Poaceae").to_parquet(
            tmp_path / f"{name}.parquet", index=False
        )
    with pytest.raises(ValueError, match="classes"):
        data_loader.load(tmp_path)
