from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model0"))

from utils import sample_records  # noqa: E402


def _records(
    *,
    stratum: object,
    count: int,
    start: int,
    label: str = "negative",
) -> list[dict[str, object]]:
    return [
        {
            "record_id": start + offset,
            "species": stratum,
            "label": label,
        }
        for offset in range(count)
    ]


def _sampler_frame() -> pd.DataFrame:
    rows = [
        *_records(stratum="Negative large", count=6, start=20),
        *_records(stratum="Negative medium", count=4, start=40),
        *_records(stratum="Negative small", count=2, start=60),
    ]
    return pd.DataFrame(rows).set_index("record_id")


def test_sampler_limits_records_to_target_num() -> None:
    dataset = _sampler_frame()

    sampled = sample_records(
        dataset,
        target_num=8,
        stratified_col="species",
        random_state=7,
    )

    assert len(sampled) == 8
    assert set(sampled["label"]) == {"negative"}


def test_sampler_stratifies_downsampling_by_requested_column() -> None:
    dataset = _sampler_frame()

    sampled = sample_records(
        dataset,
        target_num=8,
        stratified_col="species",
        random_state=7,
    )

    assert sampled["species"].value_counts().to_dict() == {
        "Negative large": 4,
        "Negative medium": 3,
        "Negative small": 1,
    }


def test_sampler_keeps_all_rows_when_count_is_within_target() -> None:
    dataset = pd.DataFrame(
        [
            *_records(stratum="Negative small", count=2, start=10),
        ]
    ).set_index("record_id")

    sampled = sample_records(
        dataset,
        target_num=3,
        stratified_col="species",
        random_state=7,
    )

    pd.testing.assert_frame_equal(sampled, dataset)
    assert sampled is not dataset


def test_sampler_returns_empty_frame_when_target_num_is_zero() -> None:
    dataset = _sampler_frame()

    sampled = sample_records(
        dataset,
        target_num=0,
        stratified_col="species",
        random_state=7,
    )

    assert sampled.empty
    assert list(sampled.columns) == list(dataset.columns)


def test_sampler_keeps_missing_stratification_values_as_a_stratum() -> None:
    dataset = pd.DataFrame(
        [
            *_records(stratum="Negative large", count=4, start=20),
            *_records(stratum=None, count=2, start=40),
            *_records(stratum="Negative small", count=2, start=60),
        ]
    ).set_index("record_id")

    sampled = sample_records(
        dataset,
        target_num=4,
        stratified_col="species",
        random_state=7,
    )

    assert sampled["species"].value_counts(dropna=False).to_dict() == {
        "Negative large": 2,
        None: 1,
        "Negative small": 1,
    }


def test_sampler_warns_when_strata_are_fully_removed_without_preview(
    caplog: pytest.LogCaptureFixture,
) -> None:
    dataset = _sampler_frame()

    with caplog.at_level("WARNING", logger="utils.sampler"):
        sample_records(
            dataset,
            target_num=1,
            stratified_col="species",
            random_state=7,
        )

    assert "Undersampling removed all records for 2 strata in 'species'." in caplog.text
    assert "Examples:" not in caplog.text
    assert "Negative large" not in caplog.text


@pytest.mark.parametrize("target_num", [-1, 1.5, True])
def test_sampler_rejects_invalid_target_num(target_num: object) -> None:
    with pytest.raises(ValidationError, match="target_num"):
        sample_records(
            _sampler_frame(),
            target_num=target_num,
            stratified_col="species",
        )


@pytest.mark.parametrize("stratified_col", ["", "   ", "missing_species"])
def test_sampler_rejects_invalid_stratified_col(stratified_col: str) -> None:
    with pytest.raises(ValidationError, match="stratified_col"):
        sample_records(
            _sampler_frame(),
            target_num=8,
            stratified_col=stratified_col,
        )
