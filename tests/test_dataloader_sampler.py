from __future__ import annotations

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model0"))
utils_stub = types.ModuleType("utils")
utils_stub.train_test_spatialsplit = None
sys.modules.setdefault("utils", utils_stub)

from data_loader import (  # noqa: E402
    BACKGROUND_LABEL,
    LABEL_COLUMN,
    SAME_FAMILY_LABEL,
    SAME_GENUS_LABEL,
    SPECIES_COLUMN,
    sample_background_records,
)


def _records(
    *,
    label: str,
    species: str,
    count: int,
    start: int,
) -> list[dict[str, object]]:
    return [
        {
            "record_id": start + offset,
            LABEL_COLUMN: label,
            SPECIES_COLUMN: species,
        }
        for offset in range(count)
    ]


def _sampler_frame() -> pd.DataFrame:
    rows = [
        *_records(label="Target alpha", species="Target alpha", count=2, start=0),
        *_records(label="Target beta", species="Target beta", count=2, start=10),
        *_records(
            label=SAME_GENUS_LABEL,
            species="Negative large",
            count=6,
            start=20,
        ),
        *_records(
            label=SAME_FAMILY_LABEL,
            species="Negative medium",
            count=4,
            start=40,
        ),
        *_records(
            label=BACKGROUND_LABEL,
            species="Negative small",
            count=2,
            start=60,
        ),
    ]
    return pd.DataFrame(rows).set_index("record_id")


def test_sampler_limits_combined_negative_labels_to_positive_multiplier() -> None:
    dataset = _sampler_frame()

    sampled = sample_background_records(
        dataset,
        negative_multiplier=2,
        random_state=7,
    )

    negative_mask = sampled[LABEL_COLUMN].isin(
        [SAME_GENUS_LABEL, SAME_FAMILY_LABEL, BACKGROUND_LABEL]
    )
    positive_records = sampled.loc[~negative_mask]
    negative_records = sampled.loc[negative_mask]

    assert len(positive_records) == 4
    assert len(negative_records) == 8
    assert set(positive_records.index) == {0, 1, 10, 11}


def test_sampler_stratifies_negative_downsampling_by_species() -> None:
    dataset = _sampler_frame()

    sampled = sample_background_records(
        dataset,
        negative_multiplier=2,
        random_state=7,
    )

    negative_records = sampled.loc[
        sampled[LABEL_COLUMN].isin(
            [SAME_GENUS_LABEL, SAME_FAMILY_LABEL, BACKGROUND_LABEL]
        )
    ]

    assert negative_records[SPECIES_COLUMN].value_counts().to_dict() == {
        "Negative large": 4,
        "Negative medium": 3,
        "Negative small": 1,
    }


def test_sampler_keeps_all_rows_when_negative_count_is_within_limit() -> None:
    dataset = pd.DataFrame(
        [
            *_records(label="Target alpha", species="Target alpha", count=3, start=0),
            *_records(
                label=SAME_GENUS_LABEL,
                species="Negative small",
                count=2,
                start=10,
            ),
        ]
    ).set_index("record_id")

    sampled = sample_background_records(
        dataset,
        negative_multiplier=3,
        random_state=7,
    )

    pd.testing.assert_frame_equal(sampled, dataset)


@pytest.mark.parametrize("negative_multiplier", [0, -1, 1.5, True])
def test_sampler_rejects_invalid_negative_multiplier(
    negative_multiplier: object,
) -> None:
    with pytest.raises(ValueError, match="negative_multiplier must be a positive integer"):
        sample_background_records(
            _sampler_frame(),
            negative_multiplier=negative_multiplier,
        )
