from __future__ import annotations

import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_clean2  # noqa: E402


def test_public_api_exposes_cleaner_without_top_level_data_clean() -> None:
    assert hasattr(data_clean2, "Cleaner")
    assert not hasattr(data_clean2, "data_clean")


def test_path_constants_use_pipeline_directories() -> None:
    assert data_clean2.STEP4_DIR == Path("sync/step4_clean")
    assert data_clean2.STEP9_DIR == Path("sync/step9_tag_ecoregion")
    assert data_clean2.STEP12_DIR == Path("sync/step12_extract")


@pytest.mark.parametrize("target_level", ["species", "genus", "family"])
def test_cleaner_accepts_supported_target_levels(target_level: data_clean2.TargetLevel) -> None:
    cleaner = data_clean2.Cleaner(target_level=target_level)

    assert cleaner.target_level == target_level


def test_cleaner_rejects_invalid_target_level() -> None:
    with pytest.raises(ValueError, match="target_level"):
        data_clean2.Cleaner(target_level="order")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"minimum_records": 0}, "minimum_records"),
        ({"max_coordinate_uncertainty_in_meters": -1}, "max_coordinate_uncertainty_in_meters"),
        ({"bbox": (-91.0, 0.0, 10.0, 20.0)}, "latitude"),
        ({"bbox": (0.0, 0.0, 91.0, 20.0)}, "latitude"),
        ({"bbox": (0.0, -181.0, 10.0, 20.0)}, "longitude"),
        ({"bbox": (0.0, 0.0, 10.0, 181.0)}, "longitude"),
        ({"bbox": (10.0, 0.0, 0.0, 20.0)}, "min.*max"),
        ({"bbox": (0.0, 20.0, 10.0, 0.0)}, "min.*max"),
    ],
)
def test_clean_validates_public_parameters(kwargs: dict[str, object], message: str) -> None:
    cleaner = data_clean2.Cleaner(target_level="species")

    with pytest.raises(ValueError, match=message):
        cleaner.clean(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target_taxon": ""}, "target_taxon"),
        ({"negative_sample_ratio": -0.1}, "negative_sample_ratio"),
        ({"negative_stratified_col": "realm"}, "negative_stratified_col"),
    ],
)
def test_sparse_validates_public_parameters(kwargs: dict[str, object], message: str) -> None:
    cleaner = data_clean2.Cleaner(target_level="species")
    cleaner._cleaned_dataset = data_clean2.empty_output_frame()
    cleaner._clean_config = data_clean2.CleanConfig(
        target_level="species",
        minimum_records=1,
        max_coordinate_uncertainty_in_meters=None,
        bbox=None,
    )

    sparse_kwargs = {"target_taxon": "Quercus robur", **kwargs}

    with pytest.raises(ValueError, match=message):
        cleaner.sparse(**sparse_kwargs)


def test_empty_output_frame_uses_id_index_and_output_columns() -> None:
    frame = data_clean2.empty_output_frame()

    assert frame.index.name == data_clean2.INDEX_COLUMN
    assert tuple(frame.columns) == data_clean2.OUTPUT_COLUMNS
    assert data_clean2.LULC_COLUMN not in frame.columns
    assert data_clean2.COORDINATE_UNCERTAINTY_COLUMN not in frame.columns
    assert data_clean2.URBAN_COLUMN not in frame.columns
