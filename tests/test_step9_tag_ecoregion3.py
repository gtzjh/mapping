from pathlib import Path

import pytest

import datapreparation.step9_tag_ecoregion3 as step9


def test_safe_ecoregion_filename_sanitizes_common_punctuation() -> None:
    assert (
        step9.safe_ecoregion_filename("A/B (test), zone")
        == "A_B_test_zone.parquet"
    )
    assert (
        step9.safe_ecoregion_filename("Eastern Arc Forests")
        == "Eastern_Arc_Forests.parquet"
    )


def test_safe_ecoregion_filename_rejects_empty_stem() -> None:
    with pytest.raises(ValueError, match="ECO_NAME"):
        step9.safe_ecoregion_filename("///")


def test_validate_ecoregion_filenames_rejects_collisions() -> None:
    with pytest.raises(ValueError, match="filename"):
        step9.validate_ecoregion_filenames(("A/B", "A B"))


def test_build_input_files_uses_configured_years_and_global_filenames(
    tmp_path: Path,
) -> None:
    assert step9.build_input_files(
        input_dir=tmp_path,
        target_years=(2020, 2024),
        input_file_template="global_{year}.parquet",
    ) == {
        2020: tmp_path / "global_2020.parquet",
        2024: tmp_path / "global_2024.parquet",
    }


def test_build_input_files_requires_year_placeholder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="year"):
        step9.build_input_files(tmp_path, (2020,), "global.parquet")


def test_build_year_output_dir_rejects_path_like_year(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="year"):
        step9.build_year_output_dir(tmp_path, "../2024")
