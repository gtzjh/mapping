"""Verify WCVP/GIFT merging, hashing and checkpoint resumption."""

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from datapreparation import step1_3_match_gbif_species_keys as gbif_step

if TYPE_CHECKING:
    StringSeries = pd.Series[str]
else:
    StringSeries = pd.Series

BUSINESS_COLUMNS = [
    "family",
    "genus",
    "taxon_name",
    "WCVP_TRAIT",
    "GIFT_TRAIT",
]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _expected_hash(row: StringSeries) -> str:
    payload = "|".join(
        f"{column}={'' if pd.isna(row.get(column)) else str(row.get(column))}"
        for column in BUSINESS_COLUMNS
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def test_build_gbif_target_df_matches_previous_step3_shape_and_hashes(
    tmp_path: Path,
) -> None:
    """Verify ordering, duplicate precedence and hashes."""
    wcvp_path = tmp_path / "classified_lifeform_from_wcvp.csv"
    gift_path = tmp_path / "classified_lifeform_from_GIFT.csv"

    _write_csv(
        wcvp_path,
        [
            {
                "family": " F2 ",
                "genus": " G2 ",
                "taxon_name": " G2 beta ",
                "lifeform_description": "Shrub",
            },
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "lifeform_description": "Tree",
            },
        ],
    )
    _write_csv(
        gift_path,
        [
            {
                "family": "F2",
                "genus": "G2",
                "taxon_name": "G2 beta",
                "lifeform_description": "Herb from GIFT",
                "lifeform_category": "herb",
            },
            {
                "family": "F3",
                "genus": "G3",
                "taxon_name": "G3 gamma",
                "lifeform_description": "Herb from GIFT",
                "lifeform_category": "herb",
            },
        ],
    )

    result = gbif_step.build_gbif_target_df(wcvp_path, gift_path)

    np.testing.assert_equal(result.index.name, "row_hash")
    np.testing.assert_equal(result.columns.tolist(), BUSINESS_COLUMNS)
    np.testing.assert_equal(
        result[["family", "genus", "taxon_name"]].to_dict("records"),
        [
            {"family": "F1", "genus": "G1", "taxon_name": "G1 alpha"},
            {"family": "F2", "genus": "G2", "taxon_name": "G2 beta"},
            {"family": "F3", "genus": "G3", "taxon_name": "G3 gamma"},
        ],
    )

    reset_result = result.reset_index()
    expected_hashes = [_expected_hash(row) for _, row in result.iterrows()]
    np.testing.assert_equal(reset_result["row_hash"].tolist(), expected_hashes)

    duplicate_row = result[result["taxon_name"] == "G2 beta"].iloc[0]
    np.testing.assert_equal(duplicate_row["WCVP_TRAIT"], "Shrub")
    np.testing.assert_equal(pd.isna(duplicate_row["GIFT_TRAIT"]), True)


def test_build_gbif_target_df_raises_for_missing_required_columns(
    tmp_path: Path,
) -> None:
    """Require a KeyError naming the missing GIFT column."""
    wcvp_path = tmp_path / "classified_lifeform_from_wcvp.csv"
    gift_path = tmp_path / "classified_lifeform_from_GIFT.csv"

    _write_csv(
        wcvp_path,
        [
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "lifeform_description": "Tree",
            }
        ],
    )
    _write_csv(
        gift_path,
        [
            {
                "family": "F2",
                "genus": "G2",
                "taxon_name": "G2 beta",
                "lifeform_description": "Herb",
            }
        ],
    )

    with pytest.raises(KeyError, match="lifeform_category"):
        gbif_step.build_gbif_target_df(wcvp_path, gift_path)


def test_main_resumes_from_final_output_without_writing_combined_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep completed rows and query each remaining name."""
    data_dir = tmp_path / "step1_3_0_wcvp"
    data_dir.mkdir()
    wcvp_path = data_dir / "classified_lifeform_from_wcvp.csv"
    gift_path = data_dir / "classified_lifeform_from_GIFT.csv"
    output_path = data_dir / "selected_species_from_wcvp_and_GIFT.csv"
    old_combined_path = data_dir / ("WCVP_" + "combined.csv")

    _write_csv(
        wcvp_path,
        [
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "lifeform_description": "Tree",
            },
            {
                "family": "F2",
                "genus": "G2",
                "taxon_name": "G2 beta",
                "lifeform_description": "Shrub",
            },
        ],
    )
    _write_csv(
        gift_path,
        [
            {
                "family": "F3",
                "genus": "G3",
                "taxon_name": "G3 gamma",
                "lifeform_description": "Herb from GIFT",
                "lifeform_category": "herb",
            }
        ],
    )

    target_df = gbif_step.build_gbif_target_df(wcvp_path, gift_path)
    completed_hash = target_df[target_df["taxon_name"] == "G1 alpha"].index[0]
    completed_row = target_df.loc[completed_hash].to_dict()
    completed_row["row_hash"] = completed_hash
    completed_row["speciesKey"] = 101
    completed_row["gbif_status"] = "ACCEPTED"
    pd.DataFrame([completed_row]).to_csv(output_path, index=False)

    calls: list[str] = []

    def fake_resolve(species_name: str) -> tuple[int | None, str | None]:
        calls.append(species_name)
        return 1000 + len(calls), "ACCEPTED"

    monkeypatch.setattr(gbif_step, "CLASSIFIED_INPUT_PATH", wcvp_path)
    monkeypatch.setattr(gbif_step, "GIFT_CLASSIFIED_INPUT_PATH", gift_path)
    monkeypatch.setattr(gbif_step, "OUTPUT_PATH", output_path)
    monkeypatch.setattr(gbif_step, "MAX_WORKERS", 2)
    monkeypatch.setattr(
        gbif_step, "resolve_accepted_species_in_gbif", fake_resolve
    )

    gbif_step.main()

    output_df = pd.read_csv(output_path)
    np.testing.assert_equal(output_df["taxon_name"].tolist()[0], "G1 alpha")
    np.testing.assert_equal(
        set(output_df["taxon_name"]), {"G1 alpha", "G2 beta", "G3 gamma"}
    )
    np.testing.assert_equal(set(calls), {"G2 beta", "G3 gamma"})
    np.testing.assert_equal(old_combined_path.exists(), False)
