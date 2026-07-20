"""Tests for local Airway filtering in step2_1_allergen_query."""

from pathlib import Path
import sys

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step2_1_allergen_query as allergen_step  # noqa: E402


def _joint_table_record(allergen_id: str, **overrides: str) -> dict[str, str]:
    """Create one complete joint-table record with meaningful defaults."""
    record = {
        "AllergenID": allergen_id,
        "Name": "Parent allergen",
        "BioNames": "Parent biochemical name",
        "MolecularMass": "15 kDa",
        "Allergenicity": "Parent allergenicity",
        "AllergenicityRef": "Parent reference",
        "Exposure": "1",
        "DateAdded": "2020-01-01",
        "DateUpdated": "2021-01-01",
        "IsoName": "",
        "IsoAllergenicity": "",
        "IsoAllergenicityRef": "",
        "IsoAllergenExposure": "",
        "IsoDateAdded": "",
        "IsoDateUpdated": "",
        "Species": "Example species",
    }
    record.update(overrides)
    return record


def test_select_airway_records_prefers_isoallergen_and_falls_back_to_exposure() -> None:
    allergen_df = pd.DataFrame(
        [
            _joint_table_record("parent-airway", Exposure="2", IsoAllergenExposure="1"),
            _joint_table_record("iso-airway", Exposure="1", IsoAllergenExposure=" 2 "),
            _joint_table_record(
                "whitespace-fallback", Exposure="2", IsoAllergenExposure="  "
            ),
            _joint_table_record("empty-fallback", Exposure="2", IsoAllergenExposure=""),
            _joint_table_record(
                "invalid", Exposure="2", IsoAllergenExposure="not-a-code"
            ),
            _joint_table_record("other-code", Exposure="2", IsoAllergenExposure="3"),
            _joint_table_record("missing", Exposure="", IsoAllergenExposure=""),
        ]
    )

    selected = allergen_step.select_airway_records(allergen_df)

    assert selected["AllergenID"].tolist() == [
        "iso-airway",
        "whitespace-fallback",
        "empty-fallback",
    ]


def test_select_airway_records_rejects_missing_required_column() -> None:
    allergen_df = pd.DataFrame([_joint_table_record("missing-species")]).drop(
        columns="Species"
    )

    with pytest.raises(ValueError, match="Species"):
        allergen_step.select_airway_records(allergen_df)


def test_build_compatible_output_maps_fields_and_standardizes_airway_route() -> None:
    airway_df = pd.DataFrame(
        [
            _joint_table_record(
                "101",
                Name="Parent 101",
                IsoName=" Iso 101 ",
                BioNames=" Biochemical 101 ",
                MolecularMass=" 10 kDa ",
                Allergenicity="Parent evidence",
                IsoAllergenicity=" Iso evidence ",
                AllergenicityRef="Parent ref",
                IsoAllergenicityRef=" Iso ref ",
                DateAdded="2020-01-01",
                IsoDateAdded=" 2020-02-01 ",
                DateUpdated="2021-01-01",
                IsoDateUpdated=" 2021-02-01 ",
                Species=" Example species ",
                Exposure="1",
                IsoAllergenExposure="2",
            ),
            _joint_table_record(
                "102",
                Name="Parent 102",
                IsoName=" ",
                Allergenicity="Parent fallback evidence",
                IsoAllergenicity="",
                AllergenicityRef="Parent fallback ref",
                IsoAllergenicityRef=" ",
                DateAdded="2022-01-01",
                IsoDateAdded="",
                DateUpdated="2023-01-01",
                IsoDateUpdated=" ",
                Exposure="2",
            ),
        ]
    )

    output_df = allergen_step.build_compatible_output(airway_df)

    assert output_df.columns.tolist() == allergen_step.OUTPUT_COLUMNS
    assert output_df.to_dict("records") == [
        {
            "allergen_name": "Iso 101",
            "biochemical_name": "Biochemical 101",
            "molecular_mass": "10 kDa",
            "allergenicity": "Iso evidence",
            "allergenicity_reference": "Iso ref",
            "route_of_allergen_exposure": "Airway",
            "created": "2020-02-01",
            "last_updated": "2021-02-01",
            "url": "https://allergen.org/viewallergen.php?aid=101",
            "species_name": "Example species",
        },
        {
            "allergen_name": "Parent 102",
            "biochemical_name": "Parent biochemical name",
            "molecular_mass": "15 kDa",
            "allergenicity": "Parent fallback evidence",
            "allergenicity_reference": "Parent fallback ref",
            "route_of_allergen_exposure": "Airway",
            "created": "2022-01-01",
            "last_updated": "2023-01-01",
            "url": "https://allergen.org/viewallergen.php?aid=102",
            "species_name": "Example species",
        },
    ]
