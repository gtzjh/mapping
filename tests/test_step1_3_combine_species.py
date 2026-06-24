from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datapreparation import step1_3_combine_species as combine_step  # noqa: E402


def _write_wcvp_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_normalize_lifeform_value_maps_descriptions_to_three_classes() -> None:
    cases = {
        "Tree": "tree",
        " evergreen TREE ": "tree",
        "Shrub": "shrub",
        "Subshrub": "shrub",
        "Herb": "herb",
        "Herbaceous perennial": "herb",
        "grass": "herb",
        "Bamboo": "herb",
        "annual": "herb",
        "biennial": "herb",
        "geophyte": "herb",
        "helophyte": "herb",
        "hydrophyte": "herb",
        "hydroannual": "herb",
        "hydroperennial": "herb",
        "hydrogeophyte": "herb",
        "liana": None,
        "": None,
        None: None,
    }

    for raw_value, expected in cases.items():
        assert combine_step.normalize_lifeform_value(raw_value) == expected


def test_derive_lifeform_prefers_gift_trait_over_wcvp_trait() -> None:
    row = pd.Series({"WCVP_TRAIT": "Tree", "GIFT_TRAIT": "herb"})

    assert combine_step.derive_lifeform(row) == "herb"


def test_derive_lifeform_falls_back_to_wcvp_when_gift_is_unmappable() -> None:
    row = pd.Series({"WCVP_TRAIT": "Shrub", "GIFT_TRAIT": "liana"})

    assert combine_step.derive_lifeform(row) == "shrub"


def test_load_wcvp_data_filters_and_adds_lifeform(tmp_path: Path) -> None:
    wcvp_path = tmp_path / "selected_species_from_wcvp_and_GIFT.csv"
    _write_wcvp_csv(
        wcvp_path,
        [
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "speciesKey": 101,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Tree",
                "GIFT_TRAIT": "",
            },
            {
                "family": "F2",
                "genus": "G2",
                "taxon_name": "G2 beta",
                "speciesKey": 102,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Tree",
                "GIFT_TRAIT": "shrub",
            },
            {
                "family": "F3",
                "genus": "G3",
                "taxon_name": "G3 gamma",
                "speciesKey": 103,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Herbaceous perennial",
                "GIFT_TRAIT": "",
            },
            {
                "family": "F4",
                "genus": "G4",
                "taxon_name": "G4 delta",
                "speciesKey": 104,
                "gbif_status": "SYNONYM",
                "WCVP_TRAIT": "Tree",
                "GIFT_TRAIT": "",
            },
            {
                "family": "F5",
                "genus": "G5",
                "taxon_name": "G5 epsilon",
                "speciesKey": "",
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Shrub",
                "GIFT_TRAIT": "",
            },
            {
                "family": "F6",
                "genus": "G6",
                "taxon_name": "G6 zeta",
                "speciesKey": 106,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Liana",
                "GIFT_TRAIT": "",
            },
        ],
    )

    result = combine_step.load_wcvp_data(wcvp_path)

    assert result.columns.tolist() == combine_step.OUTPUT_COLUMNS
    assert result.to_dict("records") == [
        {
            "family": "F1",
            "genus": "G1",
            "species": "G1 alpha",
            "speciesKey": 101,
            "lifeform": "tree",
        },
        {
            "family": "F2",
            "genus": "G2",
            "species": "G2 beta",
            "speciesKey": 102,
            "lifeform": "shrub",
        },
        {
            "family": "F3",
            "genus": "G3",
            "species": "G3 gamma",
            "speciesKey": 103,
            "lifeform": "herb",
        },
    ]
    assert set(result["lifeform"]) == {"tree", "shrub", "herb"}


def test_main_writes_wcvp_only_candidate_parquet(tmp_path: Path, monkeypatch) -> None:
    wcvp_path = tmp_path / "selected_species_from_wcvp_and_GIFT.csv"
    poll_path = tmp_path / "missing_expand_species.parquet"
    output_dir = tmp_path / "step1_3_combine_species"
    output = output_dir / "candidate_species.parquet"

    _write_wcvp_csv(
        wcvp_path,
        [
            {
                "family": "F1",
                "genus": "G1",
                "taxon_name": "G1 alpha",
                "speciesKey": 101,
                "gbif_status": "ACCEPTED",
                "WCVP_TRAIT": "Tree",
                "GIFT_TRAIT": "",
            }
        ],
    )

    monkeypatch.setattr(combine_step, "WCVP_INPUT", wcvp_path)
    monkeypatch.setattr(combine_step, "POLL_INPUT", poll_path)
    monkeypatch.setattr(combine_step, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(combine_step, "OUTPUT", output)

    combine_step.main()

    output_df = pd.read_parquet(output)
    assert output_df.to_dict("records") == [
        {
            "family": "F1",
            "genus": "G1",
            "species": "G1 alpha",
            "speciesKey": 101,
            "lifeform": "tree",
        }
    ]
