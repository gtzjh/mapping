from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL0_DIR = PROJECT_ROOT / "model0"
if str(MODEL0_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL0_DIR))

import data_clean  # noqa: E402
from data_clean import (  # noqa: E402
    BACKGROUND_LABEL,
    BIOME_NAME_COLUMN,
    CONTINENT_COLUMN,
    ECO_NAME_COLUMN,
    FAMILY_COLUMN,
    FEATURE_COLUMNS,
    GENUS_COLUMN,
    LABEL_COLUMN,
    LATITUDE_COLUMN,
    LIFEFORM_COLUMN,
    LONGITUDE_COLUMN,
    REALM_COLUMN,
    SPECIES_COLUMN,
    URBAN_COLUMN,
    YEAR_COLUMN,
)


@pytest.fixture
def raw_dataset() -> pd.DataFrame:
    columns: dict[str, list[object]] = {
        "id": list(range(7)),
        YEAR_COLUMN: [2024, 2024, 2024, 2023, 2024, 2024, 2024],
        CONTINENT_COLUMN: [
            "Europe",
            "Europe",
            "Europe",
            "Europe",
            "Asia",
            "Europe",
            "Europe",
        ],
        LATITUDE_COLUMN: [45.0, 46.0, 47.0, 45.0, 45.0, 71.0, 45.0],
        LONGITUDE_COLUMN: [10.0, 11.0, 12.0, 10.0, 10.0, 10.0, -20.0],
        FAMILY_COLUMN: [
            "Target family",
            "Other family",
            "Target family",
            "Other family",
            "Other family",
            "Other family",
            "Other family",
        ],
        GENUS_COLUMN: [
            "Target genus",
            "Other genus",
            "Target genus",
            "Other genus",
            "Other genus",
            "Other genus",
            "Other genus",
        ],
        SPECIES_COLUMN: [
            "Target species 1",
            "Other species 1",
            "Target species 2",
            "Other species 2",
            "Other species 3",
            "Other species 4",
            "Other species 5",
        ],
        URBAN_COLUMN: [False] * 7,
    }
    for feature_column in FEATURE_COLUMNS:
        columns[feature_column] = [0.0] * 7
    return pd.DataFrame(columns).set_index("id")


def write_ecoregion_file(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def write_candidate_species_file(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_join_ecoregion_columns_scans_global_files_and_ignores_tmp(
    tmp_path: Path,
) -> None:
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": "1",
                ECO_NAME_COLUMN: "eco-1",
                BIOME_NAME_COLUMN: "biome-1",
                REALM_COLUMN: "realm-1",
            },
        ],
    )
    write_ecoregion_file(
        ecoregion_dir / ".tmp" / "2024" / "tmp.parquet",
        [
            {
                "id": "2",
                ECO_NAME_COLUMN: "tmp-eco",
                BIOME_NAME_COLUMN: "tmp-biome",
                REALM_COLUMN: "tmp-realm",
            },
        ],
    )
    sampled = pd.DataFrame({"value": [10, 20]}, index=pd.Index(["1", "2"], name="id"))

    joined = data_clean.join_ecoregion_columns(sampled, ecoregion_dir=ecoregion_dir)

    assert joined.index.tolist() == ["1"]
    assert joined[ECO_NAME_COLUMN].tolist() == ["eco-1"]
    assert joined[BIOME_NAME_COLUMN].tolist() == ["biome-1"]
    assert joined[REALM_COLUMN].tolist() == ["realm-1"]


def test_join_ecoregion_columns_keeps_first_duplicate_id_by_sorted_file(
    tmp_path: Path,
) -> None:
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2023.parquet",
        [
            {
                "id": "shared",
                ECO_NAME_COLUMN: "first-eco",
                BIOME_NAME_COLUMN: "first-biome",
                REALM_COLUMN: "first-realm",
            },
        ],
    )
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": "shared",
                ECO_NAME_COLUMN: "second-eco",
                BIOME_NAME_COLUMN: "second-biome",
                REALM_COLUMN: "second-realm",
            },
        ],
    )
    sampled = pd.DataFrame({"value": [1]}, index=pd.Index(["shared"], name="id"))

    joined = data_clean.join_ecoregion_columns(sampled, ecoregion_dir=ecoregion_dir)

    assert joined.index.tolist() == ["shared"]
    assert joined[ECO_NAME_COLUMN].tolist() == ["first-eco"]
    assert joined[BIOME_NAME_COLUMN].tolist() == ["first-biome"]
    assert joined[REALM_COLUMN].tolist() == ["first-realm"]


def test_join_ecoregion_columns_filters_parquet_files_by_year(
    tmp_path: Path,
) -> None:
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2023.parquet",
        [{"id": "target"}],
    )
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": "target",
                ECO_NAME_COLUMN: "eco-2024",
                BIOME_NAME_COLUMN: "biome-2024",
                REALM_COLUMN: "realm-2024",
            },
        ],
    )
    sampled = pd.DataFrame({"value": [1]}, index=pd.Index(["target"], name="id"))

    joined = data_clean.join_ecoregion_columns(
        sampled,
        ecoregion_dir=ecoregion_dir,
        year=(2024,),
    )

    assert joined.index.tolist() == ["target"]
    assert joined[ECO_NAME_COLUMN].tolist() == ["eco-2024"]
    assert joined[BIOME_NAME_COLUMN].tolist() == ["biome-2024"]
    assert joined[REALM_COLUMN].tolist() == ["realm-2024"]


def test_join_ecoregion_columns_reports_missing_ecoregion_dir_with_year(
    tmp_path: Path,
) -> None:
    sampled = pd.DataFrame({"value": [1]}, index=pd.Index(["target"], name="id"))

    with pytest.raises(FileNotFoundError, match="No global_\\*.parquet files found"):
        data_clean.join_ecoregion_columns(
            sampled,
            ecoregion_dir=tmp_path / "missing_step9_tag_ecoregion",
            year=(2024,),
        )


def test_join_lifeform_columns_adds_lifeform_and_filters_unmatched_species(
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species", LIFEFORM_COLUMN: "shrub"},
        ],
    )
    sampled = pd.DataFrame(
        {
            SPECIES_COLUMN: [
                "Target species",
                "Missing species",
                "Other species",
            ],
            "value": [10, 20, 30],
        },
        index=pd.Index([1, 2, 3], name="id"),
    )

    joined = data_clean.join_lifeform_columns(
        sampled,
        candidate_species_path=candidate_path,
    )

    assert joined.index.tolist() == [1, 3]
    assert joined[SPECIES_COLUMN].tolist() == ["Target species", "Other species"]
    assert joined[LIFEFORM_COLUMN].tolist() == ["tree", "shrub"]
    assert joined["value"].tolist() == [10, 30]


def test_join_lifeform_columns_keeps_first_duplicate_species(
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Shared species", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Shared species", LIFEFORM_COLUMN: "herb"},
        ],
    )
    sampled = pd.DataFrame(
        {SPECIES_COLUMN: ["Shared species"]},
        index=pd.Index([1], name="id"),
    )

    joined = data_clean.join_lifeform_columns(
        sampled,
        candidate_species_path=candidate_path,
    )

    assert joined[LIFEFORM_COLUMN].tolist() == ["tree"]


def test_join_lifeform_columns_reports_missing_candidate_file(
    tmp_path: Path,
) -> None:
    sampled = pd.DataFrame(
        {SPECIES_COLUMN: ["Target species"]},
        index=pd.Index([1], name="id"),
    )

    with pytest.raises(FileNotFoundError, match="candidate_species.parquet"):
        data_clean.join_lifeform_columns(
            sampled,
            candidate_species_path=tmp_path / "candidate_species.parquet",
        )


def test_join_lifeform_columns_reports_missing_required_columns(
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [{SPECIES_COLUMN: "Target species"}],
    )
    sampled = pd.DataFrame(
        {SPECIES_COLUMN: ["Target species"]},
        index=pd.Index([1], name="id"),
    )

    with pytest.raises(ValueError, match=LIFEFORM_COLUMN):
        data_clean.join_lifeform_columns(
            sampled,
            candidate_species_path=candidate_path,
        )


def test_drop_sparse_taxa_removes_threshold_taxa_and_sorts_rows() -> None:
    dataset = pd.DataFrame(
        {
            FAMILY_COLUMN: ["fam-a", "fam-a", "fam-b", "fam-c", "fam-c", "fam-c"],
            GENUS_COLUMN: ["gen-a", "gen-a", "gen-b", "gen-c", "gen-c", "gen-c"],
            SPECIES_COLUMN: [
                "species-a",
                "species-a",
                "species-b",
                "species-c",
                "species-c",
                "species-c",
            ],
            "value": [1, 2, 3, 4, 5, 6],
        },
        index=[30, 10, 20, 60, 40, 50],
    )

    filtered = data_clean.drop_sparse_taxa(
        dataset,
        target_level="species",
        record_threshold=2,
    )

    assert filtered.index.tolist() == [40, 50, 60]
    assert filtered[SPECIES_COLUMN].tolist() == [
        "species-c",
        "species-c",
        "species-c",
    ]
    assert filtered["value"].tolist() == [5, 6, 4]


def test_drop_sparse_taxa_uses_target_level_column() -> None:
    dataset = pd.DataFrame(
        {
            FAMILY_COLUMN: ["fam-a", "fam-a", "fam-a", "fam-b"],
            GENUS_COLUMN: ["gen-a", "gen-a", "gen-b", "gen-c"],
            SPECIES_COLUMN: ["sp-1", "sp-2", "sp-3", "sp-4"],
        },
        index=[1, 2, 3, 4],
    )

    filtered = data_clean.drop_sparse_taxa(
        dataset,
        target_level="genus",
        record_threshold=1,
    )

    assert filtered.index.tolist() == [1, 2]
    assert filtered[GENUS_COLUMN].tolist() == ["gen-a", "gen-a"]


def test_drop_sparse_taxa_logs_dropped_taxa_and_record_summary(
    caplog: pytest.LogCaptureFixture,
) -> None:
    dataset = pd.DataFrame(
        {
            FAMILY_COLUMN: ["fam-a", "fam-a", "fam-b", "fam-c", "fam-c", "fam-c"],
            GENUS_COLUMN: ["gen-a", "gen-a", "gen-b", "gen-c", "gen-c", "gen-c"],
            SPECIES_COLUMN: [
                "species-a",
                "species-a",
                "species-b",
                "species-c",
                "species-c",
                "species-c",
            ],
        },
    )

    with caplog.at_level(logging.INFO, logger=data_clean.__name__):
        data_clean.drop_sparse_taxa(
            dataset,
            target_level="species",
            record_threshold=2,
        )

    assert (
        "drop_sparse_taxa dropped 2 species taxa "
        "(66.67% of 3 total species taxa) and 3 records "
        "(50.00% of 6 total records)."
    ) in caplog.messages


def test_read_parquet_files_filters_year_during_read(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    pd.DataFrame(
        {
            "id": [1, 2, 3],
            YEAR_COLUMN: [2023, 2024, 2025],
            CONTINENT_COLUMN: ["Europe", "Europe", "Europe"],
            URBAN_COLUMN: [False, False, False],
            LATITUDE_COLUMN: [45.0, 46.0, 47.0],
            LONGITUDE_COLUMN: [10.0, 11.0, 12.0],
            FAMILY_COLUMN: ["family", "family", "family"],
            GENUS_COLUMN: ["genus", "genus", "genus"],
            SPECIES_COLUMN: ["species 1", "species 2", "species 3"],
            **{feature_column: [0.0, 0.0, 0.0] for feature_column in FEATURE_COLUMNS},
        }
    ).to_parquet(dataset_path, index=False)

    filtered = data_clean.read_parquet_files(dataset_path, year=(2024,))
    full = data_clean.read_parquet_files(dataset_path, year=None)

    assert filtered.index.tolist() == [2]
    assert filtered[YEAR_COLUMN].tolist() == [2024]
    assert full.index.tolist() == [1, 2, 3]


def test_read_parquet_files_filters_directory_parquet_files_by_year(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    base_columns = {
        CONTINENT_COLUMN: ["Europe"],
        URBAN_COLUMN: [False],
        LATITUDE_COLUMN: [45.0],
        LONGITUDE_COLUMN: [10.0],
        FAMILY_COLUMN: ["family"],
        GENUS_COLUMN: ["genus"],
        SPECIES_COLUMN: ["species"],
        **{feature_column: [0.0] for feature_column in FEATURE_COLUMNS},
    }
    pd.DataFrame(
        {
            "id": [2023],
            YEAR_COLUMN: [2023],
        }
    ).to_parquet(dataset_dir / "global_2023.parquet", index=False)
    pd.DataFrame(
        {
            "id": [2024],
            YEAR_COLUMN: [2024],
            **base_columns,
        }
    ).to_parquet(dataset_dir / "global_2024.parquet", index=False)

    filtered = data_clean.read_parquet_files(dataset_dir, year=(2024,))

    assert filtered.index.tolist() == [2024]
    assert filtered[YEAR_COLUMN].tolist() == [2024]


def test_data_clean_filters_year_continent_and_bounding_box(
    raw_dataset: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset.reset_index().to_parquet(dataset_path)
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in (0, 1, 2)
        ],
    )
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species 1", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species 1", LIFEFORM_COLUMN: "shrub"},
        ],
    )
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)

    cleaned = data_clean.data_clean(
        dataset_path,
        year=(2024,),
        continent="Europe",
        bounding_box={
            "lat_min": 40.0,
            "lat_max": 50.0,
            "lon_min": 0.0,
            "lon_max": 20.0,
        },
        target_level="species",
        target_taxon=("Target species 1", "Target species 2"),
        negative_sample_ratio=10,
        record_threshold=0,
    )

    assert cleaned.index.tolist() == [0, 1]
    assert LABEL_COLUMN not in cleaned.columns
    assert cleaned[ECO_NAME_COLUMN].tolist() == ["eco-0", "eco-1"]
    assert cleaned[BIOME_NAME_COLUMN].tolist() == ["biome-0", "biome-1"]
    assert cleaned[REALM_COLUMN].tolist() == ["realm-0", "realm-1"]
    assert cleaned[LIFEFORM_COLUMN].tolist() == ["tree", "shrub"]


def test_data_clean_defaults_to_no_negative_downsampling(
    raw_dataset: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset.reset_index().to_parquet(dataset_path)
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in (0, 1, 2)
        ],
    )
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species 1", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species 1", LIFEFORM_COLUMN: "shrub"},
            {SPECIES_COLUMN: "Target species 2", LIFEFORM_COLUMN: "herb"},
        ],
    )

    class FailingSampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            raise AssertionError("Sampler should not be used when ratio is None")

    monkeypatch.setattr(data_clean, "Sampler", FailingSampler)
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)

    cleaned = data_clean.data_clean(
        dataset_path,
        year=(2024,),
        continent="Europe",
        bounding_box={"lat_max": 50.0, "lon_min": 0.0},
        target_level="species",
        target_taxon=("Target species 1", "Target species 2"),
        record_threshold=0,
    )

    assert cleaned.index.tolist() == [0, 1, 2]
    assert LABEL_COLUMN not in cleaned.columns
    assert cleaned[SPECIES_COLUMN].tolist() == [
        "Target species 1",
        "Other species 1",
        "Target species 2",
    ]
    assert cleaned[LIFEFORM_COLUMN].tolist() == ["tree", "shrub", "herb"]
    assert cleaned[ECO_NAME_COLUMN].tolist() == ["eco-0", "eco-1", "eco-2"]


def test_data_clean_downsamples_using_all_target_taxa_as_positive_pool(
    raw_dataset: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset.reset_index().to_parquet(dataset_path)
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in (0, 1, 2)
        ],
    )
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species 1", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species 1", LIFEFORM_COLUMN: "shrub"},
            {SPECIES_COLUMN: "Target species 2", LIFEFORM_COLUMN: "herb"},
        ],
    )
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset
            self.random_state = random_state

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(
                {
                    "candidate_index": self.dataset.index.tolist(),
                    "random_state": self.random_state,
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                }
            )
            return self.dataset.iloc[[0]].copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)

    cleaned = data_clean.data_clean(
        dataset_path,
        year=(2024,),
        continent="Europe",
        bounding_box={"lat_max": 50.0, "lon_min": 0.0},
        target_level="species",
        target_taxon=("Target species 1", "Target species 2"),
        negative_sample_ratio=3,
        negative_stratified_col=SPECIES_COLUMN,
        record_threshold=0,
    )

    assert sampler_calls == [
        {
            "candidate_index": [1],
            "random_state": 0,
            "target_num": 6,
            "stratified_col": SPECIES_COLUMN,
        }
    ]
    assert cleaned.index.tolist() == [0, 1, 2]
    assert LABEL_COLUMN not in cleaned.columns
    assert cleaned[LIFEFORM_COLUMN].tolist() == ["tree", "shrub", "herb"]


def test_data_clean_drops_sparse_taxa_before_negative_sampling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8],
            YEAR_COLUMN: [2024] * 8,
            CONTINENT_COLUMN: ["Europe"] * 8,
            URBAN_COLUMN: [False] * 8,
            LATITUDE_COLUMN: [45.0, 45.1, 45.2, 45.3, 45.4, 45.5, 45.6, 45.7],
            LONGITUDE_COLUMN: [10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7],
            FAMILY_COLUMN: [
                "Target family",
                "Target family",
                "Target family",
                "Background family",
                "Background family",
                "Background family",
                "Sparse family",
                "Sparse family",
            ],
            GENUS_COLUMN: [
                "Target genus",
                "Target genus",
                "Target genus",
                "Background genus",
                "Background genus",
                "Background genus",
                "Sparse genus",
                "Sparse genus",
            ],
            SPECIES_COLUMN: [
                "Target species",
                "Target species",
                "Target species",
                "Background species",
                "Background species",
                "Background species",
                "Sparse species",
                "Sparse species",
            ],
            **{feature_column: [0.0] * 8 for feature_column in FEATURE_COLUMNS},
        }
    )
    raw_dataset.to_parquet(dataset_path, index=False)
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in range(1, 9)
        ],
    )
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Background species", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Sparse species", LIFEFORM_COLUMN: "tree"},
        ],
    )
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset
            self.random_state = random_state

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(
                {
                    "candidate_species": self.dataset[SPECIES_COLUMN].tolist(),
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                }
            )
            return self.dataset.copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)

    cleaned = data_clean.data_clean(
        dataset_path,
        target_level="species",
        target_taxon="Target species",
        negative_sample_ratio=3,
        record_threshold=2,
    )

    assert sampler_calls == [
        {
            "candidate_species": [
                "Background species",
                "Background species",
                "Background species",
            ],
            "target_num": 9,
            "stratified_col": SPECIES_COLUMN,
        }
    ]
    assert cleaned[SPECIES_COLUMN].tolist() == [
        "Target species",
        "Target species",
        "Target species",
        "Background species",
        "Background species",
        "Background species",
    ]


def test_data_clean_can_preserve_same_genus_background_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset = pd.DataFrame(
        {
            "id": [1, 2, 3],
            YEAR_COLUMN: [2024, 2024, 2024],
            CONTINENT_COLUMN: ["Europe", "Europe", "Europe"],
            URBAN_COLUMN: [False, False, False],
            LATITUDE_COLUMN: [45.0, 46.0, 47.0],
            LONGITUDE_COLUMN: [10.0, 11.0, 12.0],
            FAMILY_COLUMN: ["Target family", "Target family", "Other family"],
            GENUS_COLUMN: ["Target genus", "Target genus", "Other genus"],
            SPECIES_COLUMN: [
                "Target species",
                "Related species",
                "Other species",
            ],
            **{feature_column: [0.0, 0.0, 0.0] for feature_column in FEATURE_COLUMNS},
        }
    )
    raw_dataset.to_parquet(dataset_path, index=False)
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in (1, 2, 3)
        ],
    )
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Related species", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species", LIFEFORM_COLUMN: "tree"},
        ],
    )
    sampler_calls: list[list[int]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(self.dataset.index.tolist())
            return self.dataset.copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)

    cleaned = data_clean.data_clean(
        dataset_path,
        target_level="species",
        target_taxon="Target species",
        negative_sample_ratio=1,
        exclude_target_genus=True,
        record_threshold=0,
    )

    assert sampler_calls == [[3]]
    assert cleaned.index.tolist() == [1, 2, 3]
    assert cleaned[SPECIES_COLUMN].tolist() == [
        "Target species",
        "Related species",
        "Other species",
    ]


def test_data_clean_filters_lifeform_before_negative_sampling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            YEAR_COLUMN: [2024, 2024, 2024, 2024],
            CONTINENT_COLUMN: ["Europe", "Europe", "Europe", "Europe"],
            URBAN_COLUMN: [False, False, False, False],
            LATITUDE_COLUMN: [45.0, 46.0, 47.0, 48.0],
            LONGITUDE_COLUMN: [10.0, 11.0, 12.0, 13.0],
            FAMILY_COLUMN: [
                "Target family",
                "Other family",
                "Other family",
                "Other family",
            ],
            GENUS_COLUMN: [
                "Target genus",
                "Other genus",
                "Other genus",
                "Other genus",
            ],
            SPECIES_COLUMN: [
                "Target tree",
                "Other tree",
                "Other herb",
                "Unlisted species",
            ],
            **{
                feature_column: [0.0, 0.0, 0.0, 0.0]
                for feature_column in FEATURE_COLUMNS
            },
        }
    )
    raw_dataset.to_parquet(dataset_path, index=False)

    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in (1, 2, 3, 4)
        ],
    )
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target tree", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other tree", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other herb", LIFEFORM_COLUMN: "herb"},
        ],
    )
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)
    sampler_calls: list[dict[str, object]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset
            self.random_state = random_state

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(
                {
                    "candidate_index": self.dataset.index.tolist(),
                    "candidate_species": self.dataset[SPECIES_COLUMN].tolist(),
                    "candidate_lifeform": self.dataset[LIFEFORM_COLUMN].tolist(),
                    "random_state": self.random_state,
                    "target_num": target_num,
                    "stratified_col": stratified_col,
                }
            )
            return self.dataset.copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)

    cleaned = data_clean.data_clean(
        dataset_path,
        target_level="species",
        target_taxon=("Target tree",),
        negative_sample_ratio=10,
        lifeform="tree",
        record_threshold=0,
    )

    assert sampler_calls == [
        {
            "candidate_index": [2],
            "candidate_species": ["Other tree"],
            "candidate_lifeform": ["tree"],
            "random_state": 0,
            "target_num": 10,
            "stratified_col": SPECIES_COLUMN,
        }
    ]
    assert cleaned[SPECIES_COLUMN].tolist() == ["Target tree", "Other tree"]
    assert cleaned[LIFEFORM_COLUMN].tolist() == ["tree", "tree"]


def test_sparse_by_stratified_target_preserves_same_genus_negatives_and_samples_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = pd.DataFrame(
        {
            LABEL_COLUMN: [
                "Target species",
                BACKGROUND_LABEL,
                BACKGROUND_LABEL,
                BACKGROUND_LABEL,
                BACKGROUND_LABEL,
            ],
            FAMILY_COLUMN: [
                "Target family",
                "Target family",
                "Target family",
                "Other family",
                "Other family",
            ],
            GENUS_COLUMN: [
                "Target genus",
                "Target genus",
                "Other genus",
                "Other genus",
                "Other genus",
            ],
            SPECIES_COLUMN: [
                "Target species",
                "Related species",
                "Same family species",
                "Other species 1",
                "Other species 2",
            ],
            "value": [0, 1, 2, 3, 4],
        },
        index=[10, 11, 12, 13, 14],
    )
    sampler_calls: list[list[int]] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            sampler_calls.append(self.dataset["value"].tolist())
            return self.dataset.iloc[[1]].copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)

    sampled = data_clean.sparse_by_stratified_target(
        dataset,
        label_col=LABEL_COLUMN,
        target_taxon="Target species",
        genus_col=GENUS_COLUMN,
        stratified_col=SPECIES_COLUMN,
        negative_sample_ratio=2,
        exclude_target_genus=True,
    )

    assert sampler_calls == [[2, 3, 4]]
    assert sampled.index.tolist() == [10, 11, 13]
    assert set(sampled["value"]) == {0, 1, 3}


def test_data_clean_honors_explicit_random_state(
    raw_dataset: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    raw_dataset.reset_index().to_parquet(dataset_path)
    ecoregion_dir = tmp_path / "step9_tag_ecoregion"
    write_ecoregion_file(
        ecoregion_dir / "global_2024.parquet",
        [
            {
                "id": str(row_id),
                ECO_NAME_COLUMN: f"eco-{row_id}",
                BIOME_NAME_COLUMN: f"biome-{row_id}",
                REALM_COLUMN: f"realm-{row_id}",
            }
            for row_id in (0, 1, 2)
        ],
    )
    candidate_path = tmp_path / "candidate_species.parquet"
    write_candidate_species_file(
        candidate_path,
        [
            {SPECIES_COLUMN: "Target species 1", LIFEFORM_COLUMN: "tree"},
            {SPECIES_COLUMN: "Other species 1", LIFEFORM_COLUMN: "shrub"},
            {SPECIES_COLUMN: "Target species 2", LIFEFORM_COLUMN: "herb"},
        ],
    )
    random_states: list[int] = []

    class SpySampler:
        def __init__(self, dataset: pd.DataFrame, random_state: int = 0) -> None:
            self.dataset = dataset
            random_states.append(random_state)

        def stratified_subsample(
            self,
            target_num: int,
            stratified_col: str,
        ) -> pd.DataFrame:
            return self.dataset.iloc[[0]].copy()

    monkeypatch.setattr(data_clean, "Sampler", SpySampler)
    monkeypatch.setattr(data_clean, "ECOREGION_DIR", ecoregion_dir)
    monkeypatch.setattr(data_clean, "CANDIDATE_SPECIES_PATH", candidate_path)

    data_clean.data_clean(
        dataset_path,
        target_level="species",
        target_taxon=("Target species 1", "Target species 2"),
        negative_sample_ratio=10,
        random_state=99,
        record_threshold=0,
    )

    assert random_states == [99]
