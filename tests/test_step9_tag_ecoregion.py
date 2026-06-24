import json
from pathlib import Path

import datapreparation.step9_tag_ecoregion as step9_module
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely.geometry import Point


MODULE_NAME = "datapreparation.step9_tag_ecoregion"
MODULE_PATH = Path(__file__).resolve().parents[1] / "datapreparation" / "step9_tag_ecoregion.py"


@pytest.fixture
def step9():
    return step9_module


def test_step9_default_input_uses_step4_clean(step9) -> None:
    assert step9.INPUT_DIR == step9.PROJECT_ROOT / "sync" / "step4_clean"


def _write_points_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {
        "id": [row.get("id") for row in rows],
        "decimalLongitude": [row.get("decimalLongitude") for row in rows],
        "decimalLatitude": [row.get("decimalLatitude") for row in rows],
    }
    if any("extra" in row for row in rows):
        columns["extra"] = [row.get("extra") for row in rows]
    pq.write_table(pa.table(columns), path)


def _write_ecoregions_geojson(
    path: Path,
    features: list[tuple[str, list[list[float]]]]
    | list[tuple[str, str, str, list[list[float]]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    geojson_features = []
    for feature in features:
        if len(feature) == 2:
            eco_name, coordinates = feature
            biome_name = f"biome-{eco_name}"
            realm = f"realm-{eco_name}"
        else:
            eco_name, biome_name, realm, coordinates = feature
        geojson_features.append(
            {
                "type": "Feature",
                "properties": {
                    "ECO_NAME": eco_name,
                    "BIOME_NAME": biome_name,
                    "REALM": realm,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [coordinates],
                },
            }
        )
    geojson = {"type": "FeatureCollection", "features": geojson_features}
    path.write_text(json.dumps(geojson), encoding="utf-8")


def test_safe_ecoregion_filename_sanitizes_common_punctuation(step9) -> None:
    assert (
        step9.safe_ecoregion_filename("A/B (test), zone")
        == "A_B_test_zone.parquet"
    )
    assert (
        step9.safe_ecoregion_filename("Eastern Arc Forests")
        == "Eastern_Arc_Forests.parquet"
    )


def test_safe_ecoregion_filename_rejects_empty_stem(step9) -> None:
    with pytest.raises(ValueError, match="ECO_NAME"):
        step9.safe_ecoregion_filename("///")


def test_validate_ecoregion_filenames_rejects_collisions(step9) -> None:
    with pytest.raises(ValueError, match="filename"):
        step9.validate_ecoregion_filenames(("A/B", "A B"))


def test_build_input_files_uses_configured_years_and_global_filenames(
    tmp_path: Path,
    step9,
) -> None:
    assert step9.build_input_files(
        input_dir=tmp_path,
        target_years=(2020, 2024),
        input_file_template="global_{year}.parquet",
    ) == {
        2020: tmp_path / "global_2020.parquet",
        2024: tmp_path / "global_2024.parquet",
    }


def test_build_input_files_requires_year_placeholder(tmp_path: Path, step9) -> None:
    with pytest.raises(ValueError, match="year"):
        step9.build_input_files(tmp_path, (2020,), "global.parquet")


def test_build_year_output_dir_rejects_path_like_year(tmp_path: Path, step9) -> None:
    with pytest.raises(ValueError, match="year"):
        step9.build_year_output_dir(tmp_path, "../2024")


def test_build_year_temp_output_dir_uses_dot_tmp_year(tmp_path: Path, step9) -> None:
    assert step9.build_year_temp_output_dir(tmp_path, 2024) == (
        tmp_path / ".tmp" / "2024"
    )


def test_build_year_final_output_file_uses_global_year_name(
    tmp_path: Path,
    step9,
) -> None:
    assert step9.build_year_final_output_file(tmp_path, 2024) == (
        tmp_path / "global_2024.parquet"
    )


def test_validate_parquet_columns_reports_missing_required_column(
    tmp_path: Path,
    step9,
) -> None:
    input_file = tmp_path / "missing.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["p1"],
                "decimalLongitude": [0.5],
            }
        ),
        input_file,
    )

    with pytest.raises(ValueError, match="decimalLatitude"):
        step9.validate_parquet_columns(input_file)


def test_read_candidate_points_projects_three_columns_and_applies_bbox(
    tmp_path: Path,
    step9,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_file = tmp_path / "points.parquet"
    captured_call = {}
    table = pa.table(
        {
            "id": ["inside", "boundary-candidate"],
            "decimalLongitude": [0.5, 1.0],
            "decimalLatitude": [0.5, 0.5],
        }
    )

    def fake_read_table(path, *, columns=None, filters=None):
        captured_call["path"] = path
        captured_call["columns"] = columns
        captured_call["filters"] = filters
        return table

    monkeypatch.setattr(step9.pq, "read_table", fake_read_table)

    candidates = step9.read_candidate_points(input_file, bounds=(0.0, 0.0, 1.0, 1.0))

    assert captured_call == {
        "path": input_file,
        "columns": list(step9.POINT_INPUT_COLUMNS),
        "filters": [
            ("decimalLongitude", ">=", 0.0),
            ("decimalLongitude", "<=", 1.0),
            ("decimalLatitude", ">=", 0.0),
            ("decimalLatitude", "<=", 1.0),
        ],
    }
    assert tuple(candidates.columns) == step9.POINT_INPUT_COLUMNS
    assert candidates["id"].to_list() == ["inside", "boundary-candidate"]


def test_load_grouped_ecoregions_groups_same_eco_name_geometries(
    tmp_path: Path,
    step9,
) -> None:
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            ("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            ("eco-a", [[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]]),
            ("eco-b", [[10, 10], [11, 10], [11, 11], [10, 11], [10, 10]]),
        ],
    )

    grouped = step9.load_grouped_ecoregions(ecoregion_file)

    assert grouped[step9.ECO_NAME_COLUMN].to_list() == ["eco-a", "eco-b"]
    eco_a = grouped.loc[
        grouped[step9.ECO_NAME_COLUMN] == "eco-a",
        "geometry",
    ].iloc[0]
    assert eco_a.contains(Point(2.5, 0.5))


def test_load_grouped_ecoregions_rejects_sources_with_no_valid_ecoregions(
    tmp_path: Path,
    step9,
) -> None:
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [(None, [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])],
    )

    with pytest.raises(ValueError, match="valid ecoregions"):
        step9.load_grouped_ecoregions(ecoregion_file)


def test_load_grouped_ecoregions_fallback_rejects_malformed_geojson(
    tmp_path: Path,
    step9,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ecoregion_file = tmp_path / "ecoregions.geojson"
    ecoregion_file.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"ECO_NAME": "eco-a"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]
                            ],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def fail_read_file(path):
        raise ImportError("force fallback")

    monkeypatch.setattr(step9.gpd, "read_file", fail_read_file)

    with pytest.raises(Exception):
        step9.load_grouped_ecoregions(ecoregion_file)


def test_filter_points_within_ecoregion_excludes_boundary_and_bad_coordinates(
    tmp_path: Path,
    step9,
) -> None:
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])],
    )
    geometry = step9.load_grouped_ecoregions(ecoregion_file)["geometry"].iloc[0]
    candidates = pd.DataFrame(
        {
            "id": ["inside", "boundary", "null-lon", "bad-lon", "bad-lat"],
            "decimalLongitude": [0.5, 0.0, None, 181.0, 0.5],
            "decimalLatitude": [0.5, 0.5, 0.5, 0.5, -91.0],
        }
    )

    tagged = step9.filter_points_within_ecoregion(candidates, "eco-a", geometry)

    assert tuple(tagged.columns) == step9.OUTPUT_COLUMNS
    assert tagged[["id", "ECO_NAME"]].to_records(index=False).tolist() == [
        ("inside", "eco-a")
    ]


def test_process_ecoregion_writes_four_columns_and_removes_zero_match_output(
    tmp_path: Path,
    step9,
) -> None:
    input_file = tmp_path / "points.parquet"
    output_dir = tmp_path / "out"
    stale_output = output_dir / "eco_b.parquet"
    output_dir.mkdir()
    stale_output.write_text("stale", encoding="utf-8")
    _write_points_parquet(
        input_file,
        [
            {"id": "inside", "decimalLongitude": 0.5, "decimalLatitude": 0.5},
            {"id": "boundary", "decimalLongitude": 0.0, "decimalLatitude": 0.5},
            {"id": "outside", "decimalLongitude": 2.0, "decimalLatitude": 2.0},
        ],
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            ("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            ("eco-b", [[10, 10], [11, 10], [11, 11], [10, 11], [10, 10]]),
        ],
    )
    grouped = step9.load_grouped_ecoregions(ecoregion_file)

    eco_a_output = step9.process_ecoregion(
        input_file,
        "eco-a",
        grouped.loc[grouped[step9.ECO_NAME_COLUMN] == "eco-a", "geometry"].iloc[0],
        output_dir,
    )
    eco_b_output = step9.process_ecoregion(
        input_file,
        "eco-b",
        grouped.loc[grouped[step9.ECO_NAME_COLUMN] == "eco-b", "geometry"].iloc[0],
        output_dir,
    )

    assert eco_a_output == output_dir / "eco_a.parquet"
    assert eco_b_output is None
    assert not stale_output.exists()
    output_table = pq.read_table(eco_a_output)
    assert output_table.column_names == list(step9.OUTPUT_COLUMNS)
    assert output_table.to_pydict()["id"] == ["inside"]


def test_write_year_global_table_deduplicates_and_joins_attributes(
    tmp_path: Path,
    step9,
) -> None:
    temp_year_dir = tmp_path / ".tmp" / "2024"
    output_file = tmp_path / "global_2024.parquet"
    temp_year_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "id": ["p1", "p1", "p2", "p3"],
                "decimalLongitude": [0.5, 0.5, 2.5, 5.0],
                "decimalLatitude": [0.5, 0.5, 0.5, 5.0],
                "ECO_NAME": ["eco-a", "eco-a", "eco-b", "missing-eco"],
            }
        ),
        temp_year_dir / "part_a.parquet",
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            (
                "eco-a",
                "Forest",
                "Nearctic",
                [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
            ),
            (
                "eco-b",
                "Grassland",
                "Palearctic",
                [[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]],
            ),
        ],
    )

    result = step9.write_year_global_table(
        temp_year_dir=temp_year_dir,
        output_file=output_file,
        ecoregion_shapefile=ecoregion_file,
    )

    assert result == output_file
    table = pq.read_table(output_file)
    assert table.column_names == list(step9.FINAL_OUTPUT_COLUMNS)
    rows = table.to_pydict()
    assert rows["id"] == ["p1", "p2", "p3"]
    assert rows["ECO_NAME"] == ["eco-a", "eco-b", "missing-eco"]
    assert rows["BIOME_NAME"] == ["Forest", "Grassland", None]
    assert rows["REALM"] == ["Nearctic", "Palearctic", None]


def test_write_year_global_table_runs_pandas_summary_end_to_end(
    tmp_path: Path,
    step9,
) -> None:
    temp_year_dir = tmp_path / ".tmp" / "2024"
    output_file = tmp_path / "global_2024.parquet"
    temp_year_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "id": ["p1", "p1", "p2", "p3"],
                "decimalLongitude": [0.5, 0.5, 2.5, 5.0],
                "decimalLatitude": [0.5, 0.5, 0.5, 5.0],
                "ECO_NAME": ["eco-a", "eco-a", "eco-b", "missing-eco"],
            }
        ),
        temp_year_dir / "part_a.parquet",
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            (
                "eco-a",
                "Forest",
                "Nearctic",
                [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
            ),
            (
                "eco-b",
                "Grassland",
                "Palearctic",
                [[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]],
            ),
        ],
    )

    step9.write_year_global_table(
        temp_year_dir=temp_year_dir,
        output_file=output_file,
        ecoregion_shapefile=ecoregion_file,
    )

    table = pq.read_table(output_file)
    assert table.column_names == list(step9.FINAL_OUTPUT_COLUMNS)
    rows = table.to_pydict()
    assert rows["id"] == ["p1", "p2", "p3"]
    assert rows["ECO_NAME"] == ["eco-a", "eco-b", "missing-eco"]
    assert rows["BIOME_NAME"] == ["Forest", "Grassland", None]
    assert rows["REALM"] == ["Nearctic", "Palearctic", None]


def test_write_year_global_table_keeps_first_row_by_file_and_row_order(
    tmp_path: Path,
    step9,
) -> None:
    temp_year_dir = tmp_path / ".tmp" / "2024"
    output_file = tmp_path / "global_2024.parquet"
    temp_year_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "id": ["p1"],
                "decimalLongitude": [1.0],
                "decimalLatitude": [1.0],
                "ECO_NAME": ["eco-a"],
            }
        ),
        temp_year_dir / "b_second.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "id": ["p1"],
                "decimalLongitude": [0.5],
                "decimalLatitude": [0.5],
                "ECO_NAME": ["eco-a"],
            }
        ),
        temp_year_dir / "a_first.parquet",
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            (
                "eco-a",
                "Forest",
                "Nearctic",
                [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
            )
        ],
    )

    step9.write_year_global_table(
        temp_year_dir=temp_year_dir,
        output_file=output_file,
        ecoregion_shapefile=ecoregion_file,
    )

    rows = pq.read_table(output_file).to_pydict()
    assert rows["id"] == ["p1"]
    assert rows["decimalLongitude"] == [0.5]
    assert rows["decimalLatitude"] == [0.5]


def test_write_year_global_table_writes_empty_six_column_file(
    tmp_path: Path,
    step9,
) -> None:
    temp_year_dir = tmp_path / ".tmp" / "2024"
    output_file = tmp_path / "global_2024.parquet"
    temp_year_dir.mkdir(parents=True)
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            (
                "eco-a",
                "Forest",
                "Nearctic",
                [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
            )
        ],
    )

    step9.write_year_global_table(
        temp_year_dir=temp_year_dir,
        output_file=output_file,
        ecoregion_shapefile=ecoregion_file,
    )

    table = pq.read_table(output_file)
    assert table.column_names == list(step9.FINAL_OUTPUT_COLUMNS)
    assert table.num_rows == 0


def test_read_ecoregion_attributes_rejects_conflicting_attributes(
    tmp_path: Path,
    step9,
) -> None:
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            (
                "eco-a",
                "Forest",
                "Nearctic",
                [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
            ),
            (
                "eco-a",
                "Grassland",
                "Nearctic",
                [[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]],
            ),
        ],
    )

    with pytest.raises(ValueError, match="conflicting"):
        step9.read_ecoregion_attributes(ecoregion_file)


def test_module_source_does_not_reference_duckdb(step9) -> None:
    source = MODULE_PATH.read_text(encoding="utf-8").lower()

    assert "duckdb" not in source


def test_process_year_file_resets_output_dir_and_writes_ecoregion_files(
    tmp_path: Path,
    step9,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    output_dir = tmp_path / "output"
    stale_dir = output_dir / ".tmp" / "2024"
    stale_dir.mkdir(parents=True)
    (stale_dir / "rows_000001_000010.parquet").write_text(
        "stale",
        encoding="utf-8",
    )
    _write_points_parquet(
        input_file,
        [
            {"id": "inside-a", "decimalLongitude": 0.5, "decimalLatitude": 0.5},
            {"id": "inside-b", "decimalLongitude": 2.5, "decimalLatitude": 0.5},
            {"id": "outside", "decimalLongitude": 10.0, "decimalLatitude": 10.0},
        ],
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            ("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            ("eco-b", [[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]]),
        ],
    )

    def fake_write_year_global_table(temp_year_dir, output_file, ecoregion_shapefile):
        assert temp_year_dir == output_dir / ".tmp" / "2024"
        assert ecoregion_shapefile == ecoregion_file
        pq.write_table(
            pa.table(
                {
                    "id": ["inside-a", "inside-b"],
                    "decimalLongitude": [0.5, 2.5],
                    "decimalLatitude": [0.5, 0.5],
                    "ECO_NAME": ["eco-a", "eco-b"],
                    "BIOME_NAME": ["biome-eco-a", "biome-eco-b"],
                    "REALM": ["realm-eco-a", "realm-eco-b"],
                }
            ),
            output_file,
        )
        return output_file

    monkeypatch.setattr(step9, "write_year_global_table", fake_write_year_global_table)

    output_files = step9.process_year_file(
        input_file=input_file,
        year=2024,
        output_dir=output_dir,
        ecoregion_shapefile=ecoregion_file,
    )

    assert output_files == (output_dir / "global_2024.parquet",)
    temp_year_dir = output_dir / ".tmp" / "2024"
    assert tuple(sorted(path.name for path in temp_year_dir.glob("*.parquet"))) == (
        "eco_a.parquet",
        "eco_b.parquet",
    )
    assert not (temp_year_dir / "rows_000001_000010.parquet").exists()
    global_table = pq.read_table(output_dir / "global_2024.parquet")
    assert global_table.column_names == list(step9.FINAL_OUTPUT_COLUMNS)
    assert global_table.to_pydict()["id"] == ["inside-a", "inside-b"]


def test_main_processes_configured_year_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step9,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    _write_points_parquet(
        input_dir / "global_2024.parquet",
        [{"id": "inside", "decimalLongitude": 0.5, "decimalLatitude": 0.5}],
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [("eco-a", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])],
    )

    monkeypatch.setattr(step9, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step9, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step9, "ECOREGION_SHAPEFILE", ecoregion_file)
    monkeypatch.setattr(step9, "TARGET_YEARS", (2024,))
    monkeypatch.setattr(
        step9,
        "write_year_global_table",
        lambda temp_year_dir, output_file, ecoregion_shapefile: output_file,
    )

    output_files = step9.main()

    assert output_files == [output_dir / "global_2024.parquet"]


def test_process_ecoregion_keeps_temporary_four_column_output(
    tmp_path: Path,
    step9,
) -> None:
    input_file = tmp_path / "points.parquet"
    temp_year_dir = tmp_path / ".tmp" / "2024"
    _write_points_parquet(
        input_file,
        [{"id": "inside", "decimalLongitude": 0.5, "decimalLatitude": 0.5}],
    )
    ecoregion_file = tmp_path / "ecoregions.geojson"
    _write_ecoregions_geojson(
        ecoregion_file,
        [
            (
                "eco-a",
                "Forest",
                "Nearctic",
                [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
            )
        ],
    )
    geometry = step9.load_grouped_ecoregions(ecoregion_file)["geometry"].iloc[0]

    output_file = step9.process_ecoregion(
        input_file,
        "eco-a",
        geometry,
        temp_year_dir,
    )

    assert output_file == temp_year_dir / "eco_a.parquet"
    assert pq.read_table(output_file).column_names == list(step9.OUTPUT_COLUMNS)
