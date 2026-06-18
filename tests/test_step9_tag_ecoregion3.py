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


def test_create_year_points_table_projects_three_columns_and_filters_coordinates(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "points.parquet"
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT *
                FROM (
                    VALUES
                        ('inside', 0.5, 0.5, 'unused'),
                        ('null-lon', NULL, 0.5, 'unused'),
                        ('bad-lon', 181.0, 0.5, 'unused'),
                        ('bad-lat', 0.5, -91.0, 'unused')
                ) AS t("id", "decimalLongitude", "decimalLatitude", "extra")
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        row_count = step9.create_year_points_table(con, input_file)

        assert row_count == 1
        assert con.execute(
            f'DESCRIBE SELECT * FROM "{step9.POINT_TABLE}"'
        ).fetchall() == [
            ("id", "VARCHAR", "YES", None, None, None),
            ("decimalLongitude", "DOUBLE", "YES", None, None, None),
            ("decimalLatitude", "DOUBLE", "YES", None, None, None),
        ]
        assert con.execute(
            f'SELECT "id" FROM "{step9.POINT_TABLE}"'
        ).fetchall() == [("inside",)]
    finally:
        con.close()


def test_create_year_points_table_reports_missing_required_column(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "missing.parquet"
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT 'p1'::VARCHAR AS "id", 0.5::DOUBLE AS "decimalLongitude"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        with pytest.raises(ValueError, match="decimalLatitude"):
            step9.create_year_points_table(con, input_file)
    finally:
        con.close()


def test_create_year_ecoregion_table_groups_same_eco_name_geometries() -> None:
    con = step9.create_duckdb_connection()
    try:
        source_query = """
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
            UNION ALL
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((2 0, 3 0, 3 1, 2 1, 2 0))') AS "geom"
            UNION ALL
            SELECT
                'eco-b'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((10 10, 11 10, 11 11, 10 11, 10 10))') AS "geom"
        """

        row_count = step9.create_year_ecoregion_table(
            con,
            source_query=source_query,
        )

        assert row_count == 2
        assert step9.iter_ecoregion_names(con) == ("eco-a", "eco-b")
        assert con.execute(
            f"""
            SELECT ST_Within(
                ST_Point(2.5, 0.5),
                "geom"
            )
            FROM "{step9.ECOREGION_TABLE}"
            WHERE "ECO_NAME" = 'eco-a'
            """
        ).fetchone() == (True,)
    finally:
        con.close()
