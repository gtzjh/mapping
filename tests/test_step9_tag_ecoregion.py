from pathlib import Path

import pytest

import datapreparation.step9_tag_ecoregion as step9


def test_build_tagged_ecoregion_query_uses_three_column_point_projection() -> None:
    query = step9.build_tagged_ecoregion_query(Path("input.parquet"))

    assert 'SELECT\n            "id",' in query
    assert '"decimalLongitude"' in query
    assert '"decimalLatitude"' in query
    assert "SELECT *" not in query.upper()
    assert "read_parquet" in query
    assert "ST_Intersects" in query
    assert "ecoregion_geom" in query
    assert "ecoregion_lookup" in query


def test_build_tagged_ecoregion_query_outputs_expected_columns(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_geom" (
                "ECO_NAME" VARCHAR,
                "geom" GEOMETRY
            )
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_lookup" (
                "ECO_NAME" VARCHAR,
                "BIOME_NAME" VARCHAR,
                "REALM" VARCHAR
            )
            """
        )
        input_file = tmp_path / "points.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    'p1'::VARCHAR AS "id",
                    1.0::DOUBLE AS "decimalLongitude",
                    2.0::DOUBLE AS "decimalLatitude",
                    'unused'::VARCHAR AS "species"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        query = step9.build_tagged_ecoregion_query(input_file)

        step9.validate_query_columns(
            con,
            query,
            step9.OUTPUT_COLUMNS,
            "test query",
        )
    finally:
        con.close()


def test_validate_spatial_join_plan_accepts_expected_plan() -> None:
    plan_text = """
    SPATIAL_JOIN
      READ_PARQUET
        Projections:
          decimalLongitude
          decimalLatitude
          id
    """

    step9.validate_spatial_join_plan(plan_text)


def test_validate_spatial_join_plan_rejects_missing_spatial_join() -> None:
    plan_text = """
    NESTED_LOOP_JOIN
      READ_PARQUET
        Projections:
          decimalLongitude
          decimalLatitude
          id
    """

    with pytest.raises(RuntimeError, match="SPATIAL_JOIN"):
        step9.validate_spatial_join_plan(plan_text)


def test_validate_parquet_projection_plan_rejects_unexpected_projection() -> None:
    plan_text = """
    SPATIAL_JOIN
      READ_PARQUET
        Projections:
          decimalLongitude
          decimalLatitude
          id
          species
    """

    with pytest.raises(RuntimeError, match="unexpected parquet projection"):
        step9.validate_parquet_projection_plan(
            plan_text,
            expected_columns=step9.POINT_INPUT_COLUMNS,
        )


def test_validate_parquet_projection_plan_rejects_any_extra_projection() -> None:
    plan_text = """
    SPATIAL_JOIN
      READ_PARQUET
        Projections:
          decimalLongitude
          decimalLatitude
          id
          unexpectedExtra
    """

    with pytest.raises(RuntimeError, match="unexpected parquet projection"):
        step9.validate_parquet_projection_plan(
            plan_text,
            expected_columns=step9.POINT_INPUT_COLUMNS,
        )
