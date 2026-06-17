from pathlib import Path

import pytest

import datapreparation.step9_tag_ecoregion as step9


def _create_step9_plan_fixture(
    con,
    tmp_path: Path,
) -> Path:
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
    return input_file


def _explain_plan(con, query: str) -> str:
    rows = con.execute(f"EXPLAIN {query.strip()}").fetchall()
    return "\n".join(str(value) for row in rows for value in row)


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
        input_file = _create_step9_plan_fixture(con, tmp_path)

        query = step9.build_tagged_ecoregion_query(input_file)

        step9.validate_query_columns(
            con,
            query,
            step9.OUTPUT_COLUMNS,
            "test query",
        )
    finally:
        con.close()


def test_validate_plan_accepts_real_three_column_parquet_projection(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = _create_step9_plan_fixture(con, tmp_path)
        query = step9.build_tagged_ecoregion_query(input_file)
        plan_text = _explain_plan(con, query)

        step9.validate_spatial_join_plan(plan_text)
        step9.validate_parquet_projection_plan(
            plan_text,
            expected_columns=step9.POINT_INPUT_COLUMNS,
        )
    finally:
        con.close()


def test_validate_plan_rejects_real_extra_parquet_projection(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = _create_step9_plan_fixture(con, tmp_path)
        input_literal = step9._quote_duckdb_string_literal(input_file.as_posix())
        query = f"""
        WITH points AS (
            SELECT
                "id",
                "decimalLongitude",
                "decimalLatitude",
                "species"
            FROM read_parquet({input_literal})
        )
        SELECT
            p."id",
            p."decimalLongitude",
            p."decimalLatitude",
            p."species",
            g."ECO_NAME",
            l."BIOME_NAME",
            l."REALM"
        FROM points AS p
        INNER JOIN "ecoregion_geom" AS g
            ON ST_Intersects(
                g."geom",
                ST_Point(p."decimalLongitude", p."decimalLatitude")
            )
        INNER JOIN "ecoregion_lookup" AS l
            ON g."ECO_NAME" = l."ECO_NAME"
        """
        plan_text = _explain_plan(con, query)

        with pytest.raises(RuntimeError, match="unexpected parquet projection"):
            step9.validate_parquet_projection_plan(
                plan_text,
                expected_columns=step9.POINT_INPUT_COLUMNS,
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
