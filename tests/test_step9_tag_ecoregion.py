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


def test_get_parquet_columns_returns_all_input_columns(tmp_path: Path) -> None:
    con = step9.create_duckdb_connection()
    try:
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

        assert step9.get_parquet_columns(con, input_file) == (
            "id",
            "decimalLongitude",
            "decimalLatitude",
            "species",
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


def test_process_file_writes_tagged_points_and_drops_unmatched(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = tmp_path / "points.parquet"
        output_file = tmp_path / "tagged.parquet"
        con.execute(
            """
            COPY (
                SELECT * FROM (
                    VALUES
                        ('inside'::VARCHAR, 0.5::DOUBLE, 0.5::DOUBLE, 'unused'::VARCHAR),
                        ('outside'::VARCHAR, 3.0::DOUBLE, 3.0::DOUBLE, 'unused'::VARCHAR)
                ) AS t("id", "decimalLongitude", "decimalLatitude", "species")
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_geom" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_lookup" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                'biome-a'::VARCHAR AS "BIOME_NAME",
                'realm-a'::VARCHAR AS "REALM"
            """
        )

        result = step9.process_file(
            con,
            input_file=input_file,
            output_file=output_file,
            validate_plan=False,
        )

        rows = con.execute(
            """
            SELECT
                "id",
                "decimalLongitude",
                "decimalLatitude",
                "ECO_NAME",
                "BIOME_NAME",
                "REALM"
            FROM read_parquet(?)
            """,
            [str(output_file)],
        ).fetchall()
        assert result == output_file
        assert rows == [("inside", 0.5, 0.5, "eco-a", "biome-a", "realm-a")]
    finally:
        con.close()


def test_create_ecoregion_tables_validates_unique_eco_name(tmp_path: Path) -> None:
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            CREATE TEMP TABLE "source_ecoregions" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                'biome-a'::VARCHAR AS "BIOME_NAME",
                'realm-a'::VARCHAR AS "REALM",
                ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
            UNION ALL
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                'biome-b'::VARCHAR AS "BIOME_NAME",
                'realm-b'::VARCHAR AS "REALM",
                ST_GeomFromText('POLYGON ((2 2, 3 2, 3 3, 2 3, 2 2))') AS "geom"
            """
        )

        with pytest.raises(ValueError, match="ECO_NAME"):
            step9.create_ecoregion_tables(
                con,
                source_query='SELECT * FROM "source_ecoregions"',
            )
    finally:
        con.close()


def test_create_ecoregion_tables_rejects_duplicate_eco_name_rows(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            CREATE TEMP TABLE "source_ecoregions" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                'biome-a'::VARCHAR AS "BIOME_NAME",
                'realm-a'::VARCHAR AS "REALM",
                ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
            UNION ALL
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                'biome-a'::VARCHAR AS "BIOME_NAME",
                'realm-a'::VARCHAR AS "REALM",
                ST_GeomFromText('POLYGON ((2 2, 3 2, 3 3, 2 3, 2 2))') AS "geom"
            """
        )

        with pytest.raises(ValueError, match="ECO_NAME"):
            step9.create_ecoregion_tables(
                con,
                source_query='SELECT * FROM "source_ecoregions"',
            )
    finally:
        con.close()


def test_copy_query_to_parquet_preserves_existing_output_on_failure(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        output_file = tmp_path / "tagged.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    'original'::VARCHAR AS "id",
                    1::INTEGER AS "value"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(output_file)],
        )

        with pytest.raises(Exception):
            step9.copy_query_to_parquet(
                con,
                'SELECT "missing_column" FROM "missing_table"',
                output_file,
            )

        rows = con.execute(
            """
            SELECT
                "id",
                "value"
            FROM read_parquet(?)
            """,
            [str(output_file)],
        ).fetchall()
        assert rows == [("original", 1)]
    finally:
        con.close()


def test_validate_parquet_columns_reports_missing_required_column(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = tmp_path / "missing_id.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    1.0::DOUBLE AS "decimalLongitude",
                    2.0::DOUBLE AS "decimalLatitude"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        with pytest.raises(ValueError, match="id"):
            step9.validate_parquet_columns(con, input_file, step9.POINT_INPUT_COLUMNS)
    finally:
        con.close()


def test_validate_ecoregion_columns_reports_missing_required_column() -> None:
    con = step9.create_duckdb_connection()
    try:
        with pytest.raises(ValueError, match="BIOME_NAME"):
            step9.validate_ecoregion_columns(
                con,
                """
                SELECT
                    'eco-a'::VARCHAR AS "ECO_NAME",
                    'realm-a'::VARCHAR AS "REALM",
                    ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
                """,
            )
    finally:
        con.close()


def test_process_file_rejects_same_input_and_output(tmp_path: Path) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = tmp_path / "points.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    'point'::VARCHAR AS "id",
                    0.0::DOUBLE AS "decimalLongitude",
                    0.0::DOUBLE AS "decimalLatitude"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )

        with pytest.raises(ValueError, match="input_file and output_file"):
            step9.process_file(
                con,
                input_file=input_file,
                output_file=input_file,
                validate_plan=False,
            )
    finally:
        con.close()


def test_main_processes_matching_files_with_configured_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    shapefile = tmp_path / "fake_ecoregions.shp"

    con = step9.create_duckdb_connection()
    try:
        input_file = input_dir / "global_test.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    'point'::VARCHAR AS "id",
                    0.0::DOUBLE AS "decimalLongitude",
                    0.0::DOUBLE AS "decimalLatitude"
            )
            TO ?
            (FORMAT PARQUET)
            """,
            [str(input_file)],
        )
    finally:
        con.close()

    def create_synthetic_ecoregion_tables(
        con,
        _shapefile: Path,
    ) -> None:
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_geom" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                ST_GeomFromText('POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))') AS "geom"
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_lookup" AS
            SELECT
                'eco-a'::VARCHAR AS "ECO_NAME",
                'biome-a'::VARCHAR AS "BIOME_NAME",
                'realm-a'::VARCHAR AS "REALM"
            """
        )

    monkeypatch.setattr(step9, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step9, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step9, "ECOREGION_SHAPEFILE", shapefile)
    monkeypatch.setattr(step9, "INPUT_FILE_PATTERN", "*.parquet")
    monkeypatch.setattr(
        step9,
        "create_ecoregion_tables_from_shapefile",
        create_synthetic_ecoregion_tables,
    )
    monkeypatch.setattr(step9, "validate_query_plan", lambda *_args, **_kwargs: None)

    outputs = step9.main()

    assert outputs == [output_dir / "global_test.parquet"]
    con = step9.create_duckdb_connection()
    try:
        rows = con.execute(
            """
            SELECT
                "id",
                "decimalLongitude",
                "decimalLatitude",
                "ECO_NAME",
                "BIOME_NAME",
                "REALM"
            FROM read_parquet(?)
            """,
            [str(outputs[0])],
        ).fetchall()
        assert rows == [("point", 0.0, 0.0, "eco-a", "biome-a", "realm-a")]
    finally:
        con.close()


def test_main_ignores_directory_matches_when_no_parquet_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "fake.parquet").mkdir()

    monkeypatch.setattr(step9, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step9, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step9, "INPUT_FILE_PATTERN", "*.parquet")

    with pytest.raises(FileNotFoundError, match="No Step9 input parquet files"):
        step9.main()
