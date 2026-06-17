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
    numbered_query = step9.build_numbered_points_query(Path("input.parquet"))
    batch_query = step9.build_tagged_ecoregion_query(
        Path("input.parquet"),
        start_row=1,
        end_row=10_000,
    )

    assert '"id"' in numbered_query
    assert '"decimalLongitude"' in numbered_query
    assert '"decimalLatitude"' in numbered_query
    assert "SELECT *" not in numbered_query.upper()
    assert "read_parquet" in numbered_query
    assert "row_number() OVER ()" in numbered_query
    assert "read_parquet" not in batch_query
    assert "row_number() OVER ()" not in batch_query
    assert '"step9_row_number" BETWEEN 1 AND 10000' in batch_query
    assert "ST_Intersects" in batch_query
    assert "ecoregion_geom" in batch_query
    assert "ecoregion_lookup" in batch_query


def test_build_row_batches_uses_one_based_closed_intervals() -> None:
    assert step9.build_row_batches(total_rows=25_003, batch_size=10_000) == (
        (1, 10_000),
        (10_001, 20_000),
        (20_001, 25_003),
    )


def test_build_row_batches_returns_empty_for_empty_input() -> None:
    assert step9.build_row_batches(total_rows=0, batch_size=10_000) == ()


def test_build_row_batches_rejects_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        step9.build_row_batches(total_rows=10, batch_size=0)


def test_build_batch_output_file_uses_zero_padded_row_range(
    tmp_path: Path,
) -> None:
    output_file = step9.build_batch_output_file(
        tmp_path / "2025",
        start_row=1,
        end_row=10_000,
    )

    assert output_file == tmp_path / "2025" / "rows_0000000001_0000010000.parquet"


def test_build_year_output_dir_rejects_path_like_year_without_deleting(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    escape_dir = tmp_path / "escape"
    escape_dir.mkdir()
    sentinel = escape_dir / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="year"):
        step9.build_year_output_dir(output_dir, "../escape")

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_build_input_files_uses_configured_years_and_global_filenames(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    for file_name in (
        "global_2020.parquet",
        "global_2022.parquet",
        "unlisted.parquet",
    ):
        (input_dir / file_name).touch()

    input_files = step9.build_input_files(
        input_dir=input_dir,
        target_years=(2020, 2022),
    )

    assert input_files == (
        input_dir / "global_2020.parquet",
        input_dir / "global_2022.parquet",
    )


def test_build_tagged_ecoregion_query_outputs_expected_columns(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = _create_step9_plan_fixture(con, tmp_path)
        step9.create_numbered_points_table(con, input_file, validate_plan=False)

        query = step9.build_tagged_ecoregion_query(
            input_file,
            start_row=1,
            end_row=1,
        )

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
        numbered_query = step9.build_numbered_points_query(input_file)
        numbered_plan_text = _explain_plan(con, numbered_query)
        step9.validate_parquet_projection_plan(
            numbered_plan_text,
            expected_columns=step9.POINT_INPUT_COLUMNS,
        )
        step9.create_numbered_points_table(con, input_file, validate_plan=False)
        query = step9.build_tagged_ecoregion_query(
            input_file,
            start_row=1,
            end_row=1,
        )
        plan_text = _explain_plan(con, query)

        step9.validate_spatial_join_plan(plan_text)
        assert "READ_PARQUET" not in plan_text.upper()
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


def test_process_file_writes_only_requested_input_row_batch(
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
                        ('row-1'::VARCHAR, 0.5::DOUBLE, 0.5::DOUBLE, 'unused'::VARCHAR),
                        ('row-2'::VARCHAR, 0.6::DOUBLE, 0.6::DOUBLE, 'unused'::VARCHAR),
                        ('row-3'::VARCHAR, 3.0::DOUBLE, 3.0::DOUBLE, 'unused'::VARCHAR)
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
        step9.create_numbered_points_table(con, input_file, validate_plan=False)

        result = step9.process_file(
            con,
            input_file=input_file,
            output_file=output_file,
            start_row=2,
            end_row=3,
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
        assert rows == [("row-2", 0.6, 0.6, "eco-a", "biome-a", "realm-a")]
    finally:
        con.close()


def test_process_file_writes_empty_parquet_for_zero_match_batch(
    tmp_path: Path,
) -> None:
    con = step9.create_duckdb_connection()
    try:
        input_file = tmp_path / "points.parquet"
        output_file = tmp_path / "empty.parquet"
        con.execute(
            """
            COPY (
                SELECT
                    'outside'::VARCHAR AS "id",
                    3.0::DOUBLE AS "decimalLongitude",
                    3.0::DOUBLE AS "decimalLatitude"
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
        step9.create_numbered_points_table(con, input_file, validate_plan=False)

        step9.process_file(
            con,
            input_file=input_file,
            output_file=output_file,
            start_row=1,
            end_row=1,
            validate_plan=False,
        )

        rows = con.execute(
            "SELECT * FROM read_parquet(?)",
            [str(output_file)],
        ).fetchall()
        columns = step9.get_parquet_columns(con, output_file)
        assert rows == []
        assert columns == step9.OUTPUT_COLUMNS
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
        step9.create_numbered_points_table(con, input_file, validate_plan=False)

        with pytest.raises(ValueError, match="input_file and output_file"):
            step9.process_file(
                con,
                input_file=input_file,
                output_file=input_file,
                start_row=1,
                end_row=1,
                validate_plan=False,
            )
    finally:
        con.close()


def test_main_processes_configured_year_files_into_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    shapefile = tmp_path / "fake_ecoregions.shp"

    con = step9.create_duckdb_connection()
    try:
        for year in (2024, 2025):
            input_file = input_dir / f"global_{year}.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT * FROM (
                        VALUES
                            ('point-{year}-1'::VARCHAR, 0.0::DOUBLE, 0.0::DOUBLE),
                            ('point-{year}-2'::VARCHAR, 0.1::DOUBLE, 0.1::DOUBLE),
                            ('point-{year}-3'::VARCHAR, 0.2::DOUBLE, 0.2::DOUBLE)
                    ) AS t("id", "decimalLongitude", "decimalLatitude")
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
    monkeypatch.setattr(step9, "TARGET_YEARS", (2024,))
    monkeypatch.setattr(step9, "BATCH_SIZE", 2)
    monkeypatch.setattr(
        step9,
        "create_ecoregion_tables_from_shapefile",
        create_synthetic_ecoregion_tables,
    )
    monkeypatch.setattr(step9, "validate_query_plan", lambda *_args, **_kwargs: None)

    outputs = step9.main()

    assert outputs == [
        output_dir / "2024" / "rows_0000000001_0000000002.parquet",
        output_dir / "2024" / "rows_0000000003_0000000003.parquet",
    ]
    assert not (output_dir / "2025").exists()
    con = step9.create_duckdb_connection()
    try:
        rows = con.execute(
            """
            SELECT "id"
            FROM read_parquet(?)
            ORDER BY "id"
            """,
            [str(outputs[0])],
        ).fetchall()
        assert rows == [("point-2024-1",), ("point-2024-2",)]
    finally:
        con.close()


def test_process_year_file_deletes_existing_year_directory_before_writing(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    year_output_dir = tmp_path / "output" / "2024"
    stale_file = year_output_dir / "stale.txt"
    year_output_dir.mkdir(parents=True)
    stale_file.write_text("old", encoding="utf-8")

    con = step9.create_duckdb_connection()
    try:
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

        outputs = step9.process_year_file(
            con,
            input_file=input_file,
            year=2024,
            output_dir=tmp_path / "output",
            batch_size=1,
            validate_plan=False,
        )

        assert outputs == (
            year_output_dir / "rows_0000000001_0000000001.parquet",
        )
        assert not stale_file.exists()
    finally:
        con.close()


def test_process_year_file_emits_each_input_row_once_across_batches(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    output_dir = tmp_path / "output"

    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT * FROM (
                    VALUES
                        ('row-1'::VARCHAR, 0.1::DOUBLE, 0.1::DOUBLE),
                        ('row-2'::VARCHAR, 0.2::DOUBLE, 0.2::DOUBLE),
                        ('row-3'::VARCHAR, 0.3::DOUBLE, 0.3::DOUBLE),
                        ('row-4'::VARCHAR, 0.4::DOUBLE, 0.4::DOUBLE),
                        ('row-5'::VARCHAR, 0.5::DOUBLE, 0.5::DOUBLE)
                ) AS t("id", "decimalLongitude", "decimalLatitude")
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

        outputs = step9.process_year_file(
            con,
            input_file=input_file,
            year=2024,
            output_dir=output_dir,
            batch_size=2,
            validate_plan=False,
        )

        rows = []
        for output_file in outputs:
            rows.extend(
                row[0]
                for row in con.execute(
                    """
                    SELECT "id"
                    FROM read_parquet(?)
                    ORDER BY "id"
                    """,
                    [str(output_file)],
                ).fetchall()
            )
        assert sorted(rows) == ["row-1", "row-2", "row-3", "row-4", "row-5"]
        assert len(rows) == len(set(rows))
    finally:
        con.close()


def test_process_year_file_drops_numbered_points_table_after_completion(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    output_dir = tmp_path / "output"

    con = step9.create_duckdb_connection()
    try:
        con.execute(
            """
            COPY (
                SELECT
                    'row-1'::VARCHAR AS "id",
                    0.1::DOUBLE AS "decimalLongitude",
                    0.1::DOUBLE AS "decimalLatitude"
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

        step9.process_year_file(
            con,
            input_file=input_file,
            year=2024,
            output_dir=output_dir,
            batch_size=1,
            validate_plan=False,
        )

        numbered_table = step9._build_numbered_points_table_name(input_file)
        table_count = con.execute(
            """
            SELECT count(*)
            FROM duckdb_tables()
            WHERE table_name = ?
            """,
            [numbered_table],
        ).fetchone()[0]
        assert table_count == 0
    finally:
        con.close()


def test_process_year_file_rejects_path_like_year_without_deleting(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "global_2024.parquet"
    output_dir = tmp_path / "output"
    escape_dir = tmp_path / "escape"
    escape_dir.mkdir()
    sentinel = escape_dir / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    con = step9.create_duckdb_connection()
    try:
        with pytest.raises(ValueError, match="year"):
            step9.process_year_file(
                con,
                input_file=input_file,
                year="../escape",
                output_dir=output_dir,
                batch_size=1,
                validate_plan=False,
            )

        assert sentinel.read_text(encoding="utf-8") == "keep"
    finally:
        con.close()


def test_main_reports_missing_configured_year_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "fake.parquet").mkdir()

    monkeypatch.setattr(step9, "INPUT_DIR", input_dir)
    monkeypatch.setattr(step9, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(step9, "TARGET_YEARS", (2024,))

    with pytest.raises(FileNotFoundError, match="global_2024.parquet"):
        step9.main()
