from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from datapreparation import step7_after_GEE as step7


def _write_ecoregion_geojson(path: Path, eco_name: str | None = "eco_a") -> None:
    """Write a tiny ST_Read-compatible ecoregion fixture."""
    eco_name_json = "null" if eco_name is None else f'"{eco_name}"'
    path.write_text(
        f"""
        {{
          "type": "FeatureCollection",
          "features": [
            {{
              "type": "Feature",
              "properties": {{"ECO_NAME": {eco_name_json}}},
              "geometry": {{
                "type": "Polygon",
                "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]
              }}
            }}
          ]
        }}
        """,
        encoding="utf-8",
    )


def test_ecoregion_boundary_ingestion_maps_eco_name_to_ecoregion(tmp_path) -> None:
    """Load ST_Read boundaries and preserve only matched id -> ECOREGION rows."""
    geojson_path = tmp_path / "ecoregions.geojson"
    _write_ecoregion_geojson(geojson_path)
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("LOAD spatial")
        assert step7.create_ecoregion_boundaries_table(con, geojson_path) == 1
        con.execute(
            """
            CREATE TEMP TABLE "points_year" AS
            SELECT * FROM (
                VALUES
                    ('id_inside', 0.5, 0.5),
                    ('id_outside', 5.0, 5.0)
            ) AS t("id", "decimalLongitude", "decimalLatitude")
            """
        )

        assert step7.create_ecoregion_year_table(con) == 1

        rows = con.execute(
            """
            SELECT "id", "ECOREGION"
            FROM "ecoregion_year"
            ORDER BY "id"
            """
        ).fetchall()
        assert rows == [("id_inside", "eco_a")]
    finally:
        con.close()


def test_ecoregion_boundary_ingestion_rejects_blank_eco_name(tmp_path) -> None:
    """Reject spatial boundaries that cannot produce a usable ECOREGION value."""
    geojson_path = tmp_path / "ecoregions.geojson"
    _write_ecoregion_geojson(geojson_path, eco_name="")
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("LOAD spatial")
        with pytest.raises(ValueError, match="ECO_NAME"):
            step7.create_ecoregion_boundaries_table(con, geojson_path)
    finally:
        con.close()


def test_yearly_spatial_tables_use_id_without_synthetic_row_id() -> None:
    """Annotate narrow per-year point tables by id without synthetic row ids."""
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("LOAD spatial")
        con.execute(
            """
            CREATE TEMP TABLE "points_year" AS
            SELECT * FROM (
                VALUES
                    ('id_inside', 0.5, 0.5),
                    ('id_outside', 5.0, 5.0)
            ) AS t("id", "decimalLongitude", "decimalLatitude")
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE "urban_boundaries" AS
            SELECT ST_GeomFromText('POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))') AS "geom"
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_boundaries" AS
            SELECT
                1 AS "boundary_row_id",
                'eco_a' AS "ECOREGION",
                0.0 AS "xmin",
                2.0 AS "xmax",
                0.0 AS "ymin",
                2.0 AS "ymax",
                ST_GeomFromText('POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))') AS "geom"
            """
        )

        assert step7.create_urban_year_table(con) == 2
        assert step7.create_ecoregion_year_table(con) == 1

        rows = con.execute(
            """
            SELECT "p"."id", "u"."URBAN", "e"."ECOREGION"
            FROM "points_year" AS "p"
            LEFT JOIN "urban_year" AS "u" USING ("id")
            LEFT JOIN "ecoregion_year" AS "e" USING ("id")
            ORDER BY "p"."id"
            """
        ).fetchall()
        assert rows == [
            ("id_inside", True, "eco_a"),
            ("id_outside", False, None),
        ]
    finally:
        con.close()


def test_write_year_output_uses_final_query_contract(tmp_path) -> None:
    """Write a yearly parquet from temp tables with the final Step7 schema."""
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(
            """
            CREATE TEMP TABLE "gbif_year" AS
            SELECT
                'US' AS "countryCode",
                'North America' AS "continent",
                12.5 AS "decimalLatitude",
                -77.2 AS "decimalLongitude",
                'Tracheophyta' AS "phylum",
                'Magnoliopsida' AS "class",
                'Asterales' AS "order",
                'Asteraceae' AS "family",
                'Ambrosia' AS "genus",
                'Ambrosia artemisiifolia' AS "species",
                2024 AS "year",
                'id_final' AS "id"
            """
        )
        feature_columns = ", ".join(
            f'"{column}" DOUBLE' for column in step7.GEE_FEATURE_COLUMNS
        )
        feature_values = ", ".join(
            str(index) for index, _column in enumerate(step7.GEE_FEATURE_COLUMNS)
        )
        con.execute(
            f"""
            CREATE TEMP TABLE "gee_features_year" (
                "id" VARCHAR,
                {feature_columns}
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO "gee_features_year"
            VALUES ('id_final', {feature_values})
            """
        )
        con.execute('CREATE TEMP TABLE "urban_year" ("id" VARCHAR, "URBAN" BOOLEAN)')
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_year" (
                "id" VARCHAR,
                "ECOREGION" VARCHAR
            )
            """
        )

        temp_path, output_path = step7.write_year_output(
            con,
            logger=step7.configure_logging(),
            year_value=2024,
            row_count=1,
            output_dir=tmp_path,
        )

        assert temp_path.exists()
        assert not output_path.exists()

        step7.publish_year_outputs([(temp_path, output_path)])
        assert output_path.exists()
        assert not temp_path.exists()

        rows = con.execute("SELECT * FROM read_parquet(?)", [str(output_path)]).fetchall()
        columns = tuple(
            row[0]
            for row in con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)",
                [str(output_path)],
            ).fetchall()
        )
        assert columns == step7.FINAL_OUTPUT_COLUMNS
        assert len(rows) == 1
        row = dict(zip(columns, rows[0], strict=True))
        assert row["id"] == "id_final"
        assert row["year"] == 2024
        assert row["URBAN"] is False
        assert row["ECOREGION"] is None
        assert "REALM" not in columns
        assert "ECO_NAME" not in columns
        assert "BIOME_NAME" not in columns
        assert row["A00"] == pytest.approx(0.0)
        assert row["A63"] == pytest.approx(63.0)
    finally:
        con.close()


def test_create_ecoregion_year_table_raises_on_overlapping_ecoregions() -> None:
    """Raise a clear error when one point matches multiple overlapping ecoregions."""
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("LOAD spatial")
        con.execute(
            """
            CREATE TEMP TABLE "points_year" AS
            SELECT * FROM (
                VALUES
                    ('dup_id', 0.5, 0.5)
            ) AS t("id", "decimalLongitude", "decimalLatitude")
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE "ecoregion_boundaries" AS
            SELECT * FROM (
                VALUES
                    (1, 'eco_a', 0.0, 1.0, 0.0, 1.0, ST_GeomFromText('POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))')),
                    (2, 'eco_b', 0.0, 1.0, 0.0, 1.0, ST_GeomFromText('POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))'))
            ) AS t("boundary_row_id", "ECOREGION", "xmin", "xmax", "ymin", "ymax", "geom")
            """
        )

        with pytest.raises(ValueError, match=r"重复 id|dup_id"):
            step7.create_ecoregion_year_table(con)
    finally:
        con.close()
