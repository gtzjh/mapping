# Step9 Ecoregion3 Global Summary Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a yearly DuckDB summary step to `step9_tag_ecoregion3.py` that reads temporary per-ecoregion parquet files and writes one enriched `global_<year>.parquet` file.

**Architecture:** The existing GeoPandas/Shapely/PyArrow spatial tagging remains responsible for per-ecoregion four-column parquet files. Those files move to `sync/step9_tagged_ecoregion/.tmp/<year>/`. A new standalone `write_year_global_table()` function uses DuckDB to read the whole temporary directory at once, deduplicate by `id` and `ECO_NAME`, join Ecoregions2017 attributes, and overwrite the final yearly parquet.

**Tech Stack:** Python 3.12, GeoPandas, Shapely, PyArrow, DuckDB, pytest, ruff, `conda run -n mapping`.

---

## File Structure

- Modify: `datapreparation/step9_tag_ecoregion3.py`
  - Update the Chinese top comment to describe temporary per-ecoregion outputs and final yearly output.
  - Add DuckDB import and narrowly scoped DuckDB helper functions for yearly summary only.
  - Add `TEMP_OUTPUT_DIR`, `FINAL_OUTPUT_FILE_TEMPLATE`, `BIOME_NAME_COLUMN`, `REALM_COLUMN`, and final output column constants.
  - Keep spatial tagging helpers using GeoPandas/Shapely/PyArrow.
  - Change year processing so per-ecoregion files write to `.tmp/<year>/`.
  - Add and call `write_year_global_table()`.
- Modify: `tests/test_step9_tag_ecoregion3.py`
  - Add tests for temporary path construction, final path construction, DuckDB summary output, deduplication, attribute join, empty final output, and year-level integration.
  - Replace the old “no DuckDB import” assertion with a narrower assertion that `process_ecoregion()` still calls PyArrow candidate reads and writes temporary four-column files.

## Shared Requirements

- Work in the current repository state; do not revert unrelated dirty files.
- Only edit `datapreparation/step9_tag_ecoregion3.py` and `tests/test_step9_tag_ecoregion3.py` for implementation.
- Use TDD: add failing tests before production code.
- Run all Python commands with `conda run -n mapping`.
- Do not iterate through temporary parquet files in Python to build the yearly point table. DuckDB must read `temp_year_dir/*.parquet` in one `read_parquet` operation or equivalent.
- Final yearly output columns are exactly:
  `id`, `decimalLongitude`, `decimalLatitude`, `ECO_NAME`, `BIOME_NAME`, `REALM`.

## Task 1: Add RED Tests For Temporary Paths And Yearly Summary

**Files:**
- Modify: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Add imports needed by summary tests**

Ensure the test file imports DuckDB only for test fixture creation if needed:

```python
import duckdb
```

Keep existing PyArrow, pandas, pytest, shapely, and importlib imports.

- [ ] **Step 2: Extend `_write_ecoregions_geojson()` with attributes**

Change the helper signature so tests can provide `BIOME_NAME` and `REALM` while old call sites still work:

```python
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
```

- [ ] **Step 3: Add path builder tests**

Add:

```python
def test_build_year_temp_output_dir_uses_dot_tmp_year(tmp_path: Path, step9) -> None:
    assert (
        step9.build_year_temp_output_dir(tmp_path, 2024)
        == tmp_path / ".tmp" / "2024"
    )


def test_build_year_final_output_file_uses_global_year_name(
    tmp_path: Path,
    step9,
) -> None:
    assert (
        step9.build_year_final_output_file(tmp_path, 2024)
        == tmp_path / "global_2024.parquet"
    )
```

- [ ] **Step 4: Add summary behavior test**

Add:

```python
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
            ("eco-a", "Forest", "Nearctic", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]),
            ("eco-b", "Grassland", "Palearctic", [[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]]),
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
```

- [ ] **Step 5: Add empty summary test**

Add:

```python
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
        [("eco-a", "Forest", "Nearctic", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])],
    )

    step9.write_year_global_table(
        temp_year_dir=temp_year_dir,
        output_file=output_file,
        ecoregion_shapefile=ecoregion_file,
    )

    table = pq.read_table(output_file)
    assert table.column_names == list(step9.FINAL_OUTPUT_COLUMNS)
    assert table.num_rows == 0
```

- [ ] **Step 6: Update year-level integration test expectation**

Change `test_process_year_file_resets_output_dir_and_writes_ecoregion_files` so it expects:

```python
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
```

Update the stale file setup in that test to create the stale file under
`output_dir / ".tmp" / "2024"` instead of `output_dir / "2024"`.

- [ ] **Step 7: Update main integration test expectation**

Change `test_main_processes_configured_year_files` so it expects:

```python
assert output_files == [output_dir / "global_2024.parquet"]
```

- [ ] **Step 8: Replace no-DuckDB source assertion**

Remove `test_module_source_does_not_import_or_reference_duckdb`. Add:

```python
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
        [("eco-a", "Forest", "Nearctic", [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])],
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
```

- [ ] **Step 9: Run tests and verify RED**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py -q
```

Expected: tests fail because functions/constants such as
`build_year_temp_output_dir`, `build_year_final_output_file`,
`write_year_global_table`, and `FINAL_OUTPUT_COLUMNS` do not exist yet.

## Task 2: Implement Temporary Output Paths And DuckDB Summary Function

**Files:**
- Modify: `datapreparation/step9_tag_ecoregion3.py`

- [ ] **Step 1: Update imports and module constants**

Add:

```python
import duckdb
```

Add module constants near the existing path and column constants:

```python
# Directory root where temporary per-ecoregion parquet files are kept by year.
TEMP_OUTPUT_DIR = OUTPUT_DIR / ".tmp"
# Final yearly parquet filename pattern; must include the {year} placeholder.
FINAL_OUTPUT_FILE_TEMPLATE = "global_{year}.parquet"
# DuckDB spill/temp directory for the yearly summary step.
DUCKDB_TEMP_DIR = PROJECT_ROOT / "sync" / ".duckdb_tmp"
# DuckDB worker thread count for summary SQL.
DUCKDB_THREADS = 6
# DuckDB memory limit string, using DuckDB units such as GB.
DUCKDB_MEMORY_LIMIT = "24GB"
# Disable insertion-order preservation to reduce DuckDB memory pressure.
DUCKDB_PRESERVE_INSERTION_ORDER = False
```

Add:

```python
BIOME_NAME_COLUMN = "BIOME_NAME"
REALM_COLUMN = "REALM"
FINAL_OUTPUT_COLUMNS = (
    ID_COLUMN,
    LONGITUDE_COLUMN,
    LATITUDE_COLUMN,
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)
ECOREGION_ATTRIBUTE_COLUMNS = (
    ECO_NAME_COLUMN,
    BIOME_NAME_COLUMN,
    REALM_COLUMN,
)
```

- [ ] **Step 2: Add DuckDB quote and connection helpers**

Add helpers after `LOGGER`:

```python
def _quote_duckdb_identifier(identifier: str) -> str:
    if not isinstance(identifier, str):
        raise TypeError(f"DuckDB identifier must be str: {identifier!r}")
    return f'"{identifier.replace(chr(34), chr(34) + chr(34))}"'


def _quote_duckdb_string_literal(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"DuckDB string literal must be str: {value!r}")
    return f"'{value.replace(chr(39), chr(39) + chr(39))}'"


def create_duckdb_connection() -> duckdb.DuckDBPyConnection:
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET threads = {DUCKDB_THREADS}")
        con.execute(
            "SET memory_limit = "
            f"{_quote_duckdb_string_literal(DUCKDB_MEMORY_LIMIT)}"
        )
        con.execute(
            "SET temp_directory = "
            f"{_quote_duckdb_string_literal(str(DUCKDB_TEMP_DIR))}"
        )
        con.execute(
            "SET preserve_insertion_order = "
            f"{str(DUCKDB_PRESERVE_INSERTION_ORDER).lower()}"
        )
        try:
            con.execute("LOAD spatial")
        except duckdb.Error:
            con.execute("INSTALL spatial")
            con.execute("LOAD spatial")
    except Exception:
        con.close()
        raise
    return con
```

- [ ] **Step 3: Add final and temporary path builders**

Add:

```python
def build_year_temp_output_dir(output_dir: Path, year: int) -> Path:
    if not isinstance(year, int):
        raise ValueError(f"year must be an int: {year!r}")
    return Path(output_dir) / ".tmp" / str(year)


def build_year_final_output_file(
    output_dir: Path,
    year: int,
    final_output_file_template: str = FINAL_OUTPUT_FILE_TEMPLATE,
) -> Path:
    if not isinstance(year, int):
        raise ValueError(f"year must be an int: {year!r}")
    if "{year}" not in final_output_file_template:
        raise ValueError("final_output_file_template must include {year}")
    return Path(output_dir) / final_output_file_template.format(year=year)
```

Keep `build_year_output_dir()` for compatibility with existing tests or callers,
but route new year processing through `build_year_temp_output_dir()`.

- [ ] **Step 4: Add shapefile attribute validation helper**

Add:

```python
def validate_ecoregion_attribute_columns(
    ecoregion_file: Path,
    required_columns: Sequence[str] = ECOREGION_ATTRIBUTE_COLUMNS,
) -> None:
    if not Path(ecoregion_file).is_file():
        raise FileNotFoundError(f"Ecoregion file not found: {ecoregion_file}")
    _load_conda_cpp_runtime()
    columns = tuple(gpd.read_file(ecoregion_file, rows=1).columns)
    missing_columns = tuple(column for column in required_columns if column not in columns)
    if missing_columns:
        raise ValueError(
            f"Ecoregion file {ecoregion_file} is missing required columns: "
            f"{', '.join(missing_columns)}"
        )
```

- [ ] **Step 5: Add empty final parquet writer**

Add:

```python
def write_empty_year_global_table(output_file: Path) -> Path:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            pa.field(ID_COLUMN, pa.string()),
            pa.field(LONGITUDE_COLUMN, pa.float64()),
            pa.field(LATITUDE_COLUMN, pa.float64()),
            pa.field(ECO_NAME_COLUMN, pa.string()),
            pa.field(BIOME_NAME_COLUMN, pa.string()),
            pa.field(REALM_COLUMN, pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_arrays([[] for _ in schema], schema=schema), output_file)
    return output_file
```

- [ ] **Step 6: Add `write_year_global_table()`**

Add:

```python
def write_year_global_table(
    temp_year_dir: Path,
    output_file: Path,
    ecoregion_shapefile: Path,
) -> Path:
    temp_year_dir = Path(temp_year_dir)
    output_file = Path(output_file)
    parquet_glob = temp_year_dir / "*.parquet"
    temp_files = tuple(temp_year_dir.glob("*.parquet"))
    validate_ecoregion_attribute_columns(ecoregion_shapefile)
    if not temp_files:
        LOGGER.info(
            "Writing empty Step9 Ecoregion3 yearly summary: %s",
            output_file,
        )
        return write_empty_year_global_table(output_file)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    con = create_duckdb_connection()
    try:
        input_literal = _quote_duckdb_string_literal(parquet_glob.as_posix())
        ecoregion_literal = _quote_duckdb_string_literal(Path(ecoregion_shapefile).as_posix())
        output_literal = _quote_duckdb_string_literal(output_file.as_posix())
        con.execute(
            f"""
            COPY (
                WITH point_rows AS (
                    SELECT
                        {_quote_duckdb_identifier(ID_COLUMN)},
                        {_quote_duckdb_identifier(LONGITUDE_COLUMN)},
                        {_quote_duckdb_identifier(LATITUDE_COLUMN)},
                        {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
                    FROM read_parquet({input_literal})
                ),
                deduplicated_points AS (
                    SELECT
                        {_quote_duckdb_identifier(ID_COLUMN)},
                        {_quote_duckdb_identifier(LONGITUDE_COLUMN)},
                        {_quote_duckdb_identifier(LATITUDE_COLUMN)},
                        {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
                    FROM point_rows
                    QUALIFY row_number() OVER (
                        PARTITION BY
                            {_quote_duckdb_identifier(ID_COLUMN)},
                            {_quote_duckdb_identifier(ECO_NAME_COLUMN)}
                    ) = 1
                ),
                ecoregion_attributes AS (
                    SELECT DISTINCT
                        {_quote_duckdb_identifier(ECO_NAME_COLUMN)},
                        {_quote_duckdb_identifier(BIOME_NAME_COLUMN)},
                        {_quote_duckdb_identifier(REALM_COLUMN)}
                    FROM ST_Read({ecoregion_literal})
                )
                SELECT
                    p.{_quote_duckdb_identifier(ID_COLUMN)}
                        AS {_quote_duckdb_identifier(ID_COLUMN)},
                    p.{_quote_duckdb_identifier(LONGITUDE_COLUMN)}
                        AS {_quote_duckdb_identifier(LONGITUDE_COLUMN)},
                    p.{_quote_duckdb_identifier(LATITUDE_COLUMN)}
                        AS {_quote_duckdb_identifier(LATITUDE_COLUMN)},
                    p.{_quote_duckdb_identifier(ECO_NAME_COLUMN)}
                        AS {_quote_duckdb_identifier(ECO_NAME_COLUMN)},
                    a.{_quote_duckdb_identifier(BIOME_NAME_COLUMN)}
                        AS {_quote_duckdb_identifier(BIOME_NAME_COLUMN)},
                    a.{_quote_duckdb_identifier(REALM_COLUMN)}
                        AS {_quote_duckdb_identifier(REALM_COLUMN)}
                FROM deduplicated_points AS p
                LEFT JOIN ecoregion_attributes AS a
                    ON p.{_quote_duckdb_identifier(ECO_NAME_COLUMN)}
                     = a.{_quote_duckdb_identifier(ECO_NAME_COLUMN)}
                ORDER BY
                    p.{_quote_duckdb_identifier(ID_COLUMN)},
                    p.{_quote_duckdb_identifier(ECO_NAME_COLUMN)}
            )
            TO {output_literal}
            (FORMAT PARQUET)
            """
        )
    finally:
        con.close()
    LOGGER.info("Wrote Step9 Ecoregion3 yearly summary: %s", output_file)
    return output_file
```

- [ ] **Step 7: Update `process_year_file()`**

Change it to:

```python
def process_year_file(
    input_file: Path,
    year: int,
    output_dir: Path = OUTPUT_DIR,
    ecoregion_shapefile: Path = ECOREGION_SHAPEFILE,
) -> tuple[Path, ...]:
    temp_year_dir = build_year_temp_output_dir(output_dir, year)
    final_output_file = build_year_final_output_file(output_dir, year)
    validate_parquet_columns(input_file)
    grouped_ecoregions = load_grouped_ecoregions(ecoregion_shapefile)
    validate_ecoregion_attribute_columns(ecoregion_shapefile)
    eco_names = tuple(grouped_ecoregions[ECO_NAME_COLUMN])
    validate_ecoregion_filenames(eco_names)

    reset_year_output_dir(temp_year_dir)
    LOGGER.info(
        "Processing Step9 Ecoregion3 year %s: %s grouped ecoregions",
        year,
        len(grouped_ecoregions),
    )

    temporary_files: list[Path] = []
    for _, ecoregion in grouped_ecoregions.iterrows():
        output_file = process_ecoregion(
            input_file=input_file,
            eco_name=ecoregion[ECO_NAME_COLUMN],
            geometry=ecoregion.geometry,
            year_output_dir=temp_year_dir,
        )
        if output_file is not None:
            temporary_files.append(output_file)

    LOGGER.info(
        "Finished Step9 Ecoregion3 temporary files for year %s: %s output files",
        year,
        len(temporary_files),
    )
    final_file = write_year_global_table(
        temp_year_dir=temp_year_dir,
        output_file=final_output_file,
        ecoregion_shapefile=ecoregion_shapefile,
    )
    return (final_file,)
```

- [ ] **Step 8: Update top Chinese module comment**

Ensure it says:

- per-ecoregion temporary files go to `sync/step9_tagged_ecoregion/.tmp/<year>/`;
- final yearly output is `sync/step9_tagged_ecoregion/global_<year>.parquet`;
- DuckDB is used only after temporary files are written, for yearly deduplication and attribute join;
- final columns include `BIOME_NAME` and `REALM`.

- [ ] **Step 9: Run focused tests**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py -q
```

Expected: all focused tests pass.

## Task 3: Polish, Static Checks, And Final Review

**Files:**
- Modify if needed: `datapreparation/step9_tag_ecoregion3.py`
- Modify if needed: `tests/test_step9_tag_ecoregion3.py`

- [ ] **Step 1: Run Ruff**

Run:

```bash
conda run -n mapping python -m ruff check datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
```

Expected: exit code 0.

- [ ] **Step 2: Run py_compile**

Run:

```bash
conda run -n mapping python -m py_compile datapreparation/step9_tag_ecoregion3.py
```

Expected: exit code 0.

- [ ] **Step 3: Run focused pytest again**

Run:

```bash
conda run -n mapping python -m pytest tests/test_step9_tag_ecoregion3.py
```

Expected: all tests pass.

- [ ] **Step 4: Inspect implementation against design**

Check:

```bash
rg -n "TEMP_OUTPUT_DIR|FINAL_OUTPUT_COLUMNS|write_year_global_table|read_parquet|ST_Read|BIOME_NAME|REALM" datapreparation/step9_tag_ecoregion3.py tests/test_step9_tag_ecoregion3.py
```

Expected:

- `write_year_global_table()` exists as a standalone function.
- `process_year_file()` calls `write_year_global_table()`.
- temporary files are written under `.tmp/<year>`.
- final output path uses `global_<year>.parquet`.
- final output columns include `BIOME_NAME` and `REALM`.

- [ ] **Step 5: Do Python completion review**

Review only changed Python files:

- `datapreparation/step9_tag_ecoregion3.py`
- `tests/test_step9_tag_ecoregion3.py`

Check imports, top comment, module constants, function names, validation, and
whether helper boundaries are still clear.

- [ ] **Step 6: Do not commit implementation unless requested**

Leave code changes uncommitted because the repository already has unrelated
dirty files. Report changed files and verification results.
