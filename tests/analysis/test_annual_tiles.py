"""Check annual tile records and georeferenced outer edges."""

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import csv
from decimal import Decimal
from importlib import import_module
from io import StringIO
from itertools import pairwise
import logging
from os import getpid
from pathlib import Path
from time import monotonic
from time import sleep
from typing import IO
from unittest.mock import DEFAULT
from unittest.mock import patch

from affine import Affine
import joblib
import numpy as np
import pyarrow as pa
import pyogrio
from pyogrio.errors import DataLayerError
from pyogrio.errors import DataSourceError
from pyproj import Transformer
import pytest
import rasterio
from rasterio.errors import RasterioError
from shapely import from_wkb

tiles = import_module("analysis.analysis_tiles")
COMPUTE_TILE = tiles._tile_result  # pylint: disable=protected-access
WIDTH, HEIGHT = 24, 16
NODATA = -32768
HEADER = (
    "TILE",
    "YEAR",
    "UTM",
    "ALNUS",
    "BETULA",
    "FAGUS",
    "POPULUS",
    "ERR",
    "UNCERT",
    "UN_GT05",
)
AREA_FIELDS = HEADER[3:7]
PARTS = (".cpg", ".csv", ".dbf", ".prj", ".shp", ".shx")
AFFINE = Affine(10, 0, 500000, 0, -10, 5800000)
BANDS = {
    "probability_Alnus": 500,
    "probability_Betula": 7500,
    "probability_Fagus": 500,
    "probability_Populus": 500,
    "probability_background": 1000,
    "predicted_class": 2,
}


def write_tile(
    path: Path,
    affine: Affine | None = AFFINE,
    crs: str | None = "EPSG:32632",
    names: tuple[str, ...] = tuple(BANDS),
    *,
    empty: bool = False,
    size: tuple[int, int] = (WIDTH, HEIGHT),
) -> None:
    """Write a six-band export with a NoData edge or blank interior."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=len(names),
        width=size[0],
        height=size[1],
        crs=crs,
        transform=affine,
        dtype="int16",
        nodata=NODATA,
        tiled=True,
        blockxsize=16,
        blockysize=16,
    ) as target:
        target.descriptions = names
        target.scales = tuple(
            0.0001 if name.startswith("probability_") else 1 for name in names
        )
        for index, name in enumerate(names, 1):
            data = np.full(size[::-1], BANDS[name], dtype="int16")
            data[:, 0 if empty else -1 :] = NODATA
            target.write(data, index)


@pytest.mark.parametrize(
    ("affine", "crs", "empty"),
    [
        (Affine(10, 2, 490000, 3, -14, 5800000), "EPSG:32632", True),
        (Affine(12, 1, 600000, 2, 10, 5300000), "EPSG:32633", False),
    ],
)
def test_footprint_coordinates(
    tmp_path: Path, affine: Affine, crs: str, empty: bool
) -> None:
    """Compare all edge positions to an independent transformation."""
    path = tmp_path / "tile.tif"
    write_tile(path, affine, crs, empty=empty)
    corners = [(0, 0), (0, HEIGHT), (WIDTH, HEIGHT), (WIDTH, 0), (0, 0)]
    if affine.determinant > 0:
        corners.reverse()
    transformer = Transformer.from_crs(crs, "OGC:CRS84", always_xy=True)
    expected = []
    for start, end in pairwise(corners):
        for col, row in np.linspace(start, end, 8, endpoint=False):
            x = affine.a * col + affine.b * row + affine.c
            y = affine.d * col + affine.e * row + affine.f
            expected.append(transformer.transform(x, y))
    expected.append(expected[0])
    with (
        rasterio.open(path) as source,
        patch.object(
            source,
            "read",
            side_effect=AssertionError("footprints use metadata"),
        ),
    ):
        ring = tiles.calculate_footprint(source)
    np.testing.assert_equal((len(ring), len(set(ring))), (33, 32))
    np.testing.assert_equal(ring[0], ring[-1])
    np.testing.assert_allclose(ring, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("affine", "crs"),
    [
        (AFFINE, None),
        (None, "EPSG:32632"),
        (Affine(10, 2, 500000, 5, 1, 5800000), "EPSG:32632"),
    ],
)
def test_footprint_missing_reference(
    tmp_path: Path, affine: Affine | None, crs: str | None
) -> None:
    """A missing or singular georeference cannot locate the tile."""
    path = tmp_path / "bad.tif"
    write_tile(path, affine, crs)
    with (
        rasterio.open(path) as source,
        pytest.raises((ValueError, RasterioError), match=r".+"),
    ):
        tiles.calculate_footprint(source)


def check_fields(row: dict, feature: dict) -> None:
    """Compare the text representation to the DBF field values."""
    for field in HEADER:
        value = feature[field]
        if field in AREA_FIELDS and value is not None:
            np.testing.assert_equal(row[field], f"{value:.4f}")
        elif field in {"UNCERT", "UN_GT05"} and value is not None:
            np.testing.assert_allclose(
                float(row[field]), value, rtol=0, atol=1e-12
            )
        else:
            np.testing.assert_equal(
                row[field], "" if value is None else str(value)
            )


def read_csv_rows(path: Path) -> list[dict]:
    """Check the annual CSV header and read each data row."""
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        np.testing.assert_equal(reader.fieldnames, list(HEADER))
        return list(reader)


def read_annual(directory: Path, year: str) -> list[dict]:
    """Read the two formats independently and check their records."""
    base = directory / f"tile_label_counts_{year}"
    rows = read_csv_rows(base.with_suffix(".csv"))
    info = pyogrio.read_info(base.with_suffix(".shp"))
    np.testing.assert_equal(info["fields"].tolist(), list(HEADER))
    np.testing.assert_equal(info["geometry_type"], "Polygon")
    np.testing.assert_equal(info["crs"], "EPSG:4326")
    dbf = base.with_suffix(".dbf").read_bytes()
    for index in range(3, 7):
        offset = 32 * (1 + index)
        np.testing.assert_equal(
            (chr(dbf[offset + 11]), dbf[offset + 17]), ("N", 4)
        )
    _, table = pyogrio.read_arrow(base.with_suffix(".shp"))
    features = table.to_pylist()
    for row, feature in zip(rows, features, strict=True):
        geometry = from_wkb(feature.pop(table.column_names[-1]))
        check_fields(row, feature)
        if geometry is not None:
            np.testing.assert_equal(geometry.geom_type, "Polygon")
            ring = geometry.exterior.coords
            np.testing.assert_equal((len(ring), ring[0]), (33, ring[-1]))
        feature["geometry"] = geometry
    return features


def test_fixed_area_fields(tmp_path: Path) -> None:
    """Each code gets its own exact area even on a different grid."""
    path = tmp_path / "batch" / "2024" / "32N" / "面积.tif"
    write_tile(path, Affine(30, 0, 500000, 0, -30, 5800000), size=(101, 100))
    labels = np.full(10100, NODATA, dtype="int16")
    labels[:10000] = 1
    labels[10000:10001] = 2
    labels[10001:10003] = 4
    labels[-1] = 0
    with rasterio.open(path, "r+") as dataset:
        index = dataset.descriptions.index("predicted_class") + 1
        dataset.write(labels.reshape(100, 101), index)
        counts = tiles.calculate_label(rasterio.band(dataset, index))
    np.testing.assert_equal(counts, {"1": 10000, "2": 1, "3": 0, "4": 2})
    tiles.summarize_batch(path.parents[2], tmp_path / "out")
    (feature,) = read_annual(tmp_path / "out", "2024")
    np.testing.assert_equal(
        [feature[f] for f in AREA_FIELDS], [1, 0.0001, 0, 0.0002]
    )
    np.testing.assert_equal(feature["TILE"], "面积.tif")


@pytest.mark.parametrize(
    ("scenario", "expected_mean", "expected_fraction", "error"),
    [
        ("complete", 0.54004, 0.75, 0),
        ("missing_probability", 0.55, None, 1),
        ("invalid_outside_class", None, 0.75, 1),
    ],
)
def test_classified_uncertainty_fraction(
    tmp_path: Path,
    scenario: str,
    expected_mean: float | None,
    expected_fraction: float | None,
    error: int,
) -> None:
    """Count uneven blocks with distinct label and probability masks."""
    path = tmp_path / "batch" / "2024" / "33N" / "threshold.tif"
    names = tuple(reversed(BANDS))
    write_tile(path, names=names, size=(17, 1))
    data = np.full((6, 1, 17), NODATA, dtype="int16")
    # Columns are Alnus, Betula, Fagus, Populus, background and class.
    pixels = {
        0: (2500, 2500, 0, 0, 5000, 0),
        1: (2499, 2500, 0, 0, 5001, 0),
        2: (4999, 2501, 2500, 0, 0, 1),
        3: (1000, 3000, 2000, 2000, 2000, NODATA),
        4: (1000, 6000, 1000, 1000, 1000, 2),
        16: (2501, 4998, 0, 2501, 0, 2),
    }
    for col, values in pixels.items():
        data[:, 0, col] = values
    if scenario == "missing_probability":
        data[2, 0, 16] = NODATA
    if scenario == "invalid_outside_class":
        data[2, 0, 3] = 10001
    mask = np.full((1, 17), 255, dtype="uint8")
    mask[0, 4] = 0
    with rasterio.open(path, "r+") as dataset:
        dataset.write(data[::-1])
        dataset.write_mask(mask)
    tiles.summarize_batch(path.parents[2], tmp_path / "out")
    (feature,) = read_annual(tmp_path / "out", "2024")
    np.testing.assert_equal(feature["UNCERT"], expected_mean)
    np.testing.assert_equal(feature["UN_GT05"], expected_fraction)
    np.testing.assert_equal(feature["ERR"], error)
    np.testing.assert_equal(
        [feature[f] for f in AREA_FIELDS], [0.0001, 0.0001, 0, 0]
    )


def test_batch_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Group zones by year and restrict the preview on reruns."""
    source, output = tmp_path / "batch", tmp_path / "out"
    for year, zone, name in [
        ("2017", "32N", "same.tif"),
        ("2017", "33N", "same.tif"),
        ("2024", "32N", "same.tif"),
        ("2024", "32N", "b.TIF"),
        ("2024", "33N", "excluded.tif"),
        (".state", "32N", "state.tif"),
        ("2017", "other", "other.tif"),
    ]:
        write_tile(source / year / zone / name)
    (source / "2018").mkdir()
    for name in ("part.tmp.TIF", "side.tif.ovr", "side.tif.aux.xml"):
        (source / "2024" / "32N" / name).touch()
    monkeypatch.setattr(tiles, "INPUT_DIR", source)
    monkeypatch.setattr(tiles, "OUTPUT_DIR", output)
    tiles.main()
    first = read_annual(output, "2017")
    np.testing.assert_equal([f["UTM"] for f in first], ["32N", "33N"])
    np.testing.assert_equal(read_annual(output, "2018"), [])
    preview = tmp_path / "preview"
    for _ in range(2):
        tiles.summarize_batch(
            source, preview, years=("2024",), utm_zones=("32N",)
        )
    features = read_annual(preview, "2024")
    names = [f["TILE"] for f in features]
    np.testing.assert_equal(names, ["b.TIF", "same.tif"])
    np.testing.assert_equal(
        sorted(p.suffix for p in preview.iterdir()), list(PARTS)
    )


def test_batch_failures(tmp_path: Path) -> None:
    """Keep successful values and emit null for missing geometry."""
    zone = tmp_path / "batch" / "2024" / "32N"
    output = tmp_path / "out"
    write_tile(zone / "empty.tif", empty=True)
    write_tile(zone / "nocrs.tif", crs=None)
    write_tile(zone / "nolabel.tif", names=tuple(BANDS)[:-1])
    write_tile(zone / "noprob.tif", names=tuple(BANDS)[1:])
    (zone / "bad.tif").write_bytes(b"broken")
    write_tile(zone / "z.tif")
    with patch.object(rasterio, "open", wraps=rasterio.open) as opened:
        tiles.summarize_batch(zone.parent.parent, output, num_cpu=1)
    np.testing.assert_equal(opened.call_count, 6)
    counts = [0, 0.0368, 0, 0]
    blank = [None] * 4
    expected = {
        "bad.tif": (blank, None, None, 1, False),
        "empty.tif": ([0] * 4, None, None, 0, True),
        "nocrs.tif": (counts, 0.25, 0.0, 1, False),
        "nolabel.tif": (blank, 0.25, None, 1, True),
        "noprob.tif": (counts, None, None, 1, True),
        "z.tif": (counts, 0.25, 0.0, 0, True),
    }
    features = read_annual(output, "2024")
    actual = {}
    for feature in features:
        actual[feature["TILE"]] = (
            [feature[key] for key in AREA_FIELDS],
            feature["UNCERT"],
            feature["UN_GT05"],
            feature["ERR"],
            feature["geometry"] is not None,
        )
    np.testing.assert_equal(actual, expected)


def published_parts(stem: Path) -> dict[str, bytes]:
    """Snapshot the annual products and the test's spatial index."""
    return {
        suffix: part.read_bytes()
        for suffix in (*PARTS, ".qix")
        if (part := stem.with_suffix(suffix)).is_file()
    }


def read_zone(path: Path) -> pa.Table:
    """Open an Arrow IPC file and verify all field types."""
    with path.open("rb") as file:
        table = pa.ipc.open_file(file).read_all()
    expected = pa.schema(
        [
            *((f, pa.string()) for f in HEADER[:3]),
            *((f, pa.decimal128(18, 4)) for f in AREA_FIELDS),
            ("ERR", pa.int32()),
            ("UNCERT", pa.float64()),
            ("UN_GT05", pa.float64()),
            ("geometry", pa.binary()),
        ]
    )
    np.testing.assert_equal(table.schema, expected)
    return table


def watch_final_opens(
    monkeypatch: pytest.MonkeyPatch, stem: Path, failure: str | None = None
) -> list[Path]:
    """Record final reads under the lock and inject a read error."""
    opened: list[Path] = []
    original_open = Path.open
    original_info = pyogrio.read_info
    lock = stem.parent / f".{stem.name}.publish"

    def open_path(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO:
        """Supply an empty CSV stream to exercise the header read."""
        if mode == "r" and path == stem.with_suffix(".csv"):
            np.testing.assert_equal(lock.is_dir(), True)
            opened.append(path)
            if failure == ".csv":
                return StringIO("")
        return original_open(path, mode, buffering, encoding, errors, newline)

    def layer_info(path: Path) -> dict:
        """Open the final layer or simulate a GDAL open failure."""
        if path == stem.with_suffix(".shp"):
            np.testing.assert_equal(lock.is_dir(), True)
            opened.append(path)
            if failure == ".shp":
                message = "unreadable published layer"
                raise DataSourceError(message)
        return original_info(path)

    monkeypatch.setattr(Path, "open", open_path)
    monkeypatch.setattr(pyogrio, "read_info", layer_info)
    return opened


@pytest.mark.parametrize("empty_year", [False, True])
def test_publication_opens_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_year: bool
) -> None:
    """Open both published formats, including a zero-feature year."""
    year = tmp_path / "batch" / "2024"
    year.mkdir(parents=True)
    if not empty_year:
        write_tile(year / "32N" / "tile.tif")
    stem = tmp_path / "out" / "tile_label_counts_2024"
    with monkeypatch.context() as hooks:
        opened = watch_final_opens(hooks, stem)
        tiles.summarize_batch(year.parent, stem.parent)
    np.testing.assert_equal(
        opened, [stem.with_suffix(".csv"), stem.with_suffix(".shp")]
    )
    np.testing.assert_equal(
        len(read_annual(stem.parent, "2024")), 0 if empty_year else 1
    )


@pytest.mark.parametrize("previous", [True, False])
@pytest.mark.parametrize("failure", [".csv", ".shp"])
def test_publication_readback_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    previous: bool,
    failure: str,
) -> None:
    """Restore the old files or withdraw a first publication."""
    root = tmp_path / "batch"
    tile = root / "2024" / "32N" / "tile.tif"
    stem = tmp_path / "out" / "tile_label_counts_2024"
    if previous:
        write_tile(tile, empty=True)
        tiles.summarize_batch(root, stem.parent)
        stem.with_suffix(".qix").write_bytes(b"old spatial index")
    old_parts = published_parts(stem)
    write_tile(tile)
    with monkeypatch.context() as hooks:
        watch_final_opens(hooks, stem, failure)
        with pytest.raises(
            StopIteration if failure == ".csv" else DataSourceError
        ):
            tiles.summarize_batch(root, stem.parent)
    np.testing.assert_equal(published_parts(stem), old_parts)
    np.testing.assert_equal(
        (stem.parent / f".{stem.name}.publish").exists(), False
    )
    arrow = read_zone(stem.with_name(f"{stem.name}_32N.arrow"))
    np.testing.assert_equal(arrow["BETULA"].to_pylist(), [Decimal("0.0368")])


@pytest.mark.parametrize("previous", [True, False])
def test_locked_layer_preserves_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: bool
) -> None:
    """Keep the previous pair when the layer cannot be replaced."""
    root = tmp_path / "batch"
    out = tmp_path / "out"
    path = root / "2024" / "32N" / "test.tif"
    write_tile(path, empty=True)
    if previous:
        tiles.summarize_batch(root, out)
        (out / "tile_label_counts_2024.qix").write_bytes(b"old spatial index")
    original = {p.name: p.read_bytes() for p in out.glob("*")}
    write_tile(path)
    original_replace = Path.replace

    def locked_replace(source: Path, target: Path) -> Path:
        """Simulate a GIS reader holding the final layer open."""
        if target.parent == out and target.suffix == ".shx":
            message = "locked layer"
            raise PermissionError(message)
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", locked_replace)
    with pytest.raises(PermissionError, match="locked layer"):
        tiles.summarize_batch(root, out)
    arrow = out / "tile_label_counts_2024_32N.arrow"
    np.testing.assert_equal(
        {p.name: p.read_bytes() for p in out.iterdir() if p != arrow}, original
    )
    np.testing.assert_equal(
        read_zone(arrow)["BETULA"].to_pylist(), [Decimal("0.0368")]
    )


def test_busy_year_preserves_output(tmp_path: Path) -> None:
    """A concurrent publisher keeps exclusive use of the year."""
    src = tmp_path / "batch"
    out = tmp_path / "out"
    write_tile(src / "2024" / "32N" / "tile.tif")
    lock = out / ".tile_label_counts_2024.publish"
    lock.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        tiles.summarize_batch(src, out)
    arrow = out / "tile_label_counts_2024_32N.arrow"
    np.testing.assert_equal(set(out.iterdir()), {lock, arrow})
    np.testing.assert_equal(read_zone(arrow)["TILE"].to_pylist(), ["tile.tif"])


def test_utm_batch_barrier(tmp_path: Path) -> None:
    """Check all three files between two zone computations."""
    # The mapper observes the private writer between individual results.
    # pylint: disable=protected-access
    year = tmp_path / "batch" / "2024"
    out, staged = tmp_path / "out", tmp_path / "out" / "staged"
    staged.mkdir(parents=True)
    stem = staged / "tile_label_counts_2024"
    arrow = out / "tile_label_counts_2024_32N.arrow"
    write_tile(year / "32N" / "b.tif", crs=None)
    (year / "32N" / "a.tif").write_bytes(b"broken")
    write_tile(year / "33N" / "a.tif", crs="EPSG:32633")
    sizes: list[int] = []

    def observe_tile(path: Path) -> tuple:
        """Check disk state before yielding the zone's last row."""
        if path.name == "b.tif":
            np.testing.assert_equal(
                (arrow.exists(), list(staged.iterdir())), (False, [])
            )
        return tiles._tile_result(path)

    def inspect_zone(paths: Sequence[Path]) -> Iterator[tuple]:
        """Read the first batch when the second is submitted."""
        if paths[0].parent.name == "33N":
            first = read_zone(arrow)
            csv_rows = read_csv_rows(stem.with_suffix(".csv"))
            features = read_annual(staged, "2024")
            sizes.extend((first.num_rows, len(csv_rows), len(features)))
            np.testing.assert_equal(first["geometry"].null_count, 2)
            np.testing.assert_equal(
                [f["geometry"] for f in features], [None, None]
            )
            for row, feature in zip(csv_rows, first.to_pylist(), strict=True):
                check_fields(row, feature)
        return map(observe_tile, paths)

    written = tiles._write_year(
        tiles._year_tiles(year, None), stem, out, inspect_zone, 1
    )
    np.testing.assert_equal(sizes, [2, 2, 2])
    second = out / "tile_label_counts_2024_33N.arrow"
    np.testing.assert_equal(written, [arrow, second])
    ring = from_wkb(read_zone(second)["geometry"][0].as_py()).exterior
    np.testing.assert_equal(ring.is_ccw, False)
    features = read_annual(staged, "2024")
    np.testing.assert_equal(
        [(f["UTM"], f["TILE"]) for f in features],
        [("32N", "a.tif"), ("32N", "b.tif"), ("33N", "a.tif")],
    )
    np.testing.assert_equal([f["ERR"] for f in features], [1, 1, 0])
    np.testing.assert_equal(
        [features[-1][f] for f in ("BETULA", "UNCERT", "UN_GT05")],
        [0.0368, 0.25, 0.0],
    )
    np.testing.assert_equal(
        list(features[-1]["geometry"].exterior.coords), list(ring.coords)
    )


def test_utm_batch_recompute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recompute one selected zone over stale outputs."""
    source, out = tmp_path / "batch", tmp_path / "out"
    tile = source / "2024" / "32N" / "update.tif"
    write_tile(tile)
    write_tile(source / "2024" / "33N" / "other.tif")
    tiles.summarize_batch(source, out)
    np.testing.assert_equal(
        [f["BETULA"] for f in read_annual(out, "2024")], [0.0368, 0.0368]
    )
    write_tile(tile, empty=True)
    own_arrow = out / "tile_label_counts_2024_32N.arrow"
    other_arrow = out / "tile_label_counts_2024_33N.arrow"
    own_arrow.write_bytes(b"corrupt")
    other_arrow.write_bytes(b"keep")
    removed_rows: list[dict] = []
    original_unlink = Path.unlink

    def observe_removal(path: Path, missing_ok: bool = False) -> None:
        """Read the freshly overwritten Arrow at its original path."""
        if path == own_arrow:
            removed_rows.extend(read_zone(path).to_pylist())
        original_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", observe_removal)
    tiles.summarize_batch(source, out, utm_zones=("32N",))
    (feature,) = read_annual(out, "2024")
    np.testing.assert_equal(len(removed_rows), 1)
    fields = ("UTM", "TILE", "BETULA", "UNCERT", "UN_GT05")
    for row in (feature, removed_rows[0]):
        np.testing.assert_equal(
            [row[f] for f in fields], ["32N", "update.tif", 0.0, None, None]
        )
    np.testing.assert_equal(
        (own_arrow.exists(), other_arrow.read_bytes()), (False, b"keep")
    )


def progress_args(
    caplog: pytest.LogCaptureFixture, prefix: str
) -> list[tuple]:
    """Get the zone values emitted in INFO messages from the batch."""
    return [
        record.args
        for record in caplog.records
        if record.name == tiles.__name__
        and record.levelno == logging.INFO
        and record.getMessage().startswith(prefix)
        and isinstance(record.args, tuple)
    ]


def test_utm_batch_cleanup_and_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Finish later zones and years after a cleanup failure."""
    source, out = tmp_path / "batch", tmp_path / "out"
    for year, zone in (("2017", "32N"), ("2017", "33N"), ("2018", "32N")):
        write_tile(source / year / zone / "tile.tif")
    (source / "2017" / "32N" / "bad.tif").write_bytes(b"broken")
    blocked = out / "tile_label_counts_2017_32N.arrow"
    original_unlink = Path.unlink

    def busy_arrow(path: Path, missing_ok: bool = False) -> None:
        """Hold only the first Arrow after confirming publication."""
        if path == blocked:
            np.testing.assert_equal(len(read_annual(out, "2017")), 3)
            message = "busy arrow"
            raise PermissionError(message)
        original_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", busy_arrow)
    caplog.set_level(logging.INFO, logger=tiles.__name__)
    tiles.summarize_batch(source, out)
    np.testing.assert_equal(list(out.glob("*.arrow")), [blocked])
    np.testing.assert_equal(read_zone(blocked)["ERR"].to_pylist(), [1, 0])
    np.testing.assert_equal(len(read_annual(out, "2018")), 1)
    np.testing.assert_equal(
        [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING and str(blocked) in r.getMessage()
        ],
        [f"无法删除分区文件 {blocked}: busy arrow"],
    )
    zones = [("2017", "32N", 2), ("2017", "33N", 1), ("2018", "32N", 1)]
    workers = tiles.NUM_CPU
    np.testing.assert_equal(
        progress_args(caplog, "开始 UTM"),
        [(*z, min(workers, z[2])) for z in zones],
    )
    finished = progress_args(caplog, "完成 UTM")
    np.testing.assert_equal(
        [r[:4] for r in finished],
        [(*zones[0], 1), (*zones[1], 0), (*zones[2], 0)],
    )
    np.testing.assert_equal(all(r[4] >= 0 for r in finished), True)


@pytest.mark.parametrize("previous", [True, False])
def test_utm_batch_append_failure(tmp_path: Path, previous: bool) -> None:
    """Keep both Arrow files if appending the second zone fails."""
    source, out = tmp_path / "batch", tmp_path / "out"
    tile = source / "2024" / "32N" / "tile.tif"
    stem = out / "tile_label_counts_2024"
    if previous:
        write_tile(tile, empty=True)
        tiles.summarize_batch(source, out)
        stem.with_suffix(".qix").write_bytes(b"old spatial index")
    original = published_parts(stem)
    write_tile(tile)
    write_tile(source / "2024" / "33N" / "tile.tif")
    write_tile(source / "2025" / "32N" / "later.tif")
    with (
        patch.object(
            pyogrio,
            "write_arrow",
            wraps=pyogrio.write_arrow,
            side_effect=(DEFAULT, DataLayerError("append failed")),
        ) as writer,
        pytest.raises(DataLayerError, match="append failed"),
    ):
        tiles.summarize_batch(source, out)
    np.testing.assert_equal(
        [c.kwargs.get("append", False) for c in writer.call_args_list],
        [False, True],
    )
    for zone in ("32N", "33N"):
        table = read_zone(out / f"{stem.name}_{zone}.arrow")
        np.testing.assert_equal(table["UTM"].to_pylist(), [zone])
        np.testing.assert_equal(
            table["BETULA"].to_pylist(), [Decimal("0.0368")]
        )
    np.testing.assert_equal(published_parts(stem), original)
    np.testing.assert_equal(list(out.glob("*2025*")), [])


def test_utm_pool_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use live defaults, joblib's CPU count and the serial override."""
    root, out = tmp_path / "batch", tmp_path / "out"
    write_tile(root / "2024" / "32N" / "tile.tif")
    default = tiles.NUM_CPU
    serial_pids: list[int] = []

    def record_serial(tile: Path) -> tuple:
        """Record where the single worker ran."""
        serial_pids.append(getpid())
        return COMPUTE_TILE(tile)

    with (
        patch.object(
            tiles, "ProcessPoolExecutor", wraps=ProcessPoolExecutor
        ) as pool,
        patch.object(joblib, "cpu_count", return_value=3) as cpu_count,
    ):
        tiles.summarize_batch(root, out)
        monkeypatch.setattr(tiles, "NUM_CPU", -1)
        tiles.summarize_batch(root, out)
        monkeypatch.setattr(tiles, "_tile_result", record_serial)
        tiles.summarize_batch(root, out, num_cpu=1)
    calls = [call.kwargs for call in pool.call_args_list]
    np.testing.assert_equal(
        [default, *(c["max_workers"] for c in calls)], [4, 4, 3]
    )
    np.testing.assert_equal(
        [c["mp_context"].get_start_method() for c in calls],
        ["spawn", "spawn"],
    )
    cpu_count.assert_called_once_with()
    np.testing.assert_equal(serial_pids, [getpid()])


def record_spawn_tile(tile: Path) -> tuple:
    """Make the first pair wait for each other and record every PID."""
    tile.with_suffix(".pid").write_text(str(getpid()), encoding="ascii")
    if tile.parent.name == "32N":
        peer = tile.with_name("b.pid" if tile.name == "a.tif" else "a.pid")
        deadline = monotonic() + 30
        while not peer.is_file() and monotonic() < deadline:
            sleep(0.02)
        if not peer.is_file():
            message = f"No concurrent worker for {peer}"
            raise TimeoutError(message)
    return COMPUTE_TILE(tile)


def test_utm_pool_processes(tmp_path: Path) -> None:
    """Compare both formats from serial and concurrent workers."""
    root = tmp_path / "batch"
    first = root / "2024" / "32N"
    second = root / "2024" / "33N"
    write_tile(first / "a.tif")
    write_tile(first / "b.tif", empty=True)
    write_tile(second / "缺带.tif", names=tuple(BANDS)[1:], crs="EPSG:32633")
    (second / "z.tif").write_bytes(b"broken")
    (root / "2025").mkdir()
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    tiles.summarize_batch(root, serial, num_cpu=1)
    with (
        patch.object(tiles, "_tile_result", record_spawn_tile),
        patch.object(
            tiles, "ProcessPoolExecutor", wraps=ProcessPoolExecutor
        ) as pool,
    ):
        tiles.summarize_batch(root, parallel, num_cpu=4)
    pool.assert_called_once()
    pids = {
        int(t.with_suffix(".pid").read_text(encoding="ascii"))
        for t in root.glob("*/*/*.tif")
    }
    np.testing.assert_equal(
        (2 <= len(pids) <= 4, getpid() in pids), (True, False)
    )
    for year, errors in (("2024", [0, 0, 1, 1]), ("2025", [])):
        features = read_annual(parallel, year)
        np.testing.assert_equal([f["ERR"] for f in features], errors)
        np.testing.assert_equal(features, read_annual(serial, year))
        csv_name = f"tile_label_counts_{year}.csv"
        np.testing.assert_equal(
            (parallel / csv_name).read_bytes(),
            (serial / csv_name).read_bytes(),
        )


def test_utm_pool_aborts(tmp_path: Path) -> None:
    """Keep completed outputs when a pool fails during a later zone."""
    root, out = tmp_path / "batch", tmp_path / "out"
    zones = [
        ("2017", "32N"),
        ("2018", "32N"),
        ("2018", "33N"),
        ("2018", "34N"),
        ("2019", "32N"),
    ]
    for year, zone in zones:
        write_tile(root / year / zone / "a.tif")
    write_tile(root / "2018" / "33N" / "b.tif")
    submissions: list[tuple[str, str]] = []

    def map_zone(
        compute: Callable[[Path], tuple],
        paths: Sequence[Path],
        *,
        chunksize: int,
    ) -> Iterator[tuple]:
        """Fail after one result from the second zone of 2018."""
        directory = paths[0].parent
        key = (directory.parent.name, directory.name)
        submissions.append(key)
        np.testing.assert_equal(chunksize, 1)
        if key == ("2018", "33N"):
            yield compute(paths[0])
            message = "worker exited"
            raise BrokenProcessPool(message)
        yield from map(compute, paths)

    with patch.object(tiles, "ProcessPoolExecutor", autospec=True) as pool:
        pool.return_value.map.side_effect = map_zone
        with pytest.raises(BrokenProcessPool, match="worker exited"):
            tiles.summarize_batch(root, out, num_cpu=4)
    pool.assert_called_once()
    pool.return_value.shutdown.assert_called_once()
    np.testing.assert_equal(
        pool.return_value.shutdown.call_args.kwargs["cancel_futures"], True
    )
    np.testing.assert_equal(submissions, zones[:3])
    (completed,) = read_annual(out, "2017")
    np.testing.assert_equal(
        (completed["ERR"], completed["BETULA"]), (0, 0.0368)
    )
    arrow = out / "tile_label_counts_2018_32N.arrow"
    np.testing.assert_equal(
        read_zone(arrow)["BETULA"].to_pylist(), [Decimal("0.0368")]
    )
    np.testing.assert_equal(
        {p.name for p in out.iterdir()},
        {arrow.name, *(f"tile_label_counts_2017{s}" for s in PARTS)},
    )
