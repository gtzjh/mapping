"""Synthetic-only inference tests; Step12's formula is reproduced inline."""

import importlib.util
import os
import sys
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

# Load by file path so the prescribed `pytest` executable needs no PYTHONPATH.
spec = importlib.util.spec_from_file_location(
    "model0_predict_under_test",
    Path(__file__).resolve().parents[1] / "model0/predict.py",
)
p = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model0"))
try:
    spec.loader.exec_module(p)
finally:
    sys.path.pop(0)


class FakePredictor:
    problem_type = "binary"
    class_labels = ["Fagus", "background"]
    positive_class = "Fagus"
    _decision_threshold = 0.5

    def __init__(self):
        self.batch_lengths = []

    def features(self):
        return list(p.AEF_BAND_NAMES)

    def persist(self, *, models, with_ancestors, max_memory):
        assert models == "best"
        assert with_ancestors is True
        assert max_memory == p.PERSIST_MAX_MEMORY
        return ["FakeModel"]

    def model_names(self, *, persisted):
        assert persisted is True
        return ["FakeModel"]

    def predict_proba(self, data, *, as_multiclass):
        assert as_multiclass is True
        assert tuple(data.columns) == p.AEF_BAND_NAMES
        assert np.isfinite(data.to_numpy()).all()
        np.testing.assert_allclose(np.linalg.norm(data, axis=1), 1)
        self.batch_lengths.append(len(data))
        scores = np.where(data.iloc[:, 0] > 0, 0.75, 0.5)
        # Deliberately return the positive class first: no positional assumption.
        return pd.DataFrame(
            {"Fagus": scores, "background": 1 - scores}, index=data.index
        )


@pytest.fixture(autouse=True)
def input_root(tmp_path, monkeypatch):
    # process_tile derives the source_tile_path tag relative to INPUT_ROOT.
    monkeypatch.setattr(p, "INPUT_ROOT", tmp_path / "input")


@pytest.fixture
def make_tile(tmp_path):
    def make(name="2024/zone/tile.tif", *, lulc=2, zero=False):
        path = tmp_path / "input" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        values = np.ones((65, 19, 21), dtype=np.int8)
        if zero:
            values[:64] = 0
        values[64] = lulc
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=21,
            height=19,
            count=65,
            dtype="int8",
            nodata=-128,
            crs="EPSG:4326",
            transform=from_origin(10, 40, 0.01, 0.01),
            tiled=True,
            blockxsize=16,
            blockysize=16,
        ) as dataset:
            dataset.write(values)
            dataset.descriptions = (*p.AEF_BAND_NAMES, "LULC")
        return path

    return make


@pytest.fixture
def clean_predict_logger():
    original_propagate = p.logger.propagate
    try:
        yield
    finally:
        for handler in list(p.logger.handlers):
            p.logger.removeHandler(handler)
            handler.close()
        p.logger.propagate = original_propagate


def test_step12_numeric_equivalence():
    raw = np.random.default_rng(42).integers(-127, 128, size=(100, 64), dtype=np.int8)
    raw[0] = 0
    # Independent pandas calculation matching step12_extract.py:203-231.
    frame = pd.DataFrame(raw).astype("float64")
    expected = (((frame / 127.5) ** 2) * np.sign(frame)).to_numpy()
    norms = np.linalg.norm(expected, axis=1, keepdims=True)
    valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0)
    np.testing.assert_array_equal(p.dequantize_aef(raw), expected)
    normalized, actual_valid = p.l2_normalize_rows(p.dequantize_aef(raw))
    np.testing.assert_array_equal(actual_valid, valid)
    np.testing.assert_array_equal(normalized[valid], expected[valid] / norms[valid])
    np.testing.assert_array_equal(normalized[~valid], expected[~valid])
    assert normalized.dtype == np.float64


def test_masks_and_nonfinite_rows():
    aef = np.ones((64, 2, 3))
    aef[5, 0, 0] = -128
    lulc = np.array([[2, 11, -128], [2, 2, 2]])
    np.testing.assert_array_equal(
        p.candidate_pixel_mask(aef, lulc, 2),
        [[False, False, False], [True, True, True]],
    )
    rows = np.ones((5, 64))
    rows[1] = 0
    rows[2, 0] = np.nan
    rows[3, 0] = np.inf
    rows[4, 0] = 1e300
    _, valid = p.l2_normalize_rows(p.dequantize_aef(rows))
    np.testing.assert_array_equal(valid, [True, False, False, False, False])


def test_window_threshold_and_positions():
    aef = np.ones((64, 2, 4))
    lulc = np.array([[2, 11, 2, 2], [2, -128, 2, 2]])
    aef[:, 0, 0] = -1  # Exactly threshold -> zero.
    aef[3, 0, 2] = -128
    aef[:, 1, 0] = 0
    aef[0, 1, 2] = np.nan
    predictor = FakePredictor()
    binary, probability = p.process_window(predictor, aef, lulc, 2, 0.5, 2)
    np.testing.assert_array_equal(
        binary,
        [
            [0, p.OUTPUT_NODATA, p.OUTPUT_NODATA, 1],
            [p.OUTPUT_NODATA, p.OUTPUT_NODATA, p.OUTPUT_NODATA, 1],
        ],
    )
    np.testing.assert_array_equal(
        probability,
        [
            [5000, p.OUTPUT_NODATA, p.OUTPUT_NODATA, 7500],
            [p.OUTPUT_NODATA, p.OUTPUT_NODATA, p.OUTPUT_NODATA, 7500],
        ],
    )
    assert binary.dtype == probability.dtype == np.int16
    assert max(predictor.batch_lengths) <= 2


def test_probability_encoding_and_raw_threshold(monkeypatch):
    scores = np.array([0.0, 1.0, 0.123456, 0.75001, 0.50002])
    monkeypatch.setattr(p, "predict_positive_probability", lambda *_: scores)
    aef = np.ones((64, 1, len(scores)))
    lulc = np.full((1, len(scores)), 2)

    binary, probability = p.process_window(
        FakePredictor(), aef, lulc, 2, 0.50001, len(scores)
    )

    np.testing.assert_array_equal(binary, [[0, 1, 0, 1, 1]])
    np.testing.assert_array_equal(probability, [[0, 10000, 1235, 7500, 5000]])
    assert binary.dtype == probability.dtype == np.int16
    # 0.50002 rounds to 0.5, but the binary decision uses the raw 0.50002 score.
    assert probability[0, -1] / p.PROBABILITY_SCALE_FACTOR <= 0.50001
    assert binary[0, -1] == 1


def test_probability_round_trip_error_bound(monkeypatch):
    scores = np.random.default_rng(42).random(20_000)
    monkeypatch.setattr(p, "predict_positive_probability", lambda *_: scores)
    aef = np.ones((64, 1, len(scores)))
    lulc = np.full((1, len(scores)), 2)

    _, encoded = p.process_window(FakePredictor(), aef, lulc, 2, 0.5, len(scores))

    restored = encoded.astype(np.float64) / p.PROBABILITY_SCALE_FACTOR
    assert np.max(np.abs(restored - scores)) <= 0.00005


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -0.1, 1.1])
def test_invalid_probabilities_fail_tile(invalid):
    predictor = FakePredictor()
    predictor.predict_proba = lambda data, **kwargs: pd.DataFrame(
        {"Fagus": invalid, "background": 0}, index=data.index
    )
    with pytest.raises(ValueError, match="finite and in"):
        p.process_window(predictor, np.ones((64, 1, 1)), np.array([[2]]), 2, 0.5, 1)


def test_model_contract():
    predictor = FakePredictor()
    assert p.validate_model_contract(predictor, "Fagus") == 0.5
    for threshold in (None, np.nan, np.inf, -0.1, 1.1, True):
        predictor._decision_threshold = threshold
        with pytest.raises(ValueError):
            p.validate_model_contract(predictor, "Fagus")
    predictor._decision_threshold = 0.5
    predictor.features = lambda: list(reversed(p.AEF_BAND_NAMES))
    with pytest.raises(ValueError):
        p.validate_model_contract(predictor, "Fagus")


def test_read_windows_cover_tile_without_overlap(monkeypatch):
    monkeypatch.setattr(p, "READ_WINDOW_SIZE", 8)
    windows = p.read_windows(21, 19)
    assert len(windows) == 9
    covered = np.zeros((19, 21), dtype=int)
    for window in windows:
        covered[
            window.row_off : window.row_off + window.height,
            window.col_off : window.col_off + window.width,
        ] += 1
    np.testing.assert_array_equal(covered, 1)
    monkeypatch.setattr(p, "READ_WINDOW_SIZE", 8192)
    assert [(w.width, w.height) for w in p.read_windows(21, 19)] == [(21, 19)]


@pytest.mark.parametrize("window_size", [8, 8192])
def test_window_size_does_not_change_output(
    make_tile, tmp_path, monkeypatch, window_size
):
    monkeypatch.setattr(p, "READ_WINDOW_SIZE", window_size)
    output = tmp_path / "output.tif"
    predictor = FakePredictor()
    p.process_tile(make_tile(), predictor, 2, 0.5, output, {}, False)
    assert sum(predictor.batch_lengths) == 19 * 21
    with rasterio.open(output) as result:
        np.testing.assert_array_equal(result.read(2), np.full((19, 21), 7500))


def test_output_contract_and_edges(make_tile, tmp_path):
    source = make_tile()
    output = tmp_path / "output.tif"
    outcome = p.process_tile(
        source, FakePredictor(), 2, 0.5, output, {"target_taxon": "Fagus"}, False
    )
    assert outcome.written
    with rasterio.open(source) as original, rasterio.open(output) as result:
        assert len(list(original.block_windows(1))) == 4
        assert original.dtypes == ("int8",) * 65
        assert original.nodata == -128
        assert result.count == 2
        assert result.dtypes == ("int16", "int16")
        assert result.nodatavals == (p.OUTPUT_NODATA, p.OUTPUT_NODATA)
        assert result.scales == (1, 1 / p.PROBABILITY_SCALE_FACTOR)
        assert result.offsets == (0, 0)
        assert result.descriptions == ("binary_prediction", "positive_probability")
        assert result.crs == original.crs
        assert result.transform == original.transform
        assert result.bounds == original.bounds
        assert result.shape == original.shape
        assert result.profile["tiled"]
        assert result.block_shapes == [(1024, 1024)] * 2
        assert result.compression.value == "ZSTD"
        assert result.tags(ns="IMAGE_STRUCTURE")["PREDICTOR"] == "2"
        assert result.tags()["target_taxon"] == "Fagus"
        assert result.tags()["probability_scale_factor"] == "10000"
        assert result.tags()["probability_valid_range"] == "0 10000"
        np.testing.assert_array_equal(result.read(1), np.ones(result.shape))
        np.testing.assert_array_equal(result.read(2), np.full(result.shape, 7500))
        assert result.read(2).dtype == np.int16
    assert p.build_output_profile(original.profile)["BIGTIFF"] == "IF_SAFER"
    assert not list(tmp_path.glob("*.tmp.tif"))


@pytest.mark.parametrize("zero,lulc", [(True, 2), (False, 11)])
def test_no_valid_pixels_does_not_publish(make_tile, tmp_path, zero, lulc):
    source = make_tile(zero=zero, lulc=lulc)
    output = tmp_path / "output.tif"
    outcome = p.process_tile(source, FakePredictor(), 2, 0.5, output, {}, False)
    assert not outcome.written
    assert not output.exists()
    assert not output.with_suffix(".tmp.tif").exists()


def test_atomic_failure_preserves_existing(make_tile, tmp_path, monkeypatch):
    source = make_tile()
    output = tmp_path / "output.tif"
    output.write_bytes(b"existing output")

    def reject(*args):
        raise OSError("deliberate failure")

    monkeypatch.setattr(p.os, "replace", reject)
    with pytest.raises(p.TileFailure):
        p.process_tile(source, FakePredictor(), 2, 0.5, output, {}, True)
    assert output.read_bytes() == b"existing output"
    assert not output.with_suffix(".tmp.tif").exists()
    assert not p.process_tile(
        source, FakePredictor(), 2, 0.5, output, {}, False
    ).written


class FakeExecutor:
    """In-process stand-in for ProcessPoolExecutor(spawn, initializer=...).

    Runs the initializer synchronously on construction and executes submitted
    work synchronously, wrapping the outcome in a real concurrent.futures.Future
    so p.as_completed works unmodified.
    """

    def __init__(self, max_workers, mp_context=None, initializer=None, initargs=()):
        self.max_workers = max_workers
        if initializer is not None:
            initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001 - mirrors real worker behavior
            future.set_exception(exc)
        return future


def test_pipeline_failure_isolation(
    make_tile, tmp_path, monkeypatch, clean_predict_logger
):
    bad = make_tile("2024/zone/a_bad.tif", lulc=9)
    good = make_tile("2024/zone/b_good.tif")
    ignored = make_tile("2024/zone/c.tmp.tif")
    monkeypatch.setattr(p, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(p, "OUTPUT_ROOT", tmp_path / "output")
    monkeypatch.setattr(p, "YEARS", (2024,))
    monkeypatch.setattr(p, "UTM_ZONES", None)
    monkeypatch.setattr(p, "MODEL_YEARS", (2022, 2023))
    monkeypatch.setattr(p, "READ_WINDOW_SIZE", 16)
    monkeypatch.setattr(p, "TILE_WORKERS", 1)
    monkeypatch.setattr(p, "ProcessPoolExecutor", FakeExecutor)
    loaded_model_dirs = []
    monkeypatch.setattr(
        p,
        "load_predictor",
        lambda path: loaded_model_dirs.append(path) or FakePredictor(),
    )
    assert p.discover_input_tiles(p.INPUT_ROOT, p.YEARS) == [bad, good]
    assert ignored.exists()
    with pytest.raises(RuntimeError) as error:
        p.pipeline()
    assert "1 tile(s) failed" in str(error.value)
    assert str(bad) in str(error.value)
    assert str(good) not in str(error.value)
    model_dir = Path("sync/predictors/2022-2023-Fagus-cpu-seed_42")
    # Called once in the main process (contract validation) and once per
    # spawn worker (init_worker), both against the same model_dir.
    assert loaded_model_dirs == [model_dir, model_dir]
    group = p.output_group_dir_name(p.MODE, p.TARGET_TAXON, p.SEED, p.MODEL_YEARS)
    output = p.relative_output_path(good, p.INPUT_ROOT, p.OUTPUT_ROOT, group)
    assert output.is_file()
    assert not p.relative_output_path(bad, p.INPUT_ROOT, p.OUTPUT_ROOT, group).exists()
    assert not list(p.OUTPUT_ROOT.rglob("*.tmp.tif"))
    log = (p.OUTPUT_ROOT / f"{group}.log").read_text()
    assert str(bad) in log
    assert "written=1 skipped=0 failed=1" in log
    assert f"{good.resolve()}: written" in log
    with rasterio.open(output) as result:
        assert result.tags()["source_tile_path"] == "2024/zone/b_good.tif"


def test_pipeline_empty_tile_logs_skip_to_file_and_console(
    make_tile, tmp_path, monkeypatch, capsys, clean_predict_logger
):
    empty = make_tile("2024/zone/empty.tif", zero=True)
    monkeypatch.setattr(p, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(p, "OUTPUT_ROOT", tmp_path / "output")
    monkeypatch.setattr(p, "YEARS", (2024,))
    monkeypatch.setattr(p, "UTM_ZONES", None)
    monkeypatch.setattr(p, "TILE_WORKERS", 1)
    monkeypatch.setattr(p, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(p, "load_predictor", lambda _: FakePredictor())
    monkeypatch.setattr(p, "READ_WINDOW_SIZE", 16)

    p.pipeline()

    output = p.relative_output_path(
        empty,
        p.INPUT_ROOT,
        p.OUTPUT_ROOT,
        p.output_group_dir_name(p.MODE, p.TARGET_TAXON, p.SEED, p.MODEL_YEARS),
    )
    assert not output.exists()
    assert not output.with_name(f"{output.stem}.tmp.tif").exists()
    group = p.output_group_dir_name(p.MODE, p.TARGET_TAXON, p.SEED, p.MODEL_YEARS)
    log_text = (p.OUTPUT_ROOT / f"{group}.log").read_text()
    console_text = capsys.readouterr().err
    assert log_text.count("no valid target pixels") == 1
    assert console_text.count("no valid target pixels") == 1
    assert f"{empty.resolve()}: no valid target pixels" in log_text
    assert "written=0 skipped=1 failed=0" in log_text


def test_main_returns_on_completion(monkeypatch):
    calls = []
    for name in (*p.THREAD_ENV_VARS, "OMP_THREAD_LIMIT"):
        monkeypatch.setenv(name, "6")
    monkeypatch.setenv("GDAL_CACHEMAX", "123")
    parent_env = os.environ.copy()
    monkeypatch.setattr(p, "KEEPALIVE_CORES", 17)

    def pipeline():
        calls.append("pipeline")

    def run(args, *, check, cwd, env):
        calls.append("keepcpualive.sh")
        assert args == ["bash", "./keepcpualive.sh", "17"]
        assert check is True
        assert cwd == Path(p.__file__).resolve().parent.parent
        assert env is not os.environ
        assert env["GDAL_CACHEMAX"] == "123"
        assert all(name not in env for name in (*p.THREAD_ENV_VARS, "OMP_THREAD_LIMIT"))

    monkeypatch.setattr(p, "pipeline", pipeline)
    monkeypatch.setattr(p.subprocess, "run", run)
    assert p.main() is None
    assert calls == ["pipeline", "keepcpualive.sh"]
    assert os.environ == parent_env


def test_main_logs_failure_then_runs_keepalive(monkeypatch):
    calls = []
    errors = []

    def pipeline():
        calls.append("pipeline")
        raise ValueError("prediction failed")

    def run(args, *, check, cwd, env):
        calls.append("keepcpualive.sh")
        assert args == ["bash", "./keepcpualive.sh", str(p.KEEPALIVE_CORES)]
        assert check is True
        assert cwd == Path(p.__file__).resolve().parent.parent
        assert isinstance(env, dict)

    monkeypatch.setattr(p, "pipeline", pipeline)
    monkeypatch.setattr(p.logger, "exception", errors.append)
    monkeypatch.setattr(p.subprocess, "run", run)
    assert p.main() is None
    assert calls == ["pipeline", "keepcpualive.sh"]
    assert errors == ["Prediction failed"]


def test_main_keepalive_accepts_missing_thread_variables(monkeypatch):
    for name in (*p.THREAD_ENV_VARS, "OMP_THREAD_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KEEPALIVE_TEST_SENTINEL", "preserved")
    monkeypatch.setattr(p, "pipeline", lambda: None)
    received = []

    def run(args, *, check, cwd, env):
        received.append(env)

    monkeypatch.setattr(p.subprocess, "run", run)
    p.main()

    assert len(received) == 1
    assert received[0]["KEEPALIVE_TEST_SENTINEL"] == "preserved"
    assert all(
        name not in received[0] for name in (*p.THREAD_ENV_VARS, "OMP_THREAD_LIMIT")
    )


def test_main_propagates_keepalive_failure(monkeypatch):
    monkeypatch.setattr(p, "pipeline", lambda: None)

    def run(args, *, check, cwd, env):
        raise RuntimeError("keepalive failed")

    monkeypatch.setattr(p.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="keepalive failed"):
        p.main()


def test_main_propagates_interrupt(monkeypatch):
    def pipeline():
        raise KeyboardInterrupt

    monkeypatch.setattr(p, "pipeline", pipeline)
    monkeypatch.setattr(
        p.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail(
            "keepcpualive.sh must not start after interrupt"
        ),
    )
    with pytest.raises(KeyboardInterrupt):
        p.main()


def test_species_model_path_matches_training():
    assert p.MODEL_ROOT / p.output_group_dir_name(
        "cpu", "Fagus sylvatica", 42, (2024,)
    ) == Path("sync/predictors/2024-Fagus_sylvatica-cpu-seed_42")
    assert p.MODEL_ROOT / p.output_group_dir_name(
        "cpu", "Fagus sylvatica", 42, (2023, 2021, 2022)
    ) == Path("sync/predictors/2021-2023-Fagus_sylvatica-cpu-seed_42")
    assert p.output_group_dir_name("cpu", "Fagus sylvatica", 42, (2024,)) == (
        "2024-Fagus_sylvatica-cpu-seed_42"
    )
    assert (
        p.output_group_dir_name("cpu", "Fagus sylvatica", 42, (2023, 2021, 2022))
        == "2021-2023-Fagus_sylvatica-cpu-seed_42"
    )


@pytest.mark.parametrize(
    ("source_relative", "expected_relative"),
    [
        ("2024/33N/tile.tif", "33N/tile.tif"),
        ("2024/33N/subdir/tile.tif", "33N/subdir/tile.tif"),
        ("2024/33N/2024/nested/tile.tif", "33N/2024/nested/tile.tif"),
    ],
)
def test_relative_output_path_omits_only_source_year(
    tmp_path, source_relative, expected_relative
):
    input_root = tmp_path / "input"
    output_root = tmp_path / "predictions"
    group = "2024-Fagus-cpu-seed_42"

    output = p.relative_output_path(
        input_root / source_relative, input_root, output_root, group
    )

    assert output == output_root / group / expected_relative
    assert not output_root.exists()


@pytest.mark.parametrize("invalid", [None, (), (2020, 2022), (True,)])
def test_invalid_model_years_fail_before_logging_or_output_creation(
    tmp_path, monkeypatch, invalid
):
    monkeypatch.chdir(tmp_path)
    output_root = tmp_path / "predictions"
    monkeypatch.setattr(p, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(p, "MODEL_YEARS", invalid)
    logging_calls = []
    monkeypatch.setattr(p, "configure_logging", logging_calls.append)

    with pytest.raises(ValueError, match="MODEL_YEARS"):
        p.pipeline()

    assert logging_calls == []
    assert not output_root.exists()


def test_overwrite_empty_tile_removes_stale_output(make_tile, tmp_path):
    source = make_tile(zero=True)
    output = tmp_path / "output.tif"
    output.write_bytes(b"old predictions")
    outcome = p.process_tile(source, FakePredictor(), 2, 0.5, output, {}, True)
    assert not outcome.written
    assert outcome.skip_reason == "no valid target pixels"
    assert not output.exists()
    assert not output.with_suffix(".tmp.tif").exists()


# Tests for new functionality


def test_tile_failure_pickle_roundtrip():
    """Test that TileFailure can be pickled and unpickled."""
    import pickle

    tile_path = Path("/tmp/test.tif")
    msg = "test failure message"
    exc = p.TileFailure(tile_path, msg)

    # Pickle and unpickle
    pickled = pickle.dumps(exc)
    unpickled = pickle.loads(pickled)

    # Verify attributes and string representation
    assert unpickled.tile_path == tile_path
    assert unpickled._message == msg
    assert str(unpickled) == f"{tile_path}: {msg}"


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True])
def test_validate_config_rejects_invalid_tile_workers(monkeypatch, invalid):
    """Test that validate_config rejects invalid TILE_WORKERS."""
    monkeypatch.setattr(p, "TILE_WORKERS", invalid)
    with pytest.raises(ValueError, match="TILE_WORKERS"):
        p.validate_config()


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True])
def test_validate_config_rejects_invalid_threads_per_worker(monkeypatch, invalid):
    """Test that validate_config rejects invalid THREADS_PER_WORKER."""
    monkeypatch.setattr(p, "THREADS_PER_WORKER", invalid)
    with pytest.raises(ValueError, match="THREADS_PER_WORKER"):
        p.validate_config()


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, None])
def test_validate_config_rejects_invalid_gdal_cachemax_mb(monkeypatch, invalid):
    """Test that validate_config rejects invalid GDAL_CACHEMAX_MB."""
    monkeypatch.setattr(p, "GDAL_CACHEMAX_MB", invalid)
    with pytest.raises(ValueError, match="GDAL_CACHEMAX_MB"):
        p.validate_config()


def test_pipeline_with_tile_workers_1_single_worker(
    make_tile, tmp_path, monkeypatch, clean_predict_logger
):
    """TILE_WORKERS=1 still goes through a (fake) single spawn worker."""
    good = make_tile("2024/zone/good.tif")
    monkeypatch.setattr(p, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(p, "OUTPUT_ROOT", tmp_path / "output")
    monkeypatch.setattr(p, "YEARS", (2024,))
    monkeypatch.setattr(p, "UTM_ZONES", None)
    monkeypatch.setattr(p, "TILE_WORKERS", 1)
    monkeypatch.setattr(p, "READ_WINDOW_SIZE", 16)
    monkeypatch.setattr(p, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(p, "load_predictor", lambda path: FakePredictor())

    # Run pipeline
    p.pipeline()

    # Verify output was created
    group = p.output_group_dir_name(p.MODE, p.TARGET_TAXON, p.SEED, p.MODEL_YEARS)
    output = p.relative_output_path(good, p.INPUT_ROOT, p.OUTPUT_ROOT, group)
    assert output.is_file()


def test_pipeline_sets_gdal_cachemax_env(
    make_tile, tmp_path, monkeypatch, clean_predict_logger
):
    """pipeline() exports GDAL_CACHEMAX from GDAL_CACHEMAX_MB before spawning workers."""
    make_tile("2024/zone/good.tif")
    monkeypatch.delenv("GDAL_CACHEMAX", raising=False)
    for name in p.THREAD_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(p, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(p, "OUTPUT_ROOT", tmp_path / "output")
    monkeypatch.setattr(p, "YEARS", (2024,))
    monkeypatch.setattr(p, "UTM_ZONES", None)
    monkeypatch.setattr(p, "TILE_WORKERS", 1)
    monkeypatch.setattr(p, "READ_WINDOW_SIZE", 16)
    monkeypatch.setattr(p, "GDAL_CACHEMAX_MB", 123)
    monkeypatch.setattr(p, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(p, "load_predictor", lambda path: FakePredictor())

    p.pipeline()

    assert os.environ["GDAL_CACHEMAX"] == "123"


def test_tile_failure_message_contains_path_once(tmp_path):
    """process_tile wraps a bad-source-metadata failure without duplicating the path."""
    bad = tmp_path / "bad.tif"
    with rasterio.open(
        bad,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="int8",
        nodata=-128,
        crs="EPSG:4326",
        transform=from_origin(10, 40, 0.01, 0.01),
    ) as dataset:
        dataset.write(np.zeros((1, 2, 2), dtype=np.int8))

    with pytest.raises(p.TileFailure) as error:
        p.process_tile(
            bad, FakePredictor(), 2, 0.5, bad.with_suffix(".out.tif"), {}, False
        )
    message = str(error.value)
    assert "source metadata:" in message
    assert message.count(str(bad)) == 1


def test_l2_normalize_rows_is_in_place():
    values = np.ones((3, 64), dtype=np.float64)
    normalized, valid = p.l2_normalize_rows(values)
    assert normalized is values
    assert valid.all()


def test_process_tile_tags_source_tile_path_relative_to_input_root(
    make_tile, tmp_path, monkeypatch
):
    monkeypatch.setattr(p, "INPUT_ROOT", tmp_path / "input")
    source = make_tile("2024/zone/tile.tif")
    output = tmp_path / "output.tif"
    p.process_tile(source, FakePredictor(), 2, 0.5, output, {}, False)
    with rasterio.open(output) as result:
        assert result.tags()["source_tile_path"] == "2024/zone/tile.tif"
