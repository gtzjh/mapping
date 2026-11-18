"""原生批次随机状态隔离与运行时解耦测试."""

from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import Mock

from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
import pytest
import torch

from predictor import close_logging
from predictor import configure_logging
from predictor import diagnostic_stage
from predictor import predict as pipeline
from predictor import processor

NAMES = tuple(f"A{i:02d}" for i in range(64))


LABELS = ["Populus", "background", "Alnus", "Fagus", "Betula"]


CODES = {"Populus": 1, "background": 0, "Alnus": 2, "Fagus": 3, "Betula": 4}


def source_contract():
    return {
        "feature_names": NAMES,
        "nodata": -128,
        "dtype": "int8",
        "valid_lulc": (2, 11),
    }


def native_model():
    def predict(data, *, as_multiclass=True):
        assert as_multiclass
        assert isinstance(data, pd.DataFrame)
        assert list(data.columns) == list(NAMES)
        assert data.to_numpy().dtype == np.float64
        scores = np.stack(
            [data.iloc[:, index].to_numpy() + index for index in range(5)],
            axis=1,
        )
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return pd.DataFrame(
            scores / scores.sum(axis=1, keepdims=True),
            index=data.index,
            columns=LABELS,
        )

    return SimpleNamespace(
        predict_proba=Mock(side_effect=predict), class_labels=LABELS
    )


def make_context(**options):
    return {
        "predictor": native_model(),
        "source_contract": source_contract(),
        "encoding_contract": {
            "dtype": "int16",
            "nodata": -32768,
            "scale": 10000,
        },
        "class_codes": CODES.copy(),
        "target_lulc": 2,
        "batch_size": 3,
        "base_seed": 42,
        "seed_protocol": "sha256-v1",
        "source_relative": "2024/32N/test.tif",
        "window_geometry": (0, 0, 7, 5),
        "window_index": 1,
        "options": {"raw_gpu": False, "post_gpu": False, **options},
    }


def random_predict(data, **_kwargs):
    scores = (
        np.random.random((len(data), 5))
        + random.random()
        + torch.rand(len(data), 5).numpy()
    )
    return pd.DataFrame(
        scores / scores.sum(axis=1, keepdims=True),
        index=data.index,
        columns=LABELS,
    )


def test_stable_batch_seed_restores_all_cpu_rng_states():
    context = make_context()
    context["predictor"].predict_proba.side_effect = random_predict
    frame = pd.DataFrame(np.ones((7, 64)), columns=NAMES)
    before = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state().clone(),
    )
    first = processor.predict_batch(frame, context, batch_index=1)
    second = processor.predict_batch(
        frame,
        dict(context, task_id="another", input_root="/elsewhere"),
        batch_index=1,
    )
    np.testing.assert_array_equal(first, second)
    assert random.getstate() == before[0]
    assert np.random.get_state()[0] == before[1][0]
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert np.random.get_state()[2:] == before[1][2:]
    assert torch.equal(torch.get_rng_state(), before[2])
    assert not np.array_equal(
        first, processor.predict_batch(frame, context, batch_index=2)
    )


def test_rng_is_restored_after_native_prediction_error():
    context = make_context()

    def fail(data, **kwargs):
        random_predict(data, **kwargs)
        raise RuntimeError("native failed")

    context["predictor"].predict_proba.side_effect = fail
    before = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state().clone(),
    )
    with pytest.raises(RuntimeError, match="native failed"):
        processor.predict_batch(
            pd.DataFrame(np.ones((3, 64)), columns=NAMES),
            context,
            batch_index=1,
        )
    assert random.getstate() == before[0]
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert torch.equal(torch.get_rng_state(), before[2])


def test_runtime_contains_no_model_and_preparation_keeps_native_interface():
    runtime = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    assert str(runtime["device"]) == "cpu"
    assert not {"predictor", "network", "selection", "labels"} & runtime.keys()
    context = make_context()
    context["predictor"].persist = Mock(return_value=[])
    context["predictor"].model_names = Mock(return_value=[])
    context["predictor"].model_best = "any-native-family"
    prepared = processor.prepare_prediction(
        context["predictor"],
        {"PERSIST_MAX_MEMORY": 0.4},
        {},
        CODES,
        source_contract=source_contract(),
    )
    assert prepared["predict_proba_fn"] == context["predictor"].predict_proba
    assert (
        "processor_state" not in prepared
        or prepared["processor_state"] is None
    )


def test_stage_timing_does_not_synchronize_cuda(monkeypatch):
    synchronize = Mock(side_effect=AssertionError("unexpected synchronize"))
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    with diagnostic_stage(
        "predict_proba", source_relative="2024/test.tif", batch_index=1
    ) as timing:
        pass
    assert timing["seconds"] >= 0
    synchronize.assert_not_called()
    close_logging()


def test_main_uses_model_directory_option_with_optional_cli(monkeypatch):
    run = Mock()
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setattr(
        "sys.argv", ["predictor", "--model-dir", "actual/deploy"]
    )
    monkeypatch.setattr(pipeline, "run", run)
    monkeypatch.setattr(
        pipeline,
        "default_config",
        Mock(return_value={"TARGET_LEVEL": "genus"}),
    )
    pipeline.main()
    run.assert_called_once_with(
        {
            "TARGET_LEVEL": "genus",
            "MODEL_PATH": Path("actual/deploy"),
            "YEARS": None,
            "OUTPUT_DIR": None,
        }
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA RNG state"
)
@pytest.mark.parametrize("failure", [False, True])
def test_native_batch_restores_cuda_rng_on_success_and_failure(failure):
    context = make_context()

    def native(data, **kwargs):
        torch.rand(8, device="cuda")
        if failure:
            raise RuntimeError("cuda native failed")
        return random_predict(data, **kwargs)

    context["predictor"].predict_proba.side_effect = native
    before = torch.cuda.get_rng_state_all()
    data = pd.DataFrame(np.ones((3, 64)), columns=NAMES)
    if failure:
        with pytest.raises(RuntimeError, match="cuda native failed"):
            processor.predict_batch(data, context, batch_index=1)
    else:
        processor.predict_batch(data, context, batch_index=1)
    assert all(
        torch.equal(first, last)
        for first, last in zip(
            before, torch.cuda.get_rng_state_all(), strict=True
        )
    )


def test_native_log_contains_stage_and_stable_work_identifiers(tmp_path):
    from_path = tmp_path / "stages.log"
    pipeline.close_logging()
    configure_logging(from_path, options={"traceback_delay_seconds": 0})
    context = make_context()
    frame = pd.DataFrame(np.ones((3, 64)), columns=NAMES)
    processor.predict_batch(frame, context, batch_index=1)
    context["predictor"].predict_proba.side_effect = RuntimeError(
        "prediction failed"
    )
    with pytest.raises(RuntimeError):
        processor.predict_batch(frame, context, batch_index=2)
    close_logging()
    content = from_path.read_text(encoding="utf-8")
    for item in (
        "Stage begin: predict_proba",
        "Stage end: predict_proba",
        "Stage failed: predict_proba",
        "source_relative",
        "window_geometry",
        "batch_index",
    ):
        assert item in content


def test_native_model_load_isolates_ambient_rng(monkeypatch, tmp_path):
    model = make_context()["predictor"]
    model.problem_type = "multiclass"
    model.features = lambda: list(NAMES)
    seen = []

    def load(*_args, **_kwargs):
        seen.append(
            (random.random(), np.random.random(), torch.rand(3).numpy())
        )
        return model

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fake GPU")
    monkeypatch.setattr(TabularPredictor, "load", load)
    before = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state().clone(),
    )
    processor.load_model(tmp_path, source_contract())
    processor.load_model(tmp_path, source_contract())
    assert seen[0][:2] == seen[1][:2]
    np.testing.assert_array_equal(seen[0][2], seen[1][2])
    assert random.getstate() == before[0]
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert torch.equal(torch.get_rng_state(), before[2])


def test_pipeline_frozen_compatibility_exports_are_callable():
    for name in (
        "build_dataset_tags",
        "build_output_profile",
        "close_logging",
        "diagnostic_stage",
        "log_cuda_memory",
        "prepare_prediction",
        "process_window",
        "read_windows",
        "validate_source",
    ):
        function = getattr(pipeline, name)
        assert callable(function) and function.__name__ == name
        provider = (
            "predictor.writer"
            if name.startswith("build_")
            else "predictor.processor"
        )
        if name in ("close_logging", "diagnostic_stage"):
            provider = "predictor"
        elif name in ("read_windows", "validate_source"):
            provider = "predictor.reader"
        assert function.__module__ == provider
