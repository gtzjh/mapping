"""原生批次随机状态隔离与运行时解耦测试."""

from collections.abc import Iterator
import faulthandler
import logging
from pathlib import Path
import random
import time
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import Mock

from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
import pytest
from sklearn.utils import check_random_state
from test_predictor_core import CODES
from test_predictor_core import LABELS
from test_predictor_core import make_context
from test_predictor_core import NAMES
from test_predictor_core import source_contract
import torch

import predictor as shared
from predictor import close_logging
from predictor import configure_logging
from predictor import diagnostic_stage
from predictor import predict as pipeline
from predictor import processor


def _cpu_rng_states() -> tuple[tuple, dict, torch.Tensor]:
    return (
        random.getstate(),
        check_random_state(None).get_state(legacy=False),
        torch.get_rng_state().clone(),
    )


def _check_cpu_rng_states(before: tuple[tuple, dict, torch.Tensor]) -> None:
    python, numpy, tensor = _cpu_rng_states()
    np.testing.assert_equal(python, before[0])
    np.testing.assert_equal(numpy, before[1])
    torch.testing.assert_close(tensor, before[2], rtol=0, atol=0)


def _model_random_float() -> float:
    """按 CPython 的 27+26 位采样保持原模型分数和全局状态消耗."""
    high = random.getrandbits(27)
    low = random.getrandbits(26)
    return (high * (1 << 26) + low) / (1 << 53)


def random_predict(data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame:
    """模拟原生模型的三库随机状态消耗和多类概率输出."""
    np.testing.assert_equal(as_multiclass, True)
    rng = check_random_state(None)
    scores = (
        rng.random((len(data), 5))
        + _model_random_float()
        + torch.rand(len(data), 5).numpy()
    )
    return pd.DataFrame(
        scores / scores.sum(axis=1, keepdims=True),
        index=data.index,
        columns=LABELS,
    )


def test_stable_batch_seed_restores_all_cpu_rng_states() -> None:
    """同一批次重复调用产生相同输出并完整恢复三库 CPU 状态."""
    context = make_context()
    seen = []

    def predict(data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame:
        seen.append(random.getstate())
        return random_predict(data, as_multiclass=as_multiclass)

    context["predictor"].predict_proba.side_effect = predict
    frame = pd.DataFrame(np.ones((7, 64)), columns=NAMES)
    before = _cpu_rng_states()
    first = processor.predict_batch(
        frame, context, batch_index=1, batch_start=0
    )
    second = processor.predict_batch(
        frame,
        context | {"task_id": "another", "input_root": "/elsewhere"},
        batch_index=1,
        batch_start=0,
    )
    np.testing.assert_array_equal(first, second)
    _check_cpu_rng_states(before)
    different = processor.predict_batch(
        frame, context, batch_index=2, batch_start=0
    )
    np.testing.assert_equal(seen[0], seen[1])
    if seen[0] == seen[2]:
        pytest.fail(
            "Different batch indices entered with the same Python RNG state"
        )
    if np.array_equal(first, different):
        pytest.fail(f"Different batch indices returned identical {first!r}")


def test_rng_is_restored_after_native_prediction_error() -> None:
    """模型抛错后完整恢复三库 CPU 状态."""
    context = make_context()
    primary = RuntimeError("native failed")

    def fail(data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame:
        random_predict(data, as_multiclass=as_multiclass)
        raise primary

    context["predictor"].predict_proba.side_effect = fail
    before = _cpu_rng_states()
    with pytest.raises(RuntimeError, match="native failed") as caught:
        processor.predict_batch(
            pd.DataFrame(np.ones((3, 64)), columns=NAMES),
            context,
            batch_index=1,
            batch_start=0,
        )
    if caught.value is not primary:
        pytest.fail(f"Replaced model error: {caught.value!r}")
    _check_cpu_rng_states(before)


def test_runtime_contains_no_model_and_preparation_keeps_native_interface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU 运行时独立于模型且准备阶段保留原生概率函数."""
    runtime = processor.prepare_runtime(
        source_contract(), {"device": "cpu", "pinned": False}
    )
    np.testing.assert_equal(str(runtime["device"]), "cpu")
    unexpected = {
        "predictor",
        "network",
        "selection",
        "labels",
    } & runtime.keys()
    if unexpected:
        pytest.fail(f"Unexpected model state in runtime: {unexpected}")
    context = make_context()
    model = context["predictor"]
    monkeypatch.setattr(model, "persist", Mock(return_value=[]), raising=False)
    monkeypatch.setattr(
        model, "model_names", Mock(return_value=[]), raising=False
    )
    monkeypatch.setattr(
        model, "model_best", "any-native-family", raising=False
    )
    prepared = processor.prepare_prediction(
        context["predictor"],
        {"PERSIST_MAX_MEMORY": 0.4},
        {},
        CODES,
        source_contract=source_contract(),
    )
    if prepared["predict_proba_fn"] != context["predictor"].predict_proba:
        pytest.fail(
            f"Unexpected model callable: {prepared['predict_proba_fn']!r}"
        )
    if prepared.get("processor_state") is not None:
        pytest.fail(
            f"Unexpected processor state: {prepared['processor_state']!r}"
        )


def test_stage_timing_does_not_synchronize_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认预测诊断计时不调用 CUDA 同步."""
    synchronize = Mock(side_effect=AssertionError("unexpected synchronize"))
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    with diagnostic_stage("predict_proba") as timing:
        pass
    if not timing["seconds"] >= 0:
        pytest.fail(f"Expected nonnegative duration: {timing!r}")
    synchronize.assert_not_called()
    close_logging()


def test_main_uses_model_directory_option_with_optional_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """入口将模型路径及可选参数合并到唯一的配置实参."""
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
def test_native_batch_restores_cuda_rng_on_success_and_failure(
    failure: bool,
) -> None:
    """批次正常返回或失败后每张 CUDA 卡的 RNG 状态均须恢复."""
    context = make_context()
    primary = RuntimeError("cuda native failed")

    def native(data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame:
        torch.rand(8, device="cuda")
        if failure:
            raise primary
        return random_predict(data, as_multiclass=as_multiclass)

    context["predictor"].predict_proba.side_effect = native
    before = torch.cuda.get_rng_state_all()
    data = pd.DataFrame(np.ones((3, 64)), columns=NAMES)
    if failure:
        with pytest.raises(RuntimeError, match="cuda native failed") as caught:
            processor.predict_batch(
                data, context, batch_index=1, batch_start=0
            )
        if caught.value is not primary:
            pytest.fail(f"Replaced model error: {caught.value!r}")
    else:
        processor.predict_batch(data, context, batch_index=1, batch_start=0)
    for expected, actual in zip(
        before, torch.cuda.get_rng_state_all(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_native_log_contains_stage_and_stable_work_identifiers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """预测成功与失败的阶段日志保留瓦片和批次标识."""
    monkeypatch.setattr(time, "perf_counter", Mock(return_value=10.0))
    from_path = tmp_path / "stages.log"
    pipeline.close_logging()
    configure_logging(
        from_path,
        log_level=logging.INFO,
        cuda_synchronize=False,
        traceback_delay_seconds=0,
    )
    context = make_context()
    frame = pd.DataFrame(np.ones((3, 64)), columns=NAMES)
    processor.predict_batch(frame, context, batch_index=1, batch_start=0)
    primary = RuntimeError("prediction failed")
    context["predictor"].predict_proba.side_effect = primary
    with pytest.raises(RuntimeError, match="prediction failed") as caught:
        processor.predict_batch(frame, context, batch_index=2, batch_start=0)
    close_logging()
    if caught.value is not primary:
        pytest.fail(f"Replaced model error: {caught.value!r}")
    content = from_path.read_text(encoding="utf-8")
    lines = [
        line.partition(" Stage ")[2]
        for line in content.splitlines()
        if " Stage " in line and " predict_proba " in line
    ]
    fields = {
        "clock": "host_wall",
        "source_relative": "2024/32N/test.tif",
        "window_index": 1,
        "window_geometry": (0, 0, 7, 5),
        "batch_index": 1,
        "batch_start": 0,
        "batch_rows": 3,
        "seed_protocol": "sha256-v1",
        "base_seed": 42,
    }
    second = fields | {"batch_index": 2}
    np.testing.assert_equal(
        lines,
        [
            f"begin: predict_proba {fields}",
            f"end: predict_proba elapsed=0.000000s {fields}",
            f"begin: predict_proba {second}",
            f"failed: predict_proba elapsed=0.000000s {second}",
        ],
    )


def test_native_model_load_isolates_ambient_rng(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """重复加载观察同一 Python、NumPy 和 Torch 种子并恢复环境状态."""
    model = make_context()["predictor"]
    model.problem_type = "multiclass"
    model.features = lambda: list(NAMES)
    seen = []

    def load(path: str, *, verbosity: int) -> SimpleNamespace:
        np.testing.assert_equal(path, str(tmp_path))
        np.testing.assert_equal(verbosity, processor.AUTOGLUON_VERBOSITY)
        seen.append(
            (
                _model_random_float(),
                check_random_state(None).random(),
                torch.rand(3).numpy(),
            )
        )
        return model

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fake GPU")
    monkeypatch.setattr(TabularPredictor, "load", load)
    before = _cpu_rng_states()
    processor.load_model(tmp_path, source_contract())
    processor.load_model(tmp_path, source_contract())
    np.testing.assert_equal(seen[0][:2], seen[1][:2])
    np.testing.assert_array_equal(seen[0][2], seen[1][2])
    _check_cpu_rng_states(before)


def test_pipeline_frozen_compatibility_exports_are_callable() -> None:
    """九个兼容导出保留原函数的名称和提供模块."""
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
        if not callable(function):
            pytest.fail(f"Expected callable for {name}, got {function!r}")
        np.testing.assert_equal(function.__name__, name)
        provider = (
            "predictor.writer"
            if name.startswith("build_")
            else "predictor.processor"
        )
        if name in {"read_windows", "validate_source"}:
            provider = "predictor.reader"
        np.testing.assert_equal(function.__module__, provider)


def test_package_exports_preserve_function_identity_and_loggers() -> None:
    """根入口保留函数身份、诊断默认值和两个日志器身份."""
    names = {
        "configure_logging",
        "close_logging",
        "diagnostic_stage",
        "take",
        "put",
        "window_timing",
        "worker_lifecycle",
    }
    exports = names | {
        "CUDA_SYNCHRONIZE",
        "LOG_LEVEL",
        "TRACEBACK_DELAY_SECONDS",
        "logger",
    }
    if set(shared.__all__) != exports or len(shared.__all__) != len(exports):
        pytest.fail(f"Unexpected package exports: {shared.__all__!r}")
    for name in names:
        exported = getattr(shared, name)
        if exported is not getattr(processor, name):
            pytest.fail(f"Duplicated shared function: {name}")
        if (exported.__name__, exported.__module__) != (
            name,
            "predictor.processor",
        ):
            pytest.fail(f"Unexpected provider: {name}")
    defaults = (
        shared.CUDA_SYNCHRONIZE,
        shared.LOG_LEVEL,
        shared.TRACEBACK_DELAY_SECONDS,
    )
    if defaults != (False, logging.INFO, 0):
        pytest.fail(f"Changed diagnostic defaults: {defaults!r}")
    if shared.logger is not logging.getLogger("predictor"):
        pytest.fail("Changed shared logger")
    if processor.logger is not logging.getLogger("predictor.processor"):
        pytest.fail("Changed processor logger")


def _check_nested_stages(
    owner: ModuleType, other: ModuleType, arm: Mock, cancel: Mock
) -> None:
    with owner.diagnostic_stage("outer") as outer:
        with other.diagnostic_stage("inner") as inner:
            arm.assert_called_once()
        cancel.assert_not_called()
    arm.assert_called_once()
    if (
        arm.call_args.args != (120,)
        or arm.call_args.kwargs["exit"] is not False
    ):
        pytest.fail(f"Unexpected watchdog parameters: {arm.call_args!r}")
    cancel.assert_called_once_with()
    other.close_logging()
    with (
        owner.diagnostic_stage("closed_outer") as closed_outer,
        other.diagnostic_stage("closed_inner") as closed_inner,
    ):
        arm.assert_called_once()
    arm.assert_called_once()
    cancel.assert_called_once_with()
    for timing in (outer, inner, closed_outer, closed_inner):
        if not timing.get("seconds", -1) >= 0:
            pytest.fail(f"Missing stage duration: {timing!r}")


@pytest.mark.parametrize("configure_from_root", [True, False])
def test_root_and_processor_share_diagnostic_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configure_from_root: bool
) -> None:
    """交叉入口嵌套只持有一个计时器. 反向关闭恢复默认延迟."""
    owner, other = (
        (shared, processor) if configure_from_root else (processor, shared)
    )
    arm, cancel = Mock(), Mock()
    monkeypatch.setattr(faulthandler, "dump_traceback_later", arm)
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", cancel)
    level, propagate = shared.logger.level, shared.logger.propagate
    try:
        owner.configure_logging(
            tmp_path / "nested.log",
            log_level=logging.INFO,
            cuda_synchronize=False,
            traceback_delay_seconds=120,
        )
        _check_nested_stages(owner, other, arm, cancel)
    finally:
        shared.close_logging()
        shared.logger.setLevel(level)
        shared.logger.propagate = propagate


@pytest.mark.parametrize(
    ("rows", "batch_index", "batch_start", "expected_seed"),
    [
        (7, 1, 0, 698177577),
        (3, 1, 0, 2451844203),
        (7, 2, 0, 1034667476),
        (3, 2, 7, 1018988106),
        (3, 1, 7, 3699429863),
    ],
)
def test_batch_seed_uses_fixed_identity_fields(
    rows: int, batch_index: int, batch_start: int, expected_seed: int
) -> None:
    """在原生模型调用期间观察批次身份决定的种子."""
    context = make_context()
    frame = pd.DataFrame(np.ones((rows, len(NAMES))), columns=NAMES)
    native = context["predictor"].predict_proba
    predict = native.side_effect

    def observe(data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame:
        np.testing.assert_equal(torch.initial_seed(), expected_seed)
        return predict(data, as_multiclass=as_multiclass)

    native.side_effect = observe
    processor.predict_batch(
        frame, context, batch_index=batch_index, batch_start=batch_start
    )
    native.assert_called_once_with(frame, as_multiclass=True)


def _draw_cpu_rng() -> tuple[float, float, float]:
    return (
        random.gauss(0.0, 1.0),
        float(check_random_state(None).standard_normal()),
        float(torch.rand(()).item()),
    )


def _restore_cpu_rng(before: tuple[tuple, dict, torch.Tensor]) -> None:
    random.setstate(before[0])
    check_random_state(None).set_state(before[1])
    torch.set_rng_state(before[2])


def _prime_cpu_rng(generator: np.random.BitGenerator) -> None:
    np.random.set_bit_generator(generator)
    rng = check_random_state(None)
    if rng.get_state(legacy=False)["has_gauss"]:
        rng.standard_normal()
    rng.standard_normal()
    np.testing.assert_equal(rng.get_state(legacy=False)["has_gauss"], 1)
    random.seed(53)
    random.gauss(0.0, 1.0)
    torch.random.default_generator.manual_seed(67)


@pytest.fixture(
    params=[np.random.MT19937, np.random.PCG64], ids=["MT19937", "PCG64"]
)
def ambient_seed_scope(request: pytest.FixtureRequest) -> Iterator[None]:
    """配置带缓存的外部生成器并在测试后恢复所有随机状态."""
    original = _cpu_rng_states()
    generator = np.random.get_bit_generator()
    try:
        _prime_cpu_rng(request.param(927))
        yield
    finally:
        np.random.set_bit_generator(generator)
        _restore_cpu_rng(original)


@pytest.mark.usefixtures("ambient_seed_scope")
@pytest.mark.parametrize(
    ("seed", "outcome"),
    [
        (0, "success"),
        (0, "error"),
        (698177577, "success"),
        (698177577, "error"),
        (4294967295, "success"),
        (4294967295, "error"),
        (-1, "invalid"),
    ],
)
def test_seed_scope_restores_after_operation(seed: int, outcome: str) -> None:
    """覆盖持久化成功、原始异常及种子设置失败后的三库状态."""
    before = _cpu_rng_states()
    expected_next = _draw_cpu_rng()
    _restore_cpu_rng(before)
    model = make_context()["predictor"]
    primary = RuntimeError("native persist failed")

    def persist(
        *, models: str, with_ancestors: bool, max_memory: float
    ) -> list[str]:
        np.testing.assert_equal(
            (models, with_ancestors, max_memory), ("best", True, 0.4)
        )
        np.testing.assert_equal(torch.initial_seed(), seed)
        _draw_cpu_rng()
        if outcome == "error":
            raise primary
        return ["native"]

    model.persist = Mock(side_effect=persist)
    model.model_names = Mock(return_value=["native"])
    model.model_best = "native"

    def prepare() -> dict:
        return processor.prepare_prediction(
            model,
            {"PERSIST_MAX_MEMORY": 0.4, "BASE_SEED": seed},
            {},
            CODES,
            source_contract=source_contract(),
        )

    if outcome == "invalid":
        with pytest.raises(ValueError, match=r"(?i)seed|non-negative"):
            prepare()
        model.persist.assert_not_called()
    elif outcome == "error":
        with pytest.raises(RuntimeError, match="persist failed") as caught:
            prepare()
        if caught.value is not primary:
            pytest.fail(f"Replaced persist exception: {caught.value!r}")
    else:
        result = prepare()
        if result["predict_proba_fn"] is not model.predict_proba:
            pytest.fail(f"Replaced native prediction function: {result!r}")
    if outcome != "invalid":
        model.persist.assert_called_once_with(
            models="best", with_ancestors=True, max_memory=0.4
        )
    _check_cpu_rng_states(before)
    np.testing.assert_equal(_draw_cpu_rng(), expected_next)


@pytest.mark.parametrize("phase", ["model", "before"])
def test_stage_failure_charges_elapsed_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    phase: str,
) -> None:
    """业务抛错累计已进入阶段的耗时. 进入前的同步失败保留零累计."""
    level, propagate = shared.logger.level, shared.logger.propagate

    def restore_logging() -> None:
        close_logging()
        shared.logger.setLevel(level)
        shared.logger.propagate = propagate

    request.addfinalizer(restore_logging)
    configure_logging(
        tmp_path / "timing.log",
        log_level=logging.INFO,
        traceback_delay_seconds=0,
        cuda_synchronize=phase == "before",
    )
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(time, "perf_counter", clock)
    monkeypatch.setattr(torch.cuda, "is_initialized", Mock(return_value=True))
    primary = OSError(f"failed in {phase}")

    def abort() -> None:
        clock.return_value = 12.5
        raise primary

    sync = Mock(side_effect=abort)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    frame = pd.DataFrame(np.ones((3, len(NAMES))), columns=NAMES)

    def fail(data: pd.DataFrame, *, as_multiclass: bool) -> pd.DataFrame:
        pd.testing.assert_frame_equal(data, frame)
        np.testing.assert_equal(as_multiclass, True)
        clock.return_value = 12.5
        raise primary

    context = make_context()
    native = context["predictor"].predict_proba
    native.side_effect = fail
    with pytest.raises(OSError, match=f"failed in {phase}") as caught:
        processor.predict_batch(frame, context, batch_index=1, batch_start=0)
    if caught.value is not primary:
        pytest.fail(f"Replaced {phase} failure: {caught.value!r}")
    np.testing.assert_equal(native.call_count, int(phase == "model"))
    np.testing.assert_equal(sync.call_count, int(phase == "before"))
    np.testing.assert_equal(
        context["metrics"]["wall_s"]["predict_proba"],
        2.5 if phase == "model" else 0.0,
    )
