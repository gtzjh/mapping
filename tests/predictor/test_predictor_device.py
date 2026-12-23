"""容器可见设备、UUID 和隔离预检测试."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import call
from unittest.mock import Mock

from autogluon.tabular.models.tabular_nn.torch.torch_network_modules import (
    EmbedNet,
)
import numpy as np
import pytest
from test_predictor_core import make_context
from test_predictor_core import make_window
import torch

from predictor import device as device_utils
from predictor import processor
from predictor import worker


def test_visible_devices_keeps_container_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """仅从运行时读取容器序号, 保留不可读取 UUID 的位置."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,3,0,1")
    monkeypatch.setenv("MACA_VISIBLE_DEVICES", "3,6,0,1")
    count = Mock(return_value=4)
    properties = Mock(
        side_effect=[
            SimpleNamespace(uuid="B"),
            RuntimeError("cannot read UUID"),
            SimpleNamespace(uuid="GPU-C"),
            SimpleNamespace(uuid=None),
        ]
    )
    monkeypatch.setattr(torch.cuda, "device_count", count)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)

    devices = device_utils.visible_devices()
    np.testing.assert_equal([index for index, _ in devices], list(range(4)))
    np.testing.assert_equal(devices[0], (0, "GPU-B"))
    np.testing.assert_equal(devices[2], (2, "GPU-C"))
    np.testing.assert_equal(bool(devices[1][1]), False)
    np.testing.assert_equal(bool(devices[3][1]), False)
    count.assert_called_once_with()
    np.testing.assert_equal(properties.call_count, 4)
    properties.assert_has_calls([call(i) for i in range(4)])
    np.testing.assert_equal(os.environ["CUDA_VISIBLE_DEVICES"], "6,3,0,1")
    np.testing.assert_equal(os.environ["MACA_VISIBLE_DEVICES"], "3,6,0,1")


def test_mixed_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    """父级两种环境约束不受子进程绑定影响, 并拒绝错误 UUID."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,3")
    monkeypatch.setenv("MACA_VISIBLE_DEVICES", "3,6")
    env = device_utils.device_env("GPU-B")
    np.testing.assert_equal(
        [env[key] for key in ("CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES")],
        ["GPU-B"] * 2,
    )
    np.testing.assert_equal(os.environ["CUDA_VISIBLE_DEVICES"], "6,3")
    np.testing.assert_equal(os.environ["MACA_VISIBLE_DEVICES"], "3,6")
    monkeypatch.setattr(
        device_utils, "visible_devices", lambda: [(0, "GPU-A")]
    )
    tensor = Mock()
    monkeypatch.setattr(torch, "tensor", tensor)
    with pytest.raises(RuntimeError, match="UUID"):
        device_utils.verify_device("GPU-B")
    tensor.assert_not_called()


@pytest.mark.parametrize("devices", [[], [(0, "GPU-B"), (1, "GPU-A")]])
def test_verify_requires_single_device(
    monkeypatch: pytest.MonkeyPatch, devices: list[tuple[int, str]]
) -> None:
    """即使目标 UUID 正确, 零卡或多卡的预检也失败."""
    monkeypatch.setattr(device_utils, "visible_devices", lambda: devices)
    tensor = Mock()
    monkeypatch.setattr(torch, "tensor", tensor)
    with pytest.raises(RuntimeError, match="one"):
        device_utils.verify_device("GPU-B")
    tensor.assert_not_called()


def test_verify_device_executes_float64_and_synchronizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """正确绑定后在 cuda:0 实际计算平方和并同步."""
    monkeypatch.setattr(
        device_utils, "visible_devices", lambda: [(0, "GPU-B")]
    )
    tensor = Mock(return_value=torch.tensor([1, 2, 3, 4], dtype=torch.float64))
    synchronize = Mock()
    monkeypatch.setattr(torch, "tensor", tensor)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    device_utils.verify_device("GPU-B")
    tensor.assert_called_once_with(
        [1, 2, 3, 4], dtype=torch.float64, device="cuda:0"
    )
    synchronize.assert_called_once()
    tensor.return_value = torch.zeros(4, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="30"):
        device_utils.verify_device("GPU-B")


def test_probe_launches_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    """独立 Python 解释器在导入 worker 前继承两个 UUID 变量."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,3")
    monkeypatch.setenv("MACA_VISIBLE_DEVICES", "3,6")
    run = Mock(
        return_value=SimpleNamespace(returncode=0, stderr="", stdout="")
    )
    monkeypatch.setattr(device_utils.subprocess, "run", run)
    device_utils.probe("GPU-B")
    run.assert_called_once()
    np.testing.assert_equal(
        run.call_args.args[0],
        [sys.executable, "-m", "predictor.worker", "--probe", "GPU-B"],
    )
    env = run.call_args.kwargs["env"]
    np.testing.assert_equal(env["CUDA_VISIBLE_DEVICES"], "GPU-B")
    np.testing.assert_equal(env["MACA_VISIBLE_DEVICES"], "GPU-B")
    np.testing.assert_equal(os.environ["CUDA_VISIBLE_DEVICES"], "6,3")
    np.testing.assert_equal(os.environ["MACA_VISIBLE_DEVICES"], "3,6")


@pytest.mark.parametrize("exit_code", [-9, 17])
def test_probe_rejects_failed_process(
    monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    """传播预检进程退出码及原始错误信息."""
    run = Mock(
        return_value=SimpleNamespace(
            returncode=exit_code, stderr="device offline", stdout=""
        )
    )
    monkeypatch.setattr(device_utils.subprocess, "run", run)
    with pytest.raises(
        RuntimeError,
        match=f"Device probe exited with code {exit_code}: device offline",
    ):
        device_utils.probe("GPU-B")


def test_probe_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker CLI 真实入口调用单卡检查."""
    verify = Mock()
    monkeypatch.setattr(device_utils, "verify_device", verify)
    monkeypatch.setattr(sys, "argv", ["worker", "--probe", "GPU-B"])
    worker.main()
    verify.assert_called_once_with("GPU-B")


def test_select_without_replacement(caplog: pytest.LogCaptureFixture) -> None:
    """指定数量先截取候选, 失败后保留原顺序且不补位."""
    devices = list(enumerate(["GPU-A", "GPU-B", "GPU-C", "GPU-D", "GPU-E"]))
    check = Mock(side_effect=[None, RuntimeError("offline"), None, None])
    np.testing.assert_equal(
        device_utils.select_devices(devices, 4, check),
        [devices[i] for i in (0, 2, 3)],
    )
    np.testing.assert_equal(check.call_count, 4)
    check.assert_has_calls([call(d[1]) for d in devices[:4]])
    warning = caplog.text
    np.testing.assert_equal(
        all(part in warning for part in ("1", "GPU-B", "offline")), True
    )
    with pytest.raises(ValueError, match="visible"):
        device_utils.select_devices(devices[:3], 4, check)
    np.testing.assert_equal(check.call_count, 4)

    auto = Mock(side_effect=[None, RuntimeError("offline"), None, None, None])
    np.testing.assert_equal(
        device_utils.select_devices(devices, -1, auto),
        devices[:1] + devices[2:],
    )
    np.testing.assert_equal(auto.call_count, 5)
    auto.assert_has_calls([call(d[1]) for d in devices])
    with pytest.raises(RuntimeError, match="No usable"):
        device_utils.select_devices(
            devices, -1, Mock(side_effect=RuntimeError("offline"))
        )


def test_select_missing_uuid_still_consumes_candidate(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """无法读取 UUID 的位置不触发检查, 也不会用后面的卡补足."""
    devices = [(0, "GPU-A"), (1, ""), (2, "GPU-C")]
    check = Mock()
    np.testing.assert_equal(
        device_utils.select_devices(devices, 2, check), devices[:1]
    )
    check.assert_called_once_with("GPU-A")
    np.testing.assert_equal(
        all(part in caplog.text for part in ("1", "UUID")), True
    )


def test_select_no_visible_device() -> None:
    """有输入但容器无可见设备时明确失败, 不进行预检."""
    check = Mock()
    with pytest.raises(RuntimeError, match="No usable"):
        device_utils.select_devices([], -1, check)
    check.assert_not_called()


def _forward_context(
    monkeypatch: pytest.MonkeyPatch,
    *,
    parameter_device: str = "cuda:0",
    output_device: str = "cuda:0",
    observed: bool = True,
) -> tuple[dict, Mock, Mock]:
    context = make_context()
    context["batch_size"] = 64
    context["forward_check"] = {"verified": False, "uuid": "GPU-B"}
    register = Mock()
    handle = register.return_value
    monkeypatch.setattr(
        torch.nn.modules.module, "register_module_forward_hook", register
    )
    network = Mock(spec=EmbedNet)
    parameter = Mock(spec=torch.Tensor, device=torch.device(parameter_device))
    network.parameters.side_effect = lambda: iter([parameter])
    output = Mock(spec=torch.Tensor, device=torch.device(output_device))
    predict = context["predictor"].predict_proba
    native = predict.side_effect

    def forward(data: object, *, as_multiclass: bool) -> object:
        if register.call_args is not None and not handle.remove.called:
            hook = register.call_args.args[0]
            hook(torch.nn.Identity(), (), torch.ones(1))
            if observed:
                hook(network, (), output)
        return native(data, as_multiclass=as_multiclass)

    predict.side_effect = forward
    return context, register, handle


def test_empty_then_two_valid_windows(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """空窗不探测设备, 首次真实预测验证一次且不额外预测."""
    context, register, handle = _forward_context(monkeypatch)
    with caplog.at_level("INFO", logger=device_utils.__name__):
        processor.run_window(make_window("empty"), context.copy())
        register.assert_not_called()
        processor.run_window(make_window(), context.copy())
        processor.run_window(make_window(), context.copy())
    np.testing.assert_equal(context["predictor"].predict_proba.call_count, 2)
    np.testing.assert_equal(context["forward_check"]["verified"], True)
    register.assert_called_once()
    handle.remove.assert_called_once()
    messages = [record.message for record in caplog.records]
    np.testing.assert_equal(
        [message for message in messages if "GPU-B" in message],
        ["Device forward verified: uuid=GPU-B device=cuda:0"],
    )


@pytest.mark.parametrize(
    ("parameter_device", "output_device", "observed"),
    [
        ("cpu", "cuda:0", True),
        ("cuda:0", "cpu", True),
        ("cuda:1", "cuda:0", True),
        ("cuda:0", "cuda:1", True),
        ("cuda:0", "cuda:0", False),
    ],
)
def test_invalid_forward(
    monkeypatch: pytest.MonkeyPatch,
    parameter_device: str,
    output_device: str,
    observed: bool,
) -> None:
    """参数、输出错卡或无有效网络证据都终止推理."""
    context, register, handle = _forward_context(
        monkeypatch,
        parameter_device=parameter_device,
        output_device=output_device,
        observed=observed,
    )
    with pytest.raises(device_utils.DeviceMismatch) as caught:
        processor.run_window(make_window(), context)
    np.testing.assert_equal(processor.stops_inference(caught.value), True)
    np.testing.assert_equal(context["forward_check"]["verified"], False)
    np.testing.assert_equal(context["predictor"].predict_proba.call_count, 1)
    register.assert_called_once()
    handle.remove.assert_called_once()


def test_forward_native_failure_preserves_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """原生概率调用抛出的首因不被未验证设备的错误覆盖."""
    context, register, handle = _forward_context(monkeypatch)
    primary = RuntimeError("native model failure")
    predict = context["predictor"].predict_proba
    native = predict.side_effect

    def fail(data: object, *, as_multiclass: bool) -> object:
        native(data, as_multiclass=as_multiclass)
        raise primary

    predict.side_effect = fail
    with pytest.raises(RuntimeError, match="native model failure") as caught:
        processor.run_window(make_window(), context)
    np.testing.assert_equal(caught.value is primary, True)
    np.testing.assert_equal(context["forward_check"]["verified"], False)
    register.assert_called_once()
    handle.remove.assert_called_once()
    register.reset_mock()
    handle.remove.reset_mock()
    predict.side_effect = native
    processor.run_window(make_window(), context)
    np.testing.assert_equal(context["forward_check"]["verified"], True)
    register.assert_called_once()
    handle.remove.assert_called_once()
