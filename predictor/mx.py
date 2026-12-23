"""容器内 MX 设备枚举、UUID 隔离与张量预检."""

from collections.abc import Callable
import logging
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from typing import TypeVar

from autogluon.tabular.models.tabular_nn.torch.torch_network_modules import (
    EmbedNet,
)
import torch

logger = logging.getLogger(__name__)
PROBE_SUM = 30
T = TypeVar("T")


class WorkerFailure(RuntimeError):  # ruff: ignore[error-suffix-on-exception-name]
    """须终止整批推理的工作进程错误."""


class DeviceMismatch(WorkerFailure):  # pylint: disable=too-many-ancestors
    """学生网络未在工作进程已核实的设备前向."""


def _device_uuid(index: int) -> str:
    properties = torch.cuda.get_device_properties(index)
    raw = getattr(properties, "uuid", None)
    uuid = str(raw).strip() if raw is not None else ""
    if not uuid or uuid == "GPU-":
        message = "Device UUID unavailable"
        raise RuntimeError(message)
    return uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"


def visible_devices() -> list[tuple[int, str]]:
    """按容器运行时顺序枚举, 保留 UUID 无法读取的设备位置."""
    devices = []
    for index in range(torch.cuda.device_count()):
        try:
            uuid = _device_uuid(index)
        except Exception as error:  # pylint: disable=broad-exception-caught
            logger.warning(
                "Cannot read UUID for MX device %d: %s", index, error
            )
            uuid = ""
        devices.append((index, uuid))
    return devices


def device_env(uuid: str) -> dict[str, str]:
    """创建仅对目标 UUID 可见的子进程环境."""
    if not uuid.startswith("GPU-") or uuid == "GPU-":
        message = f"Invalid device UUID: {uuid!r}"
        raise ValueError(message)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = uuid
    env["MACA_VISIBLE_DEVICES"] = uuid
    return env


def verify_device(uuid: str) -> None:
    """校验唯一可见卡和完整 UUID, 并执行 float64 张量运算."""
    devices = visible_devices()
    if len(devices) != 1:
        message = (
            f"Expected exactly one visible MX device, found {len(devices)}"
        )
        raise RuntimeError(message)
    bound_uuid = devices[0][1]
    if not bound_uuid or bound_uuid != uuid:
        message = f"Device UUID mismatch: expected {uuid}, got {bound_uuid!r}"
        raise RuntimeError(message)
    values = torch.tensor([1, 2, 3, 4], dtype=torch.float64, device="cuda:0")
    total = values.square().sum()
    torch.cuda.synchronize("cuda:0")
    actual = total.item()
    if actual != PROBE_SUM:
        message = f"MX tensor probe expected {PROBE_SUM}, got {actual}"
        raise RuntimeError(message)


def probe(uuid: str) -> None:
    """在独立解释器导入 predictor 前设置双重 UUID 隔离并预检."""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-m", "predictor.worker", "--probe", uuid],
        env=device_env(uuid),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode:
        reason = result.stderr.strip() or result.stdout.strip()
        message = f"MX probe exited with code {result.returncode}: {reason}"
        raise RuntimeError(message)


def _check_candidate(
    index: int, uuid: str, check: Callable[[str], None]
) -> bool:
    if not uuid:
        logger.warning("Skipping MX device %d: UUID unavailable", index)
        return False
    try:
        check(uuid)
    except Exception as error:  # pylint: disable=broad-exception-caught
        logger.warning(
            "Skipping MX device %d (UUID %r): %s", index, uuid, error
        )
        return False
    return True


def select_devices(
    visible: list[tuple[int, str]],
    n_devices: int,
    check: Callable[[str], None],
) -> list[tuple[int, str]]:
    """先限制候选数再检查, 跳过失败卡且不补位."""
    if type(n_devices) is not int or n_devices == 0 or n_devices < -1:
        message = "n_devices must be -1 or a positive integer"
        raise ValueError(message)
    if n_devices > len(visible):
        message = (
            f"Requested {n_devices} MX devices, only {len(visible)} visible"
        )
        raise ValueError(message)
    candidates = visible if n_devices == -1 else visible[:n_devices]
    usable = [
        (index, uuid)
        for index, uuid in candidates
        if _check_candidate(index, uuid, check)
    ]
    if not usable:
        message = "No usable MX devices"
        raise RuntimeError(message)
    return usable


def is_unrecoverable_cuda_error(error: BaseException) -> bool:
    """判断错误是否代表不可恢复的 CUDA 执行故障."""
    oom = torch.cuda.OutOfMemoryError
    markers = (
        "cuda error|device-side assert|illegal memory access|"
        "cublas_status_execution_failed|cudnn_status_execution_failed"
    )
    fatal = isinstance(error, RuntimeError) and not isinstance(error, oom)
    return fatal and any(
        value in str(error).lower() for value in markers.split("|")
    )


def _verify_forward(module: EmbedNet, output: object, uuid: str) -> None:
    expected = torch.device("cuda:0")
    parameters = tuple(module.parameters())
    if not parameters or any(p.device != expected for p in parameters):
        devices = [str(p.device) for p in parameters]
        message = f"EmbedNet parameters on {devices}, expected cuda:0 ({uuid})"
        raise DeviceMismatch(message)
    if not isinstance(output, torch.Tensor) or output.device != expected:
        actual = getattr(output, "device", None)
        message = f"EmbedNet output on {actual}, expected cuda:0 ({uuid})"
        raise DeviceMismatch(message)


def checked_forward(state: dict, call: Callable[[], T]) -> T:
    """在首次有效的原生概率调用中观察实际网络及前向输出."""
    if state["verified"]:
        return call()
    observed = False
    uuid = state["uuid"]

    def observe(
        module: torch.nn.Module, _inputs: tuple, output: object
    ) -> None:
        nonlocal observed
        if isinstance(module, EmbedNet):
            _verify_forward(module, output, uuid)
            observed = True

    handle = torch.nn.modules.module.register_module_forward_hook(observe)
    primary: BaseException | None = None
    try:
        result = call()
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            handle.remove()
        except BaseException as error:  # pylint: disable=broad-exception-caught
            if primary is None:
                raise
            primary.add_note(f"Could not remove forward observer: {error}")
    if not observed:
        message = f"No EmbedNet forward observed on cuda:0 ({uuid})"
        raise DeviceMismatch(message)
    state["verified"] = True
    logger.info("MX forward verified: uuid=%s device=cuda:0", uuid)
    return result
