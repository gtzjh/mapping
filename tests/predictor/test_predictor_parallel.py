"""并行配置、年度静态轮分及常驻工作进程会话测试."""

# Check the shared diagnostic state before and after worker cleanup.
# pylint: disable=protected-access

from collections.abc import Callable, Iterator
from copy import deepcopy
from io import StringIO
import json
import logging
import os
from pathlib import Path
from queue import Empty
from queue import Queue
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from threading import Event
from threading import Thread
from typing import IO
from unittest.mock import Mock

import numpy as np
import pytest
from test_predictor_core import CODES
from test_predictor_core import source_contract

from predictor import device as device_utils
from predictor import parallel
from predictor import predict as pipeline
from predictor import processor
from predictor import worker


@pytest.mark.parametrize(("n_devices", "n_jobs"), [(-1, 1), (1, 2), (8, 4)])
def test_valid_counts(n_devices: int, n_jobs: int) -> None:
    """自动及显式选卡均接受正整数进程数."""
    parallel.validate_counts(n_devices, n_jobs)


@pytest.mark.parametrize("bad", [False, True, 0, -2, 1.5, "2", None])
def test_invalid_device_count(bad: float | str | None) -> None:
    """设备数量仅接受 -1 或正整数."""
    with pytest.raises(ValueError, match="n-devices"):
        parallel.validate_counts(bad, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [False, True, 0, -1, -2, 1.5, "2", None])
def test_invalid_job_count(bad: float | str | None) -> None:
    """每卡进程数量仅接受正整数."""
    with pytest.raises(ValueError, match="n-jobs"):
        parallel.validate_counts(-1, bad)  # type: ignore[arg-type]


def test_card_first() -> None:
    """优先铺开各卡, 并以单年最多 TIFF 数限制槽位."""
    devices = list(enumerate("ABCDEFGH"))
    np.testing.assert_equal(
        parallel.worker_slots(devices, 4, 3),
        [(0, "A", 0), (1, "B", 0), (2, "C", 0)],
    )
    np.testing.assert_equal(
        parallel.worker_slots(devices[:2], 2, 5),
        [(0, "A", 0), (1, "B", 0), (0, "A", 1), (1, "B", 1)],
    )
    np.testing.assert_equal(
        parallel.worker_slots([(0, "A"), (2, "C")], 2, 3),
        [(0, "A", 0), (2, "C", 0), (0, "A", 1)],
    )


def test_empty_slots() -> None:
    """无 TIFF 或设备时返回空槽位."""
    np.testing.assert_equal(parallel.worker_slots([(0, "A")], 2, 0), [])
    np.testing.assert_equal(parallel.worker_slots([], 2, 3), [])


def test_partition() -> None:
    """根据原路径顺序轮分, 任务不可重复或遗漏."""
    tiles = list(map(Path, "EDCBA"))
    parts = parallel.partition(tiles, 4)
    np.testing.assert_equal(
        parts, [list(map(Path, g)) for g in ("AE", "B", "C", "D")]
    )
    np.testing.assert_equal(tiles, list(map(Path, "EDCBA")))


def test_partition_preserves_empty_shards() -> None:
    """年内图少于常驻槽位时, 保留空分片."""
    np.testing.assert_equal(
        parallel.partition([Path("B"), Path("A")], 4),
        [[Path("A")], [Path("B")], [], []],
    )
    np.testing.assert_equal(parallel.partition([], 3), [[], [], []])
    np.testing.assert_equal(parallel.partition([], 0), [])


def test_partition_rejects_unassigned_tiles() -> None:
    """存在输入时必须有槽位承接任务."""
    with pytest.raises(ValueError, match="workers"):
        parallel.partition([Path("A")], 0)


def _commands(messages: list[dict]) -> StringIO:
    return StringIO("".join(json.dumps(row) + "\n" for row in messages))


def _events(stream: StringIO) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


@pytest.fixture(name="session")
def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """用真实准备流程和替身模型构造两年的进程会话."""
    config = pipeline.default_config()
    config.update(
        INPUT_ROOT=tmp_path / "inputs",
        OUTPUT_ROOT=tmp_path / "outputs",
        MODEL_PATH=tmp_path / "model",
        CUDA_SYNCHRONIZE=True,
    )
    wire_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in config.items()
    }
    init = {
        "command": "init",
        "config": wire_config,
        "source_contract": source_contract(),
        "target_lulc": 2,
        "slot": [0, "GPU-A", 0],
    }
    tasks = []
    for year in (2023, 2024):
        relative = Path(str(year)) / "32N/tile.tif"
        source = str(config["INPUT_ROOT"] / relative)
        tasks.append(
            {
                "command": "tile",
                "year": year,
                "source": source,
                "dest": str(config["OUTPUT_ROOT"] / relative),
                "record": {"source": source, "valid_pixels": 0},
            }
        )
    model = Mock()
    model.persist.return_value = ["best"]
    model.model_names.return_value = ["best"]
    model.model_best = "best"
    load = Mock(return_value=(model, CODES))
    prepare = Mock(wraps=pipeline.prepare_prediction)
    runtime = Mock(return_value={"device": "cuda:0"})
    verify, release, process = Mock(), Mock(), Mock()
    identity = {"package_id": "model-id", "inference_id": "inference-id"}
    identity_builder = Mock(return_value=identity)
    monkeypatch.setattr(device_utils, "verify_device", verify)
    monkeypatch.setattr(pipeline, "_load_for_startup", load)
    monkeypatch.setattr(pipeline, "prepare_prediction", prepare)
    monkeypatch.setattr(pipeline, "build_model_identity", identity_builder)
    monkeypatch.setattr(processor, "prepare_runtime", runtime)
    monkeypatch.setattr(processor.torch, "set_num_threads", Mock())
    monkeypatch.setattr(pipeline, "_empty_cuda_cache", release)
    monkeypatch.setattr(pipeline, "process_tile_with_record", process)
    return {
        "init": init,
        "tiles": tasks,
        "config": config,
        "model": model,
        "load": load,
        "prepare": prepare,
        "runtime": runtime,
        "verify": verify,
        "release": release,
        "process": process,
        "identity": identity,
        "identity_builder": identity_builder,
    }


def _check_lifecycle(session: dict) -> None:
    session["verify"].assert_called_once_with("GPU-A")
    session["load"].assert_called_once()
    np.testing.assert_equal(
        session["load"].call_args.args[0], session["config"]["MODEL_PATH"]
    )
    session["prepare"].assert_called_once()
    session["runtime"].assert_called_once()
    session["identity_builder"].assert_called_once()
    session["model"].persist.assert_called_once()
    session["model"].unpersist.assert_called_once()
    session["release"].assert_called_once()
    np.testing.assert_equal(
        processor._diagnostic_options["cuda_synchronize"],
        processor.CUDA_SYNCHRONIZE,
    )


@pytest.mark.parametrize("first_status", ["written", "failed", "empty"])
def test_worker_reuses_model(
    session: dict, first_status: str, capsys: pytest.CaptureFixture
) -> None:
    """正常、失败及空图均继续处理次年, 复用准备后的同一模型."""
    seen: list[dict] = []
    config = session["config"]

    def process(
        source: Path, dest: Path, context: dict, *, record: dict
    ) -> tuple[str, str | None]:
        task = session["tiles"][len(seen)]
        np.testing.assert_equal(source, Path(task["source"]))
        np.testing.assert_equal(dest, Path(task["dest"]))
        np.testing.assert_equal(context["input_root"], config["INPUT_ROOT"])
        np.testing.assert_equal(context["output_root"], config["OUTPUT_ROOT"])
        np.testing.assert_equal(context["target_lulc"], 2)
        np.testing.assert_equal(
            processor._diagnostic_options["cuda_synchronize"], True
        )
        logging.getLogger("predictor.session_test").info("project worker log")
        logging.getLogger("autogluon.session_test").info("library worker log")
        np.testing.assert_equal(context["model_identity"], session["identity"])
        for key, value in session["identity"].items():
            np.testing.assert_equal(context["dataset_tags"][key], value)
        np.testing.assert_equal(context["predictor"] is session["model"], True)
        seen.append(context["forward_check"])
        status = first_status if len(seen) == 1 else "written"
        record["valid_pixels"] = 17 if status == "written" else 0
        return {
            "written": ("written", None),
            "failed": ("failed", "bad tile"),
            "empty": ("skipped", "no valid target pixels"),
        }[status]

    session["process"].side_effect = process
    events = StringIO()
    worker.serve(
        _commands([session["init"], *session["tiles"], {"command": "stop"}]),
        events,
    )
    replies = _events(events)
    np.testing.assert_equal(
        [row["event"] for row in replies], ["ready", "result", "result"]
    )
    ready, *results = replies
    np.testing.assert_equal(ready["pid"], os.getpid())
    np.testing.assert_equal(ready["slot"], session["init"]["slot"])
    np.testing.assert_equal(ready["model_identity"], session["identity"])
    np.testing.assert_equal(ready["options"]["torch_threads"], 4)
    np.testing.assert_equal([row["year"] for row in results], [2023, 2024])
    np.testing.assert_equal(
        [row["source"] for row in results],
        [task["source"] for task in session["tiles"]],
    )
    np.testing.assert_equal(
        [row["status"] for row in results], [first_status, "written"]
    )
    np.testing.assert_equal(
        [row["record"]["status"] for row in results], [first_status, "written"]
    )
    np.testing.assert_equal(results[1]["record"]["valid_pixels"], 17)
    np.testing.assert_equal(seen[0] is seen[1], True)
    np.testing.assert_equal(seen[0]["uuid"], "GPU-A")
    _check_lifecycle(session)
    np.testing.assert_equal((config["OUTPUT_ROOT"] / "log").exists(), False)
    stderr = capsys.readouterr().err
    np.testing.assert_equal("project worker log" in stderr, True)
    np.testing.assert_equal("library worker log" in stderr, True)


@pytest.mark.parametrize("shared", [False, True])
def test_worker_stream_policy_reaches_runtime(
    session: dict, shared: bool
) -> None:
    """会话内部流选项传递到真实准备流程, 并由 ready 回报."""
    config = deepcopy(session["config"])
    init = deepcopy(session["init"])
    expected = pipeline._run_options(config)
    if shared:
        init["default_cuda_stream"] = True
        expected["default_cuda_stream"] = True
    events = StringIO()
    worker.serve(_commands([init, {"command": "stop"}]), events)
    np.testing.assert_equal(session["runtime"].call_args.args[1], expected)
    ready = _events(events)
    np.testing.assert_equal([row["event"] for row in ready], ["ready"])
    np.testing.assert_equal(ready[0]["options"], expected)
    np.testing.assert_equal(ready[0]["model_identity"], session["identity"])
    np.testing.assert_equal(session["config"], config)
    _check_lifecycle(session)


def test_default_stream_keeps_model_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """改变流调度不改变模型和数值推理身份."""
    monkeypatch.setattr(processor.torch.cuda, "is_available", lambda: False)
    model = tmp_path / "model"
    model.mkdir()
    (model / "weights").write_bytes(b"sample model")
    options = pipeline._run_options(pipeline.default_config())
    context = {
        "source_contract": source_contract(),
        "target_lulc": 2,
        "window_size": 1024,
        "batch_size": 262144,
        "base_seed": 42,
        "seed_protocol": "sha256-v1",
        "class_codes": CODES,
        "options": options,
    }
    expected = pipeline.build_model_identity(model, context)
    shared = dict(context, options=options | {"default_cuda_stream": True})
    np.testing.assert_equal(
        pipeline.build_model_identity(model, shared), expected
    )


@pytest.mark.parametrize("stage", ["verify", "load", "process"])
def test_worker_fatal(session: dict, stage: str) -> None:
    """设备绑定、加载或致命设备故障发出首因后立即退出并释放资源."""
    primary = (
        "illegal memory access" if stage == "process" else f"{stage} failed"
    )
    session[stage].side_effect = RuntimeError(primary)
    if stage == "process":
        session["model"].unpersist.side_effect = RuntimeError(
            "CUDA error during cleanup"
        )
    events = StringIO()
    with pytest.raises(RuntimeError, match=primary) as caught:
        worker.serve(
            _commands(
                [session["init"], *session["tiles"], {"command": "stop"}]
            ),
            events,
        )
    replies = _events(events)
    expected = ["ready", "fatal"] if stage == "process" else ["fatal"]
    np.testing.assert_equal([row["event"] for row in replies], expected)
    fatal = replies[-1]
    np.testing.assert_equal(primary in fatal["error"], True)
    np.testing.assert_equal(bool(fatal["stage"]), True)
    if stage == "process":
        np.testing.assert_equal(fatal["source"], session["tiles"][0]["source"])
        session["process"].assert_called_once()
        session["model"].unpersist.assert_called_once()
        np.testing.assert_equal(
            "CUDA error during cleanup" in " ".join(caught.value.__notes__),
            True,
        )
    else:
        session["process"].assert_not_called()
        session["model"].persist.assert_not_called()
    if stage == "verify":
        session["load"].assert_not_called()
    session["release"].assert_called_once()


def test_worker_command_pipe_closed(session: dict) -> None:
    """意外 EOF 作为致命协议错误报告, 并释放已准备模型."""
    events = StringIO()
    with pytest.raises(device_utils.WorkerFailure, match="before stop"):
        worker.serve(_commands([session["init"]]), events)
    replies = _events(events)
    np.testing.assert_equal(
        [row["event"] for row in replies], ["ready", "fatal"]
    )
    np.testing.assert_equal(replies[-1]["stage"], "command")
    session["process"].assert_not_called()
    _check_lifecycle(session)


def test_worker_cuda_cleanup_failure(session: dict) -> None:
    """正常 stop 后的致命清理错误同样使会话失败."""
    session["model"].unpersist.side_effect = RuntimeError(
        "CUDA error during cleanup"
    )
    events = StringIO()
    with pytest.raises(RuntimeError, match="CUDA error during cleanup"):
        worker.serve(_commands([session["init"], {"command": "stop"}]), events)
    replies = _events(events)
    np.testing.assert_equal(
        [row["event"] for row in replies], ["ready", "fatal"]
    )
    np.testing.assert_equal(replies[-1]["stage"], "cleanup")
    _check_lifecycle(session)


def test_worker_main_reserves_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    """真实 CLI 的事件独占 stdout, 普通库输出转往 stderr."""
    commands = _commands([{"command": "stop"}])
    stdout, stderr = StringIO(), StringIO()

    def serve(source: StringIO, events: StringIO) -> None:
        np.testing.assert_equal(source is commands, True)
        sys.stdout.write("library console output\n")
        events.write('{"event":"ready"}\n')

    monkeypatch.setattr(worker, "serve", serve, raising=False)
    monkeypatch.setattr(sys, "argv", ["predictor.worker", "--serve"])
    monkeypatch.setattr(sys, "stdin", commands)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    worker.main()
    np.testing.assert_equal(_events(stdout), [{"event": "ready"}])
    np.testing.assert_equal(
        "library console output" in stderr.getvalue(), True
    )


CLEANUP_CLI = """
import atexit
import runpy
import sys
import time

from predictor import device as device_utils
from predictor import predict, processor

mode = sys.argv[1]
cuda_released = False

class StubModel:
    def unpersist(self):
        sys.stderr.write("release: model\\n")
        if mode == "cuda_error":
            raise RuntimeError("CUDA error during cleanup")
        if mode == "ordinary_error":
            raise RuntimeError("ordinary cleanup error")

def setup_model(config, context, path, inputs, codes):
    context.update(options={"torch_threads": 4}, dataset_tags={})

def release_cuda():
    global cuda_released
    sys.stderr.write("release: cuda cache\\n")
    cuda_released = True

close_logging = processor.close_logging
def release_logging():
    close_logging()
    if cuda_released:
        sys.stderr.write("release: logs")

def delay_interpreter_teardown():
    sys.stderr.write("\\ninterpreter teardown entered\\n")
    sys.stderr.flush()
    time.sleep(30)

device_utils.verify_device = lambda uuid: None
predict._load_for_startup = lambda path, contract: (StubModel(), {})
predict._setup_model = setup_model
predict.build_model_identity = lambda path, context: {
    "package_id": "model", "inference_id": "inference",
}
predict._empty_cuda_cache = release_cuda
processor.close_logging = release_logging
if mode == "delayed_exit":
    atexit.register(delay_interpreter_teardown)
sys.argv = ["predictor.worker", "--serve"]
runpy.run_module("predictor.worker", run_name="__main__")
"""


def _read_cli_ready(stream: IO[str]) -> dict:
    received: Queue[str] = Queue()
    reader = Thread(
        target=lambda: received.put(stream.readline()), daemon=True
    )
    reader.start()
    ready = received.get(timeout=30)
    reader.join(timeout=1)
    return json.loads(ready)


def _start_cli(process: subprocess.Popen[str], init: dict) -> dict:
    if process.stdin is None or process.stdout is None:
        pytest.fail("Expected worker command and event pipes")
    process.stdin.write(_commands([init]).getvalue())
    process.stdin.flush()
    ready = _read_cli_ready(process.stdout)
    np.testing.assert_equal(ready["event"], "ready")
    return ready


def _stop_cli(process: subprocess.Popen[str]) -> tuple[str, bool]:
    try:
        trailing, _ = process.communicate(
            _commands([{"command": "stop"}]).getvalue(), timeout=5
        )
    except subprocess.TimeoutExpired:
        process.kill()
        trailing, _ = process.communicate(timeout=5)
        return trailing, True
    return trailing, False


def _run_cleanup_cli(tmp_path: Path, mode: str) -> tuple[int, list[dict], str]:
    init = {
        "command": "init",
        "config": {
            "MODEL_PATH": "model",
            "INPUT_ROOT": "inputs",
            "OUTPUT_ROOT": "outputs",
        },
        "source_contract": source_contract(),
        "target_lulc": 2,
        "slot": [0, "GPU-A", 0],
    }
    diagnostics = tmp_path / "worker-stderr.log"
    with (
        diagnostics.open("w", encoding="utf-8") as stream,
        subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
            [sys.executable, "-c", CLEANUP_CLI, mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stream,
            encoding="utf-8",
            text=True,
        ) as process,
    ):
        try:
            ready = _start_cli(process, init)
            trailing, timed_out = _stop_cli(process)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        code = process.returncode
    log = diagnostics.read_text(encoding="utf-8", errors="replace")
    if timed_out:
        pytest.fail(f"Worker did not exit within 5s after stop:\n{log}")
    if code is None:
        pytest.fail("Expected worker exit code")
    return code, [ready, *_events(StringIO(trailing))], log


def _check_cli_release(log: str) -> None:
    markers = ("release: model", "release: cuda cache", "release: logs")
    positions = [log.index(marker) for marker in markers]
    np.testing.assert_equal(positions, sorted(positions))
    np.testing.assert_equal([log.count(marker) for marker in markers], [1] * 3)


def test_worker_cli_exits_after_release(tmp_path: Path) -> None:
    """完成明确释放及刷流后, 不受阻塞的解释器退出钩子影响."""
    code, events, log = _run_cleanup_cli(tmp_path, "delayed_exit")
    np.testing.assert_equal(code, 0)
    np.testing.assert_equal([event["event"] for event in events], ["ready"])
    _check_cli_release(log)
    np.testing.assert_equal("Worker resources released" in log, True)
    np.testing.assert_equal("interpreter teardown entered" in log, False)


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("cuda_error", "CUDA error during cleanup"),
        ("ordinary_error", "ordinary cleanup error"),
    ],
)
def test_worker_cli_cleanup_error_is_fatal(
    tmp_path: Path, mode: str, reason: str
) -> None:
    """明确释放失败仍发送原始错误, 且不能伪报正常退出."""
    code, events, log = _run_cleanup_cli(tmp_path, mode)
    np.testing.assert_equal(code != 0, True)
    np.testing.assert_equal(
        [event["event"] for event in events], ["ready", "fatal"]
    )
    np.testing.assert_equal(events[-1]["stage"], "cleanup")
    np.testing.assert_equal(events[-1]["error"], reason)
    _check_cli_release(log)
    np.testing.assert_equal("Worker resources released" in log, False)


FAKE_WORKER = """
import json
import os
import sys
import time

mode = sys.argv[1]
init = json.loads(sys.stdin.readline())
device, uuid, job = init["slot"]
if os.environ["CUDA_VISIBLE_DEVICES"] != uuid:
    raise RuntimeError("incorrect CUDA mask")
if os.environ["MACA_VISIBLE_DEVICES"] != uuid:
    raise RuntimeError("incorrect MACA mask")
identity = {"package_id": "model", "inference_id": "inference"}
options = {"torch_threads": 4}
if "default_cuda_stream" in init:
    options["default_cuda_stream"] = init["default_cuda_stream"]
if mode == "mismatch" and device == 1:
    identity["inference_id"] = "different"
if mode == "startup_failure" and device == 1:
    print(json.dumps({
        "event": "fatal", "stage": "model_loading",
        "error": "model load failed",
    }), flush=True)
    sys.exit(18)
print(json.dumps({
    "event": "ready", "pid": os.getpid(), "slot": init["slot"],
    "model_identity": identity, "options": options,
}), flush=True)
for line in sys.stdin:
    task = json.loads(line)
    if task["command"] == "stop":
        if mode == "cleanup_failure" and device == 0:
            print(json.dumps({
                "event": "fatal", "stage": "cleanup",
                "error": "worker cleanup failed",
            }), flush=True)
            sys.exit(19)
        break
    if mode == "flood":
        if device == 0:
            sys.stderr.write("x" * (2 * 1024 * 1024) + "\\n")
            sys.stderr.flush()
            sys.exit(17)
        continue
    status = "failed" if task["source"].endswith("A.tif") else "written"
    record = task["record"]
    record.update(status=status, device=device, uuid=uuid, job=job,
                  pid=os.getpid())
    result = {"event": "result", "source": task["source"],
              "year": task["year"], "status": status, "record": record}
    if mode == "unknown" and device == 0:
        result["source"] = "unknown.tif"
    if mode in ("unknown", "duplicate") and device == 1:
        time.sleep(0.25)
    sys.stderr.write("processed " + task["source"] + "\\n")
    print(json.dumps(result), flush=True)
    if mode == "duplicate" and device == 0:
        print(json.dumps(result), flush=True)
"""


@pytest.fixture(name="simulated_children")
def _simulated_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[str, int], dict]]:
    """执行真正的 Python 子进程, 用替身命令协议排除硬件依赖."""
    monkeypatch.setattr(
        device_utils,
        "visible_devices",
        Mock(return_value=[(0, "GPU-A"), (1, "GPU-B")]),
    )
    monkeypatch.setattr(device_utils, "probe", Mock())
    original = subprocess.Popen
    children: list[subprocess.Popen[str]] = []

    def worker_factory(mode: str, n_jobs: int) -> dict:
        def spawn(
            args: list[str],
            *,
            stdin: int,
            stdout: int,
            stderr: int,
            text: bool,
            encoding: str,
            errors: str,
            bufsize: int,
            env: dict,
        ) -> subprocess.Popen[str]:
            np.testing.assert_equal(args[-2:], ["predictor.worker", "--serve"])
            process = original(
                [sys.executable, "-u", "-c", FAKE_WORKER, mode],
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                text=text,
                encoding=encoding,
                errors=errors,
                bufsize=bufsize,
                env=env,
            )
            children.append(process)
            return process

        monkeypatch.setattr(subprocess, "Popen", spawn)
        config = pipeline.default_config()
        config.update(
            N_DEVICES=2,
            N_JOBS=n_jobs,
            MODEL_PATH=tmp_path / "my model",
            INPUT_ROOT=tmp_path / "inputs",
            OUTPUT_ROOT=tmp_path / "outputs",
        )
        return {
            "config": config,
            "inputs": {"source_contract": source_contract(), "target_lulc": 2},
            "children": children,
        }

    yield worker_factory
    for child in children:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def _tasks(year: int, tile_names: str) -> list[dict]:
    tasks = []
    for name in tile_names:
        source = str(Path(str(year), "32N", f"{name}.tif"))
        tasks.append(
            {
                "command": "tile",
                "year": year,
                "source": source,
                "dest": f"out/{source}",
                "record": {"source": source},
            }
        )
    return tasks


@pytest.mark.parametrize(
    ("n_devices", "n_jobs", "max_tiles", "shared"),
    [
        (1, 1, 4, False),
        (1, 2, 1, False),
        (1, 2, 2, True),
        (2, 1, 3, False),
        (2, 2, 2, False),
        (2, 2, 3, True),
        (8, 4, 3, False),
    ],
)
def test_pool_stream_policy_follows_actual_slots(
    simulated_children: Callable[[str, int], dict],
    monkeypatch: pytest.MonkeyPatch,
    n_devices: int,
    n_jobs: int,
    max_tiles: int,
    shared: bool,
) -> None:
    """只有实际存在同卡槽位才启用全池一致的默认流."""
    case = simulated_children("normal", n_jobs)
    config = case["config"]
    config["N_DEVICES"] = n_devices
    devices = [(index, f"GPU-{index}") for index in range(n_devices)]
    monkeypatch.setattr(
        device_utils, "visible_devices", Mock(return_value=devices)
    )
    config_before = deepcopy(config)
    send = Mock(wraps=parallel._send)
    monkeypatch.setattr(parallel, "_send", send)
    pool = parallel.start(config, case["inputs"], max_tiles)
    try:
        init = [call.args[2] for call in send.call_args_list]
    finally:
        parallel.close(pool)
    expected = {"torch_threads": 4}
    if shared:
        expected["default_cuda_stream"] = True
    np.testing.assert_equal(pool["options"], expected)
    np.testing.assert_equal(
        pool["summary"]["worker_count"],
        min(n_devices * n_jobs, max_tiles),
    )
    np.testing.assert_equal(
        pool["model_identity"]["inference_id"], "inference"
    )
    np.testing.assert_equal(len(init), pool["summary"]["worker_count"])
    for message in init:
        np.testing.assert_equal(message["command"], "init")
        np.testing.assert_equal(message["config"], config_before)
        np.testing.assert_equal("default_cuda_stream" in message, shared)
        if shared:
            np.testing.assert_equal(message["default_cuda_stream"], True)
    np.testing.assert_equal(config, config_before)
    np.testing.assert_equal(
        all(child.poll() == 0 for child in case["children"]), True
    )


def test_pool_partitions_and_reuses_workers(
    simulated_children: Callable[[str, int], dict],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """各年按路径固定轮分, 普通错误不阻止剩余任务或下一年."""
    case = simulated_children("normal", 2)
    caplog.set_level(logging.INFO, logger="predictor.parallel")
    pool = parallel.start(case["config"], case["inputs"], 5)
    try:
        first = list(parallel.run_batch(pool, _tasks(2023, "EDCBA")))
        second = list(parallel.run_batch(pool, _tasks(2024, "A")))
    finally:
        parallel.close(pool)
    np.testing.assert_equal(pool["summary"]["worker_count"], 4)
    np.testing.assert_equal(pool["summary"]["visible_devices"], 2)
    np.testing.assert_equal(pool["summary"]["usable_devices"], 2)
    np.testing.assert_equal(
        pool["model_identity"]["inference_id"], "inference"
    )
    slots = {
        Path(event["source"]).stem: (
            event["record"]["device"],
            event["record"]["job"],
        )
        for event in first
    }
    np.testing.assert_equal(
        slots,
        {"A": (0, 0), "E": (0, 0), "B": (1, 0), "C": (0, 1), "D": (1, 1)},
    )
    np.testing.assert_equal(len(first), 5)
    a = next(event for event in first if Path(event["source"]).stem == "A")
    np.testing.assert_equal(a["status"], "failed")
    np.testing.assert_equal(second[0]["record"]["pid"], a["record"]["pid"])
    np.testing.assert_equal(len(case["children"]), 4)
    np.testing.assert_equal(
        all(child.poll() is not None for child in case["children"]), True
    )
    np.testing.assert_equal(
        all(
            value in caplog.text
            for value in ("device=0", "job=0", "pid=", "processed")
        ),
        True,
    )


@pytest.mark.parametrize(
    ("mode", "reason"),
    [("mismatch", "identity"), ("startup_failure", "model load failed")],
)
def test_pool_start_failure_reaps(
    simulated_children: Callable[[str, int], dict], mode: str, reason: str
) -> None:
    """任何工作进程模型身份或启动出错时, 其余进程也须回收."""
    case = simulated_children(mode, 1)
    summary = parallel.empty_summary(case["config"])
    case["inputs"]["parallel_summary"] = summary
    with pytest.raises(device_utils.WorkerFailure, match=reason):
        parallel.start(case["config"], case["inputs"], 2)
    np.testing.assert_equal(len(case["children"]), 2)
    np.testing.assert_equal(summary["worker_count"], 2)
    np.testing.assert_equal(
        [row["pid"] for row in summary["workers"]],
        [child.pid for child in case["children"]],
    )
    np.testing.assert_equal(
        all(child.poll() is not None for child in case["children"]), True
    )


@pytest.mark.parametrize("mode", ["unknown", "duplicate"])
def test_pool_rejects_invalid_results(
    simulated_children: Callable[[str, int], dict], mode: str
) -> None:
    """未知及重复完成事件均须终止批次."""
    case = simulated_children(mode, 1)
    pool = parallel.start(case["config"], case["inputs"], 4)
    try:
        with pytest.raises(device_utils.WorkerFailure, match="result"):
            list(parallel.run_batch(pool, _tasks(2023, "ABCD")))
    finally:
        parallel.close(pool)
    np.testing.assert_equal(
        all(child.poll() is not None for child in case["children"]), True
    )


def test_worker_exit_during_log_flood(
    simulated_children: Callable[[str, int], dict],
) -> None:
    """排空 2 MiB stderr 并报告退出码, 整个过程限时 15 秒."""
    case = simulated_children("flood", 1)
    response: Queue[BaseException | None] = Queue()

    def execute() -> None:
        try:
            pool = parallel.start(case["config"], case["inputs"], 2)
            try:
                list(parallel.run_batch(pool, _tasks(2023, "AB")))
            finally:
                parallel.close(pool)
        except BaseException as error:  # pylint: disable=broad-exception-caught
            response.put(error)
        else:
            response.put(None)

    running = Thread(target=execute, daemon=True)
    running.start()
    error = response.get(timeout=15)
    np.testing.assert_equal(
        isinstance(error, device_utils.WorkerFailure), True
    )
    np.testing.assert_equal("17" in str(error), True)
    np.testing.assert_equal("device=0" in str(error), True)
    np.testing.assert_equal("pid=" in str(error), True)
    np.testing.assert_equal(
        all(child.poll() is not None for child in case["children"]), True
    )


def test_worker_exit_preserves_delayed_fatal_event() -> None:
    """进程退出后, 等待已写入管道但尚未入队的首因."""
    events: Queue = Queue()
    release = Event()

    def read_fatal() -> None:
        if release.wait(timeout=5):
            events.put(
                (
                    0,
                    {
                        "event": "fatal",
                        "stage": "inference",
                        "error": "original CUDA failure",
                    },
                )
            )

    def poll_exit() -> int:
        release.set()
        return 17

    process = Mock(pid=123, returncode=17)
    process.poll.side_effect = poll_exit
    running = Thread(target=read_fatal, daemon=True)
    pool: dict = {
        "workers": [parallel._Worker((0, "GPU-A", 0), process)],
        "events": events,
        "active": {0: {"source": "tile.tif"}},
    }
    running.start()
    try:
        with pytest.raises(
            device_utils.WorkerFailure, match="original CUDA failure"
        ):
            parallel._timed_event(pool)
    finally:
        release.set()
        running.join(timeout=5)
    np.testing.assert_equal(pool["failure"]["source"], "tile.tif")
    np.testing.assert_equal(pool["failure"]["worker"]["pid"], 123)


def test_worker_exit_without_pipe_event_is_bounded() -> None:
    """退出后管道未关闭时, 有界等待事件并保留退出码."""
    events = Mock(spec=Queue)
    events.get.side_effect = Empty
    process = Mock(pid=123, returncode=17)
    process.poll.return_value = 17
    pool = {
        "workers": [parallel._Worker((0, "GPU-A", 0), process)],
        "events": events,
        "active": {},
    }
    with pytest.raises(device_utils.WorkerFailure, match="exit code=17"):
        parallel._timed_event(pool)
    np.testing.assert_equal(events.get.call_count, 2)
    np.testing.assert_equal(
        all(call.kwargs["timeout"] > 0 for call in events.get.call_args_list),
        True,
    )


def test_pool_reports_cleanup_fatal(
    simulated_children: Callable[[str, int], dict],
) -> None:
    """正常结束时保留工作进程清理首因, 其余工作进程亦退出."""
    case = simulated_children("cleanup_failure", 1)
    pool = parallel.start(case["config"], case["inputs"], 2)
    with pytest.raises(
        device_utils.WorkerFailure, match="worker cleanup failed"
    ):
        parallel.close(pool)
    np.testing.assert_equal(
        all(child.poll() is not None for child in case["children"]), True
    )
    parallel.close(pool)
