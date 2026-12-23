"""单卡预检和常驻推理工作进程, 以 UTF-8 JSON 行通信."""

# Reuse fixed startup and diagnostics interfaces in the same package.
# pylint: disable=protected-access

import argparse
from functools import partial
from io import TextIOWrapper
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import TextIO

import rasterio

from predictor import device as device_utils
from predictor import predict
from predictor import processor

logger = logging.getLogger(__name__)


def _route_logger(
    target: logging.Logger, handler: logging.Handler, level: int | str
) -> None:
    processor._restore.extend(
        [
            partial(target.setLevel, target.level),
            partial(setattr, target, "propagate", target.propagate),
        ]
    )
    for previous in target.handlers[:]:
        target.removeHandler(previous)
        processor._restore.append(partial(target.addHandler, previous))
    target.setLevel(level)
    target.propagate = False
    target.addHandler(handler)
    processor._restore.append(partial(target.removeHandler, handler))


def configure_stream(config: dict) -> None:
    """使用共享诊断配置, 将本工作进程日志仅写入 stderr."""
    processor.close_logging()
    level = config.get("LOG_LEVEL", processor.LOG_LEVEL)
    processor._diagnostic_options.update(
        log_level=level,
        cuda_synchronize=config.get(
            "CUDA_SYNCHRONIZE", processor.CUDA_SYNCHRONIZE
        ),
        traceback_delay_seconds=config.get(
            "TRACEBACK_DELAY_SECONDS", processor.TRACEBACK_DELAY_SECONDS
        ),
    )
    handler = logging.StreamHandler(sys.stderr)
    processor._owned_handlers.append(handler)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s pid=%(process)d "
            "thread=%(threadName)s %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )
    )
    _route_logger(processor.package_logger, handler, level)
    _route_logger(logging.getLogger("autogluon"), handler, logging.DEBUG)
    logger.info("Diagnostics: %s", processor._diagnostic_options)


def _initialize(message: dict, context: dict) -> None:
    if message.get("command") != "init":
        reason = "Expected init as the first worker command"
        raise device_utils.WorkerFailure(reason)
    config = message["config"]
    for key in ("MODEL_PATH", "INPUT_ROOT", "OUTPUT_ROOT"):
        config[key] = Path(config[key])
    configure_stream(config)
    context["stage"] = "device_binding"
    context["slot"] = slot = message["slot"]
    device_utils.verify_device(slot[1])
    context["default_cuda_stream"] = message.get("default_cuda_stream", False)
    context["forward_check"] = {"verified": False, "uuid": slot[1]}
    inputs = {
        "source_contract": message["source_contract"],
        "target_lulc": message["target_lulc"],
    }
    context["stage"] = "model_loading"
    path = config["MODEL_PATH"]
    context["predictor"], codes = predict._load_for_startup(
        path, inputs["source_contract"]
    )
    predict._setup_model(config, context, path, inputs, codes)
    context["stage"] = "model_identity"
    identity = predict.build_model_identity(path, context)
    context["model_identity"] = identity
    context["dataset_tags"].update(
        {key: identity[key] for key in ("package_id", "inference_id")}
    )


def _emit(events: TextIO, event: dict) -> None:
    events.write(json.dumps(event, ensure_ascii=False) + "\n")
    events.flush()


def _process(message: dict, context: dict) -> dict:
    source, dest = Path(message["source"]), Path(message["dest"])
    context["source"], context["stage"] = str(source), "tile"
    device, uuid, job = context["slot"]
    began = time.monotonic()
    record = message["record"]
    queued = record.get("queue_enqueued_monotonic", began)
    record.update(
        processing_started_monotonic=began,
        queue_wait_seconds=began - queued,
        device=device,
        uuid=uuid,
        job=job,
        pid=os.getpid(),
    )
    try:
        status, detail = predict.process_tile_with_record(
            source, dest, dict(context, overwrite=True), record=record
        )
    except Exception as error:  # pylint: disable=broad-exception-caught
        if processor.stops_inference(error):
            raise
        logger.exception("Tile failed: %s", source)
        status, detail = "failed", str(error)
    if (status, detail) == ("skipped", "no valid target pixels"):
        status = "empty"
    record.update(
        status=status,
        error=detail,
        processing_until_return_seconds=time.monotonic() - began,
    )
    return {
        "event": "result",
        "source": str(source),
        "year": message["year"],
        "status": status,
        "record": record,
    }


def _serve_tiles(commands: TextIO, events: TextIO, context: dict) -> None:
    with rasterio.Env():
        for line in commands:
            context.update(stage="command", source=None)
            message = json.loads(line)
            if message.get("command") == "stop":
                return
            if message.get("command") != "tile":
                reason = f"Unexpected worker command: {message.get('command')}"
                raise device_utils.WorkerFailure(reason)
            _emit(events, _process(message, context))
    context.update(stage="command", source=None)
    reason = "Worker command stream closed before stop"
    raise device_utils.WorkerFailure(reason)


def _fatal(events: TextIO, context: dict, error: BaseException) -> None:
    try:
        _emit(
            events,
            {
                "event": "fatal",
                "source": context.get("source"),
                "stage": context["stage"],
                "error": str(error),
            },
        )
    except Exception as output_error:  # pylint: disable=broad-exception-caught
        error.add_note(f"Could not send worker fatal event: {output_error}")


def _release(context: dict) -> list[BaseException]:
    errors: list[BaseException] = []
    if context.get("predictor") is not None:
        predict._attempt(context["predictor"].unpersist, errors)
    context.clear()
    predict._attempt(predict._empty_cuda_cache, errors)
    predict._attempt(processor.close_logging, errors)
    return errors


def _finish_session(
    events: TextIO, context: dict, primary: BaseException | None
) -> None:
    errors = _release(context)
    if primary is not None:
        for cleanup in errors:
            primary.add_note(f"Worker cleanup failed: {cleanup}")
        return
    failure = processor.select_failure(None, errors)
    if failure is not None:
        _fatal(events, {"stage": "cleanup"}, failure)
        raise failure


def serve(commands: TextIO, events: TextIO) -> None:
    """加载并复用模型, 执行整幅 TIFF 命令直至 stop 或致命错误."""
    context: dict = {"stage": "initialization", "source": None}
    primary = None
    try:
        _initialize(json.loads(commands.readline()), context)
        _emit(
            events,
            {
                "event": "ready",
                "pid": os.getpid(),
                "slot": context["slot"],
                "model_identity": context["model_identity"],
                "options": context["options"],
            },
        )
        _serve_tiles(commands, events, context)
    except BaseException as error:
        primary = error
        _fatal(events, context, error)
        raise
    finally:
        _finish_session(events, context, primary)


def _serve_cli() -> None:
    commands, events, diagnostics = sys.stdin, sys.stdout, sys.stderr
    for stream in (commands, events, diagnostics):
        if isinstance(stream, TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    sys.stdout = diagnostics
    try:
        serve(commands, events)
    finally:
        sys.stdout = events


def _exit_released_worker() -> None:
    """仅在会话正常清理完成后结束独立解释器, 避免 MX 退出阶段阻塞."""
    sys.stdout.flush()
    sys.stderr.write("Worker resources released\n")
    sys.stderr.flush()
    os._exit(0)


def main() -> None:
    """运行单卡预检或常驻工作进程."""
    parser = argparse.ArgumentParser(description="GPU prediction worker")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", metavar="UUID")
    mode.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.serve:
        _serve_cli()
        if __name__ == "__main__":
            _exit_released_worker()
    else:
        device_utils.verify_device(args.probe)


if __name__ == "__main__":
    main()
