# 本模块用于集中 step6 GEE 结果数据落盘。
# 核心流程：后台消费 chunk 结果队列，按输出 schema 校验并合并结果后先写出临时 parquet，
#          再按实际文件字节计算 SHA256，并用 hash 命名最终 parquet。
# 参考文档：PyArrow parquet writer、hashlib、Queue、Thread。
# 输入：主流程传入的输出目录、输出 schema、批量 flush 大小、progress 回调和 ChunkResult 兼容对象。
# 输出：以文件字节 SHA256 命名的 parquet 结果文件；progress CSV 由主流程通过回调自行写入。
# 可配置参数：Step6BatchWriter 的 output_dir、output_schema 与 batch_flush_chunks；
#            本模块内的 FILE_HASH_CHUNK_BYTES 控制文件 hash 的流式读取块大小。
# 注意：默认路径、progress 日志文件和主流程日志配置仍由 step6_fetch_GEE.py 管理。

from __future__ import annotations

import hashlib
import logging
import uuid
from collections.abc import Callable
from collections.abc import Mapping
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Protocol

import pandas as pd

from .schema import (
    normalize_output_schema,
    parquet_schema_matches,
    prepare_dataframe_for_output_schema,
    write_dataframe_to_parquet,
)


# 计算输出文件 SHA256 时每次读取的字节数，默认 1 MiB。
FILE_HASH_CHUNK_BYTES = 1024 * 1024

# 临时 parquet 文件名格式，隐藏文件避免被正常 parquet glob 误读。
TEMP_PARQUET_PREFIX = ".step6-"
TEMP_PARQUET_SUFFIX = ".parquet.tmp"

# 最终 parquet 文件扩展名。
PARQUET_SUFFIX = ".parquet"


class ChunkResultLike(Protocol):
    """Step6BatchWriter 需要的 chunk 结果最小接口。"""

    chunk_id: str
    year: int
    num_points: int
    result_df: pd.DataFrame | None
    error_message: str


ProgressCallback = Callable[
    [str, int, int, str, str, str],
    None,
]


def compute_file_sha256(
    file_path: Path,
    chunk_size: int = FILE_HASH_CHUNK_BYTES,
) -> str:
    """基于文件实际字节计算 SHA256。"""
    assert chunk_size > 0, f"chunk_size 必须为正整数: {chunk_size}"
    hasher = hashlib.sha256()
    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_temporary_parquet_path(output_dir: Path) -> Path:
    """构造同目录临时 parquet 路径。"""
    return output_dir / f"{TEMP_PARQUET_PREFIX}{uuid.uuid4().hex}{TEMP_PARQUET_SUFFIX}"


def build_hashed_parquet_path(output_dir: Path, file_hash: str) -> Path:
    """基于文件 hash 构造最终 parquet 路径。"""
    normalized_hash = file_hash.strip().lower()
    assert normalized_hash, "file_hash 不能为空"
    return output_dir / f"{normalized_hash}{PARQUET_SUFFIX}"


def _validate_hashed_parquet_file(
    output_path: Path,
    expected_hash: str,
    output_schema: Mapping[str, object],
) -> None:
    """校验 hash 命名 parquet 文件的字节 hash 与 schema。"""
    actual_hash = compute_file_sha256(output_path)
    if actual_hash != expected_hash:
        raise ValueError(
            "parquet 文件名 hash 与实际文件 SHA256 不一致: "
            f"file={output_path}, expected={expected_hash}, actual={actual_hash}"
        )
    if not parquet_schema_matches(output_path, output_schema):
        raise ValueError(f"parquet 文件 schema 与 OUTPUT_SCHEMA 不一致: {output_path}")


def write_dataframe_to_hashed_parquet(
    df: pd.DataFrame,
    output_dir: Path,
    output_schema: Mapping[str, object],
) -> Path:
    """先写临时 parquet，再按实际文件字节 SHA256 命名最终文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_path = build_temporary_parquet_path(output_dir)

    try:
        # 先写临时文件，避免未完成 parquet 暴露为正式输出。
        write_dataframe_to_parquet(df, temp_path, output_schema)
        file_hash = compute_file_sha256(temp_path)
        output_path = build_hashed_parquet_path(output_dir, file_hash)

        # 同 hash 文件已存在时，验证字节 hash 和 schema 后复用。
        if output_path.exists():
            _validate_hashed_parquet_file(output_path, file_hash, output_schema)
            temp_path.unlink()
            return output_path

        # 同目录切换为最终路径，随后校验最终文件。
        temp_path.replace(output_path)
        _validate_hashed_parquet_file(output_path, file_hash, output_schema)
        return output_path
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise


class Step6BatchWriter:
    """管理 step6 结果批量 parquet 落盘。"""

    def __init__(
        self,
        *,
        output_dir: Path,
        output_schema: dict[str, str],
        batch_flush_chunks: int,
        progress_callback: ProgressCallback,
    ) -> None:
        self.output_dir = output_dir
        self.output_schema = normalize_output_schema(output_schema)
        self.batch_flush_chunks = batch_flush_chunks
        self.progress_callback = progress_callback
        self._result_queue: Queue[ChunkResultLike] = Queue()
        self._writer_stop_event = Event()
        self._batch_thread: Thread | None = None

    def initialize_output_dir(self) -> None:
        """初始化 parquet 输出目录。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def start(self, stats: dict[str, int], stats_lock: Lock) -> None:
        """启动结果批量写入后台线程。"""
        if self._batch_thread is not None:
            raise RuntimeError("Step6BatchWriter 已启动，不能重复 start")

        self.initialize_output_dir()
        self._writer_stop_event.clear()
        self._batch_thread = Thread(
            target=self._batch_writer_worker,
            args=(stats, stats_lock),
            name="step6-batch-writer",
        )
        self._batch_thread.start()

    def submit_result(self, chunk_result: ChunkResultLike) -> None:
        """提交一个已处理 chunk，等待后台批量写出。"""
        self._result_queue.put(chunk_result)

    def close(self) -> None:
        """等待后台 parquet 写入完成并关闭 writer。"""
        if self._batch_thread is None:
            return

        self._result_queue.join()
        self._writer_stop_event.set()
        self._batch_thread.join()
        self._batch_thread = None

    def _append_progress_row(
        self,
        *,
        chunk_id: str,
        year: int,
        num_points: int,
        status: str,
        error_message: str,
        output_file: str,
    ) -> None:
        self.progress_callback(
            chunk_id,
            year,
            num_points,
            status,
            error_message,
            output_file,
        )

    def _prepare_result_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """按 writer 输出 schema 校验并重排 chunk 结果。"""
        return prepare_dataframe_for_output_schema(df, self.output_schema)

    def _batch_writer_worker(self, stats: dict[str, int], stats_lock: Lock) -> None:
        """消费结果队列，并在累计到固定 chunk 数后批量写入 parquet。"""

        buffered_chunks: list[ChunkResultLike] = []
        buffered_frames: list[pd.DataFrame] = []
        buffered_rows = 0

        def flush_buffer() -> None:
            nonlocal buffered_rows, buffered_chunks, buffered_frames
            if not buffered_chunks:
                return

            output_file_path = self.output_dir / "uncomputed.parquet"
            try:
                batch_df = pd.concat(buffered_frames, ignore_index=True)
                output_file_path = write_dataframe_to_hashed_parquet(
                    batch_df,
                    self.output_dir,
                    self.output_schema,
                )
                logging.info(
                    "flush 成功: file=%s, chunk=%s, rows=%s",
                    output_file_path.name,
                    len(buffered_chunks),
                    buffered_rows,
                )
                output_file = str(output_file_path)
                for chunk_result in buffered_chunks:
                    self._append_progress_row(
                        chunk_id=chunk_result.chunk_id,
                        year=chunk_result.year,
                        num_points=chunk_result.num_points,
                        status="completed",
                        error_message="",
                        output_file=output_file,
                    )
                with stats_lock:
                    stats["completed"] += len(buffered_chunks)
            except Exception as exc:
                error_message = f"{type(exc).__name__}: {exc}"
                logging.warning(
                    "flush 失败: file=%s, chunk=%s, rows=%s, error=%s",
                    output_file_path.name,
                    len(buffered_chunks),
                    buffered_rows,
                    error_message,
                )
                for chunk_result in buffered_chunks:
                    self._append_progress_row(
                        chunk_id=chunk_result.chunk_id,
                        year=chunk_result.year,
                        num_points=chunk_result.num_points,
                        status="failed",
                        error_message=error_message,
                        output_file="",
                    )
                with stats_lock:
                    stats["failed"] += len(buffered_chunks)
            finally:
                buffered_chunks = []
                buffered_frames = []
                buffered_rows = 0

        while not self._writer_stop_event.is_set() or not self._result_queue.empty():
            try:
                chunk_result = self._result_queue.get(timeout=1.0)
            except Empty:
                continue
            try:
                if chunk_result.result_df is None:
                    error_message = (
                        chunk_result.error_message
                        or "Chunk result is empty; expected a complete sampled dataframe"
                    )
                    self._append_progress_row(
                        chunk_id=chunk_result.chunk_id,
                        year=chunk_result.year,
                        num_points=chunk_result.num_points,
                        status="failed",
                        error_message=error_message,
                        output_file="",
                    )
                    with stats_lock:
                        stats["failed"] += 1
                    logging.warning(
                        "chunk=%s 返回空结果，按失败处理，错误=%s",
                        chunk_result.chunk_id,
                        error_message,
                    )
                    continue

                prepared_df = self._prepare_result_dataframe(chunk_result.result_df)
                buffered_chunks.append(chunk_result)
                buffered_frames.append(prepared_df)
                buffered_rows += len(prepared_df)
                if len(buffered_chunks) >= self.batch_flush_chunks:
                    flush_buffer()
            except Exception as exc:
                error_message = f"{type(exc).__name__}: {exc}"
                self._append_progress_row(
                    chunk_id=chunk_result.chunk_id,
                    year=chunk_result.year,
                    num_points=chunk_result.num_points,
                    status="failed",
                    error_message=error_message,
                    output_file="",
                )
                with stats_lock:
                    stats["failed"] += 1
                logging.warning(
                    "chunk=%s schema 校验失败，按失败处理，错误=%s",
                    chunk_result.chunk_id,
                    error_message,
                )
            finally:
                self._result_queue.task_done()

        flush_buffer()
