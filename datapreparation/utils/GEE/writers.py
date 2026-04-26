# 本模块用于集中 step6 GEE 结果数据落盘。
# 核心流程：后台消费 chunk 结果队列，按输出 schema 校验并合并结果后写出 parquet。
# 参考文档：PyArrow parquet writer、Queue、Thread。
# 输入：主流程传入的输出目录、输出 schema、批量 flush 大小、progress 回调和 ChunkResult 兼容对象。
# 输出：parquet 结果文件；progress CSV 由主流程通过回调自行写入。
# 可配置参数：Step6BatchWriter 的 output_dir、output_schema 与 batch_flush_chunks。
# 注意：默认路径、progress 日志文件和主流程日志配置仍由 step6_fetch_GEE.py 管理。

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from collections.abc import Mapping
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Protocol

import pandas as pd

from .schema import (
    dataframe_to_arrow_ipc_bytes,
    normalize_output_schema,
    prepare_dataframe_for_output_schema,
    write_dataframe_to_parquet,
)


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


def compute_dataframe_sha1(
    df: pd.DataFrame,
    output_schema: Mapping[str, object] | None = None,
) -> str:
    """基于 DataFrame 当前内容计算稳定的 SHA1。"""

    hasher = hashlib.sha1()
    if output_schema is not None:
        hasher.update(dataframe_to_arrow_ipc_bytes(df, output_schema))
        return hasher.hexdigest()

    hasher.update(f"rows={len(df)};cols={len(df.columns)}".encode("utf-8"))
    hasher.update(b"\x00")

    for column_name, dtype in zip(df.columns, df.dtypes.astype(str), strict=False):
        hasher.update(str(column_name).encode("utf-8"))
        hasher.update(b"\x1f")
        hasher.update(str(dtype).encode("utf-8"))
        hasher.update(b"\x1e")

    row_hashes = pd.util.hash_pandas_object(df, index=False, categorize=False)
    hasher.update(row_hashes.to_numpy(dtype="uint64", copy=False).tobytes())
    return hasher.hexdigest()


def build_output_file_path(
    output_dir: Path,
    df: pd.DataFrame,
    output_schema: Mapping[str, object] | None = None,
) -> Path:
    """为即将写出的 DataFrame 构造基于内容哈希的 parquet 路径。"""

    return output_dir / f"{compute_dataframe_sha1(df, output_schema)}.parquet"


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
                output_file_path = build_output_file_path(
                    self.output_dir,
                    batch_df,
                    self.output_schema,
                )
                if not output_file_path.exists() or output_file_path.stat().st_size == 0:
                    write_dataframe_to_parquet(
                        batch_df,
                        output_file_path,
                        self.output_schema,
                    )
                    logging.info(
                        "flush 成功: file=%s, chunk=%s, rows=%s",
                        output_file_path.name,
                        len(buffered_chunks),
                        buffered_rows,
                    )
                else:
                    logging.info(
                        "flush 复用已存在文件: file=%s, chunk=%s, rows=%s",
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
