"""临时诊断脚本：测量多进程 x 线程组合下的推理总吞吐，以及 Window 大小对读取与预处理的影响。

用途：为 predict.py 的 tile 并行改造确定 worker 数、每 worker 线程数、
``PREDICTION_BATCH_SIZE`` 与 ``READ_WINDOW_SIZE``；结论出来后删除本脚本；不写任何预测结果。
流程：记录 CPU（cpu_count、affinity、cgroup 配额）与内存 -> 从 TILE_PATH 收集
max(ROWS_PER_CALL) 行候选像元（复用 predict.py 的掩膜、反量化与 L2 归一化）并存为临时
.npy -> Stage A：对每个 (rows, workers, threads) 组合启动 workers 个 spawn 子进程，
各自加载并 persist 模型、预热、用 Barrier 同步后计时 REPEATS 次 predict_proba，报告
总吞吐（总行数 / 所有 worker 最早开始到最晚结束）、相对 BASELINE_CONFIG 的加速比、
每 worker 繁忙核数（CPU 时间/墙钟时间）、峰值内存与加载耗时，每组结束立即写日志，
最后按吞吐排序汇总 -> Stage B：每个 WINDOW_SIZES 在独立子进程中按该大小读取整张
TILE_PATH，只做候选掩膜、反量化与 L2 归一化，报告耗时与峰值内存。
输入：predict.py 配置对应的模型目录与 TILE_PATH；输出：终端与 LOG_PATH。
运行：从项目根目录 ``python model0/bench_parallel.py``；完成或报错后执行保活脚本，
手动中断（KeyboardInterrupt）直接退出。
注意：
1. 线程数通过父进程设置 THREAD_ENV_VARS 后由子进程继承，子进程内另调用
   torch.set_num_threads；日志中的繁忙核数用于确认限制是否生效。
2. 组合按 rows 升序、workers 升序运行，内存占用由低到高；某组失败（含 OOM kill）
   只记录错误并继续下一组，已完成的结果已写入日志。
3. 候选像元不足时循环重复已有行补足并告警。
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import resource
import time
import traceback
from pathlib import Path
from queue import Empty

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.windows import Window

import predict as p

TILE_PATH = Path(
    "LargeImages/masked/2024/29N/x3szuiiqonu8li08u-0000000000-0000008192.tif"
)  # 取样 tile，需含足够目标 LULC 像元。
LOG_PATH = Path("LargeImages/predictions/bench_parallel.log")  # 诊断日志文件。
SAMPLE_PATH = Path(
    "LargeImages/predictions/bench_parallel_sample.npy"
)  # 子进程共享的临时样本文件，结束后删除。
WORKER_THREAD_CONFIGS: tuple[tuple[int, int], ...] = (
    (1, 64),
    (2, 32),
    (4, 16),
    (8, 8),
    (16, 4),
    (1, 100),
    (2, 50),
    (4, 25),
    (8, 12),
)  # (worker 进程数, 每 worker 线程数) 组合。
BASELINE_CONFIG = (1, 64)  # 加速比基准组合，对应当前 predict.py 的单进程默认行为。
ROWS_PER_CALL: tuple[int, ...] = (
    262_144,
    1_048_576,
)  # 每个 worker 单次 predict_proba 的行数（PREDICTION_BATCH_SIZE 候选值）。
REPEATS = 2  # 每组重复计时次数，报告最快一轮。
WARMUP_SIZE = 1_000  # 预热行数，排除首次调用的惰性初始化开销。
WINDOW_SIZES: tuple[int, ...] = (1024, 8192)  # Stage B 对比的读取 Window 边长（像元）。
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)  # 限制子进程线程数的环境变量。
KEEPALIVE_MINUTES = 80  # 结束后保活脚本参数。

STAGE_A_FORMAT = (
    "STAGE_A rows=%-8d workers=%-2d threads=%-3d px/s=%9.0f speedup=%5.2f "
    "cores_mean=%5.1f cores_max=%5.1f max_rss=%6.1fGB load=%5.1fs torch_threads=%s"
)

logger = logging.getLogger("bench_parallel")


def configure_logging() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(message)s")
    for handler in (
        logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def read_cgroup_info() -> str:
    """读取 cgroup CPU 限制信息，若不可读返回 'n/a'。"""
    try:
        # 尝试 cgroup v2
        if Path("/sys/fs/cgroup/cpu.max").exists():
            with open("/sys/fs/cgroup/cpu.max") as f:
                return f.read().strip()
    except Exception:
        pass
    try:
        # 尝试 cgroup v1
        quota = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if quota.exists() and period.exists():
            with open(quota) as f:
                q = f.read().strip()
            with open(period) as f:
                p_val = f.read().strip()
            return f"quota_us={q} period_us={p_val}"
    except Exception:
        pass
    return "n/a"


def read_meminfo() -> tuple[int, int]:
    """返回 (MemTotal MB, MemAvailable MB) 或 (0, 0) 若失败。"""
    try:
        with open("/proc/meminfo") as f:
            lines = f.readlines()
        meminfo = {}
        for line in lines:
            if ":" in line:
                key, val = line.split(":")
                meminfo[key.strip()] = int(val.split()[0])
        return (
            meminfo.get("MemTotal", 0) // 1024,
            meminfo.get("MemAvailable", 0) // 1024,
        )
    except Exception:
        return 0, 0


def log_system_info() -> None:
    """记录系统硬件信息。"""
    cpu_count = os.cpu_count()
    affinity_count = len(os.sched_getaffinity(0))
    cgroup_info = read_cgroup_info()
    mem_total, mem_avail = read_meminfo()
    logger.info(
        "System: cpu_count=%s affinity=%d cgroup=%s mem=%dMB/%dMB",
        cpu_count,
        affinity_count,
        cgroup_info,
        mem_total,
        mem_avail,
    )


def load_sample(tile_path: Path, target_lulc: int, size: int) -> np.ndarray:
    """按原生 block 顺序收集前 size 个有效候选像元，预处理与 predict.py 一致。

    返回 float64 数组（与 predict.py 送入模型的 dtype 一致）；候选像元不足 size
    时循环重复已有行补足并告警（吞吐测试不关心行是否重复）。
    """
    chunks, count = [], 0
    with rasterio.open(tile_path) as source:
        for _, window in source.block_windows(1):
            values = source.read(window=window)
            aef = values[: p.AEF_BAND_COUNT]
            mask = p.candidate_pixel_mask(aef, values[p.AEF_BAND_COUNT], target_lulc)
            raw = aef.reshape(p.AEF_BAND_COUNT, -1)[:, np.flatnonzero(mask)].T
            features, valid = p.l2_normalize_rows(p.dequantize_aef(raw))
            chunks.append(features[valid])
            count += int(valid.sum())
            if count >= size:
                break
    if count == 0:
        raise ValueError(f"no candidate pixels in {tile_path}")
    sample = np.concatenate(chunks)
    if count < size:
        logger.warning(
            "Only %d candidate pixels available (requested %d); repeating rows",
            count,
            size,
        )
        sample = np.resize(sample, (size, sample.shape[1]))
    return sample[:size]


def max_rss_gb() -> float:
    """当前进程峰值常驻内存（GB）；Linux 上 ru_maxrss 单位为 KB。"""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def stage_a_worker(index, sample_path, rows, threads, barrier, queue) -> None:
    """Stage A 子进程：加载并驻留模型，预热后与其他 worker 同步开始，计时推理。

    结果或错误都通过 queue 返回；出错时 abort barrier，避免其他 worker 永久等待。
    """
    try:
        torch.set_num_threads(threads)
        started = time.perf_counter()
        model_dir = p.model_dir_for_config(
            p.MODE, p.TARGET_TAXON, p.SEED, p.MODEL_YEARS
        )
        predictor = p.load_predictor(model_dir)
        predictor.persist(
            models="best", with_ancestors=True, max_memory=p.PERSIST_MAX_MEMORY
        )
        data = pd.DataFrame(np.load(sample_path)[:rows], columns=p.AEF_BAND_NAMES)
        load_seconds = time.perf_counter() - started
        predictor.predict_proba(data.iloc[:WARMUP_SIZE], as_multiclass=True)
        barrier.wait()
        repeats = []
        for _ in range(REPEATS):
            # time.time() 可跨进程比较，用于计算所有 worker 的总墙钟跨度。
            wall, cpu = time.time(), time.process_time()
            predictor.predict_proba(data, as_multiclass=True)
            repeats.append((wall, time.time(), time.process_time() - cpu))
        queue.put(
            {
                "index": index,
                "load_seconds": load_seconds,
                "repeats": repeats,
                "rss_gb": max_rss_gb(),
                "torch_threads": torch.get_num_threads(),
            }
        )
    except Exception:
        barrier.abort()
        queue.put({"index": index, "error": traceback.format_exc()})


def stage_b_worker(window_size, target_lulc, queue) -> None:
    """Stage B 子进程：按 window_size 读取 TILE_PATH 并做候选掩膜、反量化与 L2 归一化。"""
    try:
        started, rows = time.perf_counter(), 0
        with rasterio.open(TILE_PATH) as source:
            for row_off in range(0, source.height, window_size):
                for col_off in range(0, source.width, window_size):
                    window = Window(
                        col_off,
                        row_off,
                        min(window_size, source.width - col_off),
                        min(window_size, source.height - row_off),
                    )
                    values = source.read(window=window)
                    aef = values[: p.AEF_BAND_COUNT]
                    mask = p.candidate_pixel_mask(
                        aef, values[p.AEF_BAND_COUNT], target_lulc
                    )
                    raw = aef.reshape(p.AEF_BAND_COUNT, -1)[:, np.flatnonzero(mask)].T
                    _, valid = p.l2_normalize_rows(p.dequantize_aef(raw))
                    rows += int(valid.sum())
        queue.put(
            {
                "rows": rows,
                "seconds": time.perf_counter() - started,
                "rss_gb": max_rss_gb(),
            }
        )
    except Exception:
        queue.put({"error": traceback.format_exc()})


def run_processes(ctx, target, args_list) -> list[dict] | None:
    """启动一组子进程并收集各自一条结果；任何子进程出错或异常退出时记录并返回 None。

    先轮询取结果再 join，避免 queue 中的大对象导致 join 死锁；子进程被 OOM kill
    等无结果退出时，终止其余子进程，不让父进程无限等待。
    """
    queue = ctx.Queue()
    processes = [ctx.Process(target=target, args=(*args, queue)) for args in args_list]
    for process in processes:
        process.start()
    results = []
    while len(results) < len(processes):
        try:
            results.append(queue.get(timeout=5))
        except Empty:
            if any(pr.exitcode not in (None, 0) for pr in processes):
                break
    for process in processes:
        if process.is_alive() and len(results) < len(processes):
            process.terminate()
        process.join()
    errors = [r["error"] for r in results if "error" in r]
    exitcodes = [pr.exitcode for pr in processes]
    if errors or len(results) < len(processes):
        logger.error("Subprocess failed: exitcodes=%s", exitcodes)
        for error in errors:
            logger.error("%s", error)
        return None
    return results


def stage_a(ctx, sample_path: Path) -> None:
    """Stage A：按内存从低到高依次测量各 (rows, workers, threads) 组合的总吞吐。"""
    baseline: dict[int, float] = {}  # rows -> 基准配置 (1, 64) 的吞吐
    summary = []
    for rows in sorted(ROWS_PER_CALL):
        for workers, threads in sorted(WORKER_THREAD_CONFIGS, key=lambda c: c[0]):
            # 线程环境变量须在子进程启动前设置，由 spawn 子进程继承。
            saved = {name: os.environ.get(name) for name in THREAD_ENV_VARS}
            os.environ.update({name: str(threads) for name in THREAD_ENV_VARS})
            try:
                barrier = ctx.Barrier(workers)
                results = run_processes(
                    ctx,
                    stage_a_worker,
                    [(i, sample_path, rows, threads, barrier) for i in range(workers)],
                )
            finally:
                for name, value in saved.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
            if results is None:
                logger.error(
                    "STAGE_A rows=%d workers=%d threads=%d failed",
                    rows,
                    workers,
                    threads,
                )
                continue
            # 每轮取所有 worker 的最早开始到最晚结束作为跨度，报告最快一轮。
            spans = [
                max(r["repeats"][i][1] for r in results)
                - min(r["repeats"][i][0] for r in results)
                for i in range(REPEATS)
            ]
            best = int(np.argmin(spans))
            throughput = workers * rows / spans[best]
            if (workers, threads) == BASELINE_CONFIG:
                baseline[rows] = throughput
            cores = [
                r["repeats"][best][2] / (r["repeats"][best][1] - r["repeats"][best][0])
                for r in results
            ]
            row = (
                rows,
                workers,
                threads,
                throughput,
                throughput / baseline[rows] if rows in baseline else float("nan"),
                float(np.mean(cores)),
                max(cores),
                max(r["rss_gb"] for r in results),
                float(np.mean([r["load_seconds"] for r in results])),
                sorted({r["torch_threads"] for r in results}),
            )
            summary.append(row)
            logger.info(STAGE_A_FORMAT, *row)
    logger.info("Stage A summary (sorted by throughput):")
    for row in sorted(summary, key=lambda item: -item[3]):
        logger.info(STAGE_A_FORMAT, *row)


def stage_b(ctx, target_lulc: int) -> None:
    """Stage B：每个 window 大小在独立子进程中运行，使 ru_maxrss 互不影响。"""
    for window_size in WINDOW_SIZES:
        results = run_processes(ctx, stage_b_worker, [(window_size, target_lulc)])
        if results is None:
            logger.error("STAGE_B window=%d failed", window_size)
            continue
        result = results[0]
        logger.info(
            "STAGE_B window=%-5d rows=%d sec=%.1f px/s=%.0f max_rss=%.1fGB",
            window_size,
            result["rows"],
            result["seconds"],
            result["rows"] / result["seconds"] if result["seconds"] > 0 else 0.0,
            result["rss_gb"],
        )


def main() -> None:
    configure_logging()
    log_system_info()
    model_dir = p.model_dir_for_config(p.MODE, p.TARGET_TAXON, p.SEED, p.MODEL_YEARS)
    logger.info(
        "Model dir: %s | best: %s", model_dir, p.load_predictor(model_dir).model_best
    )
    target_lulc = p.target_lulc_for_model_group(p.MODEL_GROUP)
    started = time.perf_counter()
    sample = load_sample(TILE_PATH, target_lulc, max(ROWS_PER_CALL))
    logger.info(
        "Sample: %d rows from %s (%.1fs)",
        len(sample),
        TILE_PATH,
        time.perf_counter() - started,
    )
    ctx = mp.get_context("spawn")
    try:
        np.save(SAMPLE_PATH, sample)
        del sample
        stage_a(ctx, SAMPLE_PATH)
    finally:
        SAMPLE_PATH.unlink(missing_ok=True)
    stage_b(ctx, target_lulc)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Benchmark failed")
    else:
        logger.info("Benchmark completed")
    p.run_keepalive_script(KEEPALIVE_MINUTES)
