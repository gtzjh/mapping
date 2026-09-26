"""临时诊断脚本：测量 predict.py 所用集成模型中各基模型的推理耗时与集成权重。

用途：定位推理瓶颈，结论出来后删除本脚本；不写任何预测结果。
流程：按 predict.py 的模型配置加载并 persist 模型 -> 从 TILE_PATH 按原生 block
顺序收集 SAMPLE_SIZE 个候选像元（复用 predict.py 的掩膜、反量化与 L2 归一化）->
预热 -> 对完整集成和每个基模型分别计时 REPEATS 次 -> 输出耗时、吞吐、集成权重、
score_val 及当前线程/批次设置。
输入：predict.py 配置对应的模型目录与 TILE_PATH；输出：终端与 LOG_PATH。
运行：从项目根目录 ``python model0/bench_predict.py``，结束后执行保活脚本。
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

import predict as p

TILE_PATH = Path(
    "LargeImages/masked/2024/29N/x3szuiiqonu8li08u-0000000000-0000008192.tif"
)  # 取样 tile，需含足够目标 LULC 像元。
SAMPLE_SIZE = 200_000  # 参与计时的候选像元行数。
WARMUP_SIZE = 1_000  # 预热行数，排除首次调用的惰性初始化开销。
REPEATS = 2  # 每个模型重复计时次数，报告最小值。
LOG_PATH = Path("LargeImages/predictions/bench_predict.log")  # 诊断日志文件。

logger = logging.getLogger("bench_predict")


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


def load_sample(tile_path: Path, target_lulc: int, size: int) -> pd.DataFrame:
    """按原生 block 顺序收集前 size 个有效候选像元，预处理与 predict.py 一致。"""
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
    if count < size:
        logger.warning("Only %d candidate pixels available (requested %d)", count, size)
    return pd.DataFrame(np.concatenate(chunks)[:size], columns=p.AEF_BAND_NAMES)


def time_model(predictor, data: pd.DataFrame, model: str) -> float:
    """返回 REPEATS 次 predict_proba 的最短耗时（秒）。"""
    elapsed = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        predictor.predict_proba(data, model=model, as_multiclass=True)
        elapsed.append(time.perf_counter() - started)
    return min(elapsed)


def batch_setting(predictor, model: str) -> str:
    """读取基模型当前的推理批次设置（Torch 的 max_batch_size、FastAI 的 bs）。"""
    try:
        bag = predictor._trainer.load_model(model)
        child = bag.load_child(bag.models[0])
        if hasattr(child, "max_batch_size"):
            return f"max_batch_size={child.max_batch_size}"
        if model.startswith("NeuralNetFastAI"):
            return f"bs={child.model.dls.valid.bs}"
    except Exception as exc:  # 仅用于诊断展示，读取失败不影响计时。
        return f"n/a ({type(exc).__name__})"
    return "-"


def main() -> None:
    configure_logging()
    model_dir = p.model_dir_for_config(p.MODE, p.TARGET_TAXON, p.SEED, p.MODEL_YEARS)
    predictor = p.load_predictor(model_dir)
    predictor.persist(
        models="best", with_ancestors=True, max_memory=p.PERSIST_MAX_MEMORY
    )
    best = predictor.model_best
    base_models = [m for m in predictor.model_names(persisted=True) if m != best]
    weights = predictor._trainer.load_model(best)._get_model_weights()
    leaderboard = predictor.leaderboard(silent=True).set_index("model")

    logger.info("Model dir: %s | best: %s", model_dir, best)
    logger.info(
        "os.cpu_count=%s torch.get_num_threads=%d OMP_NUM_THREADS=%s",
        os.cpu_count(),
        torch.get_num_threads(),
        os.environ.get("OMP_NUM_THREADS"),
    )

    target_lulc = p.target_lulc_for_model_group(p.MODEL_GROUP)
    started = time.perf_counter()
    data = load_sample(TILE_PATH, target_lulc, SAMPLE_SIZE)
    logger.info(
        "Sample: %d rows from %s (%.1fs)",
        len(data),
        TILE_PATH,
        time.perf_counter() - started,
    )

    predictor.predict_proba(data.iloc[:WARMUP_SIZE], as_multiclass=True)
    ensemble_seconds = time_model(predictor, data, best)
    results = []
    for model in base_models:
        seconds = time_model(predictor, data, model)
        results.append((model, seconds))
        logger.info("Timed %s: %.2fs", model, seconds)

    base_total = sum(seconds for _, seconds in results)
    logger.info(
        "%-36s %8s %9s %7s %8s %10s  %s",
        "model",
        "weight",
        "score_val",
        "sec",
        "share",
        "px/s",
        "batch",
    )
    for model, seconds in sorted(results, key=lambda item: -item[1]):
        # _FULL 模型没有验证分数，回退到对应的原始 bagged 模型。
        score = np.nan
        for name in (model, model.removesuffix("_FULL")):
            if name in leaderboard.index and pd.notna(
                leaderboard.loc[name, "score_val"]
            ):
                score = leaderboard.loc[name, "score_val"]
                break
        logger.info(
            "%-36s %8.4f %9.5f %7.2f %7.1f%% %10.0f  %s",
            model,
            # _FULL 集成的权重以原始 bagged 模型名为键。
            weights.get(model, weights.get(model.removesuffix("_FULL"), 0.0)),
            score,
            seconds,
            100 * seconds / base_total,
            len(data) / seconds,
            batch_setting(predictor, model),
        )
    logger.info(
        "Ensemble %s: %.2fs (%.0f px/s); sum of base models: %.2fs; overhead: %.2fs",
        best,
        ensemble_seconds,
        len(data) / ensemble_seconds,
        base_total,
        ensemble_seconds - base_total,
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        logger.exception("Benchmark failed")
        raise
    finally:
        p.run_keepalive_script(80)
