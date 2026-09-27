"""临时诊断脚本：评估 predict.py 特征改用 float32 后的数值差异与速度收益。

用途：决定是否把推理特征从 float64 改为 float32，结论出来后删除本脚本；不写任何预测结果。
流程：按 predict.py 的配置加载并 persist 模型 -> 从 TILE_PATH 按原生 block 顺序收集
SAMPLE_SIZE 个候选像元的原始 int8 值 -> 用三种变体做预处理：
  base：现行 float64 反量化与 L2 归一化；
  A：base 结果在送入模型前 astype(float32)；
  B：反量化与 L2 归一化全程 float32。
-> 1. dtype 探针：比较 float64/float32 输入经 transform_features 后的列 dtype；
   2. 数值等价性：集成与每个基模型的正类概率相对 base 的最大/99.99 分位差异、
      Band 2 编码（np.rint(p * 10000)）不一致像元数，以及集成的 Band 1 二值翻转数；
   3. 速度与内存：各变体预处理与集成 predict_proba 耗时（交替执行 REPEATS 次取最小，
      每轮按 base、A、B 顺序）、平均繁忙核数、预处理峰值内存。
输入：predict.py 配置对应的模型目录与 TILE_PATH；输出：终端与 LOG_PATH。
运行：从项目根目录 ``python model0/bench_float32.py``；无论成功与否结束后执行
``bash ./run.sh 80``。
注意：torch 线程数设为 predict.THREADS_PER_WORKER 以模拟单个 worker；各变体共用同一
线程设置，只比较相对差异。
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

import predict as p

TILE_PATH: Path | None = (
    None  # 取样 tile；None 时取 predict.py 配置下发现的第一个 tile。
)
SAMPLE_SIZE = 200_000  # 参与比较的候选像元行数。
WARMUP_SIZE = 1_000  # 预热行数，排除首次调用的惰性初始化开销。
REPEATS = 3  # 每个变体的计时次数，报告最小值。
PROBE_SIZE = 1_000  # dtype 探针使用的行数。
LOG_PATH = Path("LargeImages/predictions/bench_float32.log")  # 诊断日志文件。
KEEPALIVE_MINUTES = 80  # 结束后传给 run.sh 的保活参数。

logger = logging.getLogger("bench_float32")


def configure_logging() -> None:
    """配置追加式文件日志与终端输出。"""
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


def load_sample(tile_path: Path, target_lulc: int, size: int) -> np.ndarray:
    """按原生 block 顺序收集前 size 个有效候选像元的原始 int8 行数据。"""
    chunks, count = [], 0
    with rasterio.open(tile_path) as source:
        for _, window in source.block_windows(1):
            values = source.read(window=window)
            aef = values[: p.AEF_BAND_COUNT]
            mask = p.candidate_pixel_mask(aef, values[p.AEF_BAND_COUNT], target_lulc)
            raw = aef.reshape(p.AEF_BAND_COUNT, -1)[:, np.flatnonzero(mask)].T
            chunks.append(raw)
            count += len(raw)
            if count >= size:
                break
    if count == 0:
        raise ValueError(f"no candidate pixels in {tile_path}")
    if count < size:
        logger.warning("Only %d candidate pixels available (requested %d)", count, size)
    return np.concatenate(chunks)[:size]


def dequantize_aef_float32(raw_rows: np.ndarray) -> np.ndarray:
    """Float32 版本的反量化：sign(raw) * (raw / 127.5) ** 2，全程 float32。

    返回 (n, 64) float32 数组。
    """
    raw = np.asarray(raw_rows, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.sign(raw) * (raw / np.float32(127.5)) ** 2


def l2_normalize_rows_float32(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Float32 版本的 L2 归一化，全程 float32。

    返回 (normalized, valid_mask)，normalized dtype 为 float32。
    """
    normalized = np.asarray(values, dtype=np.float32, copy=True)
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(normalized, axis=1)
    valid = np.isfinite(norms) & (norms > np.float32(0))
    normalized[valid] /= norms[valid, None].astype(np.float32)
    return normalized, valid


def compare_probabilities(
    proba_a: np.ndarray, proba_b: np.ndarray, threshold: float
) -> dict:
    """计算两个概率数组间的数值差异与翻转。

    proba_a, proba_b: (n,) float64 概率数组。
    threshold: 二值化阈值。
    返回 dict with keys:
      - max_diff: 最大绝对差异
      - p9999_diff: 99.99 百分位差异
      - encoded_mismatch_count: 编码后不一致像元数
      - encoded_mismatch_frac: 编码后不一致比例
      - max_encoded_diff: 编码后最大绝对差异
      - flip_count: 二值化（p > threshold）翻转数
      - flip_frac: 二值化翻转比例
      - verdict: "PASS" or "FAIL"（基于 flip_frac < 1e-5 and max_encoded_diff <= 1）
    """
    diff = np.abs(proba_a - proba_b)
    max_diff = float(np.max(diff))
    p9999_diff = float(np.percentile(diff, 99.99))

    # 编码为 int32 以避免溢出歧义
    encoded_a = np.rint(proba_a * p.PROBABILITY_SCALE_FACTOR).astype(np.int32)
    encoded_b = np.rint(proba_b * p.PROBABILITY_SCALE_FACTOR).astype(np.int32)
    encoded_diff = np.abs(encoded_a - encoded_b)

    encoded_mismatch_count = int((encoded_a != encoded_b).sum())
    encoded_mismatch_frac = encoded_mismatch_count / len(encoded_a)
    max_encoded_diff = int(np.max(encoded_diff))

    # 二值化翻转，规则与 predict.binarize_probability 一致
    flip_count = int(((proba_a > threshold) != (proba_b > threshold)).sum())
    flip_frac = flip_count / len(proba_a)

    verdict = "PASS" if (flip_frac < 1e-5 and max_encoded_diff <= 1) else "FAIL"

    return {
        "max_diff": max_diff,
        "p9999_diff": p9999_diff,
        "encoded_mismatch_count": encoded_mismatch_count,
        "encoded_mismatch_frac": encoded_mismatch_frac,
        "max_encoded_diff": max_encoded_diff,
        "flip_count": flip_count,
        "flip_frac": flip_frac,
        "verdict": verdict,
    }


def get_model_probabilities(predictor, df: pd.DataFrame, model_name: str) -> np.ndarray:
    """获取单个模型的正类概率 (n,) float64 数组。"""
    result = predictor.predict_proba(df, model=model_name, as_multiclass=True)
    if isinstance(result, pd.DataFrame):
        return result[predictor.positive_class].to_numpy(dtype=np.float64)
    return np.asarray(result, dtype=np.float64)


def preprocess_base(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Base variant: float64 反量化与 L2 归一化，返回 (features_unfiltered, valid)。"""
    features, valid = p.l2_normalize_rows(p.dequantize_aef(raw))
    return features, valid


def preprocess_variant_a(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Variant A: float64 反量化与 L2 归一化后转 float32，返回 (features_unfiltered, valid)。"""
    features, valid = p.l2_normalize_rows(p.dequantize_aef(raw))
    features = features.astype(np.float32)
    return features, valid


def preprocess_variant_b(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Variant B: float32 全程反量化与 L2 归一化，返回 (features_unfiltered, valid)。"""
    features, valid = l2_normalize_rows_float32(dequantize_aef_float32(raw))
    return features, valid


def step1_dtype_probe(predictor, raw: np.ndarray) -> None:
    """Step 1: 比较 float64/float32 输入经 transform_features 后的列 dtype。"""
    logger.info("=== STEP 1: dtype probe ===")

    features_f64, valid = preprocess_base(raw[:PROBE_SIZE])
    df_f64 = pd.DataFrame(features_f64[valid], columns=p.AEF_BAND_NAMES)
    df_f32 = df_f64.astype(np.float32)

    result_f64 = predictor.transform_features(df_f64)
    result_f32 = predictor.transform_features(df_f32)

    dtypes_f64 = result_f64.dtypes.value_counts()
    dtypes_f32 = result_f32.dtypes.value_counts()

    logger.info("float64 input -> dtypes: %s", dtypes_f64.to_dict())
    logger.info("float32 input -> dtypes: %s", dtypes_f32.to_dict())


def step2_equivalence(predictor, raw: np.ndarray, threshold: float) -> None:
    """Step 2: 数值等价性对比：base vs A/B，集成与基模型。"""
    logger.info("=== STEP 2: equivalence ===")

    # 预处理各变体，获取未过滤特征和有效掩膜
    features_base, valid_base = preprocess_base(raw)
    features_a, valid_a = preprocess_variant_a(raw)
    features_b, valid_b = preprocess_variant_b(raw)

    # 记录有效性差异
    valid_diff_ab = valid_base != valid_a
    valid_diff_bb = valid_base != valid_b
    if valid_diff_ab.any():
        logger.warning(
            "Variant A valid mask differs from base: %d rows", valid_diff_ab.sum()
        )
    if valid_diff_bb.any():
        logger.warning(
            "Variant B valid mask differs from base: %d rows", valid_diff_bb.sum()
        )

    # 计算所有三个变体共同有效的行
    common = valid_base & valid_a & valid_b
    logger.info(
        "Common valid rows: %d / %d (%.2f%%)",
        common.sum(),
        len(common),
        100 * common.sum() / len(common),
    )

    # 构建 DataFrame（仅用公共有效行）
    df_base = pd.DataFrame(features_base[common], columns=p.AEF_BAND_NAMES)
    df_a = pd.DataFrame(features_a[common], columns=p.AEF_BAND_NAMES)
    df_b = pd.DataFrame(features_b[common], columns=p.AEF_BAND_NAMES)

    # 获取所有模型（集成 + 基模型）
    best = predictor.model_best
    base_models = [m for m in predictor.model_names(persisted=True) if m != best]

    # 处理集成和每个基模型
    for model_name in [best] + base_models:
        probs_base = get_model_probabilities(predictor, df_base, model_name)
        probs_a = get_model_probabilities(predictor, df_a, model_name)
        probs_b = get_model_probabilities(predictor, df_b, model_name)

        # 对比 A
        metrics_a = compare_probabilities(probs_base, probs_a, threshold)
        logger.info(
            "%s Variant A: max_diff=%.2e p99.99_diff=%.2e encoded_diff=%d (%.4f%%) "
            "max_encoded_diff=%d",
            model_name,
            metrics_a["max_diff"],
            metrics_a["p9999_diff"],
            metrics_a["encoded_mismatch_count"],
            100 * metrics_a["encoded_mismatch_frac"],
            metrics_a["max_encoded_diff"],
        )

        # 对比 B
        metrics_b = compare_probabilities(probs_base, probs_b, threshold)
        logger.info(
            "%s Variant B: max_diff=%.2e p99.99_diff=%.2e encoded_diff=%d (%.4f%%) "
            "max_encoded_diff=%d",
            model_name,
            metrics_b["max_diff"],
            metrics_b["p9999_diff"],
            metrics_b["encoded_mismatch_count"],
            100 * metrics_b["encoded_mismatch_frac"],
            metrics_b["max_encoded_diff"],
        )

        # 集成的 Band 1 翻转信息
        if model_name == best:
            logger.info(
                "Ensemble Band 1 flips: A=%d (%.4f%%) %s; B=%d (%.4f%%) %s",
                metrics_a["flip_count"],
                100 * metrics_a["flip_frac"],
                metrics_a["verdict"],
                metrics_b["flip_count"],
                100 * metrics_b["flip_frac"],
                metrics_b["verdict"],
            )


def step3_speed_memory(predictor, raw: np.ndarray) -> None:
    """Step 3: 速度与内存对比。

    交替执行 REPEATS 次，每轮按 base、A、B 顺序运行。预处理不含 tracemalloc 计时；
    单独做一次 tracemalloc 通过测每个变体的峰值内存。
    """
    logger.info("=== STEP 3: speed & memory ===")

    # 预热：每个变体用真实样本行各调用一次，排除惰性初始化
    for preprocess_func in (
        preprocess_base,
        preprocess_variant_a,
        preprocess_variant_b,
    ):
        features, valid = preprocess_func(raw[:WARMUP_SIZE])
        warmup_df = pd.DataFrame(features[valid], columns=p.AEF_BAND_NAMES)
        predictor.predict_proba(warmup_df, as_multiclass=True)

    # 计时循环：交替执行 REPEATS 次，每轮按 base、A、B 顺序
    timing_results = {"base": [], "A": [], "B": []}
    memory_peak = {"base": 0, "A": 0, "B": 0}

    for round_idx in range(REPEATS):
        for variant_name in ["base", "A", "B"]:
            if variant_name == "base":
                preprocess_func = preprocess_base
            elif variant_name == "A":
                preprocess_func = preprocess_variant_a
            else:
                preprocess_func = preprocess_variant_b

            # 时间预处理（包括 DataFrame 构造），不含 tracemalloc
            wall_start = time.perf_counter()
            cpu_start = time.process_time()
            features, valid = preprocess_func(raw)
            df = pd.DataFrame(features[valid], columns=p.AEF_BAND_NAMES)
            wall_preprocess = time.perf_counter() - wall_start
            cpu_preprocess = time.process_time() - cpu_start

            # 单独做 tracemalloc 通过测预处理峰值
            if round_idx == 0:  # 仅第一轮做 tracemalloc
                tracemalloc.start()
                features_mem, valid_mem = preprocess_func(raw)
                _ = pd.DataFrame(features_mem[valid_mem], columns=p.AEF_BAND_NAMES)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                memory_peak[variant_name] = peak

            # 时间 predict_proba
            wall_pred_start = time.perf_counter()
            cpu_pred_start = time.process_time()
            _ = predictor.predict_proba(df, as_multiclass=True)
            wall_predict = time.perf_counter() - wall_pred_start
            cpu_predict = time.process_time() - cpu_pred_start

            timing_results[variant_name].append(
                {
                    "round": round_idx,
                    "preprocess_wall": wall_preprocess,
                    "preprocess_cpu": cpu_preprocess,
                    "predict_wall": wall_predict,
                    "predict_cpu": cpu_predict,
                    "valid_count": valid.sum(),
                }
            )

    # 查找每个变体的最小耗时运行
    for variant_name in ["base", "A", "B"]:
        min_preprocess = min(r["preprocess_wall"] for r in timing_results[variant_name])
        min_predict = min(r["predict_wall"] for r in timing_results[variant_name])

        # 查找最小预处理运行的有效行数
        min_preprocess_result = next(
            r
            for r in timing_results[variant_name]
            if r["preprocess_wall"] == min_preprocess
        )
        valid_count = min_preprocess_result["valid_count"]

        # 查找最小预测运行的 CPU 时间
        min_predict_result = next(
            r for r in timing_results[variant_name] if r["predict_wall"] == min_predict
        )
        cores_predict = (
            min_predict_result["predict_cpu"] / min_predict_result["predict_wall"]
            if min_predict_result["predict_wall"] > 0
            else 0
        )

        px_per_sec_preprocess = (
            valid_count / min_preprocess if min_preprocess > 0 else 0
        )
        px_per_sec_predict = valid_count / min_predict if min_predict > 0 else 0

        logger.info(
            "%s: preprocess=%.2fs (%.0f px/s, cores=%.1f) memory_peak=%.1f MB; "
            "predict=%.2fs (%.0f px/s, cores=%.1f)",
            variant_name,
            min_preprocess,
            px_per_sec_preprocess,
            min_preprocess_result["preprocess_cpu"] / min_preprocess
            if min_preprocess > 0
            else 0,
            memory_peak[variant_name] / 1024 / 1024,
            min_predict,
            px_per_sec_predict,
            cores_predict,
        )


def main() -> None:
    configure_logging()
    logger.info("Starting float32 benchmark")

    # 初始化 torch
    torch.set_num_threads(p.THREADS_PER_WORKER)
    logger.info(
        "torch.get_num_threads=%d OMP_NUM_THREADS=%s",
        torch.get_num_threads(),
        os.environ.get("OMP_NUM_THREADS"),
    )

    # 加载模型
    model_dir = p.model_dir_for_config(p.MODE, p.TARGET_TAXON, p.SEED, p.MODEL_YEARS)
    predictor = p.load_predictor(model_dir)
    threshold = p.validate_model_contract(predictor, p.TARGET_TAXON)
    p.make_resident(predictor)
    logger.info("Model dir: %s | decision_threshold: %.4f", model_dir, threshold)

    # 发现或使用指定 tile
    target_lulc = p.target_lulc_for_model_group(p.MODEL_GROUP)
    tile_to_load = TILE_PATH
    if tile_to_load is None:
        tiles = p.discover_input_tiles(p.INPUT_ROOT, p.YEARS, p.UTM_ZONES)
        if not tiles:
            raise ValueError("No input tiles found")
        tile_to_load = tiles[0]

    # 加载样本（原始 int8）
    started = time.perf_counter()
    raw = load_sample(tile_to_load, target_lulc, SAMPLE_SIZE)
    elapsed = time.perf_counter() - started
    logger.info("Sample: %d rows from %s (%.1fs)", len(raw), tile_to_load, elapsed)

    # 执行三个诊断步骤
    step1_dtype_probe(predictor, raw)
    step2_equivalence(predictor, raw, threshold)
    step3_speed_memory(predictor, raw)

    logger.info("Benchmark complete")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        logger.exception("Benchmark failed")
        raise
    finally:
        repo_root = Path(__file__).resolve().parent.parent
        subprocess.run(
            ["bash", "./run.sh", str(KEEPALIVE_MINUTES)],
            check=True,
            cwd=repo_root,
        )
