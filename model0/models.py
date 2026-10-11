"""使用 AutoGluon 1.6.x 的八类 GPU 分类模型和 33 套官方或默认参数训练。

1. 模型与参数来源：
   从官方组合读取 TabPFN-3、TabICLv2、TabDPT-Turbo、RealMLP、TabM、
   NN_TORCH 和 FASTAI 参数，并加入 FT_TRANSFORMER 默认配置。
   RealMLP 和 TabM 同时保留模型默认配置与官方调优配置。
2. 调参策略：不添加自定义超参数变体，不执行全局 HPO。
3. 输入与输出：输入训练表、预测器参数和训练资源参数；输出已拟合的 TabularPredictor。
4. 训练与集成：保留调用方的空间分组、折数、评价指标和资源预算；
   单轮 bagging，关闭 stacking，保留 L2 加权集成及模型内部早停。
5. 重训策略：不调用训练后的 refit_full；基础模型内部 refit_folds 保持官方默认。
6. 候选限制：样本数、类别数和内存限制仍可能导致候选被跳过。
7. 配置位置：下列模块常量集中定义官方参数来源、基础模型清单、
   每模型 GPU 预算和 TabICL 行数上限。
"""

from __future__ import annotations

import logging
from copy import deepcopy
from time import perf_counter
from typing import Any

from autogluon.tabular import TabularPredictor
from autogluon.tabular.configs.hyperparameter_configs import get_hyperparameter_config

logger = logging.getLogger(__name__)

# 官方参数组合名称；固定日期以避免跟随预设别名更换候选。
FOUNDATION_PORTFOLIO = "noncommercial_2026_08_05"
GPU_PORTFOLIO = "zeroshot_2025_12_18_gpu"
NEURAL_PORTFOLIO = "zeroshot_2025_12_18_cpu"

# 每个候选最多使用一张 GPU，且不超过调用方预算；TabICL 最多接受 50 万行。
MODEL_NUM_GPUS = 1
TABICL_MAX_ROWS = 500_000

# 只选取各基础模型最新版本的官方配置，不从其他模型或旧版本迁移超参数。
FOUNDATION_MODELS = ("TABPFN-3", "TABICL", "TABDPT-TURBO")

# 固定训练策略；时限、空间折数、评价指标和总资源继续由调用方配置。
FIT_OPTIONS = {
    "presets": "noncommercial",
    "num_bag_sets": 1,
    "num_stack_levels": 0,
    "dynamic_stacking": False,
    "fit_weighted_ensemble": True,
    "hyperparameter_tune_kwargs": None,
    "fit_strategy": "sequential",
    "callbacks": [],
}
FOLD_FITTING_STRATEGY = "sequential_local"


def _build_hyperparameters(num_gpus: int) -> dict[str, list[dict[str, Any]]]:
    """Build 33 isolated candidates from official configurations and defaults.

    RealMLP and TabM include model defaults and all official configurations.
    FT-Transformer uses its model default. Other families use official values.
    Adjust only AutoGluon row caps, GPU budgets, names, and priorities.
    Preserve other caps and internal refit flags without changing sources.
    """
    foundation = get_hyperparameter_config(FOUNDATION_PORTFOLIO)
    gpu = get_hyperparameter_config(GPU_PORTFOLIO)
    neural = get_hyperparameter_config(NEURAL_PORTFOLIO)

    hyperparameters = {
        family: [deepcopy(candidate) for candidate in foundation[family]]
        for family in FOUNDATION_MODELS
    }
    hyperparameters["REALMLP"] = [{}] + [
        deepcopy(candidate) for candidate in foundation["REALMLP"]
    ]
    hyperparameters["TABM"] = [{}] + [deepcopy(candidate) for candidate in gpu["TABM"]]
    for family in ("NN_TORCH", "FASTAI"):
        hyperparameters[family] = [deepcopy(candidate) for candidate in neural[family]]
    hyperparameters["FT_TRANSFORMER"] = [{}]

    priority = sum(len(candidates) for candidates in hyperparameters.values())
    for family, candidates in hyperparameters.items():
        for index, candidate in enumerate(candidates, 1):
            candidate.pop("ag.min_rows", None)
            if family == "TABICL":
                candidate["ag.max_rows"] = TABICL_MAX_ROWS
            candidate.setdefault("ag_args_fit", {})["num_gpus"] = min(
                num_gpus, MODEL_NUM_GPUS
            )
            ag_args = candidate.setdefault("ag_args", {})
            ag_args["name_suffix"] = f"{ag_args.get('name_suffix', '')}_c{index:02d}"
            ag_args["priority"] = priority
            priority -= 1
    return hyperparameters


def run_autogluon(
    train_data: Any,
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    random_state: int,
) -> TabularPredictor:
    """Fit the fixed GPU portfolio once and retain the selected fitted model.

    Preserve caller resources, time limit, folds, groups, and evaluation metric.
    Use sequential folds with a learner seed and seed variation across folds.
    Apply the fixed ensemble strategy and disable post-training refit.
    Log configuration, candidate counts, elapsed fit time, and model results.
    """
    resolved_predictor_kwargs = deepcopy(predictor_kwargs)
    resolved_predictor_kwargs["verbosity"] = 3
    resolved_predictor_kwargs["learner_kwargs"] = {"random_state": random_state}
    resolved_fit_kwargs = deepcopy(fit_kwargs)
    resolved_fit_kwargs.update(deepcopy(FIT_OPTIONS))
    resolved_fit_kwargs.setdefault("time_limit", None)
    resolved_fit_kwargs["ag_args_ensemble"] = {
        "fold_fitting_strategy": FOLD_FITTING_STRATEGY,
        "model_random_seed": random_state,
        "vary_seed_across_folds": True,
    }
    resolved_fit_kwargs["refit_full"] = False
    resolved_fit_kwargs["set_best_to_refit_full"] = False
    resolved_fit_kwargs["hyperparameters"] = _build_hyperparameters(
        resolved_fit_kwargs["num_gpus"]
    )

    family_counts = {
        family: len(candidates)
        for family, candidates in resolved_fit_kwargs["hyperparameters"].items()
    }
    logger.info(
        "Model families: %s; candidate counts: %s; total candidates: %s",
        len(family_counts),
        family_counts,
        sum(family_counts.values()),
    )
    logger.info("Predictor configuration: %s", resolved_predictor_kwargs)
    logger.info("Fit configuration: %s", resolved_fit_kwargs)

    predictor = TabularPredictor(**resolved_predictor_kwargs)
    start = perf_counter()
    predictor = predictor.fit(train_data=train_data, **resolved_fit_kwargs)
    logger.info("Fit time: %.2f seconds", perf_counter() - start)
    logger.info("Leaderboard:\n%s", predictor.leaderboard().to_string(index=False))
    logger.info(
        "Model failures:\n%s", predictor.model_failures().to_string(index=False)
    )
    logger.info("Selected model: %s", predictor.model_best)
    return predictor
