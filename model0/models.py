"""Train four GPU model families with nine AutoGluon 1.6.x candidates.

输入训练表、预测器和资源参数，输出已拟合的 TabularPredictor。
保留 TabPFN-3、TabICLv2、TabDPT-Turbo，以及 TabM 默认和官方调优配置。
沿用调用方空间折、指标和预算；顺序单轮 bagging、无 stacking/HPO。
保留加权集成和早停，关闭训练后 refit_full。
内部 refit_folds 沿用官方默认；样本、类别和内存限制可能跳过候选。
下列常量配置官方参数来源、基础模型清单、GPU 预算和 TabICL 行数上限。
"""

from __future__ import annotations

from copy import deepcopy
import logging
from time import perf_counter
from typing import Any

from autogluon.tabular import TabularPredictor
from autogluon.tabular.configs.hyperparameter_configs import (
    get_hyperparameter_config,
)

logger = logging.getLogger(__name__)

# 官方参数组合名称；固定日期以避免跟随预设别名更换候选。
FOUNDATION_PORTFOLIO = "noncommercial_2026_08_05"
GPU_PORTFOLIO = "zeroshot_2025_12_18_gpu"

# 每个候选最多使用一张 GPU，且不超过调用方预算。
# TabICL 最多接受 50 万行。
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
    """Build nine independent candidates with capped GPU budgets."""
    foundation = get_hyperparameter_config(FOUNDATION_PORTFOLIO)
    hyperparameters = deepcopy(
        {family: foundation[family] for family in FOUNDATION_MODELS}
    )
    hyperparameters["TABM"] = [{}] + deepcopy(
        get_hyperparameter_config(GPU_PORTFOLIO)["TABM"]
    )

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
            ag_args["name_suffix"] = (
                f"{ag_args.get('name_suffix', '')}_c{index:02d}"
            )
            ag_args["priority"] = priority
            priority -= 1
    return hyperparameters


def run_autogluon(
    train_data: Any,
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    random_state: int,
) -> TabularPredictor:
    """Fit sequential folds and log candidate and selected models."""
    resolved_predictor_kwargs = deepcopy(predictor_kwargs)
    resolved_predictor_kwargs["verbosity"] = 3
    resolved_predictor_kwargs["learner_kwargs"] = {
        "random_state": random_state
    }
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
        for family, candidates in resolved_fit_kwargs[
            "hyperparameters"
        ].items()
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
    logger.info(
        "Leaderboard:\n%s", predictor.leaderboard().to_string(index=False)
    )
    logger.info(
        "Model failures:\n%s",
        predictor.model_failures().to_string(index=False),
    )
    logger.info("Selected model: %s", predictor.model_best)
    return predictor
