"""Train, refit and distill AutoGluon teachers with native APIs.

输入训练表、独立学生验证表及资源配置，输出预测器和各候选状态。
保留 TabPFN-3、TabICLv2、TabDPT-Turbo，以及 TabM 默认和官方调优配置。
沿用调用方空间折、指标和预算；顺序单轮 bagging、无 stacking/HPO。
教师先拟合，再按获胜层级显式 refit；L2 获胜时另保留最佳 L1。
三个学生分别为 NN_TORCH、GBM、CAT，均学习同一 refit 后教师。
学生不重训；保留源预测器缓存，部署副本通过原生克隆接口清理。
内部 refit_folds 沿用官方默认；样本、类别和内存限制可能跳过候选。
下列常量配置官方参数来源、基础模型清单、GPU 预算和 TabICL 行数上限。
"""

from __future__ import annotations

from copy import deepcopy
import logging
from pathlib import Path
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

# 每类学生先使用一个默认配置；不启用自动 HPO。
STUDENT_HYPERPARAMETERS = {"NN_TORCH": {}, "GBM": {}, "CAT": {}}
STUDENT_TYPES = {
    "NN_TORCH": "TabularNeuralNetTorchModel",
    "GBM": "LGBModel",
    "CAT": "CatBoostModel",
}
# 学生总预算（秒）；None 沿用当前不限时策略及模型自身早停。
DISTILL_TIME_LIMIT = None


def build_hyperparameters(num_gpus: int) -> dict[str, list[dict[str, Any]]]:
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
    resolved_fit_kwargs["hyperparameters"] = build_hyperparameters(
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


def select_teachers(predictor: Any) -> dict[str, Any]:
    """Select the winner and its required L1 comparison."""
    leaderboard = predictor.leaderboard()
    eligible = leaderboard.loc[
        leaderboard["can_infer"] & leaderboard["score_val"].notna()
    ]
    winner = predictor.model_best
    winner_row = eligible.loc[eligible["model"] == winner].iloc[0]
    if winner_row["stack_level"] == 1:
        selected = [_teacher_record(winner_row, "teacher_l1")]
    else:
        best_l1 = (
            eligible.loc[eligible["stack_level"] == 1]
            .sort_values("score_val", ascending=False, kind="stable")
            .iloc[0]
        )
        selected = [
            _teacher_record(best_l1, "teacher_l1"),
            _teacher_record(winner_row, "teacher_l2"),
        ]
    return {"winner": winner, "selected": selected}


def _teacher_record(row: Any, role: str) -> dict[str, Any]:
    """Describe the selected teacher before refit."""
    return {
        "role": role,
        "original_model": str(row["model"]),
        "original_score_val": float(row["score_val"]),
    }


def refit_teachers(
    predictor: Any, selection: dict[str, Any], resources: dict[str, Any]
) -> dict[str, Any]:
    """Refit teachers and return their mapping and outcome records."""
    selected_names = [item["original_model"] for item in selection["selected"]]
    mapping = predictor.refit_full(
        model=selected_names,
        set_best_to_refit_full=False,
        num_cpus=resources["num_cpus"],
        num_gpus=resources["num_gpus"],
        fit_strategy="sequential",
    )
    winner = selection["winner"]
    if winner not in mapping:
        raise RuntimeError(f"Native refit did not produce teacher {winner!r}.")
    records = [
        _refit_record(predictor, item, mapping)
        for item in selection["selected"]
    ]
    return {
        "teacher_model": mapping[winner],
        "records": records,
        "refit_map": mapping,
    }


def _refit_record(
    predictor: Any, item: dict[str, Any], mapping: dict[str, str]
) -> dict[str, Any]:
    """Describe native refit, including TabM's first-fold fallback."""
    original = item["original_model"]
    model_name = mapping.get(original)
    record = {
        **item,
        "model": model_name,
        "status": "ready" if model_name else "failed",
        "error": "" if model_name else f"Native refit produced no {original}.",
    }
    if model_name:
        info = predictor.model_info(original)
        bag = info.get("bagged_info", {})
        model_type = bag.get("child_model_type", info.get("model_type", ""))
        record.update(
            original_model_type=model_type,
            original_child_count=bag.get("num_child_models"),
            refit_action=(
                "copy_first_fold"
                if model_type == "TabMModel"
                else "native_refit"
            ),
        )
        if model_type == "TabMModel":
            logger.warning(
                "%s uses native TabM refit: the first fold is copied, "
                "not retrained on all rows.",
                original,
            )
    return record


def distill_students(
    predictor: Any,
    datasets: dict[str, Any],
    resources: dict[str, Any],
    random_state: int,
) -> list[dict[str, Any]]:
    """Distill three families and record each outcome."""
    teacher = predictor.model_best
    failure = ""
    names = []
    try:
        names = predictor.distill(
            train_data=datasets["train"],
            tuning_data=datasets["validation"],
            hyperparameters=_student_parameters(resources, random_state),
            teacher_preds="soft",
            augment_method=None,
            time_limit=DISTILL_TIME_LIMIT,
        )
    except Exception as error:
        logger.exception("Native student distillation failed")
        failure = f"{type(error).__name__}: {error}"
    finally:
        predictor.set_model_best(teacher, save_trainer=True)
    information = {name: predictor.model_info(name) for name in names}
    failures = predictor.model_failures().to_string(index=False)
    return [
        _student_record(family, information, teacher, failure or failures)
        for family in STUDENT_HYPERPARAMETERS
    ]


def _student_parameters(
    resources: dict[str, Any], random_state: int
) -> dict[str, dict[str, Any]]:
    """Apply CPU/GPU budgets and seeds to independent defaults."""
    parameters = deepcopy(STUDENT_HYPERPARAMETERS)
    seed_parameters = {
        "NN_TORCH": "seed_value",
        "GBM": "seed",
        "CAT": "random_seed",
    }
    for family, options in parameters.items():
        options[seed_parameters[family]] = random_state
        options["ag_args_fit"] = {
            "num_cpus": resources["num_cpus"],
            "num_gpus": (
                min(resources["num_gpus"], MODEL_NUM_GPUS)
                if family == "NN_TORCH"
                else 0
            ),
        }
    return parameters


def _student_record(
    family: str,
    information: dict[str, dict[str, Any]],
    teacher: str,
    failure: str,
) -> dict[str, Any]:
    """Select a requested student, excluding auxiliary ensembles."""
    names = [
        name
        for name, info in information.items()
        if info.get("model_type") == STUDENT_TYPES[family]
    ]
    model_name = names[0] if names else None
    return {
        "role": f"student_{family.lower()}",
        "family": family,
        "original_model": model_name,
        "model": model_name,
        "teacher_model": teacher,
        "status": "ready" if model_name else "failed",
        "error": ""
        if model_name
        else f"No fitted {family} student. {failure}",
        "refit_action": "not_requested",
    }


def train_candidates(
    datasets: dict[str, Any],
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    random_state: int,
) -> dict[str, Any]:
    """Fit, refit and distill without using the independent test set."""
    predictor = run_autogluon(
        datasets["train"], predictor_kwargs, fit_kwargs, random_state
    )
    selection = select_teachers(predictor)
    refitted = refit_teachers(predictor, selection, fit_kwargs)
    teacher = refitted["teacher_model"]
    predictor.set_model_best(teacher, save_trainer=True)
    student_data = {
        "train": datasets["train"].drop(columns=[predictor_kwargs["groups"]]),
        "validation": datasets["validation"],
    }
    records = refitted["records"] + distill_students(
        predictor, student_data, fit_kwargs, random_state
    )
    predictor.set_model_best(teacher, save_trainer=True)
    return {
        "predictor": predictor,
        "teacher_model": teacher,
        "winner_original": selection["winner"],
        "refit_map": refitted["refit_map"],
        "records": records,
        "complete": all(item["status"] == "ready" for item in records),
    }


def export_model(
    predictor: Any, model_name: str, output_path: Path
) -> dict[str, Any]:
    """Clone a default model and reload its deployment predictor."""
    predictor.set_model_best(model_name, save_trainer=True)
    clone_path = predictor.clone_for_deployment(
        path=str(output_path), model=model_name
    )
    started = perf_counter()
    deployment = TabularPredictor.load(str(clone_path))
    return {
        "predictor": deployment,
        "load_seconds": perf_counter() - started,
        "deployment_path": str(clone_path),
    }
