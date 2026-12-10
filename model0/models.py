"""Train and refit AutoGluon teachers, and export deployment copies.

根据教师训练表及资源配置返回预测器和教师候选状态。
使用 TabPFN-3、TabICLv2、TabDPT-Turbo 及 TabM 默认和官方调优配置。
沿用调用方空间折、指标和预算。按模型顺序执行单轮 bagging。
关闭 stacking 和 HPO。
资源参数为 -1 时探测可见 GPU、CPU 亲和性及容器和宿主机配额。
至少有两个 GPU 折槽位和两个折时使用 Ray 并行。
每折使用一张卡并按并发折数分配 CPU。
自动内存上限为配额的 65% (并行) 或 80% (串行)。
拟合结束或失败后回收本次启动的 Ray。单卡和 CPU 串行拟合各折。
拟合后按获胜层级显式 refit。L2 获胜时另保留最佳 L1。
蒸馏由独立模块承担。本模块保留源预测器缓存。
部署时克隆源预测器并在副本中选定默认模型后裁剪及重载。
内部 refit_folds 沿用官方默认。样本、类别及内存限制可能跳过候选。
"""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
import logging
import math
import os
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import Any

from autogluon.tabular import TabularPredictor
from autogluon.tabular.configs.hyperparameter_configs import (
    get_hyperparameter_config,
)
import pandas as pd
import psutil

logger = logging.getLogger(__name__)

# 固定官方参数组合的日期以避免跟随预设别名更换候选。
FOUNDATION_PORTFOLIO = "noncommercial_2026_08_05"
GPU_PORTFOLIO = "zeroshot_2025_12_18_gpu"

# 每个候选最多使用一张 GPU 且不超过调用方预算。
# TabICL 最多接受 50 万行。
MODEL_NUM_GPUS = 1
TABICL_MAX_ROWS = 500_000
# False 使用 CPU 预处理以避开 PPU 上的 QR 分解崩溃。
# 模型推理仍可使用 PPU。
TABPFN3_ENABLE_GPU_PREPROCESSING = False

# 选取各基础模型最新版本的官方配置。
FOUNDATION_MODELS = ("TABPFN-3", "TABICL", "TABDPT-TURBO")

# 时限、空间折数、评价指标和总资源由调用方配置。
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
AUTO_RESOURCE = -1
SEQUENTIAL_FOLD_STRATEGY = "sequential_local"
PARALLEL_FOLD_STRATEGY = "parallel_local"
FOLD_FITTING_STRATEGY = SEQUENTIAL_FOLD_STRATEGY
PARALLEL_MEMORY_RATIO = 0.65
SEQUENTIAL_MEMORY_RATIO = 0.80
GIB_BYTES = 1024**3
CGROUP_UNLIMITED_BYTES = 1 << 60
CGROUP_CPU_MAX_FIELDS = 2
CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
CGROUP_CPU_QUOTA = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
CGROUP_CPU_PERIOD = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
CGROUP_MEMORY_MAX = Path("/sys/fs/cgroup/memory.max")
CGROUP_MEMORY_LIMIT = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")


def _read_cgroup(path: Path) -> str:
    """Read a quota file when the current runtime exposes it."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _cpu_quota(quota: str, period: str) -> int:
    """Return the whole-core cap or zero for an unavailable quota."""
    try:
        quota_us, period_us = int(quota), int(period)
    except ValueError:
        return 0
    if quota_us > 0 and period_us > 0:
        return max(1, quota_us // period_us)
    return 0


def _affinity_cpu_count() -> int:
    """Count CPUs in the process affinity mask when supported."""
    get_affinity = getattr(os, "sched_getaffinity", None)
    if get_affinity is None:
        return 0
    try:
        return len(get_affinity(0))
    except OSError:
        return 0


def _detect_num_cpus() -> int:
    """Use the tightest positive CPU limit."""
    limits = [
        os.cpu_count() or 0,
        _affinity_cpu_count(),
        _cpu_quota(
            _read_cgroup(CGROUP_CPU_QUOTA), _read_cgroup(CGROUP_CPU_PERIOD)
        ),
    ]
    cpu_max = _read_cgroup(CGROUP_CPU_MAX).split()
    if len(cpu_max) == CGROUP_CPU_MAX_FIELDS:
        limits.append(_cpu_quota(*cpu_max))
    return min((count for count in limits if count > 0), default=1)


def _resolve_num_cpus(num_cpus: object) -> int:
    """Validate an explicit CPU count or detect the available count."""
    message = "num_cpus must be -1 or a positive integer."
    if isinstance(num_cpus, bool):
        raise ValueError(message)  # ruff: ignore[type-check-without-type-error]
    if not isinstance(num_cpus, int):
        raise TypeError(message)
    if num_cpus == AUTO_RESOURCE:
        return _detect_num_cpus()
    if num_cpus < 1:
        raise ValueError(message)
    return num_cpus


def _resolve_num_gpus(num_gpus: object) -> int | float:
    """Validate an explicit GPU budget or count visible CUDA devices."""
    message = "num_gpus must be -1 or a finite non-negative number."
    if isinstance(num_gpus, bool):
        raise ValueError(message)  # ruff: ignore[type-check-without-type-error]
    if not isinstance(num_gpus, (int, float)):
        raise TypeError(message)
    if num_gpus == AUTO_RESOURCE:
        torch = import_module("torch")

        return (
            int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        )
    if num_gpus < 0 or (
        isinstance(num_gpus, float) and not math.isfinite(num_gpus)
    ):
        raise ValueError(message)
    return num_gpus


def _detect_memory_bytes() -> int:
    """Use the tightest physical or finite Cgroup memory limit."""
    limits = [psutil.virtual_memory().total]
    for path in (CGROUP_MEMORY_MAX, CGROUP_MEMORY_LIMIT):
        try:
            limit = int(_read_cgroup(path))
        except ValueError:
            continue
        if 0 < limit < CGROUP_UNLIMITED_BYTES:
            limits.append(limit)
    return min(limits)


def _gpu_slots(num_gpus: float) -> int:
    """Count the full GPU allocations available to folds."""
    return int(num_gpus // MODEL_NUM_GPUS)


def _select_fold_strategy(num_gpus: float, num_bag_folds: int) -> str:
    """Select local parallelism when at least two folds can run."""
    if _gpu_slots(num_gpus) > 1 and num_bag_folds > 1:
        return PARALLEL_FOLD_STRATEGY
    return FOLD_FITTING_STRATEGY


def _resolve_memory_limit(memory_limit: object, strategy: str) -> int | float:
    """Resolve the AutoGluon soft memory limit in GiB."""
    message = "memory_limit must be -1 or a finite positive number in GiB."
    if isinstance(memory_limit, bool):
        raise ValueError(message)  # ruff: ignore[type-check-without-type-error]
    if not isinstance(memory_limit, (int, float)):
        raise TypeError(message)
    if memory_limit == AUTO_RESOURCE:
        ratio = (
            PARALLEL_MEMORY_RATIO
            if strategy == PARALLEL_FOLD_STRATEGY
            else SEQUENTIAL_MEMORY_RATIO
        )
        return round(_detect_memory_bytes() / GIB_BYTES * ratio, 2)
    if memory_limit <= 0 or (
        isinstance(memory_limit, float) and not math.isfinite(memory_limit)
    ):
        raise ValueError(message)
    return memory_limit


def resolve_fit_resources(fit_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Copy fit options and replace automatic resource requests."""
    resolved = deepcopy(fit_kwargs)
    resolved["num_gpus"] = _resolve_num_gpus(resolved["num_gpus"])
    resolved["num_cpus"] = _resolve_num_cpus(resolved["num_cpus"])
    if resolved.get("memory_limit") is not None:
        strategy = _select_fold_strategy(
            resolved["num_gpus"], int(resolved.get("num_bag_folds", 1))
        )
        resolved["memory_limit"] = _resolve_memory_limit(
            resolved["memory_limit"], strategy
        )
    return resolved


def _candidate_resources(
    num_gpus: float, num_cpus: int | None, num_bag_folds: int | None
) -> dict[str, int | float]:
    """Cap GPU usage and divide CPUs among parallel folds."""
    resources = {"num_gpus": min(num_gpus, MODEL_NUM_GPUS)}
    gpu_slots = _gpu_slots(num_gpus)
    if (
        gpu_slots > 1
        and num_cpus is not None
        and (num_bag_folds is None or num_bag_folds > 1)
    ):
        parallel_folds = (
            gpu_slots
            if num_bag_folds is None
            else min(num_bag_folds, gpu_slots)
        )
        resources["num_cpus"] = max(1, num_cpus // parallel_folds)
    return resources


def _prepare_candidate(
    candidate: dict[str, Any],
    family: str,
    index: int,
    priority: int,
    resources: dict[str, int | float],
) -> None:
    """Set family overrides, resources and identity."""
    candidate.pop("ag.min_rows", None)
    if family == "TABICL":
        candidate["ag.max_rows"] = TABICL_MAX_ROWS
    elif family == "TABPFN-3":
        candidate["inference_config/ENABLE_GPU_PREPROCESSING"] = (
            TABPFN3_ENABLE_GPU_PREPROCESSING
        )
    candidate.setdefault("ag_args_fit", {}).update(resources)
    ag_args = candidate.setdefault("ag_args", {})
    ag_args["name_suffix"] = f"{ag_args.get('name_suffix', '')}_c{index:02d}"
    ag_args["priority"] = priority


def build_hyperparameters(
    num_gpus: int | float,  # ruff: ignore[redundant-numeric-union]
    *,
    num_cpus: int | None = None,
    num_bag_folds: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build nine independent candidates with capped GPU budgets."""
    foundation = get_hyperparameter_config(FOUNDATION_PORTFOLIO)
    hyperparameters = deepcopy(
        {family: foundation[family] for family in FOUNDATION_MODELS}
    )
    hyperparameters["TABM"] = [
        {},
        *deepcopy(get_hyperparameter_config(GPU_PORTFOLIO)["TABM"]),
    ]

    resources = _candidate_resources(num_gpus, num_cpus, num_bag_folds)
    priority = sum(len(candidates) for candidates in hyperparameters.values())
    for family, candidates in hyperparameters.items():
        for index, candidate in enumerate(candidates, 1):
            _prepare_candidate(candidate, family, index, priority, resources)
            priority -= 1
    return hyperparameters


def _get_uninitialized_ray(strategy: str) -> ModuleType | None:
    """Return Ray if parallel folds need a new instance."""
    if strategy != PARALLEL_FOLD_STRATEGY:
        return None
    try:
        ray = import_module("ray")
    except ImportError:
        return None
    return None if ray.is_initialized() else ray


def run_autogluon(
    train_data: pd.DataFrame | str,
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    random_state: int,
) -> TabularPredictor:
    """Fit folds using the available resources and log the outcomes."""
    resolved_fit_kwargs = resolve_fit_resources(fit_kwargs)
    resolved_predictor_kwargs = deepcopy(predictor_kwargs)
    resolved_predictor_kwargs["verbosity"] = 3
    resolved_predictor_kwargs["learner_kwargs"] = {
        "random_state": random_state
    }
    resolved_fit_kwargs.update(deepcopy(FIT_OPTIONS))
    resolved_fit_kwargs.setdefault("time_limit", None)
    num_gpus = resolved_fit_kwargs["num_gpus"]
    num_bag_folds = int(resolved_fit_kwargs.get("num_bag_folds", 1))
    strategy = _select_fold_strategy(num_gpus, num_bag_folds)
    resolved_fit_kwargs["ag_args_ensemble"] = {
        "fold_fitting_strategy": strategy,
        "model_random_seed": random_state,
        "vary_seed_across_folds": True,
    }
    resolved_fit_kwargs["refit_full"] = False
    resolved_fit_kwargs["set_best_to_refit_full"] = False
    resolved_fit_kwargs["hyperparameters"] = build_hyperparameters(
        num_gpus,
        num_cpus=resolved_fit_kwargs["num_cpus"],
        num_bag_folds=num_bag_folds,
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
    local_ray = _get_uninitialized_ray(strategy)
    start = perf_counter()
    try:
        predictor = predictor.fit(train_data=train_data, **resolved_fit_kwargs)
    finally:
        if local_ray is not None and local_ray.is_initialized():
            local_ray.shutdown()
            logger.info("Shut down local Ray after %s", strategy)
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


def select_teachers(predictor: TabularPredictor) -> dict[str, Any]:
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


def _teacher_record(row: pd.Series, role: str) -> dict[str, Any]:
    """Describe the selected teacher before refit."""
    return {
        "role": role,
        "original_model": str(row["model"]),
        "original_score_val": float(row["score_val"]),
    }


def refit_teachers(
    predictor: TabularPredictor,
    selection: dict[str, Any],
    resources: dict[str, Any],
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
        message = f"Native refit did not produce teacher {winner!r}."
        raise RuntimeError(message)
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
    predictor: TabularPredictor, item: dict[str, Any], mapping: dict[str, str]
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


def train_teachers(
    train_data: pd.DataFrame | str,
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    random_state: int,
) -> dict[str, Any]:
    """Fit and refit teachers, and persist the selected default."""
    resources = resolve_fit_resources(fit_kwargs)
    predictor = run_autogluon(
        train_data, predictor_kwargs, resources, random_state
    )
    selection = select_teachers(predictor)
    refitted = refit_teachers(predictor, selection, resources)
    teacher = refitted["teacher_model"]
    predictor.set_model_best(teacher, save_trainer=True)
    return {
        "predictor": predictor,
        "teacher_model": teacher,
        "winner_original": selection["winner"],
        "refit_map": refitted["refit_map"],
        "records": refitted["records"],
    }


def export_model(
    predictor: TabularPredictor, model_name: str, output_path: Path
) -> dict[str, Any]:
    """Export and reload a model without changing the source default."""
    deployment = predictor.clone(path=str(output_path), return_clone=True)
    selected_model = (
        deployment.model_best if model_name == "best" else model_name
    )
    # Select before pruning: refit models may have no validation timing.
    deployment.set_model_best(selected_model, save_trainer=True)
    deployment.delete_models(models_to_keep=selected_model, dry_run=False)
    deployment.save_space()
    clone_path = deployment.path
    started = perf_counter()
    deployment = TabularPredictor.load(str(clone_path))
    return {
        "predictor": deployment,
        "load_seconds": perf_counter() - started,
    }
