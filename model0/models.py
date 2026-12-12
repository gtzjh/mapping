"""Train and refit AutoGluon teachers, and export deployment copies.

根据教师训练表、留出空间折及资源配置返回预测器和候选状态。
使用 TabPFN-3、TabICLv2、TabDPT-Turbo、TabM 和 NN_TORCH。
沿用调用方的空间折、指标、预算和种子。
合并 21 个固定和 38 个预采样配置。
按家族顺序执行单轮 L1 bagging。关闭原生 HPO。
L2 加权集成的贪心选择上限为 80 步。
在同一预测器追加两个以折外概率为特征的 stacker。
资源参数为 -1 时探测可见 GPU、CPU 亲和性及容器和宿主机配额。
至少有两个 GPU 折槽位和两个折时使用 Ray 并行。
教师训练要求 CUDA 可用且至少有一张卡的预算。
每折使用一张卡并按并发折数分配 CPU。
自动内存上限为配额的 65% (并行) 或 80% (串行)。
拟合结束或失败后回收本次启动的 Ray。单卡串行拟合各折。
联合 refit 可用 L2 和最佳 L1。使用留出空间折选出实际 FULL 教师。
蒸馏由独立模块承担。本模块保留源预测器缓存。
部署时克隆源预测器并在副本中选定默认模型后裁剪及重载。
内部 refit_folds 沿用官方默认。框架记录单候选失败和约束跳过。
其余成功候选继续参与选模。
"""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
import json
import logging
import math
from operator import itemgetter
import os
from pathlib import Path

# AutoGluon loads the OOF artifacts. Handle its corrupt-artifact error.
from pickle import UnpicklingError  # ruff: ignore[suspicious-pickle-import]
from time import perf_counter
from types import ModuleType
from typing import Any

from autogluon.core.utils.exceptions import ConstraintViolationError
from autogluon.core.utils.exceptions import InsufficientTime
from autogluon.core.utils.exceptions import NoGPUError
from autogluon.core.utils.exceptions import NotEnoughCudaMemoryError
from autogluon.core.utils.exceptions import NotEnoughMemoryError
from autogluon.core.utils.exceptions import NotValidStacker
from autogluon.core.utils.exceptions import NoValidFeatures
from autogluon.tabular import TabularPredictor
from autogluon.tabular.configs.hyperparameter_configs import (
    get_hyperparameter_config,
)
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score

logger = logging.getLogger(__name__)

RECOVERABLE_ERRORS = (
    MemoryError,
    OSError,
    RuntimeError,
    ValueError,
    ConstraintViolationError,
    InsufficientTime,
    NoGPUError,
    NotEnoughCudaMemoryError,
    NotEnoughMemoryError,
    NotValidStacker,
    NoValidFeatures,
)

# 固定官方参数组合的日期以避免跟随预设别名更换候选。
FOUNDATION_PORTFOLIO = "noncommercial_2026_08_05"
GPU_PORTFOLIO = "zeroshot_2025_12_18_gpu"

# 每个候选最多使用一张 GPU 且不超过调用方预算。
# TabICL 和 TabDPT-Turbo 最多接受 50 万行。
MODEL_NUM_GPUS = 1
FOUNDATION_MAX_ROWS = 500_000
FOUNDATION_OPTIONS: dict[str, dict[str, Any]] = {
    # 使用 CPU 预处理以避开 PPU 上的 QR 分解崩溃。
    "TABPFN-3": {"inference_config/ENABLE_GPU_PREPROCESSING": False},
    "TABICL": {"ag.max_rows": FOUNDATION_MAX_ROWS},
    "TABDPT-TURBO": {"ag.max_rows": FOUNDATION_MAX_ROWS},
}
TABPFN3_CHECKPOINTS = (
    "tabpfn-v3-classifier-v3_default.ckpt",
    "tabpfn-v3-classifier-v3_20260417_multiclass.ckpt",
    "tabpfn-v3-classifier-v3_20260506_ood.ckpt",
)
TABM_EXPLICIT_OPTIONS = {
    "num_emb_type": "pwl",
    "gradient_clipping_norm": 1.0,
    "patience": 16,
    "share_training_batches": False,
    "allow_amp": False,
    "batch_size": "auto",
}

# k 档位对应可选宽度、深度和学习率上限。每档两种结构各采样两次。
TABM_RANDOM_CAPACITY = {
    16: (range(512, 1025, 128), (2, 4), 0.003),
    32: (range(768, 1537, 128), (3, 5), 0.003),
    64: (range(1024, 2049, 128), (4, 6), 0.0015),
}
TABDPT_RANDOM_CONTEXTS = (4096, 8192, 16384, 32768, None)
TABICL_RANDOM_NORMALIZERS = (
    ("none", "power"),
    ("none", "power", "quantile_rtdl"),
    ("none", "power", "robust"),
    "quantile_rtdl",
    "power",
    "none",
)
MAX_CANDIDATE_DRAWS = 256
_TABM_SMALL_BIN_PROBABILITY = 0.5
_ZERO_REGULARIZATION_PROBABILITY = 0.25
# Pinned wrapper defaults for search dimensions that fixed anchors omit.
_TEACHER_PARAMETER_DEFAULTS: dict[str, dict[str, Any]] = {
    "TABPFN-3": {
        "zip_model_path": dict.fromkeys(
            ("binary", "multiclass"), TABPFN3_CHECKPOINTS[0]
        ),
        "n_estimators": 8,
        "balance_probabilities": False,
        "softmax_temperature": 0.9,
        "average_before_softmax": False,
    },
    "TABICL": {
        "n_estimators": 8,
        "norm_methods": None,
        "outlier_threshold": 4.0,
        "softmax_temperature": 0.9,
        "average_logits": True,
        "feat_shuffle_method": "latin",
        "checkpoint_version": "tabicl-classifier-v2-20260212.ckpt",
    },
    "TABDPT-TURBO": {
        "context_size": None,
        "context_reduction": "subsample",
        "n_ensembles": 8,
        "batch_size": None,
        "normalizer": "standard",
        "temperature": 1.0,
        "clip_sigma": 8,
    },
    "TABM": {
        **TABM_EXPLICIT_OPTIONS,
        "arch_type": "tabm-mini",
        "tabm_k": 32,
        "n_blocks": "auto",
        "d_block": 512,
        "num_emb_n_bins": 48,
        "d_embedding": 16,
        "lr": 0.002,
        "dropout": 0.1,
        "weight_decay": 0.0003,
    },
    "NN_TORCH": {
        "num_layers": 4,
        "hidden_size": 128,
        "activation": "relu",
        "use_batchnorm": False,
        "optimizer": "adam",
        "learning_rate": 0.0003,
        "dropout_prob": 0.1,
        "weight_decay": 0.000001,
        "batch_size": None,
        "max_batch_size": 512,
        "proc.skew_threshold": 0.99,
    },
}
_RESOURCE_PARAMETERS = frozenset(
    {
        "num_cpus",
        "num_gpus",
        "max_memory_usage_ratio",
        "max_gpu_memory_usage_ratio",
    }
)

# 选取各基础模型最新版本的官方配置。
FOUNDATION_MODELS = ("TABPFN-3", "TABICL", "TABDPT-TURBO")

TEACHER_L2_MODELS = (
    ("weighted", "WeightedEnsemble_L2"),
    ("stacking_lgbm", "LightGBM_STACK_BAG_L2"),
    ("stacking_nntorch", "NeuralNetTorch_STACK_BAG_L2"),
)
STACK_BASE_MODEL_LIMITS = {"max_base_models": 0, "max_base_models_per_type": 0}
TEACHER_STACK_HYPERPARAMETERS = {
    "GBM": {
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.05,
        "num_boost_round": 200,
        "min_data_in_leaf": 20,
        "ag.num_gpus": 0,
    },
    "NN_TORCH": {
        "num_layers": 2,
        "hidden_size": 64,
        "learning_rate": 0.001,
        "num_epochs": 40,
        "epochs_wo_improve": 8,
        "dropout_prob": 0.1,
        "max_batch_size": 512,
    },
}

# 时限、空间折数、评价指标和总资源由调用方配置。
FIT_OPTIONS = {
    "presets": "noncommercial",
    "num_bag_sets": 1,
    "num_stack_levels": 0,
    "dynamic_stacking": False,
    "fit_weighted_ensemble": True,
    "aux_kwargs": {
        "child_hyperparameters": {"ensemble_size": 80},
        "ag_args_ensemble": STACK_BASE_MODEL_LIMITS,
    },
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


def _apply_candidate_limits(candidate: dict[str, Any], family: str) -> None:
    """Apply family eligibility and preprocessing options."""
    candidate.pop("ag.min_rows", None)
    candidate.update(FOUNDATION_OPTIONS.get(family, {}))


def _prepare_candidate(
    candidate: dict[str, Any],
    index: int,
    priority: int,
    resources: dict[str, int | float],
) -> None:
    """Set fold resources and the candidate's identity."""
    candidate.setdefault("ag_args_fit", {}).update(resources)
    ag_args = candidate.setdefault("ag_args", {})
    ag_args["name_suffix"] = f"{ag_args.get('name_suffix', '')}_c{index:02d}"
    ag_args["priority"] = priority


def _tabpfn3_checkpoint(checkpoint: str) -> dict[str, str]:
    """Use one TabPFN-3 classifier checkpoint for both label types."""
    return {"binary": checkpoint, "multiclass": checkpoint}


def _fixed_tabm_candidates() -> list[dict[str, Any]]:
    """Keep the six TabM anchors and add four larger configurations."""
    official = deepcopy(get_hyperparameter_config(GPU_PORTFOLIO)["TABM"])
    for candidate in official:
        # AutoGluon reads allow_amp and defaults to False.
        candidate.setdefault("allow_amp", candidate.pop("amp", False))
    added = [
        {
            "arch_type": "tabm",
            "tabm_k": 32,
            "n_blocks": 4,
            "d_block": 1024,
            "num_emb_n_bins": 16,
            "d_embedding": 16,
            "lr": 0.001,
            "dropout": 0.1,
            "weight_decay": 0.0003,
        },
        {
            "arch_type": "tabm",
            "tabm_k": 64,
            "n_blocks": 5,
            "d_block": 1536,
            "num_emb_n_bins": 16,
            "d_embedding": 24,
            "lr": 0.0008,
            "dropout": 0.15,
            "weight_decay": 0.0003,
        },
        {
            "arch_type": "tabm-mini",
            "tabm_k": 64,
            "n_blocks": 5,
            "d_block": 1536,
            "num_emb_n_bins": 8,
            "d_embedding": 24,
            "lr": 0.0008,
            "dropout": 0.1,
            "weight_decay": 0.0003,
        },
        {
            "arch_type": "tabm",
            "tabm_k": 32,
            "n_blocks": 6,
            "d_block": 2048,
            "num_emb_n_bins": 8,
            "d_embedding": 32,
            "lr": 0.001,
            "dropout": 0.1,
            "weight_decay": 0.001,
        },
    ]
    return [
        {},
        *official,
        *[
            {
                **TABM_EXPLICIT_OPTIONS,
                **candidate,
                "ag_args": {"name_suffix": f"_m{index:02d}"},
            }
            for index, candidate in enumerate(added, 6)
        ],
    ]


def _fixed_nn_torch_candidates() -> list[dict[str, Any]]:
    """Use the default Torch model and three larger MLPs."""
    added = [
        {
            "num_layers": 4,
            "hidden_size": 512,
            "activation": "relu",
            "learning_rate": 0.001,
            "dropout_prob": 0.1,
            "weight_decay": 0.0001,
            "batch_size": 512,
            "proc.skew_threshold": 100.0,
        },
        {
            "num_layers": 5,
            "hidden_size": 1024,
            "activation": "elu",
            "learning_rate": 0.0005,
            "dropout_prob": 0.15,
            "weight_decay": 0.0001,
            "batch_size": 1024,
            "proc.skew_threshold": 100.0,
        },
        {
            "num_layers": 6,
            "hidden_size": 1024,
            "activation": "relu",
            "learning_rate": 0.0003,
            "dropout_prob": 0.2,
            "weight_decay": 0.001,
            "batch_size": 512,
            "proc.skew_threshold": 0.99,
        },
    ]
    return [
        {},
        *[
            {
                **candidate,
                "use_batchnorm": True,
                "optimizer": "adamw",
                "max_batch_size": candidate["batch_size"],
                "ag_args": {"name_suffix": f"_n{index:02d}"},
            }
            for index, candidate in enumerate(added, 1)
        ],
    ]


def _build_fixed_candidates() -> dict[str, list[dict[str, Any]]]:
    """Return independent fixed candidates in teacher family order."""
    foundation = get_hyperparameter_config(FOUNDATION_PORTFOLIO)
    hyperparameters = deepcopy(
        {family: foundation[family] for family in FOUNDATION_MODELS}
    )
    hyperparameters["TABPFN-3"].extend(
        {
            "zip_model_path": _tabpfn3_checkpoint(checkpoint),
            "n_estimators": 32,
            "balance_probabilities": False,
            "softmax_temperature": 0.9,
            "average_before_softmax": False,
            "ag_args": {"name_suffix": f"_p{index:02d}"},
        }
        for index, checkpoint in enumerate(TABPFN3_CHECKPOINTS[1:], 1)
    )
    hyperparameters["TABICL"].append(
        {
            "n_estimators": 32,
            "norm_methods": ["none", "power", "quantile_rtdl"],
            "outlier_threshold": 4.0,
            "softmax_temperature": 0.9,
            "average_logits": True,
            "feat_shuffle_method": "latin",
            "ag_args": {"name_suffix": "v2_i01"},
        }
    )
    hyperparameters["TABDPT-TURBO"].append(
        {
            "normalizer": "standard",
            "temperature": 1.0,
            "clip_sigma": 8,
            "context_reduction": "subsample",
            "context_size": None,
            "n_ensembles": 32,
            "batch_size": None,
            "ag_args": {"name_suffix": "_d01"},
        }
    )
    hyperparameters["TABM"] = _fixed_tabm_candidates()
    hyperparameters["NN_TORCH"] = _fixed_nn_torch_candidates()
    for family, candidates in hyperparameters.items():
        for candidate in candidates:
            _apply_candidate_limits(candidate, family)
    return hyperparameters


def _tabpfn_strata(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Independently shuffle the four TabPFN quota dimensions."""
    checkpoints = [*TABPFN3_CHECKPOINTS, str(rng.choice(TABPFN3_CHECKPOINTS))]
    estimators = [16, 16, 32, 32]
    balance = [False, False, True, True]
    average = balance.copy()
    for values in (checkpoints, estimators, balance, average):
        rng.shuffle(values)
    return [
        {
            "zip_model_path": _tabpfn3_checkpoint(checkpoint),
            "n_estimators": count,
            "balance_probabilities": balanced,
            "average_before_softmax": logits,
        }
        for checkpoint, count, balanced, logits in zip(
            checkpoints, estimators, balance, average, strict=True
        )
    ]


def _tabdpt_strata(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Allocate four contexts, alternating modes in finite slots."""
    modes = ("subsample", "subsample-balanced")
    mode_index = int(rng.integers(len(modes)))
    strata = []
    for _ in range(4):
        index = int(rng.integers(len(TABDPT_RANDOM_CONTEXTS)))
        context = TABDPT_RANDOM_CONTEXTS[index]
        mode = "subsample"
        if context is not None:
            mode = modes[mode_index]
            mode_index = 1 - mode_index
        strata.append({"context_size": context, "context_reduction": mode})
    return strata


def _sampling_strata(
    family: str, rng: np.random.Generator
) -> list[dict[str, Any]]:
    """Allocate family coverage before sampling free dimensions."""
    if family == "TABPFN-3":
        return _tabpfn_strata(rng)
    if family == "TABDPT-TURBO":
        return _tabdpt_strata(rng)
    strata: list[dict[str, Any]]
    if family == "TABICL":
        strata = [
            {"average_logits": average}
            for average in (False, False, True, True)
        ]
    elif family == "TABM":
        strata = [
            {"tabm_k": k, "arch_type": arch}
            for k in TABM_RANDOM_CAPACITY
            for arch in ("tabm", "tabm-mini", "tabm", "tabm-mini")
        ]
    else:
        quadrants = [
            (activation, use_batchnorm)
            for activation in ("relu", "elu")
            for use_batchnorm in (False, True)
        ]
        rng.shuffle(quadrants)
        strata = [
            {"activation": activation, "use_batchnorm": use_batchnorm}
            for activation, use_batchnorm in quadrants * 3 + quadrants[:2]
        ]
    rng.shuffle(strata)
    return strata


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    """Draw a number uniformly on the log scale."""
    return math.exp(float(rng.uniform(math.log(low), math.log(high))))


def _draw_tabm_candidate(
    rng: np.random.Generator, stratum: dict[str, Any]
) -> dict[str, Any]:
    """Draw TabM parameters for an assigned k and architecture."""
    widths, (min_depth, max_depth), max_lr = TABM_RANDOM_CAPACITY[
        stratum["tabm_k"]
    ]
    bins = (2, 17) if rng.random() < _TABM_SMALL_BIN_PROBABILITY else (17, 129)
    return {
        **TABM_EXPLICIT_OPTIONS,
        **stratum,
        "d_block": int(rng.choice(widths)),
        "n_blocks": int(rng.integers(min_depth, max_depth + 1)),
        "lr": _log_uniform(rng, 0.0003, max_lr),
        "num_emb_n_bins": int(rng.integers(*bins)),
        "d_embedding": int(rng.choice((8, 16, 24, 32))),
        "dropout": (
            0.0
            if rng.random() < _ZERO_REGULARIZATION_PROBABILITY
            else float(rng.uniform(0.05, 0.45))
        ),
        "weight_decay": (
            0.0
            if rng.random() < _ZERO_REGULARIZATION_PROBABILITY
            else _log_uniform(rng, 0.0001, 0.1)
        ),
    }


def _draw_nn_torch_candidate(
    rng: np.random.Generator, stratum: dict[str, Any]
) -> dict[str, Any]:
    """Draw NN_TORCH capacity, optimizer and an explicit batch size."""
    batch_size = int(rng.choice((256, 512, 1024)))
    return {
        **stratum,
        "hidden_size": int(rng.choice((256, 384, 512, 768, 1024, 1536))),
        "num_layers": int(rng.integers(2, 7)),
        "learning_rate": _log_uniform(rng, 0.0001, 0.01),
        "dropout_prob": (
            0.0
            if rng.random() < _ZERO_REGULARIZATION_PROBABILITY
            else float(rng.uniform(0.05, 0.5))
        ),
        "optimizer": str(rng.choice(("adam", "adamw"))),
        "weight_decay": (
            0.0
            if rng.random() < _ZERO_REGULARIZATION_PROBABILITY
            else _log_uniform(rng, 0.000001, 0.01)
        ),
        "batch_size": batch_size,
        "max_batch_size": batch_size,
        "proc.skew_threshold": float(rng.choice((0.5, 0.99, 100.0))),
    }


def _draw_teacher_candidate(
    family: str, rng: np.random.Generator, stratum: dict[str, Any]
) -> dict[str, Any]:
    """Draw one candidate governed by the family's assigned stratum."""
    if family == "TABPFN-3":
        return {
            **stratum,
            "softmax_temperature": float(rng.choice((0.75, 0.9, 1.0))),
        }
    if family == "TABICL":
        index = int(rng.integers(len(TABICL_RANDOM_NORMALIZERS)))
        methods = TABICL_RANDOM_NORMALIZERS[index]
        return {
            **stratum,
            "n_estimators": int(rng.choice((16, 32, 48))),
            "norm_methods": (
                list(methods) if isinstance(methods, tuple) else methods
            ),
            "outlier_threshold": float(rng.choice((4.0, 6.0, 8.0))),
            "softmax_temperature": float(rng.choice((0.8, 0.9, 1.0))),
            "feat_shuffle_method": "latin",
        }
    if family == "TABDPT-TURBO":
        return {
            **stratum,
            "n_ensembles": int(rng.choice((16, 32, 64))),
            "normalizer": str(rng.choice(("standard", "robust", "power"))),
            "temperature": float(rng.uniform(0.7, 1.0)),
            "clip_sigma": 8,
            "batch_size": None,
        }
    if family == "TABM":
        return _draw_tabm_candidate(rng, stratum)
    return _draw_nn_torch_candidate(rng, stratum)


def _candidate_key(family: str, candidate: dict[str, Any]) -> str:
    """Identify a candidate by its effective model parameters."""
    parameters = {
        **_TEACHER_PARAMETER_DEFAULTS[family],
        **{
            name: value
            for name, value in candidate.items()
            if name.removeprefix("ag.") not in _RESOURCE_PARAMETERS
        },
    }
    for group, excluded in (
        ("ag_args", {"name_suffix", "name", "priority"}),
        ("ag_args_fit", _RESOURCE_PARAMETERS),
    ):
        settings = {
            name: value
            for name, value in parameters.pop(group, {}).items()
            if name.removeprefix("ag.") not in excluded
        }
        if settings:
            parameters[group] = settings
    if family == "TABDPT-TURBO" and parameters["context_size"] is None:
        parameters["context_reduction"] = "subsample"
    elif family == "TABICL":
        methods = parameters["norm_methods"] or ["none", "power"]
        parameters["norm_methods"] = (
            [methods] if isinstance(methods, str) else methods
        )
    return json.dumps(parameters, sort_keys=True)


def _draw_unique_candidate(
    family: str,
    rng: np.random.Generator,
    stratum: dict[str, Any],
    seen: set[str],
) -> dict[str, Any]:
    """Fill one quota slot, redrawing parameters that coincide."""
    for _ in range(MAX_CANDIDATE_DRAWS):
        candidate = _draw_teacher_candidate(family, rng, stratum)
        _apply_candidate_limits(candidate, family)
        key = _candidate_key(family, candidate)
        if key not in seen:
            seen.add(key)
            candidate.setdefault("ag_args", {})["name_suffix"] = "_random"
            return candidate
    message = f"Could not draw a unique {family} teacher for {stratum!r}."
    raise RuntimeError(message)


def _add_random_candidates(
    hyperparameters: dict[str, list[dict[str, Any]]], random_state: int
) -> None:
    """Extend fixed lists using independently seeded random streams."""
    seeds = np.random.SeedSequence(random_state).spawn(len(hyperparameters))
    for (family, candidates), seed in zip(
        hyperparameters.items(), seeds, strict=True
    ):
        rng = np.random.default_rng(seed)
        seen = {_candidate_key(family, candidate) for candidate in candidates}
        candidates.extend(
            _draw_unique_candidate(family, rng, stratum, seen)
            for stratum in _sampling_strata(family, rng)
        )


def build_hyperparameters(
    num_gpus: int | float,  # ruff: ignore[redundant-numeric-union]
    *,
    random_state: int,
    num_cpus: int | None = None,
    num_bag_folds: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build fixed and seeded random candidates within the budget."""
    hyperparameters = _build_fixed_candidates()
    _add_random_candidates(hyperparameters, random_state)
    resources = _candidate_resources(num_gpus, num_cpus, num_bag_folds)
    priority = sum(len(candidates) for candidates in hyperparameters.values())
    for candidates in hyperparameters.values():
        for index, candidate in enumerate(candidates, 1):
            _prepare_candidate(candidate, index, priority, resources)
            priority -= 1
    return hyperparameters


def _require_teacher_gpu(
    num_gpus: int | float,  # ruff: ignore[redundant-numeric-union]
) -> None:
    """Require a full GPU budget and CUDA for teacher fit."""
    if num_gpus < MODEL_NUM_GPUS:
        message = (
            "Teacher training requires at least one CUDA GPU, "
            f"got num_gpus={num_gpus}."
        )
        raise RuntimeError(message)
    if not import_module("torch").cuda.is_available():
        message = "Teacher training requires CUDA, but CUDA is unavailable."
        raise RuntimeError(message)


def _get_uninitialized_ray(strategy: str) -> ModuleType | None:
    """Return Ray if parallel folds need a new instance."""
    if strategy != PARALLEL_FOLD_STRATEGY:
        return None
    try:
        ray = import_module("ray")
    except ImportError:
        return None
    return None if ray.is_initialized() else ray


def _fit_teacher_stackers(
    predictor: TabularPredictor, fit_kwargs: dict[str, Any], started_at: float
) -> None:
    """Add probability-only stackers to the fitted teacher predictor."""
    weighted_name = TEACHER_L2_MODELS[0][1]
    if weighted_name in predictor.model_names(level=2):
        logger.info(
            "%s OOF input candidates: %s",
            weighted_name,
            predictor.model_names(stack_name="core", level=1),
        )
        weighted_info = predictor.model_info(weighted_name)["stacker_info"]
        logger.info(
            "%s inference dependencies: %s",
            weighted_name,
            weighted_info["base_model_names"],
        )
    time_limit = fit_kwargs["time_limit"]
    deadline = None if time_limit is None else started_at + time_limit
    if deadline is not None and perf_counter() >= deadline:
        logger.info("Skipping teacher stackers: %s", "fit budget exhausted")
        return

    base_names = _teacher_stack_bases(predictor)
    if not base_names:
        logger.info("Skipping teacher stackers: %s", "no usable L1 OOF inputs")
        return

    hyperparameters = deepcopy(TEACHER_STACK_HYPERPARAMETERS)
    num_gpus = fit_kwargs["num_gpus"]
    hyperparameters["NN_TORCH"]["ag.num_gpus"] = min(num_gpus, MODEL_NUM_GPUS)
    extra_started = perf_counter()
    remaining = None if deadline is None else deadline - extra_started
    if remaining is not None and remaining <= 0:
        logger.info("Skipping teacher stackers: %s", "fit budget exhausted")
        return

    predictor.fit_extra(
        hyperparameters=hyperparameters,
        time_limit=remaining,
        base_model_names=base_names,
        fit_weighted_ensemble=False,
        num_stack_levels=0,
        num_cpus=fit_kwargs["num_cpus"],
        num_gpus=num_gpus,
        memory_limit=fit_kwargs.get("memory_limit", "auto"),
        fit_strategy=fit_kwargs["fit_strategy"],
        ag_args={"name_suffix": "_STACK"},
        ag_args_ensemble={
            **fit_kwargs["ag_args_ensemble"],
            "use_orig_features": False,
            **STACK_BASE_MODEL_LIMITS,
        },
    )
    logger.info(
        "Teacher stacker fit time: %.2f seconds",
        perf_counter() - extra_started,
    )


def _teacher_stack_bases(predictor: TabularPredictor) -> list[str]:
    """Collect compatible OOF sources in first-fit model order."""
    originals = predictor.model_names(stack_name="core", level=1)
    if not originals:
        return []
    eligible = set(
        predictor.model_names(stack_name="core", level=1, can_infer=True)
    )
    scores = predictor.leaderboard().set_index("model")["score_val"]
    _, labels = predictor.load_data_internal(return_X=False)
    base_names = []
    excluded = {}
    for name in originals:
        if name not in eligible:
            excluded[name] = "model cannot infer"
            continue
        if pd.isna(scores.get(name)) or not math.isfinite(scores[name]):
            excluded[name] = "no finite validation score"
            continue
        try:
            _check_teacher_oof(predictor, name, labels.index)
        except (
            AssertionError,
            EOFError,
            OSError,
            UnpicklingError,
            ValueError,
        ) as error:
            excluded[name] = f"{type(error).__name__}: {error}"
        else:
            base_names.append(name)
    logger.info(
        "Teacher stacker OOF inputs (%d): %s", len(base_names), base_names
    )
    logger.info("Excluded teacher stacker OOF inputs: %s", excluded)
    return base_names


def _check_teacher_oof(
    predictor: TabularPredictor, model: str, train_index: pd.Index
) -> None:
    """Check OOF probabilities against the training index."""
    oof = predictor.predict_proba_oof(model=model, internal_oof=True)
    if not oof.index.equals(train_index) or oof.empty:
        message = "OOF probabilities do not align with internal training rows"
        raise ValueError(message)
    if not np.isfinite(oof.to_numpy()).all():
        message = "OOF probabilities contain non-finite values"
        raise ValueError(message)


def run_autogluon(
    train_data: pd.DataFrame | str,
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    random_state: int,
) -> TabularPredictor:
    """Fit folds using the available resources and log the outcomes."""
    resolved_fit_kwargs = resolve_fit_resources(fit_kwargs)
    num_gpus = resolved_fit_kwargs["num_gpus"]
    _require_teacher_gpu(num_gpus)
    resolved_predictor_kwargs = deepcopy(predictor_kwargs)
    resolved_predictor_kwargs["verbosity"] = 3
    resolved_predictor_kwargs["learner_kwargs"] = {
        "random_state": random_state
    }
    resolved_fit_kwargs.update(deepcopy(FIT_OPTIONS))
    resolved_fit_kwargs.setdefault("time_limit", None)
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
        random_state=random_state,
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
        logger.info(
            "L1 and weighted ensemble fit time: %.2f seconds",
            perf_counter() - start,
        )
        _fit_teacher_stackers(predictor, resolved_fit_kwargs, start)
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
    logger.info("Default model after fit: %s", predictor.model_best)
    return predictor


def _fitted_teacher_records(
    predictor: TabularPredictor,
) -> list[dict[str, Any]]:
    """Enumerate the required L2s and the strongest available L1."""
    leaderboard = predictor.leaderboard().set_index("model", drop=False)
    scores = pd.to_numeric(leaderboard["score_val"])
    best_l1 = leaderboard.loc[
        (leaderboard["stack_level"] == 1)
        & leaderboard["can_infer"]
        & np.isfinite(scores)
    ].sort_values("score_val", ascending=False, kind="stable")
    l1_record = {
        "role": "teacher_l1",
        "original_model": None,
        "original_score_val": None,
        "fit_status": "skipped",
        "error": "No fitted L1 with a finite score can infer.",
    }
    if not best_l1.empty:
        row = best_l1.iloc[0]
        l1_record.update(
            original_model=str(row["model"]),
            original_score_val=float(row["score_val"]),
            fit_status="success",
            error="",
        )
    failures = _teacher_failure_messages(predictor)
    return [
        l1_record,
        *[
            _fitted_l2_record(leaderboard, kind, name, failures.get(name, ""))
            for kind, name in TEACHER_L2_MODELS
        ],
    ]


def _teacher_failure_messages(predictor: TabularPredictor) -> dict[str, str]:
    """Keep framework exception types and messages."""
    return {
        row.model: f"{row.exc_type}: {row.exc_str}"
        for row in predictor.model_failures().itertuples(index=False)
    }


def _fitted_l2_record(
    leaderboard: pd.DataFrame, kind: str, name: str, failure: str
) -> dict[str, Any]:
    """Describe each planned original even when training skipped it."""
    record: dict[str, Any] = {
        "teacher_kind": kind,
        "original_model": name,
        "original_score_val": None,
        "fit_status": "failed" if failure else "skipped",
        "error": failure or "The planned L2 was not fitted.",
    }
    if name in leaderboard.index:
        row = leaderboard.loc[name]
        score = row["score_val"]
        finite = pd.notna(score) and math.isfinite(score)
        available = row["can_infer"] and finite
        record.update(
            original_score_val=float(score) if finite else None,
            fit_status="success" if available else "failed",
            error=(
                ""
                if available
                else failure
                or "The fitted L2 cannot infer or has no finite score."
            ),
        )
    return record


def refit_teachers(
    predictor: TabularPredictor,
    candidates: list[dict[str, Any]],
    resources: dict[str, Any],
) -> dict[str, Any]:
    """Refit eligible teachers with their shared dependency graph."""
    names = [
        item["original_model"]
        for item in candidates
        if item["fit_status"] == "success"
    ]
    started = perf_counter()
    mapping = {}
    refit_error = ""
    if names:
        try:
            mapping = predictor.refit_full(
                model=names,
                set_best_to_refit_full=False,
                num_cpus=resources["num_cpus"],
                num_gpus=resources["num_gpus"],
                fit_strategy="sequential",
            )
        except RECOVERABLE_ERRORS as error:
            refit_error = f"{type(error).__name__}: {error}"
            logger.exception("Joint teacher refit failed for %s", names)
    logger.info(
        "Joint teacher refit time: %.2f seconds; mapping: %s",
        perf_counter() - started,
        mapping,
    )
    inferable = (
        set(predictor.model_names(can_infer=True)) if mapping else set()
    )
    failures = _teacher_failure_messages(predictor) if names else {}
    records = [
        _refit_record(
            predictor, item, mapping, inferable, failures, refit_error
        )
        for item in candidates
    ]
    return {"records": records, "refit_map": mapping}


def _refit_record(
    predictor: TabularPredictor,
    item: dict[str, Any],
    mapping: dict[str, str],
    inferable: set[str],
    failures: dict[str, str],
    refit_error: str,
) -> dict[str, Any]:
    """Describe each actual refit model and any first-fold fallback."""
    record = {
        **item,
        "model": None,
        "base_models": [],
        "refit_status": "skipped",
    }
    if item["fit_status"] != "success":
        return record
    original = item["original_model"]
    model_name = mapping.get(original)
    record.update(model=model_name, refit_status="failed")
    if not model_name:
        record["error"] = (
            failures.get(f"{original}_FULL")
            or refit_error
            or f"Native refit produced no mapping for {original}."
        )
    elif model_name not in inferable:
        record["error"] = f"Refitted model {model_name} cannot infer."
    else:
        try:
            record.update(
                _refit_metadata(predictor, original, model_name, failures)
            )
        except RECOVERABLE_ERRORS as error:
            record["error"] = f"{type(error).__name__}: {error}"
            logger.exception(
                "Could not read refit metadata for %s", model_name
            )
    return record


def _refit_metadata(
    predictor: TabularPredictor,
    original: str,
    model_name: str,
    failures: dict[str, str],
) -> dict[str, Any]:
    """Record refit metadata and direct inference dependencies."""
    info = predictor.model_info(original)
    bag = info.get("bagged_info", {})
    model_type = bag.get("child_model_type", info.get("model_type", ""))
    copied = model_type == "TabMModel" or model_name in failures
    if copied:
        logger.warning(
            "%s uses a first-fold copy of %s after refit. %s",
            model_name,
            original,
            failures.get(model_name, ""),
        )
    return {
        "refit_status": "success",
        "original_model_type": model_type,
        "original_child_count": bag.get("num_child_models"),
        "refit_action": "copy_first_fold" if copied else "native_refit",
        "base_models": _active_base_models(predictor, model_name),
    }


def _active_base_models(
    predictor: TabularPredictor, model_name: str
) -> list[str]:
    """Return model graph parents in the stacker's feature order."""
    info = predictor.model_info(model_name).get("stacker_info", {})
    reported = info.get("base_model_names", [])
    # AutoGluon 1.6.1 retains old names in stacker_info after relinking.
    # pylint: disable-next=protected-access
    active = predictor._trainer.get_base_model_names(model_name)
    active_names = set(active)
    ordered = dict.fromkeys([*reported, *active])
    return [name for name in ordered if name in active_names]


def score_teacher_models(
    predictor: TabularPredictor, data: pd.DataFrame, model_names: list[str]
) -> dict[str, dict[str, Any]]:
    """Score specified models against the predictor's fixed classes."""
    if not model_names:
        return {}
    if data.empty:
        return {
            name: {
                "macro_f1": None,
                "accuracy": None,
                "sample_count": 0,
                "status": "skipped",
                "error": "No rows to score.",
            }
            for name in model_names
        }
    class_labels = pd.Index(predictor.class_labels)
    target = class_labels.get_indexer(data[predictor.label])
    if (target < 0).any():
        message = "Scoring labels fall outside predictor.class_labels."
        raise ValueError(message)
    features = data.drop(columns=[predictor.label])

    probabilities: dict[str, Any] | None
    try:
        probabilities = predictor.predict_proba_multi(
            data=features, models=model_names, as_multiclass=True
        )
    except RECOVERABLE_ERRORS as error:
        logger.warning(
            "Teacher prediction batch failed for %s: %s: %s",
            model_names,
            type(error).__name__,
            error,
        )
        probabilities = None
    return {
        name: _score_teacher_model(
            predictor, features, name, class_labels, target, probabilities
        )
        for name in model_names
    }


def _score_teacher_model(
    predictor: TabularPredictor,
    features: pd.DataFrame,
    name: str,
    class_labels: pd.Index,
    target: np.ndarray,
    probabilities: dict[str, Any] | None,
) -> dict[str, Any]:
    """Score one result and isolate expected candidate errors."""
    try:
        if probabilities is None:
            probabilities = predictor.predict_proba_multi(
                data=features, models=[name], as_multiclass=True
            )
        return _teacher_scores(
            probabilities.get(name), features.index, class_labels, target
        )
    except RECOVERABLE_ERRORS as error:
        logger.warning(
            "Teacher scoring failed for %s: %s: %s",
            name,
            type(error).__name__,
            error,
        )
        return {
            "macro_f1": None,
            "accuracy": None,
            "sample_count": None,
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }


def _teacher_scores(
    probabilities: pd.DataFrame | None,
    index: pd.Index,
    class_labels: pd.Index,
    target: np.ndarray,
) -> dict[str, Any]:
    """Validate probability alignment and compute the two metrics."""
    if probabilities is None:
        message = "No prediction probabilities were returned."
        raise ValueError(message)
    if not isinstance(probabilities, pd.DataFrame):
        message = "Prediction probabilities must be a pandas DataFrame."
        raise TypeError(message)
    if not probabilities.index.equals(index):
        message = "Probability index does not match evaluation rows."
        raise ValueError(message)
    if not probabilities.columns.equals(class_labels):
        message = "Probability columns do not match predictor.class_labels."
        raise ValueError(message)
    values = probabilities.to_numpy(dtype=float)
    if not ((values >= 0) & (values <= 1)).all():
        message = "Probabilities contain nonfinite or out-of-range values."
        raise ValueError(message)
    predictions = values.argmax(axis=1)
    return {
        "macro_f1": float(
            f1_score(
                target,
                predictions,
                labels=np.arange(len(class_labels)),
                average="macro",
                zero_division=0,
            )
        ),
        "accuracy": float(accuracy_score(target, predictions)),
        "sample_count": len(target),
        "status": "success",
        "error": "",
    }


def select_teachers(
    predictor: TabularPredictor,
    refitted: dict[str, Any],
    selection_data: pd.DataFrame,
) -> dict[str, Any]:
    """Select the best FULL L2 on the reserved spatial fold."""
    by_kind = {
        row["teacher_kind"]: row
        for row in refitted["records"]
        if "teacher_kind" in row
    }
    candidates = [by_kind[kind] for kind, _ in TEACHER_L2_MODELS]
    usable = [
        row["model"] for row in candidates if row["refit_status"] == "success"
    ]
    start = perf_counter()
    scores = score_teacher_models(predictor, selection_data, usable)
    logger.info(
        "Teacher validation scoring time: %.2f seconds; rows: %d",
        perf_counter() - start,
        len(selection_data),
    )
    candidates = [_validation_record(row, scores) for row in candidates]
    winner = max(
        (row for row in candidates if row["validation_status"] == "success"),
        key=itemgetter("validation_macro_f1", "validation_accuracy"),
        default=None,
    )
    if winner is None:
        reasons = "; ".join(
            f"{row['original_model']}: {row['error']}" for row in candidates
        )
        message = f"No available L2 teacher. {reasons}"
        raise RuntimeError(message)
    winner["selected"] = True
    logger.info(
        "Selected teacher %s: holdout macro-F1=%s, accuracy=%s",
        winner["model"],
        winner["validation_macro_f1"],
        winner["validation_accuracy"],
    )
    records = [
        {
            **row,
            "status": "ready"
            if row["refit_status"] == "success"
            else "failed",
        }
        for row in refitted["records"]
        if row.get("role") == "teacher_l1"
    ]
    records.append({**winner, "role": "teacher_l2", "status": "ready"})
    return {
        "winner_original": winner["original_model"],
        "teacher_model": winner["model"],
        "records": records,
        "teacher_candidates": candidates,
    }


def _validation_record(
    row: dict[str, Any], scores: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Attach held-out validation outcomes to a candidate."""
    score = scores.get(row["model"], {})
    return {
        **row,
        "validation_status": score.get("status", "skipped"),
        "validation_macro_f1": score.get("macro_f1"),
        "validation_accuracy": score.get("accuracy"),
        "selected": False,
        "error": score.get("error", row["error"]),
    }


def train_teachers(
    train_data: pd.DataFrame | str,
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    random_state: int,
    *,
    selection_data: pd.DataFrame,
) -> dict[str, Any]:
    """Fit and refit teachers, and persist the selected default."""
    resources = resolve_fit_resources(fit_kwargs)
    predictor = run_autogluon(
        train_data, predictor_kwargs, resources, random_state
    )
    candidates = _fitted_teacher_records(predictor)
    refitted = refit_teachers(predictor, candidates, resources)
    selection = select_teachers(predictor, refitted, selection_data)
    predictor.set_model_best(selection["teacher_model"], save_trainer=True)
    return {
        "predictor": predictor,
        "refit_map": refitted["refit_map"],
        **selection,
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
