"""Distill students from a separate teacher predictor directory.

输入为保留训练缓存的 AutoGluon 目录、学生训练表、验证表及 CPU/GPU 配额。
目录中的默认模型为教师。学生写入同一副本目录。
本模块自行加载预测器。测试集由调用方独立评估。
NN_TORCH、GBM、CAT 默认各用一组基线和两组内置搜索空间抽样配置。
所有候选共享一次软标签蒸馏。每个家族按验证分数选优。
学生保留蒸馏参数。蒸馏整体异常向上传播。缺失学生记录为失败。
结束或异常时恢复副本默认教师。源教师目录由调用方隔离保存。
"""

from __future__ import annotations

from copy import deepcopy
import logging
from math import isfinite
from pathlib import Path
from typing import Any

from autogluon.common.space import Space
from autogluon.core.constants import MULTICLASS
from autogluon.core.constants import SOFTCLASS
from autogluon.core.searcher.exceptions import ExhaustedSearchSpaceError
from autogluon.core.searcher.local_random_searcher import LocalRandomSearcher
from autogluon.tabular import TabularPredictor
from autogluon.tabular.models.catboost.hyperparameters import (
    searchspaces as cat_spaces,
)
from autogluon.tabular.models.lgb.hyperparameters import (
    searchspaces as gbm_spaces,
)
from autogluon.tabular.models.tabular_nn.hyperparameters import (
    searchspaces as nn_spaces,
)
import pandas as pd

RANDOM_STATE = 42
STUDENT_NUM_GPUS = 1  # NN 最多一张 GPU。GBM 与 CAT 使用 CPU。
DISTILL_TIME_LIMIT = None  # 总时限以秒计。None 表示不限时。

STUDENT_TRIALS_PER_FAMILY = 3  # 包含一组基线的候选数量上限。
# 键为启用的家族。字典可固定该家族候选的超参数。
STUDENT_HYPERPARAMETERS: dict[str, dict[str, Any]] = {
    "NN_TORCH": {},
    "GBM": {},
    "CAT": {},
}
STUDENT_TYPES = {
    "NN_TORCH": "TabularNeuralNetTorchModel",
    "GBM": "LGBModel",
    "CAT": "CatBoostModel",
}

logger = logging.getLogger(__name__)


def distill_students(
    teacher_dir: str | Path,
    train_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    *,
    num_cpus: int,
    num_gpus: int,
) -> list[dict[str, Any]]:
    """Load a teacher copy and return distilled student records."""
    source_dir = str(Path(teacher_dir).resolve())
    logger.info("Loading distillation teacher copy: %s", source_dir)
    predictor = TabularPredictor.load(source_dir)
    teacher = predictor.model_best
    parameters = _student_parameters(num_cpus=num_cpus, num_gpus=num_gpus)
    logger.info(
        "Student configuration: teacher=%s, source=%s, random_state=%s, "
        "time_limit=%s, hyperparameters=%s",
        teacher,
        source_dir,
        RANDOM_STATE,
        DISTILL_TIME_LIMIT,
        parameters,
    )
    try:
        names = predictor.distill(
            train_data=train_data,
            tuning_data=validation_data,
            hyperparameters=parameters,
            teacher_preds="soft",
            augment_method=None,
            time_limit=DISTILL_TIME_LIMIT,
        )
    finally:
        predictor.set_model_best(teacher, save_trainer=True)
    scores = _validation_scores(predictor, names)
    logger.info(
        "Student validation %s: %s", predictor.eval_metric.name, scores
    )
    information = {
        name: predictor.model_info(name) for name in names if name in scores
    }
    failures = predictor.model_failures().to_string(index=False)
    return [
        {
            **_student_record(family, information, scores, teacher, failures),
            "source_dir": source_dir,
        }
        for family in STUDENT_HYPERPARAMETERS
    ]


def _student_parameters(
    *, num_cpus: int, num_gpus: int
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic fixed candidates with family resources."""
    if STUDENT_TRIALS_PER_FAMILY < 1:
        msg = "STUDENT_TRIALS_PER_FAMILY must be at least 1."
        raise ValueError(msg)

    seed_parameters = {
        "NN_TORCH": "seed_value",
        "GBM": "seed",
        "CAT": "random_seed",
    }
    parameters = {}
    for family, fixed in STUDENT_HYPERPARAMETERS.items():
        options = deepcopy(fixed)
        options[seed_parameters[family]] = RANDOM_STATE
        options["ag_args_fit"] = {
            "num_cpus": num_cpus,
            "num_gpus": (
                min(num_gpus, STUDENT_NUM_GPUS) if family == "NN_TORCH" else 0
            ),
        }
        parameters[family] = _student_candidates(family, options)
    return parameters


def _student_searchspace(family: str) -> dict[str, Space]:
    """Read AutoGluon's default search space for a student family."""
    if family == "NN_TORCH":
        # The 1.6.1 NN search-space builder has no SOFTCLASS branch.
        return nn_spaces.get_default_searchspace(
            MULTICLASS, framework="pytorch"
        )
    builders = {
        "GBM": gbm_spaces.get_default_searchspace,
        "CAT": cat_spaces.get_default_searchspace,
    }
    return builders[family](SOFTCLASS)


def _student_candidates(
    family: str, baseline: dict[str, Any]
) -> list[dict[str, Any]]:
    """Keep the baseline and draw candidates from unfixed dimensions."""
    candidates = [baseline]
    if STUDENT_TRIALS_PER_FAMILY == 1:
        return candidates

    search_space = {
        name: value
        for name, value in _student_searchspace(family).items()
        if name not in baseline
    }
    if not search_space:
        return candidates

    searcher = LocalRandomSearcher(
        search_space=search_space,
        first_is_default=False,
        random_seed=RANDOM_STATE,
    )
    for trial in range(1, STUDENT_TRIALS_PER_FAMILY):
        try:
            sampled = searcher.get_config()
        except ExhaustedSearchSpaceError:
            logger.info(
                "%s search space exhausted after %d total candidates.",
                family,
                len(candidates),
            )
            break
        candidate = deepcopy(baseline)
        candidate.update(sampled)
        ag_args = candidate.setdefault("ag_args", {})
        prefix = ag_args.get("name_suffix", "")
        ag_args["name_suffix"] = f"{prefix}_T{trial:02d}"
        candidates.append(candidate)
    return candidates


def _validation_scores(
    predictor: TabularPredictor, names: list[str]
) -> dict[str, float]:
    """Read usable validation scores for this distillation only."""
    leaderboard = predictor.leaderboard(silent=True)
    candidates = leaderboard.loc[
        leaderboard["model"].isin(names) & leaderboard["can_infer"],
        ["model", "score_val"],
    ].dropna(subset=["score_val"])
    return {
        name: score
        for name, score in candidates.itertuples(index=False, name=None)
        if isfinite(score)
    }


def _student_record(
    family: str,
    information: dict[str, dict[str, Any]],
    scores: dict[str, float],
    teacher: str,
    failure: str,
) -> dict[str, Any]:
    """Select the highest-scoring student of the requested family."""
    names = (
        name
        for name, info in information.items()
        if info.get("model_type") == STUDENT_TYPES[family]
    )
    model_name = max(names, key=scores.__getitem__, default=None)
    logger.info("Selected %s student: %s", family, model_name)
    return {
        "role": f"student_{family.lower()}",
        "family": family,
        "original_model": model_name,
        "model": model_name,
        "teacher_model": teacher,
        "status": "ready" if model_name else "failed",
        "error": ""
        if model_name
        else f"No fitted {family} student has a usable score. {failure}",
        "refit_action": "not_requested",
    }
