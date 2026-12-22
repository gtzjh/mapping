"""Distill students from a separate teacher predictor directory.

输入为保留训练缓存的 AutoGluon 目录、学生训练表、验证表及 CPU/GPU 配额。
目录中的默认模型为教师。学生写入同一副本目录。
本模块自行加载预测器。测试集由调用方独立评估。
只蒸馏一个默认 NN_TORCH 学生。使用软标签。关闭增强和超参抽样。
学生保留蒸馏参数。蒸馏整体异常向上传播。缺失学生记录为失败。
结束或异常时恢复副本默认教师。源教师目录由调用方隔离保存。
"""

from __future__ import annotations

import logging
from math import isfinite
from pathlib import Path
from typing import Any

from autogluon.tabular import TabularPredictor
import pandas as pd

RANDOM_STATE = 42
STUDENT_NUM_GPUS = 1  # NN 最多一张 GPU。
DISTILL_TIME_LIMIT = None  # 总时限以秒计。None 表示不限时。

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
    student = next(
        (
            name
            for name in names
            if name in scores
            and predictor.model_info(name)["model_type"]
            == "TabularNeuralNetTorchModel"
        ),
        None,
    )
    error = ""
    if student is None:
        failures = predictor.model_failures().to_string(index=False)
        error = f"No fitted NN_TORCH student has a usable score. {failures}"
    return [
        {
            "role": "student_nn_torch",
            "family": "NN_TORCH",
            "original_model": student,
            "model": student,
            "source_dir": source_dir,
            "teacher_model": teacher,
            "status": "ready" if student else "failed",
            "error": error,
            "refit_action": "not_requested",
        }
    ]


def _student_parameters(
    *, num_cpus: int, num_gpus: int
) -> dict[str, dict[str, Any]]:
    """Set the seed and resource budget for the default NN."""
    return {
        "NN_TORCH": {
            "seed_value": RANDOM_STATE,
            "ag_args_fit": {
                "num_cpus": num_cpus,
                "num_gpus": min(num_gpus, STUDENT_NUM_GPUS),
            },
        }
    }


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
