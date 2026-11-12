"""Distill students from a separate teacher predictor directory.

输入为保留训练缓存的 AutoGluon 目录、学生训练表和验证表。
目录中已保存的默认模型就是教师；学生写入同一副本目录。
本模块自行加载预测器，不依赖项目内其他模块，不接收测试集。
独立配置资源、随机种子和三个学生；软标签、无增强、无 HPO，
学生不 refit。蒸馏整体异常向上传播，缺失学生单独记录为失败。
结束或异常时恢复副本默认教师；源教师目录由调用方隔离保存。
"""

from __future__ import annotations

from copy import deepcopy
import logging
from pathlib import Path
from typing import Any

from autogluon.tabular import TabularPredictor
import pandas as pd

# 学生独立资源和随机种子，不跟随教师管线配置。
NUM_CPUS = 15
NUM_GPUS = 1
RANDOM_STATE = 42
STUDENT_NUM_GPUS = 1  # NN 最多使用一张 GPU；GBM、CAT 使用 CPU。
DISTILL_TIME_LIMIT = None  # 总时限，单位秒；None 表示不限时。

# 每类学生使用一个默认配置，不启用自动 HPO。
STUDENT_HYPERPARAMETERS = {"NN_TORCH": {}, "GBM": {}, "CAT": {}}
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
) -> list[dict[str, Any]]:
    """Load a teacher copy and return distilled student records."""
    source_dir = str(Path(teacher_dir).resolve())
    logger.info("Loading distillation teacher copy: %s", source_dir)
    predictor = TabularPredictor.load(source_dir)
    teacher = predictor.model_best
    parameters = _student_parameters()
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
    information = {name: predictor.model_info(name) for name in names}
    failures = predictor.model_failures().to_string(index=False)
    return [
        {
            **_student_record(family, information, teacher, failures),
            "source_dir": source_dir,
        }
        for family in STUDENT_HYPERPARAMETERS
    ]


def _student_parameters() -> dict[str, dict[str, Any]]:
    """Apply independent student resource caps and seeds."""
    parameters = deepcopy(STUDENT_HYPERPARAMETERS)
    seed_parameters = {
        "NN_TORCH": "seed_value",
        "GBM": "seed",
        "CAT": "random_seed",
    }
    for family, options in parameters.items():
        options[seed_parameters[family]] = RANDOM_STATE
        options["ag_args_fit"] = {
            "num_cpus": NUM_CPUS,
            "num_gpus": (
                min(NUM_GPUS, STUDENT_NUM_GPUS) if family == "NN_TORCH" else 0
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
