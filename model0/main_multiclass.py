"""按年份任务和生活型训练、评估多分类 GPU 模型。

1. 启动与配置：run_multiclass_gpu.sh 加载 Bash 分类单元配置，按有效分类级别选择数组，
   设置全部命令行参数和本地模型缓存；附加参数可覆盖默认值。
2. 核心流程：读取配置，按任务清洗与空间切分，联合训练，再按训练集和测试集评估。
3. 模型与集成：模型及参数由 models.py 配置，
   保留 L2 加权集成，关闭 stacking 和训练后重训。
4. 年份任务：使用整数列表组成的 JSON 列表，按输入顺序执行，不去重。
5. 生活型与标签：生活型组不使用组名，每组为字符串或字符串列表；
   所有组共用命令行传入的排除和目标分类单元列表，不在本模块加载分类单元配置；
   目标列表为空时，清洗和排除后各分类单元各自成类；
   非空时，目标各自成类，其余为 background。年份不作特征。
6. 输出文件：每轮在输出根目录创建系统本地时间戳目录，
   保存 log、autogluon/，以及训练集和测试集各五份 CSV。
   训练、两组评估和 save_space 全部成功后，在 autogluon/ 内原子写入
   supported_years.json；内容为最终训练样本年份去重、排序后的整数列表。
7. 失败与日志处理：模块导入时统一设置日志，由 root 处理普通日志和 AutoGluon 输出；
   控制台和文件共用时间、级别、消息格式，日志时间使用系统本地时区；
   失败时保留日志并继续下一轮，每轮结束后移除并关闭文件日志处理器。
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import datetime
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Any

from data_clean import Cleaner
from data_loader import load_multiclass_dataset
from models import run_autogluon
from multiclass_evaluator import MulticlassEvaluator

Y_NAME = "label"
SUPPORTED_YEARS_FILENAME = "supported_years.json"  # 随模型保存的预测年份列表。
TRAIN_GROUP_COL = (
    "_spatial_fold_xyzxyzxyz"  # 用一个比较奇怪的名字来保证不与任何输入重名
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True
)
root_logger = logging.getLogger()
autogluon_logger = logging.getLogger("autogluon")
autogluon_logger.handlers.clear()
autogluon_logger.propagate = True
LOG_FORMATTER = root_logger.handlers[0].formatter


def _parse_args(argv: list[str] | None = None) -> dict[str, Any]:
    """Parse flat CLI settings, JSON task lists and literal taxon name lists."""
    parser = argparse.ArgumentParser(
        description="按年份任务和生活型训练、评估多分类 GPU 模型。",
        allow_abbrev=False,
    )
    parameters = (
        ("RANDOM_STATE", int),
        ("TARGET_LEVEL", str),
        ("YEAR", json.loads),
        ("MODEL_GROUPS", json.loads),
        ("BOUNDING_BOX", json.loads),
        ("MAX_COORDINATE_UNCERTAINTY_IN_METERS", float),
        ("MINIMUM_CLASS_RECORDS", int),
        ("STRICT_LIFEFORM_FILTER", json.loads),
        ("SPATIAL_GRID_SIZE", float),
        ("SPATIAL_CRS", int),
        ("SPATIAL_BUFFER_DISTANCE", float),
        ("TRAIN_FOLD_COUNT", int),
        ("NUM_CPUS", int),
        ("NUM_GPUS", int),
        ("MEMORY_LIMIT", float),
        ("TIME_LIMIT", json.loads),
        ("EVAL_METRIC", str),
        ("MODEL_ROOT", Path),
        ("EXCLUDE_TAXON", str),
        ("TARGET_TAXON", str),
    )
    for name, converter in parameters:
        parser.add_argument(
            f"--{name.lower().replace('_', '-')}",
            dest=name,
            type=converter,
            nargs="*" if name in ("EXCLUDE_TAXON", "TARGET_TAXON") else None,
            required=True,
        )
    return vars(parser.parse_args(argv))


def write_supported_years(model_dir: Path, years: Sequence[int]) -> None:
    """校验实际训练年份，排序去重并原子写入模型目录内的 UTF-8 JSON。

    逐项校验后用集合去重，再排序为 Python int 列表；拒绝空列表、布尔值、非整数和非正数。
    临时文件名从 SUPPORTED_YEARS_FILENAME 派生为 *.tmp.json。
    写入或发布失败向上传播；临时文件清理失败只记录，不覆盖原始异常。
    """
    unique_years = set()
    for year in years:
        if isinstance(year, bool) or not isinstance(year, Integral):
            raise TypeError("Supported years must contain integer values.")
        if year <= 0:
            raise ValueError("Supported years must contain positive integers.")
        unique_years.add(int(year))
    if not unique_years:
        raise ValueError("Supported years must not be empty.")
    normalized_years = sorted(unique_years)

    output_path = model_dir / SUPPORTED_YEARS_FILENAME
    temporary_path = output_path.with_suffix(".tmp.json")
    try:
        temporary_path.write_text(json.dumps(normalized_years), encoding="utf-8")
        temporary_path.replace(output_path)
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            logger.warning(
                f"Could not remove temporary supported years file: {temporary_path}",
                exc_info=True,
            )
    logger.info(f"Saved supported years {normalized_years} to {output_path}")


def main():
    """Parse settings and run year tasks and lifeform groups in order."""
    config = _parse_args()
    for years in config["YEAR"]:
        for lifeform in config["MODEL_GROUPS"]:
            handler = None
            try:
                run_dir = config["MODEL_ROOT"] / f"{datetime.now():%Y%m%d_%H%M%S_%f}"
                run_dir.mkdir(parents=True, exist_ok=False)
                handler = logging.FileHandler(run_dir / "log", encoding="utf-8")
                handler.setFormatter(LOG_FORMATTER)
                root_logger.addHandler(handler)
                logger.info(
                    f"Task: years={years}, lifeform={lifeform}, output={run_dir}\n"
                    f"Configuration: {config}\n"
                    f"Taxa: target={config['TARGET_TAXON']}, exclude={config['EXCLUDE_TAXON']}"
                )
                cleaned_dataset = Cleaner(target_level=config["TARGET_LEVEL"]).clean(
                    year=years,
                    bounding_box=config["BOUNDING_BOX"],
                    lifeform=lifeform,
                    exclude_taxa=config["EXCLUDE_TAXON"],
                    max_coordinate_uncertainty_in_meters=config[
                        "MAX_COORDINATE_UNCERTAINTY_IN_METERS"
                    ],
                    minimum_records=config["MINIMUM_CLASS_RECORDS"],
                    strict_lifeform_filter=config["STRICT_LIFEFORM_FILTER"],
                )
                datasets = load_multiclass_dataset(
                    dataset=cleaned_dataset,
                    target_level=config["TARGET_LEVEL"],
                    target_taxa=config["TARGET_TAXON"] or None,
                    spatial_grid_size=config["SPATIAL_GRID_SIZE"],
                    spatial_crs=config["SPATIAL_CRS"],
                    spatial_buffer_distance=config["SPATIAL_BUFFER_DISTANCE"],
                    train_fold_count=config["TRAIN_FOLD_COUNT"],
                    train_group_col=TRAIN_GROUP_COL,
                    random_state=config["RANDOM_STATE"],
                )
                train_data, test_data = datasets["train"], datasets["test"]
                logger.info(
                    f"Dataset: train_rows={len(train_data)}, test_rows={len(test_data)}, "
                    f"features={len(train_data.columns.difference([Y_NAME, TRAIN_GROUP_COL, 'balance_weight']))}, "
                    f"classes={train_data[Y_NAME].nunique()}, "
                    f"spatial_folds={train_data[TRAIN_GROUP_COL].nunique()}"
                )
                model_dir = run_dir / "autogluon"
                predictor_kwargs = {
                    "label": Y_NAME,
                    "eval_metric": config["EVAL_METRIC"],
                    "sample_weight": "balance_weight",
                    "path": model_dir,
                    "groups": TRAIN_GROUP_COL,
                }
                predictor = run_autogluon(
                    train_data,
                    predictor_kwargs,
                    {
                        "num_cpus": config["NUM_CPUS"],
                        "num_gpus": config["NUM_GPUS"],
                        "memory_limit": config["MEMORY_LIMIT"],
                        "time_limit": config["TIME_LIMIT"],
                        "num_bag_folds": config["TRAIN_FOLD_COUNT"],
                    },
                    random_state=config["RANDOM_STATE"],
                )
                evaluator = MulticlassEvaluator(predictor=predictor)
                for split_name, split_data in (
                    ("train", train_data),
                    ("test", test_data),
                ):
                    started = perf_counter()
                    evaluator.evaluate(
                        split_name=split_name,
                        data=split_data,
                        y_name=Y_NAME,
                        year_values=cleaned_dataset.loc[split_data.index, "year"],
                        evaluation_years=years,
                        metrics_csv_path=run_dir / f"{split_name}_metrics.csv",
                        prediction_csv_path=run_dir / f"{split_name}_predictions.csv",
                        per_class_csv_path=run_dir
                        / f"{split_name}_per_class_metrics.csv",
                        confusion_matrix_csv_path=run_dir
                        / f"{split_name}_confusion_matrix.csv",
                        top_confusion_pairs_csv_path=run_dir
                        / f"{split_name}_top_confusion_pairs.csv",
                    )
                    logger.info(
                        "Evaluation elapsed seconds (prediction, metrics and CSV): "
                        f"split={split_name}, seconds={perf_counter() - started:.3f}"
                    )
                predictor.save_space()
                write_supported_years(
                    model_dir,
                    cleaned_dataset.loc[train_data.index, "year"].tolist(),
                )
                logger.info(
                    f"Run completed: years={years}, lifeform={lifeform}, output={run_dir}"
                )
            except Exception:
                logger.exception(
                    f"Run failed: years={years}, lifeform={lifeform}, seed={config['RANDOM_STATE']}"
                )
            finally:
                if handler is not None:
                    root_logger.removeHandler(handler)
                    handler.close()


if __name__ == "__main__":
    main()
