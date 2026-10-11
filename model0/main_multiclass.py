"""按年份任务和生活型训练、评估多分类 GPU 模型。

1. 启动与配置：通过 run_multiclass_gpu.sh 设置全部命令行参数和本地模型缓存，
   附加参数可覆盖默认值。
2. 核心流程：读取配置，按任务清洗与空间切分，联合训练，再按训练集和测试集评估。
3. 模型与集成：使用八类 GPU 模型和 33 套官方或默认参数，
   保留 L2 加权集成，关闭 stacking 和训练后重训。
4. 年份任务：使用整数列表组成的 JSON 列表，按输入顺序执行，不去重。
5. 生活型与标签：生活型组不使用组名，每组为字符串或字符串列表；
   目标分类单元各自成类，其余为 background，年份不作特征。
6. 输出文件：每轮在输出根目录创建北京时间时间戳目录，
   保存 log、autogluon/，以及训练集和测试集各五份 CSV。
7. 失败与日志处理：失败时保留日志并继续下一轮；
   每轮结束后移除并关闭日志处理器。
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from data_clean import Cleaner
from data_loader import load_multiclass_dataset
from models import run_autogluon
from multiclass_evaluator import MulticlassEvaluator
from taxon_config import load_exclude_taxon, load_target_taxon

Y_NAME = "label"
TRAIN_GROUP_COL = "_spatial_fold"
RUN_TIMEZONE = timezone(timedelta(hours=8))
RUN_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S_%f"
RUN_LOG_FILENAME = "log"
AUTOGLUON_DIRECTORY = "autogluon"
logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> dict[str, Any]:
    """Parse flat CLI settings; keep year tasks and lifeform groups as JSON lists."""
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
    )
    for name, converter in parameters:
        parser.add_argument(
            f"--{name.lower().replace('_', '-')}",
            dest=name,
            type=converter,
            required=True,
        )
    return vars(parser.parse_args(argv))


def _group_target_taxa(
    lifeform: str | list[str],
    target_taxa_by_lifeform: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    """Merge the group's target taxa in order, removing duplicate taxa."""
    lifeforms = (lifeform,) if isinstance(lifeform, str) else lifeform
    return tuple(
        dict.fromkeys(
            taxon for key in lifeforms for taxon in target_taxa_by_lifeform.get(key, ())
        )
    )


def _log_formatter() -> logging.Formatter:
    """Format log timestamps in Beijing time."""
    formatter = logging.Formatter("{asctime} {levelname} {message}", style="{")
    formatter.converter = lambda timestamp: datetime.fromtimestamp(
        timestamp, RUN_TIMEZONE
    ).timetuple()
    return formatter


def pipeline(years: list[int], *, config: dict[str, Any]) -> None:
    """Run unnamed lifeform groups for one literal year task and retain failures."""
    root_logger = logging.getLogger()
    autogluon_logger = logging.getLogger("autogluon")
    for lifeform in config["MODEL_GROUPS"]:
        handler = None
        try:
            run_dir = config["MODEL_ROOT"] / datetime.now(RUN_TIMEZONE).strftime(
                RUN_TIMESTAMP_FORMAT
            )
            run_dir.mkdir(parents=True, exist_ok=False)
            handler = logging.FileHandler(run_dir / RUN_LOG_FILENAME, encoding="utf-8")
            handler.setFormatter(_log_formatter())
            root_logger.addHandler(handler)
            # A non-propagating AutoGluon logger needs the same file handler.
            if not autogluon_logger.propagate:
                autogluon_logger.addHandler(handler)
            logger.info(f"Task: years={years}, lifeform={lifeform}, output={run_dir}")
            logger.info(f"Configuration: {config}")
            target_taxa = _group_target_taxa(
                lifeform, load_target_taxon(config["TARGET_LEVEL"])
            )
            exclude_taxa = load_exclude_taxon(config["TARGET_LEVEL"])
            logger.info(f"Taxa: target={target_taxa}, exclude={exclude_taxa}")
            cleaned_dataset = Cleaner(target_level=config["TARGET_LEVEL"]).clean(
                year=years,
                bounding_box=config["BOUNDING_BOX"],
                lifeform=lifeform,
                exclude_taxa=exclude_taxa,
                max_coordinate_uncertainty_in_meters=config[
                    "MAX_COORDINATE_UNCERTAINTY_IN_METERS"
                ],
                minimum_records=config["MINIMUM_CLASS_RECORDS"],
                strict_lifeform_filter=config["STRICT_LIFEFORM_FILTER"],
            )
            datasets = load_multiclass_dataset(
                dataset=cleaned_dataset,
                target_level=config["TARGET_LEVEL"],
                target_taxa=target_taxa,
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
            predictor_kwargs = {
                "label": Y_NAME,
                "eval_metric": config["EVAL_METRIC"],
                "sample_weight": "balance_weight",
                "path": run_dir / AUTOGLUON_DIRECTORY,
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
            for split_name, split_data in (("train", train_data), ("test", test_data)):
                started = perf_counter()
                evaluator.evaluate(
                    split_name=split_name,
                    data=split_data,
                    y_name=Y_NAME,
                    year_values=cleaned_dataset.loc[split_data.index, "year"],
                    evaluation_years=years,
                    metrics_csv_path=run_dir / f"{split_name}_metrics.csv",
                    prediction_csv_path=run_dir / f"{split_name}_predictions.csv",
                    per_class_csv_path=run_dir / f"{split_name}_per_class_metrics.csv",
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
                autogluon_logger.removeHandler(handler)
                handler.close()


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments, configure logging and run tasks in order.

    Help and parser errors exit before logging setup or task execution.
    """
    config = _parse_args(argv)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(_log_formatter())
    logging.basicConfig(
        level=logging.INFO,
        handlers=[console_handler],
        force=True,
    )
    for years in config["YEAR"]:
        pipeline(years, config=config)


if __name__ == "__main__":
    main()
