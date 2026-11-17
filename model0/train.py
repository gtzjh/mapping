"""Train spatial teachers and students, then publish tested models.

1. 启动与配置：train.sh 加载 Bash 分类单元配置，按有效分类级别选择数组，
   设置全部命令行参数和本地模型缓存；附加参数可覆盖默认值。
2. 核心流程：空间折数由 train.sh 配置，固定留出最后一折作学生验证，
   其余折训练教师；独立测试集不进入训练、refit 或蒸馏选型。
3. 模型与集成：教师模型及参数由 models.py 配置，
   保留 L2 加权集成，教师先 refit，再普通克隆到 distillation/。
   distill.py 自行加载副本，以独立资源和种子蒸馏不重训的 NN_TORCH 学生；
   两个阶段仅通过模型目录、训练表和验证表交接。
   L1 获胜时保留最佳 L1；L2 获胜时额外保留最佳 L1 对照。
4. 年份任务：使用整数列表组成的 JSON 列表，按输入顺序执行，不去重。
5. 生活型与标签：生活型组不使用组名，每组为字符串或字符串列表；
   所有组共用命令行传入的排除和目标分类单元列表，不在本模块加载分类单元配置；
   目标列表为空时，清洗和排除后各分类单元各自成类；
   非空时，目标各自成类，其余为 background。年份不作特征。
6. 输出文件：log、autogluon/、distillation/、split_manifest.csv、
   model_comparison.csv、
   deployment_manifest.json，以及每个模型的 results/ 和 deploy/。
   每个部署副本重载后，在相同且隔离的 Torch 随机状态下核对概率，
   再评估同一个测试集；核对结束或失败时恢复外部 CPU/CUDA 随机状态。
   教师训练成功后写入 supported_years.json，此后教师源目录保持只读。
   部署副本先清除继承的年份文件，通过验证和评估后再发布该文件。
   候选记录中的 source_dir 区分教师源目录与蒸馏副本。
7. 失败与日志处理：模块导入时统一设置日志，
   由 root 处理普通日志和 AutoGluon 输出；
   控制台和文件共用时间、级别、消息格式，日志时间使用系统本地时区；
   训练、克隆、源目录加载或蒸馏整体异常时停止本轮，保留失败现场；
   学生缺失及单候选部署失败记录为 partial，继续处理其他候选。
   每轮结束后关闭文件日志处理器，并继续下一轮。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
import json
import logging
from numbers import Integral
from pathlib import Path
from typing import Any

from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
import torch

from model0.data_clean import clean_data
from model0.data_loader import load_multiclass_dataset
from model0.distill import distill_students
from model0.evaluator import evaluate
from model0.models import export_model
from model0.models import train_teachers

Y_NAME = "label"
SUPPORTED_YEARS_FILENAME = "supported_years.json"  # 随模型保存的预测年份列表。
TRAIN_GROUP_COL = (
    "_spatial_fold_xyzxyzxyz"  # 用一个比较奇怪的名字来保证不与任何输入重名
)
DEPLOYMENT_CHECK_ROWS = 64  # 使用学生验证集前 64 行核对部署前后概率。
PROBABILITY_RTOL = 1e-6  # 部署副本与源模型浮点概率比较容差。
PROBABILITY_ATOL = 1e-7

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    force=True,
)
root_logger = logging.getLogger()
autogluon_logger = logging.getLogger("autogluon")
autogluon_logger.handlers.clear()
autogluon_logger.propagate = True
LOG_FORMATTER = root_logger.handlers[0].formatter


def parse_args(argv: list[str] | None = None) -> dict[str, Any]:
    """Parse CLI settings, JSON tasks, and literal taxon lists."""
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
    """Write validated training years as an atomic UTF-8 JSON file.

    逐项校验后用集合去重，再排序为 Python int 列表。
    拒绝空列表、布尔值、非整数和非正数。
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
        temporary_path.write_text(
            json.dumps(normalized_years), encoding="utf-8"
        )
        temporary_path.replace(output_path)
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            logger.warning(
                "Could not remove temporary supported years file: %s",
                temporary_path,
                exc_info=True,
            )
    logger.info(
        "Saved supported years %s to %s", normalized_years, output_path
    )


def prepare_run_directory(model_root: Path) -> Path:
    """Create and return a timestamped training output directory."""
    run_dir = model_root / f"{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def run_task(
    config: dict[str, Any],
    years: Sequence[int],
    lifeform: str | list[str],
    run_dir: Path,
) -> None:
    """Train and publish per-model deployment and test results."""
    logger.info(
        "Task: years=%s, lifeform=%s, output=%s\n"
        "Configuration: %s\nTaxa: target=%s, exclude=%s",
        years,
        lifeform,
        run_dir,
        config,
        config["TARGET_TAXON"],
        config["EXCLUDE_TAXON"],
    )
    cleaned, datasets = _prepare_data(config, years, lifeform)
    datasets["manifest"]["year"] = cleaned.loc[
        datasets["manifest"]["id"], "year"
    ].to_numpy()
    datasets["manifest"].to_csv(run_dir / "split_manifest.csv", index=False)
    predictor_kwargs, fit_kwargs = _model_configuration(
        config, run_dir, datasets["train"][TRAIN_GROUP_COL].nunique()
    )
    context = {
        "run_dir": run_dir,
        "years": years,
        "cleaned": cleaned,
        "datasets": datasets,
        "random_state": config["RANDOM_STATE"],
    }
    context["training_years"] = _training_years(context)
    workflow = _train_stages(datasets, predictor_kwargs, fit_kwargs, context)
    outcomes = _evaluate_sources(workflow["records"], context)
    _publish_results(workflow, outcomes, context)


def _train_stages(
    datasets: dict[str, Any],
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Freeze teachers and clone a separate distillation directory."""
    workflow = train_teachers(
        datasets["train"],
        predictor_kwargs,
        fit_kwargs,
        context["random_state"],
    )
    teacher_dir = Path(predictor_kwargs["path"]).resolve()
    write_supported_years(teacher_dir, context["training_years"])
    distillation_dir = (context["run_dir"] / "distillation").resolve()
    predictor = workflow.pop("predictor")
    logger.info(
        "Cloning frozen teacher predictor from %s to %s",
        teacher_dir,
        distillation_dir,
    )
    predictor.clone(path=str(distillation_dir))
    del predictor
    workflow["records"] = [
        {
            **record,
            "teacher_model": workflow["teacher_model"],
            "source_dir": str(teacher_dir),
        }
        for record in workflow["records"]
    ]
    workflow["records"].extend(
        distill_students(
            distillation_dir,
            datasets["train"].drop(columns=[TRAIN_GROUP_COL]),
            datasets["validation"],
        )
    )
    return workflow


def _prepare_data(
    config: dict[str, Any], years: Sequence[int], lifeform: str | list[str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, split once and reserve student validation."""
    cleaned = clean_data(
        target_level=config["TARGET_LEVEL"],
        year=years,
        bounding_box=config["BOUNDING_BOX"],
        lifeform=lifeform,
        exclude_taxa=config["EXCLUDE_TAXON"],
        rules={
            "max_coordinate_uncertainty_in_meters": config[
                "MAX_COORDINATE_UNCERTAINTY_IN_METERS"
            ],
            "minimum_records": config["MINIMUM_CLASS_RECORDS"],
            "strict_lifeform_filter": config["STRICT_LIFEFORM_FILTER"],
        },
    )
    datasets = load_multiclass_dataset(
        dataset=cleaned,
        target_level=config["TARGET_LEVEL"],
        target_taxa=config["TARGET_TAXON"] or None,
        spatial_grid_size=config["SPATIAL_GRID_SIZE"],
        spatial_crs=config["SPATIAL_CRS"],
        spatial_buffer_distance=config["SPATIAL_BUFFER_DISTANCE"],
        train_fold_count=config["TRAIN_FOLD_COUNT"],
        train_group_col=TRAIN_GROUP_COL,
        random_state=config["RANDOM_STATE"],
    )
    datasets = split_teacher_data(datasets, TRAIN_GROUP_COL)
    logger.info(
        "Dataset: teacher_rows=%s, validation_rows=%s, test_rows=%s, "
        "teacher_folds=%s, validation_fold=%s",
        len(datasets["train"]),
        len(datasets["validation"]),
        len(datasets["test"]),
        datasets["train"][TRAIN_GROUP_COL].nunique(),
        datasets["validation_fold"],
    )
    return cleaned, datasets


def _model_configuration(
    config: dict[str, Any], run_dir: Path, teacher_folds: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Configure a teacher without ineffective balance weights."""
    predictor_kwargs = {
        "label": Y_NAME,
        "eval_metric": config["EVAL_METRIC"],
        "path": run_dir / "autogluon",
        "groups": TRAIN_GROUP_COL,
    }
    fit_kwargs = {
        "num_cpus": config["NUM_CPUS"],
        "num_gpus": config["NUM_GPUS"],
        "memory_limit": config["MEMORY_LIMIT"],
        "time_limit": config["TIME_LIMIT"],
        "num_bag_folds": int(teacher_folds),
    }
    return predictor_kwargs, fit_kwargs


def _evaluate_sources(
    records: list[dict[str, Any]], context: dict[str, Any]
) -> list[dict[str, Any]]:
    """Load each usable source once for candidate evaluation."""
    outcomes = []
    for source_dir in dict.fromkeys(
        record["source_dir"] for record in records
    ):
        source_records = [
            record for record in records if record["source_dir"] == source_dir
        ]
        if all(record["status"] == "failed" for record in source_records):
            outcomes.extend(source_records)
            continue
        logger.info("Loading candidate source predictor: %s", source_dir)
        predictor = TabularPredictor.load(source_dir)
        outcomes.extend(
            _evaluate_candidate(predictor, record, context)
            for record in source_records
        )
        del predictor
    return outcomes


def _evaluate_candidate(
    predictor: Any, record: dict[str, Any], context: dict[str, Any]
) -> dict[str, Any]:
    """Record each failure while allowing other candidates to finish."""
    result = dict(record)
    if result["status"] == "failed":
        return result
    try:
        result.update(_evaluate_export(predictor, result, context))
    except Exception as error:
        logger.exception("Deployment/test failed for %s", result["role"])
        result.update(
            status="failed", error=f"{type(error).__name__}: {error}"
        )
    return result


def _evaluate_export(
    predictor: Any, record: dict[str, Any], context: dict[str, Any]
) -> dict[str, Any]:
    """Verify a deployment and report its test predictions."""
    deployment_path = context["run_dir"] / "deploy" / record["role"]
    package = _export_deployment(predictor, record["model"], deployment_path)
    _verify_deployment(
        predictor,
        package["predictor"],
        record["model"],
        context["datasets"]["validation"],
        random_state=context["random_state"],
    )
    test_data = context["datasets"]["test"]
    result = evaluate(
        predictor=package["predictor"],
        data=test_data,
        context={
            "split_name": "test",
            "y_name": Y_NAME,
            "year_values": context["cleaned"].loc[test_data.index, "year"],
            "evaluation_years": context["years"],
        },
        output_dir=context["run_dir"] / "results" / record["role"],
    )
    write_supported_years(deployment_path, context["training_years"])
    return {
        **result,
        "status": "success",
        "error": "",
        "deployment_path": str(deployment_path),
        "load_seconds": package["load_seconds"],
    }


def _export_deployment(
    predictor: Any, model_name: str, output_path: Path
) -> dict[str, Any]:
    """Export a copy without inherited supported-year metadata."""
    new_directory = not output_path.exists()
    try:
        package = export_model(predictor, model_name, output_path)
    finally:
        if new_directory:
            (output_path / SUPPORTED_YEARS_FILENAME).unlink(missing_ok=True)
    return package


def _verify_deployment(
    source: Any,
    deployment: Any,
    model_name: str,
    validation: pd.DataFrame,
    *,
    random_state: int,
) -> None:
    """Check probabilities with isolated CPU/CUDA random states."""
    if deployment.model_best != model_name:
        raise RuntimeError(
            "Deployment default model differs from the selected model."
        )
    if list(source.class_labels) != list(deployment.class_labels):
        raise RuntimeError(
            "Deployment class order differs from the source model."
        )
    check_data = validation.drop(columns=[Y_NAME]).head(DEPLOYMENT_CHECK_ROWS)
    probabilities = []
    devices = list(range(torch.cuda.device_count()))
    for predictor, options in (
        (source, {"model": model_name}),
        (deployment, {}),
    ):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(random_state)
            probabilities.append(
                predictor.predict_proba(
                    check_data, as_multiclass=True, **options
                )
            )
    pd.testing.assert_frame_equal(
        probabilities[0],
        probabilities[1],
        check_dtype=False,
        check_exact=False,
        rtol=PROBABILITY_RTOL,
        atol=PROBABILITY_ATOL,
    )


def _training_years(context: dict[str, Any]) -> list[int]:
    """Read supported years from actual teacher-training rows only."""
    return (
        context["cleaned"]
        .loc[context["datasets"]["train"].index, "year"]
        .tolist()
    )


def _publish_results(
    workflow: dict[str, Any],
    outcomes: list[dict[str, Any]],
    context: dict[str, Any],
) -> None:
    """Publish results without changing the frozen teacher directory."""
    complete = all(item["status"] == "success" for item in outcomes)
    report = pd.DataFrame(outcomes)
    for column in (
        "sample_count",
        "load_seconds",
        "prediction_seconds",
        "rows_per_second",
    ):
        if column not in report:
            report[column] = pd.NA
    report.to_csv(context["run_dir"] / "model_comparison.csv", index=False)
    manifest = {
        "status": "complete" if complete else "partial",
        "winner_original": workflow["winner_original"],
        "teacher_model": workflow["teacher_model"],
        "default_model": workflow["teacher_model"],
        "validation_fold": context["datasets"]["validation_fold"],
        "teacher_folds": int(
            context["datasets"]["train"][TRAIN_GROUP_COL].nunique()
        ),
        "refit_map": workflow.get("refit_map", {}),
        "timing_protocol": "first_full_test_after_validation_check",
        "models": outcomes,
    }
    _write_manifest(context["run_dir"] / "deployment_manifest.json", manifest)
    if complete:
        logger.info("Run completed: output=%s", context["run_dir"])
    else:
        logger.error(
            "Run incomplete: output=%s; see model_comparison.csv",
            context["run_dir"],
        )


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Atomically store JSON metadata with native scalar conversion."""
    temporary = path.with_suffix(".tmp.json")
    try:
        temporary.write_text(
            json.dumps(
                manifest,
                ensure_ascii=False,
                indent=2,
                default=_json_value,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            logger.warning(
                "Could not clean metadata temporary file %s", temporary
            )


def _json_value(value: Any) -> Any:
    """Convert metadata paths and numpy scalars for JSON encoding."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(
        f"Cannot encode metadata value of type {type(value).__name__}."
    )


def run_logged_task(
    config: dict[str, Any], years: Sequence[int], lifeform: str | list[str]
) -> None:
    """Log one task, handle failures, and close its file handler."""
    handler = None
    run_dir = None
    try:
        run_dir = prepare_run_directory(config["MODEL_ROOT"])
        handler = logging.FileHandler(run_dir / "log", encoding="utf-8")
        handler.setFormatter(LOG_FORMATTER)
        root_logger.addHandler(handler)
        run_task(config, years, lifeform, run_dir)
    except Exception as error:
        logger.exception(
            "Run failed: years=%s, lifeform=%s, seed=%s",
            years,
            lifeform,
            config["RANDOM_STATE"],
        )
        if run_dir is not None:
            _record_task_failure(run_dir, error)
    finally:
        if handler is not None:
            root_logger.removeHandler(handler)
            handler.close()


def _record_task_failure(run_dir: Path, error: Exception) -> None:
    """Persist failed status without replacing the primary exception."""
    try:
        _write_manifest(
            run_dir / "deployment_manifest.json",
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
        )
    except OSError:
        logger.exception("Could not save failed task metadata in %s", run_dir)


def main() -> None:
    """Run configured year tasks and lifeform groups in order."""
    config = parse_args()
    for years in config["YEAR"]:
        for lifeform in config["MODEL_GROUPS"]:
            run_logged_task(config, years, lifeform)


def split_teacher_data(
    datasets: dict[str, Any], group_column: str
) -> dict[str, Any]:
    """Reserve the last spatial fold and record the split."""
    train, test = datasets["train"], datasets["test"]
    if not train.index.is_unique or not test.index.is_unique:
        raise ValueError("Spatial data indices must be unique.")
    if not train.index.intersection(test.index).empty:
        raise ValueError(
            "Teacher and test indices overlap; splits must be disjoint."
        )
    if train[group_column].isna().any():
        raise ValueError("Spatial fold coverage is incomplete.")
    validation_fold = train[group_column].max()
    teacher = train.loc[train[group_column] != validation_fold].copy()
    validation = (
        train.loc[train[group_column] == validation_fold]
        .drop(columns=[group_column])
        .copy()
    )
    labels = pd.Index(pd.concat([train[Y_NAME], test[Y_NAME]]).unique())
    coverage = teacher.groupby(Y_NAME, observed=True)[group_column].nunique()
    if coverage.reindex(labels, fill_value=0).lt(2).any():
        raise ValueError(
            "Each class needs coverage in at least two teacher folds."
        )
    parts = {
        "teacher_train": teacher,
        "student_validation": validation,
        "test": test,
    }
    manifest = pd.concat(
        [
            _split_rows(frame, role, train[group_column])
            for role, frame in parts.items()
        ],
        ignore_index=True,
    )
    return {
        "train": teacher,
        "validation": validation,
        "test": test,
        "manifest": manifest,
        "validation_fold": int(validation_fold),
    }


def _split_rows(
    frame: pd.DataFrame, role: str, folds: pd.Series
) -> pd.DataFrame:
    """Preserve original row IDs and folds in the audit table."""
    return pd.DataFrame(
        {
            "id": frame.index.to_numpy(),
            "split": role,
            "spatial_fold": folds.reindex(frame.index).to_numpy(),
            "label": frame[Y_NAME].to_numpy(),
        }
    )


if __name__ == "__main__":
    main()
