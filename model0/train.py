"""Train, distill and evaluate models from one prepared Parquet pair.

train.sh 显式传入实验目录和全部训练参数, 不限时传 --time-limit null。
加载器从 data/ 读回空间折, 留出最高折供学生验证。
教师只按 spatial_fold 分组, 监督列为 target。
年度报告覆盖两表实有年份, 部署年份仅取教师训练行。
分类信息仅供评估使用。

1. 模型与集成: 联合 refit 最佳 L1 对照和 L2 加权集成。
   仅用加权集成 FULL 作为教师, 失败时终止本轮。
   克隆冻结教师到 distillation/, 复用入口资源蒸馏一个默认 NN_TORCH。
2. 输出文件: train.log、autogluon/、distillation/、
   split_manifest.csv、model_comparison.csv、deployment_manifest.json
   和每个模型的 results/ 和 deploy/。
   对照表记录最佳 L1、加权集成和 NN 学生的独立测试结果。
   部署清单中的 L2 记录包含参与集成的模型和权重。
   每个部署副本重载后, 在相同且隔离的 Torch 随机状态下核对概率,
   再评估同一个测试集; 核对结束或失败时恢复外部 CPU/CUDA 随机状态。
   概率不一致仅在比较处将 AssertionError 转为 RuntimeError,
   并保留原异常链。
   教师、候选源与副本须同时保留全部目标的公开标签与内部映射。
   教师通过检查后写入 supported_years.json, 此后教师源目录保持只读。
   部署副本先清除继承的年份文件, 通过验证和评估后再发布该文件。
   候选记录中的 source_dir 区分教师源目录与蒸馏副本。
3. 失败与日志处理: 模块导入时统一设置日志,
   由 root 处理普通日志和 AutoGluon 输出;
   控制台和文件共用时间、级别、消息格式, 日志时间使用系统本地时区;
   可恢复的整轮失败写入失败清单并返回非零退出码。
   部分候选成功记为 partial。全部候选失败时保留逐项诊断并非零退出。
   未列举的异常保留原对象向上传播, 不写入失败记录。
   每轮结束或异常上抛前均关闭已经创建的文件日志处理器。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import logging
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Any

from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
import torch

from model0.data_loader import load
from model0.distill import distill_students
from model0.evaluator import evaluate
from model0.models import export_model
from model0.models import RECOVERABLE_ERRORS
from model0.models import resolve_fit_resources
from model0.models import train_teachers

Y_NAME = "target"
SUPPORTED_YEARS_FILENAME = "supported_years.json"  # 随模型保存的预测年份列表。
TRAIN_GROUP_COL = "spatial_fold"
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
    """Parse the experiment directory and training settings."""
    parser = argparse.ArgumentParser(
        description="在本次实验目录训练和评估模型。",
        allow_abbrev=False,
    )
    parser.add_argument("--run-dir", dest="RUN_DIR", type=Path, required=True)
    parser.add_argument(
        "--random-state", dest="RANDOM_STATE", type=int, required=True
    )
    parser.add_argument("--num-cpus", dest="NUM_CPUS", type=int, required=True)
    parser.add_argument("--num-gpus", dest="NUM_GPUS", type=int, required=True)
    parser.add_argument(
        "--memory-limit", dest="MEMORY_LIMIT", type=float, required=True
    )
    parser.add_argument(
        "--time-limit", dest="TIME_LIMIT", type=json.loads, required=True
    )
    parser.add_argument("--eval-metric", dest="EVAL_METRIC", required=True)
    return vars(parser.parse_args(argv))


def write_supported_years(model_dir: Path, years: Sequence[int]) -> None:
    """Write validated training years as an atomic UTF-8 JSON file.

    逐项校验后用集合去重, 再排序为 Python int 列表。
    拒绝空列表、布尔值、非整数和非正数。
    临时文件名从 SUPPORTED_YEARS_FILENAME 派生为 *.tmp.json。
    写入或发布失败向上传播; 临时文件清理失败只记录, 不覆盖原始异常。
    """
    unique_years: set[int] = set()
    for year in years:
        if isinstance(year, bool) or not isinstance(year, Integral):
            message = "Supported years must contain integer values."
            raise TypeError(message)
        if year <= 0:
            message = "Supported years must contain positive integers."
            raise ValueError(message)
        unique_years.add(int(year))
    if not unique_years:
        message = "Supported years must not be empty."
        raise ValueError(message)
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


def run_task(config: dict[str, Any], run_dir: Path) -> None:
    """Train and publish per-model deployment and test results."""
    logger.info("Training in %s with configuration %s", run_dir, config)
    datasets = load(run_dir / "data")
    datasets["manifest"].to_csv(run_dir / "split_manifest.csv", index=False)
    teacher = datasets["train"]
    teacher_folds = teacher[TRAIN_GROUP_COL].nunique()
    logger.info(
        "Dataset: teacher_rows=%s, validation_rows=%s, test_rows=%s, "
        "teacher_folds=%s, validation_fold=%s",
        len(teacher),
        len(datasets["validation"]),
        len(datasets["test"]),
        teacher_folds,
        datasets["validation_fold"],
    )
    predictor_kwargs, fit_kwargs = _model_configuration(
        config, run_dir, teacher_folds
    )
    context = {
        "run_dir": run_dir,
        "datasets": datasets,
        "random_state": config["RANDOM_STATE"],
        "training_years": _training_years(datasets),
        "targets": set(teacher[Y_NAME].unique()),
        "evaluation": _evaluation_context(datasets),
    }
    workflow = _train_stages(datasets, predictor_kwargs, fit_kwargs, context)
    started = perf_counter()
    outcomes = _evaluate_sources(workflow, context)
    logger.info(
        "Independent testing and deployment time: %.2f seconds",
        perf_counter() - started,
    )
    _publish_results(workflow, outcomes, context)


def _train_stages(
    datasets: dict[str, Any],
    predictor_kwargs: dict[str, Any],
    fit_kwargs: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Freeze teachers and clone a separate distillation directory."""
    resources = resolve_fit_resources(
        {
            "num_cpus": fit_kwargs["num_cpus"],
            "num_gpus": fit_kwargs["num_gpus"],
        }
    )
    workflow = train_teachers(
        datasets["train"],
        predictor_kwargs,
        {**fit_kwargs, **resources},
        context["random_state"],
    )
    predictor = workflow.pop("predictor")
    _check_model_targets(predictor, context["targets"])
    teacher_dir = Path(predictor_kwargs["path"]).resolve()
    write_supported_years(teacher_dir, context["training_years"])
    distillation_dir = (context["run_dir"] / "distillation").resolve()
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
    started = perf_counter()
    try:
        students = distill_students(
            distillation_dir,
            datasets["train"].drop(columns=[TRAIN_GROUP_COL]),
            datasets["validation"],
            num_cpus=resources["num_cpus"],
            num_gpus=resources["num_gpus"],
        )
    finally:
        logger.info(
            "Distillation time: %.2f seconds", perf_counter() - started
        )
    workflow["records"].extend(students)
    return workflow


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
    workflow: dict[str, Any], context: dict[str, Any]
) -> list[dict[str, Any]]:
    """Load each source once and evaluate the exported models."""
    records = workflow["records"]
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
    predictor: TabularPredictor,
    record: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Record expected failures and propagate unlisted errors."""
    result = dict(record)
    if result["status"] == "failed":
        return result
    try:
        result.update(_evaluate_export(predictor, result, context))
    except RECOVERABLE_ERRORS as error:
        logger.exception("Deployment/test failed for %s", result["role"])
        result.update(
            status="failed", error=f"{type(error).__name__}: {error}"
        )
    return result


def _check_model_targets(
    predictor: TabularPredictor, targets: set[str]
) -> None:
    """Reject dropped targets even if predictions include zeros."""
    learned = set(predictor.class_labels).intersection(
        predictor.class_labels_internal_map
    )
    missing = targets - learned
    if missing:
        message = f"Model is missing targets: {sorted(missing)}"
        raise RuntimeError(message)


def _evaluate_export(
    predictor: TabularPredictor,
    record: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Verify a deployment and report its test predictions."""
    _check_model_targets(predictor, context["targets"])
    deployment_path = context["run_dir"] / "deploy" / record["role"]
    package = _export_deployment(predictor, record["model"], deployment_path)
    _check_model_targets(package["predictor"], context["targets"])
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
        context=context["evaluation"],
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
    predictor: TabularPredictor, model_name: str, output_path: Path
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
    source: TabularPredictor,
    deployment: TabularPredictor,
    model_name: str,
    validation: pd.DataFrame,
    *,
    random_state: int,
) -> None:
    """Check probabilities with isolated CPU/CUDA random states."""
    if deployment.model_best != model_name:
        message = "Deployment default model differs from the selected model."
        raise RuntimeError(message)
    if list(source.class_labels) != list(deployment.class_labels):
        message = "Deployment class order differs from the source model."
        raise RuntimeError(message)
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
    try:
        pd.testing.assert_frame_equal(
            probabilities[0],
            probabilities[1],
            check_dtype=False,
            check_exact=False,
            rtol=PROBABILITY_RTOL,
            atol=PROBABILITY_ATOL,
        )
    except AssertionError as error:
        message = "Deployment probabilities differ from the source model."
        raise RuntimeError(message) from error


def _training_years(datasets: dict[str, Any]) -> list[int]:
    """Read supported years from actual teacher-training rows only."""
    teacher_ids = datasets["train"].index
    return datasets["metadata"].loc[teacher_ids, "year"].unique().tolist()


def _evaluation_context(datasets: dict[str, Any]) -> dict[str, Any]:
    """Align lineage and dates by ID outside the model input tables."""
    metadata = datasets["metadata"]
    test_ids = datasets["test"].index
    taxonomy = [Y_NAME, "family", "genus", "species"]
    return {
        "split_name": "test",
        "y_name": Y_NAME,
        "year_values": metadata.loc[test_ids, "year"],
        "evaluation_years": sorted(metadata["year"].unique().tolist()),
        "teacher_taxonomy": metadata.loc[datasets["train"].index, taxonomy],
        "test_taxonomy": metadata.loc[test_ids, taxonomy],
    }


def _publish_results(
    workflow: dict[str, Any],
    outcomes: list[dict[str, Any]],
    context: dict[str, Any],
) -> None:
    """Publish results without changing the frozen teacher directory."""
    successes = sum(item["status"] == "success" for item in outcomes)
    if not successes:
        status = "failed"
    elif successes == len(outcomes):
        status = "complete"
    else:
        status = "partial"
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
        "status": status,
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
    if status == "failed":
        logger.error("No model succeeded in %s", context["run_dir"])
        raise SystemExit(1)
    if status == "complete":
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


def _json_value(value: object) -> object:
    """Convert metadata paths and numpy scalars for JSON encoding."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    message = f"Cannot encode metadata value of type {type(value).__name__}."
    raise TypeError(message)


def run_logged_task(config: dict[str, Any], run_dir: Path) -> None:
    """Handle expected failures and close the task file handler."""
    handler = None
    try:
        handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
        _attach_log_handler(handler)
        run_task(config, run_dir)
    except RECOVERABLE_ERRORS as error:
        logger.exception("Run failed: %s", run_dir)
        _record_task_failure(run_dir, error)
        raise SystemExit(1) from error
    finally:
        if handler is not None:
            root_logger.removeHandler(handler)
            handler.close()


def _attach_log_handler(handler: logging.FileHandler) -> None:
    """Use the same log format in the console and experiment file."""
    handler.setFormatter(LOG_FORMATTER)
    root_logger.addHandler(handler)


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
    """Train one model group in the freshly prepared experiment."""
    config = parse_args()
    run_logged_task(config, config["RUN_DIR"])


if __name__ == "__main__":
    main()
