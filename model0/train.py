"""Train spatial teachers and students, then publish tested models.

1. 启动与配置: train.sh 加载 Bash 分类单元配置, 按有效分类级别选择数组,
   设置全部命令行参数和本地模型缓存; 附加参数可覆盖默认值。
2. 核心流程: 空间折数由 train.sh 配置, 最后一折用于教师选优和学生验证,
   其余折训练教师。教师和学生确定后再使用独立测试集评分。
3. 模型与集成: models.py 训练 L2 加权集成和两个概率 stacker。
   联合 refit 后按留出折选出一个 L2 教师, 同时保留最佳 L1 对照。
   冻结胜出的 L2 后克隆到 distillation/, 由 distill.py 蒸馏两类学生。
   蒸馏复用训练入口的 CPU/GPU 配额, 学生保留蒸馏参数。
4. 年份任务: 使用整数列表组成的 JSON 列表, 按输入顺序执行, 不去重。
5. 生活型与标签: 生活型组不使用组名, 每组为字符串或字符串列表;
   所有组共用命令行传入的排除和目标分类单元列表,
   不在本模块加载分类单元配置;
   目标列表为空时, 清洗和排除后各分类单元各自成类;
   非空时, 目标各自成类, 其余为 background。年份不作特征。
6. 输出文件: log、autogluon/、distillation/、split_manifest.csv、
   model_comparison.csv、
   deployment_manifest.json, 以及每个模型的 results/ 和 deploy/。
   对照表保留三个 L2 的验证和测试结果。落选 L2 在冻结源内合批测试,
   赢家的测试分数来自重载部署包。部署清单单独记录教师对照完成状态。
   每个部署副本重载后, 在相同且隔离的 Torch 随机状态下核对概率,
   再评估同一个测试集; 核对结束或失败时恢复外部 CPU/CUDA 随机状态。
   概率不一致仅在比较处将 AssertionError 转为 RuntimeError,
   并保留原异常链。
   教师训练成功后写入 supported_years.json, 此后教师源目录保持只读。
   部署副本先清除继承的年份文件, 通过验证和评估后再发布该文件。
   候选记录中的 source_dir 区分教师源目录与蒸馏副本。
7. 失败与日志处理: 模块导入时统一设置日志,
   由 root 处理普通日志和 AutoGluon 输出;
   控制台和文件共用时间、级别、消息格式, 日志时间使用系统本地时区;
   已列举的预期异常使当前候选或本轮失败, 保留现场并继续其他候选或下一轮;
   学生缺失及单候选部署失败记录为 partial, 继续处理其他候选。
   未列举的异常保留原对象向上传播, 中止后续任务, 不写入失败记录。
   每轮结束或异常上抛前均关闭已经创建的文件日志处理器。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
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

from model0.data_clean import clean_data
from model0.data_clean import Lifeform
from model0.data_loader import load
from model0.distill import distill_students
from model0.evaluator import evaluate
from model0.models import export_model
from model0.models import RECOVERABLE_ERRORS
from model0.models import resolve_fit_resources
from model0.models import score_teacher_models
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
    parameters: dict[str, dict[str, Any]] = {
        "RANDOM_STATE": {"type": int},
        "TARGET_LEVEL": {"type": str},
        "YEAR": {"type": json.loads},
        "MODEL_GROUPS": {"type": json.loads},
        "BOUNDING_BOX": {"type": json.loads},
        "MAX_COORDINATE_UNCERTAINTY_IN_METERS": {"type": float},
        "MINIMUM_CLASS_RECORDS": {"type": int},
        "STRICT_LIFEFORM_FILTER": {"type": json.loads},
        "SPATIAL_GRID_SIZE": {"type": float},
        "SPATIAL_CRS": {"type": int},
        "SPATIAL_BUFFER_DISTANCE": {"type": float},
        "TRAIN_FOLD_COUNT": {"type": int},
        "NUM_CPUS": {"type": int},
        "NUM_GPUS": {"type": int},
        "MEMORY_LIMIT": {"type": float},
        "TIME_LIMIT": {"type": json.loads},
        "EVAL_METRIC": {"type": str},
        "MODEL_ROOT": {"type": Path},
        "EXCLUDE_TAXON": {"type": str, "nargs": "*"},
        "KEEP_RATIO": {"type": float},
        "TARGET_TAXON": {"type": str, "nargs": "*"},
        "TEST_SIZE": {"type": float},
    }
    for name, options in parameters.items():
        parser.add_argument(
            f"--{name.lower().replace('_', '-')}", dest=name, **options
        )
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


def prepare_run_directory(model_root: Path) -> Path:
    """Create and return a timestamped training output directory."""
    run_dir = model_root / f"{datetime.now().astimezone():%Y%m%d_%H%M%S_%f}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def run_task(
    config: dict[str, Any],
    years: list[int] | tuple[int, ...],
    lifeform: str | list[Lifeform],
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
    started = perf_counter()
    outcomes, comparison = _evaluate_sources(workflow, context)
    logger.info(
        "Independent testing and deployment time: %.2f seconds",
        perf_counter() - started,
    )
    _publish_results(
        {**workflow, "teacher_candidates": comparison}, outcomes, context
    )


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
        selection_data=datasets["validation"],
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


def _prepare_data(
    config: dict[str, Any],
    years: list[int] | tuple[int, ...],
    lifeform: str | list[Lifeform],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, split once and reserve student validation."""
    cleaned = clean_data(
        target_level=config["TARGET_LEVEL"],
        year=years,
        bounding_box=config["BOUNDING_BOX"],
        lifeform=lifeform,
        exclude_taxa=config["EXCLUDE_TAXON"],
        keep_ratio=config["KEEP_RATIO"],
        rules={
            "max_coordinate_uncertainty_in_meters": config[
                "MAX_COORDINATE_UNCERTAINTY_IN_METERS"
            ],
            "minimum_records": config["MINIMUM_CLASS_RECORDS"],
            "strict_lifeform_filter": config["STRICT_LIFEFORM_FILTER"],
        },
    )
    datasets = load(
        dataset=cleaned,
        target_level=config["TARGET_LEVEL"],
        target_taxa=config["TARGET_TAXON"] or None,
        spatial_grid_size=config["SPATIAL_GRID_SIZE"],
        spatial_crs=config["SPATIAL_CRS"],
        spatial_buffer_distance=config["SPATIAL_BUFFER_DISTANCE"],
        test_size=config["TEST_SIZE"],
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
    workflow: dict[str, Any], context: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load each source once to evaluate deployments and L2 teachers."""
    records = workflow["records"]
    outcomes = []
    comparison = []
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
        source_outcomes = [
            _evaluate_candidate(predictor, record, context)
            for record in source_records
        ]
        outcomes.extend(source_outcomes)
        if any(record["role"] == "teacher_l2" for record in source_records):
            comparison = _evaluate_teacher_comparison(
                workflow,
                source_outcomes,
                {**context, "teacher_source": predictor},
            )
        del predictor
    return outcomes, comparison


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


def _evaluate_export(
    predictor: TabularPredictor,
    record: dict[str, Any],
    context: dict[str, Any],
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


def _training_years(context: dict[str, Any]) -> list[int]:
    """Read supported years from actual teacher-training rows only."""
    return (
        context["cleaned"]
        .loc[context["datasets"]["train"].index, "year"]
        .tolist()
    )


def _evaluate_teacher_comparison(
    workflow: dict[str, Any],
    outcomes: list[dict[str, Any]],
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return ordered L2 candidates with independent test results."""
    candidates = workflow.get("teacher_candidates", [])
    winner = next(
        outcome for outcome in outcomes if outcome["role"] == "teacher_l2"
    )
    model_names = [
        row["model"]
        for row in candidates
        if not row["selected"] and row["validation_status"] == "success"
    ]
    scores = _score_losing_teachers(
        context["teacher_source"], context["datasets"]["test"], model_names
    )
    return [
        _teacher_test_record(
            row, winner if row["selected"] else scores.get(row["model"], {})
        )
        for row in candidates
    ]


def _score_losing_teachers(
    predictor: TabularPredictor, test_data: pd.DataFrame, names: list[str]
) -> dict[str, dict[str, Any]]:
    """Reuse inference dependencies and log combined elapsed time."""
    if not names:
        return {}
    started = perf_counter()
    try:
        return score_teacher_models(predictor, test_data, names)
    except RECOVERABLE_ERRORS as error:
        logger.exception("Teacher test scoring failed for %s", names)
        return {
            name: {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
            for name in names
        }
    finally:
        logger.info(
            "Teacher comparison test time for %s: %.2f seconds",
            names,
            perf_counter() - started,
        )


def _teacher_test_record(
    candidate: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """Attach test metrics and keep skipped fields empty."""
    return {
        **candidate,
        "test_status": result.get("status", "skipped"),
        "error": result.get("error", candidate["error"]),
        **{
            key: result.get(key)
            for key in (
                "macro_f1",
                "accuracy",
                "sample_count",
                "deployment_path",
                "load_seconds",
                "prediction_seconds",
                "rows_per_second",
            )
        },
    }


def _comparison_rows(
    outcomes: list[dict[str, Any]], candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge the winner's summary and append the two comparison rows."""
    selected = next((row for row in candidates if row["selected"]), {})
    return [
        *[
            {**row, **selected} if row["role"] == "teacher_l2" else row
            for row in outcomes
        ],
        *[
            {**row, "role": f"teacher_l2_{row['teacher_kind']}"}
            for row in candidates
            if not row["selected"]
        ],
    ]


def _publish_results(
    workflow: dict[str, Any],
    outcomes: list[dict[str, Any]],
    context: dict[str, Any],
) -> None:
    """Publish results without changing the frozen teacher directory."""
    complete = all(item["status"] == "success" for item in outcomes)
    candidates = workflow["teacher_candidates"]
    comparison_complete = bool(candidates) and all(
        row["validation_status"] == row["test_status"] == "success"
        for row in candidates
    )
    report = pd.DataFrame(_comparison_rows(outcomes, candidates))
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
        "teacher_candidates": candidates,
        "teacher_comparison_status": (
            "complete" if comparison_complete else "partial"
        ),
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


def _json_value(value: object) -> object:
    """Convert metadata paths and numpy scalars for JSON encoding."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    message = f"Cannot encode metadata value of type {type(value).__name__}."
    raise TypeError(message)


def run_logged_task(
    config: dict[str, Any],
    years: list[int] | tuple[int, ...],
    lifeform: str | list[Lifeform],
) -> None:
    """Handle expected failures and close the task file handler."""
    handler = None
    run_dir = None
    try:
        run_dir = prepare_run_directory(config["MODEL_ROOT"])
        handler = logging.FileHandler(run_dir / "log", encoding="utf-8")
        _run_with_logging(config, years, lifeform, run_dir, handler)
    except RECOVERABLE_ERRORS as error:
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


def _run_with_logging(
    config: dict[str, Any],
    years: list[int] | tuple[int, ...],
    lifeform: str | list[Lifeform],
    run_dir: Path,
    handler: logging.FileHandler,
) -> None:
    """Configure the owned handler and run its training task."""
    handler.setFormatter(LOG_FORMATTER)
    root_logger.addHandler(handler)
    run_task(config, years, lifeform, run_dir)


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
        message = "Spatial data indices must be unique."
        raise ValueError(message)
    if not train.index.intersection(test.index).empty:
        message = "Teacher and test indices overlap; splits must be disjoint."
        raise ValueError(message)
    if train[group_column].isna().any():
        message = "Spatial fold coverage is incomplete."
        raise ValueError(message)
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
        message = "Each class needs coverage in at least two teacher folds."
        raise ValueError(message)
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
