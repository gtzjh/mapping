"""Test the renamed training entry and frozen deployment contracts."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from datetime import datetime
from datetime import timezone
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import sys
from types import ModuleType
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

from autogluon.core.utils.exceptions import AutoGluonException
from autogluon.core.utils.exceptions import ConstraintViolationError
from autogluon.core.utils.exceptions import InsufficientTime
from autogluon.core.utils.exceptions import NoGPUError
from autogluon.core.utils.exceptions import NoStackFeatures
from autogluon.core.utils.exceptions import NotEnoughCudaMemoryError
from autogluon.core.utils.exceptions import NotEnoughMemoryError
from autogluon.core.utils.exceptions import NotValidStacker
from autogluon.core.utils.exceptions import NoValidFeatures
from autogluon.core.utils.exceptions import TimeLimitExceeded
import numpy as np
import pandas as pd
import pytest
import torch

from model0 import models as teacher_models

MAIN_PATH = Path(__file__).resolve().parents[2] / "model0" / "train.py"
CSV_FILENAME_PATTERNS = (
    "{split}_metrics.csv",
    "{split}_predictions.csv",
    "{split}_per_class_metrics.csv",
    "{split}_confusion_matrix.csv",
    "{split}_top_confusion_pairs.csv",
)


RECOVERABLE_ERROR_TYPES = (
    OSError,
    ValueError,
    RuntimeError,
    MemoryError,
    InsufficientTime,
    TimeLimitExceeded,
    NotEnoughMemoryError,
    NotEnoughCudaMemoryError,
    NoGPUError,
    NoValidFeatures,
    NoStackFeatures,
    NotValidStacker,
    ConstraintViolationError,
)
UNKNOWN_ERROR_TYPES = (
    TypeError,
    KeyError,
    AttributeError,
    AssertionError,
    Exception,
    AutoGluonException,
)


def check(condition: bool, message: str) -> None:
    """Fail with context even when Python optimization is enabled."""
    if not condition:
        pytest.fail(message)


def arguments(
    overrides: dict[str, str | list[str]] | None = None,
) -> list[str]:
    """Arguments."""
    values: dict[str, str | list[str]] = {
        "RANDOM_STATE": "42",
        "TARGET_LEVEL": "genus",
        "EXCLUDE_TAXON": ["Excluded"],
        "KEEP_RATIO": "0.0",
        "TARGET_TAXON": ["a", "b"],
        "YEAR": "[[2020,2021]]",
        "MODEL_GROUPS": '["tree"]',
        "BOUNDING_BOX": '{"lon_min":-10,"lon_max":40}',
        "MAX_COORDINATE_UNCERTAINTY_IN_METERS": "10",
        "MINIMUM_CLASS_RECORDS": "3",
        "STRICT_LIFEFORM_FILTER": "true",
        "SPATIAL_GRID_SIZE": "10000",
        "SPATIAL_CRS": "3035",
        "SPATIAL_BUFFER_DISTANCE": "100",
        "TEST_SIZE": "0.2",
        "TRAIN_FOLD_COUNT": "6",
        "NUM_CPUS": "15",
        "NUM_GPUS": "1",
        "MEMORY_LIMIT": "250",
        "TIME_LIMIT": "null",
        "EVAL_METRIC": "f1_macro",
        "MODEL_ROOT": "output/predictors",
    }
    return [
        token
        for key, value in (values | (overrides or {})).items()
        for token in (
            f"--{key.lower().replace('_', '-')}",
            *(value if isinstance(value, list) else [value]),
        )
    ]


@pytest.fixture(autouse=True)
def restore_loggers() -> Iterator[None]:
    """Restore loggers."""
    targets = [logging.getLogger(), logging.getLogger("autogluon")]
    states = [
        (item.handlers[:], item.level, item.propagate) for item in targets
    ]
    for item in targets:
        item.handlers = []
    yield
    for item, (handlers, level, propagate) in zip(
        targets, states, strict=True
    ):
        close_new_handlers(item, handlers)
        item.handlers = handlers
        item.setLevel(level)
        item.propagate = propagate


def close_new_handlers(
    target: logging.Logger, original_handlers: list[logging.Handler]
) -> None:
    """Close handlers created by the isolated training module."""
    for handler in target.handlers:
        if handler not in original_handlers:
            handler.close()


@pytest.fixture(name="train_module")
def load_train_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the training entry with isolated mock dependencies."""
    exports = {
        "model0.data_clean": {
            "clean_data": Mock(),
            "Lifeform": Literal["tree", "shrub", "herb"],
        },
        "model0.data_loader": {"load": Mock()},
        "model0.models": {
            "train_teachers": Mock(),
            "export_model": Mock(),
            "resolve_fit_resources": Mock(side_effect=dict),
            "RECOVERABLE_ERRORS": RECOVERABLE_ERROR_TYPES,
            "score_teacher_models": teacher_models.score_teacher_models,
        },
        "model0.distill": {"distill_students": Mock()},
        "autogluon.tabular": {"TabularPredictor": Mock()},
        "model0.evaluator": {"evaluate": Mock()},
    }
    for name, members in exports.items():
        dependency = ModuleType(name)
        vars(dependency).update(members)
        monkeypatch.setitem(sys.modules, name, dependency)
    spec = importlib.util.spec_from_file_location("train_contract", MAIN_PATH)
    if spec is None or spec.loader is None:
        pytest.fail("The training module must have a usable loader.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def spatial_frames(
    group_column: str, fold_count: int = 6
) -> dict[str, pd.DataFrame]:
    """Spatial frames."""
    row_count = fold_count * 2
    train = pd.DataFrame(
        {
            "A00": np.arange(row_count, dtype=float),
            "label": ["a", "b"] * fold_count,
            group_column: np.repeat(np.arange(fold_count), 2),
        },
        index=np.arange(101, 101 + row_count),
    )
    test = pd.DataFrame(
        {"A00": [20.0, 21.0], "label": ["a", "b"]}, index=[201, 202]
    )
    return {"train": train, "test": test}


def test_parser_preserves_literal_values_and_does_not_mutate(
    train_module: ModuleType,
) -> None:
    """Test parser preserves literal values and does not mutate."""
    supplied = arguments(
        {
            "YEAR": "[[2024],[2020,2022,2020],[2024]]",
            "MODEL_GROUPS": '["tree",["shrub","herb"]]',
            "TARGET_TAXON": ["", " a ", "NA", "a", "a"],
            "MODEL_ROOT": "output with spaces",
        }
    )
    before = supplied.copy()
    parsed = train_module.parse_args(supplied)
    check(
        parsed["YEAR"] == [[2024], [2020, 2022, 2020], [2024]],
        "parsed['YEAR'] == [[2024], [2020, 2022, 2020], [2024]]",
    )
    check(
        parsed["MODEL_GROUPS"] == ["tree", ["shrub", "herb"]],
        "parsed['MODEL_GROUPS'] == ['tree', ['shrub', 'herb']]",
    )
    check(
        parsed["TARGET_TAXON"] == ["", " a ", "NA", "a", "a"],
        "parsed['TARGET_TAXON'] == ['', ' a ', 'NA', 'a', 'a']",
    )
    check(
        parsed["MODEL_ROOT"] == Path("output with spaces"),
        "parsed['MODEL_ROOT'] == Path('output with spaces')",
    )
    check(parsed["TIME_LIMIT"] is None, "parsed['TIME_LIMIT'] is None")
    check(parsed["TRAIN_FOLD_COUNT"] == 6, "parsed['TRAIN_FOLD_COUNT'] == 6")
    check(len(parsed) == 22, "len(parsed) == 22")
    check(supplied == before, "supplied == before")
    check(
        parsed["KEEP_RATIO"] == pytest.approx(0.0, rel=0, abs=0),
        "parsed['KEEP_RATIO'] == 0.0",
    )


@pytest.mark.parametrize("keep_ratio", ["0.0", "0.1", "0.5", "1.0"])
def test_parser_keep_ratio_uses_a_float_and_the_last_override(
    train_module: ModuleType, keep_ratio: str
) -> None:
    """Parse float ratios and use the last supplied flag."""
    supplied = [*arguments({"KEEP_RATIO": "0.9"}), "--keep-ratio", keep_ratio]
    parsed = train_module.parse_args(supplied)
    check(
        isinstance(parsed["KEEP_RATIO"], float),
        "isinstance(parsed['KEEP_RATIO'], float)",
    )
    check(
        parsed["KEEP_RATIO"] == pytest.approx(float(keep_ratio), rel=0, abs=0),
        "parsed['KEEP_RATIO'] == float(keep_ratio)",
    )


def test_parser_test_size_uses_last_override(
    train_module: ModuleType,
) -> None:
    """Use the last explicit test ratio."""
    supplied = [*arguments(), "--test-size", "0.25"]
    parsed = train_module.parse_args(supplied)
    check(
        parsed["TEST_SIZE"] == pytest.approx(0.25, rel=0, abs=0),
        "parsed['TEST_SIZE'] == 0.25",
    )


def test_parser_keeps_native_parsing_without_range_checks(
    train_module: ModuleType,
) -> None:
    """Test parser keeps native parsing without range checks."""
    parsed = train_module.parse_args(
        arguments(
            {
                "NUM_CPUS": "0",
                "NUM_GPUS": "0",
                "TRAIN_FOLD_COUNT": "1",
                "RANDOM_STATE": "-1",
                "SPATIAL_GRID_SIZE": "-1",
                "KEEP_RATIO": "1.1",
                "TEST_SIZE": "0",
                "TIME_LIMIT": "0.5",
                "TARGET_LEVEL": "arbitrary",
            }
        )
    )
    check(
        parsed["NUM_CPUS"] == parsed["NUM_GPUS"],
        "parsed['NUM_CPUS'] == parsed['NUM_GPUS']",
    )
    check(parsed["NUM_GPUS"] == 0, "parsed['NUM_GPUS'] == 0")
    check(parsed["TRAIN_FOLD_COUNT"] == 1, "parsed['TRAIN_FOLD_COUNT'] == 1")
    check(parsed["RANDOM_STATE"] == -1, "parsed['RANDOM_STATE'] == -1")
    check(
        parsed["SPATIAL_GRID_SIZE"] == -1, "parsed['SPATIAL_GRID_SIZE'] == -1"
    )
    check(
        parsed["KEEP_RATIO"] == pytest.approx(1.1, rel=0, abs=0),
        "parsed['KEEP_RATIO'] == 1.1",
    )
    check(
        parsed["TEST_SIZE"] == pytest.approx(0.0, rel=0, abs=0),
        "parsed['TEST_SIZE'] == 0.0",
    )
    check(
        parsed["TIME_LIMIT"] == pytest.approx(0.5, rel=0, abs=0),
        "parsed['TIME_LIMIT'] == 0.5",
    )


def test_parser_omitted_flags_are_none_and_ignore_environment(
    train_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leave omitted flags unset even if an environment value exists."""
    monkeypatch.setenv("MODEL0_KEEP_RATIO", "0.9")
    parsed = train_module.parse_args([])
    check(
        len(parsed) == 22 and all(value is None for value in parsed.values()),
        "Expected all 22 omitted arguments to be None",
    )


@pytest.mark.parametrize(
    "suffix",
    [
        ["--unknown", "1"],
        ["--num-c", "1"],
        ["--num-cpus", "bad"],
        ["--year", "[bad-json"],
        ["--strict-lifeform-filter", "False"],
        ["--time-limit", "None"],
        ["--keep-ratio", "bad"],
        ["--keep-ratio"],
        ["--test-size", "20%"],
    ],
)
def test_parser_rejects_native_syntax_errors(
    train_module: ModuleType, suffix: list[str]
) -> None:
    """Reject invalid CLI syntax and malformed ratio arguments."""
    with pytest.raises(SystemExit) as caught:
        train_module.parse_args(arguments() + suffix)
    check(caught.value.code == 2, "caught.value.code == 2")


def test_parser_last_flag_wins_and_can_read_argv(
    train_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test parser last flag wins and can read argv."""
    supplied = [*arguments(), "--year", "[[2024]]", "--target-taxon"]
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *supplied])
    parsed = train_module.parse_args()
    check(parsed["YEAR"] == [[2024]], "parsed['YEAR'] == [[2024]]")
    check(parsed["TARGET_TAXON"] == [], "parsed['TARGET_TAXON'] == []")


@pytest.mark.parametrize("keep_ratio", [0.0, 0.1])
def test_run_task_forwards_keep_ratio_to_clean_data(
    train_module: ModuleType, tmp_path: Path, keep_ratio: float
) -> None:
    """Pass the configured ratio directly into cleaning."""
    _, cleaned, _, _ = setup_run(train_module)
    supplied = arguments({"KEEP_RATIO": str(keep_ratio)})
    train_module.run_task(
        train_module.parse_args(supplied), [2020, 2021], "tree", tmp_path
    )
    train_module.load.assert_called_once()
    check(
        train_module.load.call_args.kwargs["dataset"] is cleaned,
        "Pass the original cleaned frame into the public data loader",
    )
    check(
        len(train_module.train_teachers.call_args.args[0]) == 10,
        "Teacher training retains ten rows after validation holdout",
    )
    train_module.clean_data.assert_called_once_with(
        target_level="genus",
        year=[2020, 2021],
        bounding_box={"lon_min": -10, "lon_max": 40},
        lifeform="tree",
        exclude_taxa=["Excluded"],
        keep_ratio=keep_ratio,
        rules={
            "max_coordinate_uncertainty_in_meters": 10,
            "minimum_records": 3,
            "strict_lifeform_filter": True,
        },
    )


@pytest.mark.parametrize(
    ("overrides", "expected_test_size"),
    [([], 0.2), (["--test-size", "0.25"], 0.25)],
)
def test_run_task_forwards_test_size_to_loader(
    train_module: ModuleType,
    tmp_path: Path,
    overrides: list[str],
    expected_test_size: float,
) -> None:
    """Forward the effective test ratio to the data loader."""
    setup_run(train_module)
    config = train_module.parse_args([*arguments(), *overrides])
    train_module.run_task(config, [2020, 2021], "tree", tmp_path)
    train_module.load.assert_called_once()
    actual = train_module.load.call_args.kwargs.get("test_size")
    check(
        actual == expected_test_size,
        f"Expected {expected_test_size}, got {actual}",
    )


def test_main_preserves_task_order_and_duplicates(
    train_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test main preserves task order and duplicates."""
    config = train_module.parse_args(
        arguments(
            {
                "YEAR": "[[2024],[2020,2022],[2024]]",
                "MODEL_GROUPS": '["tree","herb"]',
            }
        )
    )
    calls = Mock()
    monkeypatch.setattr(train_module, "parse_args", Mock(return_value=config))
    monkeypatch.setattr(train_module, "run_logged_task", calls)
    train_module.main()
    expected = [
        (config, years, group)
        for years in config["YEAR"]
        for group in config["MODEL_GROUPS"]
    ]
    check(
        [call.args for call in calls.call_args_list] == expected,
        "[call.args for call in calls.call_args_list] == expected",
    )


@pytest.mark.parametrize("fold_count", [6, 11])
def test_split_reserves_one_fold_without_touching_test(
    train_module: ModuleType, fold_count: int
) -> None:
    """Test split reserves one fold without touching test."""
    frames = spatial_frames(train_module.TRAIN_GROUP_COL, fold_count)
    original = {name: frame.copy(deep=True) for name, frame in frames.items()}
    split = train_module.split_teacher_data(
        frames, train_module.TRAIN_GROUP_COL
    )
    validation_ids = [99 + fold_count * 2, 100 + fold_count * 2]
    check(
        split["validation_fold"] == fold_count - 1,
        "split['validation_fold'] == fold_count - 1",
    )
    check(
        split["train"][train_module.TRAIN_GROUP_COL].nunique()
        == fold_count - 1,
        (
            "split['train'][train_module.TRAIN_GROUP_COL].nunique() "
            "== fold_count - 1"
        ),
    )
    check(
        split["validation"].index.tolist() == validation_ids,
        "split['validation'].index.tolist() == validation_ids",
    )
    check(
        train_module.TRAIN_GROUP_COL not in split["validation"],
        "train_module.TRAIN_GROUP_COL not in split['validation']",
    )
    pd.testing.assert_frame_equal(split["test"], frames["test"])
    check(
        not set(split["train"].index) & set(split["validation"].index),
        ("not set(split['train'].index) & set(split['validation'].index)"),
    )
    manifest = split["manifest"].set_index("id")
    check(manifest.index.is_unique, "manifest.index.is_unique")
    check(
        len(manifest) == fold_count * 2 + 2,
        "len(manifest) == fold_count * 2 + 2",
    )
    check(
        set(manifest.loc[validation_ids, "split"]) == {"student_validation"},
        (
            "set(manifest.loc[validation_ids, 'split']) == "
            "{'student_validation'}"
        ),
    )
    check(
        set(manifest.loc[[201, 202], "split"]) == {"test"},
        "set(manifest.loc[[201, 202], 'split']) == {'test'}",
    )
    check(
        set(manifest.loc[101 : validation_ids[0] - 1, "split"])
        == {"teacher_train"},
        (
            "set(manifest.loc[101:validation_ids[0] - 1, "
            "'split']) == {'teacher_train'}"
        ),
    )
    for name, frame in original.items():
        pd.testing.assert_frame_equal(frames[name], frame)


def test_split_reserves_highest_existing_id_without_reassigning(
    train_module: ModuleType,
) -> None:
    """Test split reserves highest existing id without reassigning."""
    frames = spatial_frames(train_module.TRAIN_GROUP_COL)
    frames["train"][train_module.TRAIN_GROUP_COL] += 10
    split = train_module.split_teacher_data(
        frames, train_module.TRAIN_GROUP_COL
    )
    check(split["validation_fold"] == 15, "split['validation_fold'] == 15")
    check(
        split["train"][train_module.TRAIN_GROUP_COL].unique().tolist()
        == [10, 11, 12, 13, 14],
        (
            "split['train'][train_module.TRAIN_GROUP_COL].unique().tolist() "
            "== [10, 11, 12, 13, 14]"
        ),
    )


def test_split_rejects_insufficient_class_coverage_after_holdout(
    train_module: ModuleType,
) -> None:
    """Test split rejects insufficient class coverage after holdout."""
    frames = spatial_frames(train_module.TRAIN_GROUP_COL)
    frames["train"]["label"] = "a"
    frames["train"].loc[[101, 111], "label"] = "b"
    with pytest.raises(ValueError, match=r"fold|coverage"):
        train_module.split_teacher_data(frames, train_module.TRAIN_GROUP_COL)


def test_split_rejects_overlap_and_missing_training_classes(
    train_module: ModuleType,
) -> None:
    """Test split rejects overlap and missing training classes."""
    frames = spatial_frames(train_module.TRAIN_GROUP_COL)
    frames["test"].index = [101, 202]
    with pytest.raises(ValueError, match=r"overlap|disjoint"):
        train_module.split_teacher_data(frames, train_module.TRAIN_GROUP_COL)
    frames = spatial_frames(train_module.TRAIN_GROUP_COL)
    frames["train"].loc[[111, 112], "label"] = "unseen"
    with pytest.raises(ValueError, match=r"class|label|coverage"):
        train_module.split_teacher_data(frames, train_module.TRAIN_GROUP_COL)


def fake_probabilities(
    data: pd.DataFrame, *, as_multiclass: bool = True, model: str | None = None
) -> pd.DataFrame:
    """Fake probabilities."""
    check(as_multiclass, "as_multiclass")
    check(
        model is None or isinstance(model, str),
        "model is None or isinstance(model, str)",
    )
    return pd.DataFrame(
        [[0.6, 0.4]] * len(data), columns=["a", "b"], index=data.index
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("outcome", ["success", "mismatch", "exception"])
def test_deployment_check_isolates_random_state(
    train_module: ModuleType, tmp_path: Path, device: str, outcome: str
) -> None:
    """Test deployment check isolates random state."""
    if device == "cuda" and (not torch.cuda.is_available()):
        pytest.skip("CUDA is not available")
    calls = []

    def predict(
        data: pd.DataFrame, *, as_multiclass: bool, model: str | None = None
    ) -> pd.DataFrame:
        """Predict."""
        check(as_multiclass, "as_multiclass")
        check("label" not in data, "'label' not in data")
        check(
            model is None or isinstance(model, str),
            "model is None or isinstance(model, str)",
        )
        values = torch.rand((len(data), 2), device=device).cpu().numpy()
        calls.append(values.copy())
        if len(calls) == 2:
            if outcome == "exception":
                message = "prediction failed"
                raise RuntimeError(message)
            if outcome == "mismatch":
                values += 0.01
        return pd.DataFrame(values, index=data.index, columns=["a", "b"])

    _, _, predictor, _ = setup_run(train_module)
    predictor.predict_proba = predict
    original_export = train_module.export_model.side_effect

    def export(
        source: SimpleNamespace, name: str, path: Path
    ) -> dict[str, object]:
        """Export."""
        result = original_export(source, name, path)
        result["predictor"].predict_proba = predict
        return result

    train_module.export_model.side_effect = export
    cuda_before = torch.cuda.get_rng_state_all()
    cpu_before = torch.get_rng_state().clone()
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    report = pd.read_csv(
        tmp_path / "model_comparison.csv", keep_default_na=False
    ).set_index("role")
    check(
        report.loc["teacher_l1", "status"]
        == ("success" if outcome == "success" else "failed"),
        (
            "report.loc['teacher_l1', 'status'] == ('success' if "
            "outcome == 'success' else 'failed')"
        ),
    )
    if outcome == "mismatch":
        check(
            "RuntimeError" in report.loc["teacher_l1", "error"],
            "Probability mismatch is recorded as a RuntimeError",
        )
    if outcome == "exception":
        check(
            "prediction failed" in report.loc["teacher_l1", "error"],
            "'prediction failed' in report.loc['teacher_l1', 'error']",
        )
    np.testing.assert_array_equal(calls[0], calls[1])
    check(
        torch.equal(cpu_before, torch.get_rng_state()),
        "torch.equal(cpu_before, torch.get_rng_state())",
    )
    for before, after in zip(
        cuda_before, torch.cuda.get_rng_state_all(), strict=True
    ):
        check(torch.equal(before, after), "torch.equal(before, after)")


def candidate_records(
    winner: str, *, failed_cat: bool = False
) -> list[dict[str, str | None]]:
    """Candidate records."""
    records: list[dict[str, str | None]] = [
        {"role": "teacher_l1", "original_model": "base", "model": "base_FULL"}
    ]
    if winner == "ensemble_FULL":
        records.append(
            {
                "role": "teacher_l2",
                "original_model": "ensemble",
                "model": winner,
            }
        )
    records.extend(
        {
            "role": f"student_{family}",
            "original_model": family,
            "model": family,
        }
        for family in ("nn_torch", "gbm", "cat")
    )
    for record in records:
        record.update(status="ready", error="", teacher_model=winner)
    if failed_cat:
        records[-1].update(
            status="failed", model=None, error="CatBoost unavailable"
        )
    return records


def mock_evaluation(
    *,
    predictor: SimpleNamespace,
    data: pd.DataFrame,
    context: dict[str, object],
    output_dir: Path,
) -> dict[str, float]:
    """Mock evaluation."""
    deployment_path = output_dir.parent.parent / "deploy" / output_dir.name
    check(
        not (deployment_path / "supported_years.json").exists(),
        "not (deployment_path / 'supported_years.json').exists()",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for pattern in CSV_FILENAME_PATTERNS:
        filename = pattern.format(split=context["split_name"])
        (output_dir / filename).write_text("value\n1\n", encoding="utf-8")
    year_values = context["year_values"]
    if not isinstance(year_values, pd.Series):
        pytest.fail("Evaluation years must remain a labelled series.")
    check(
        year_values.index.equals(data.index),
        "context['year_values'].index.equals(data.index)",
    )
    check(
        predictor.class_labels == ["a", "b"],
        "predictor.class_labels == ['a', 'b']",
    )
    return {
        "sample_count": len(data),
        "accuracy": 0.5,
        "macro_f1": 0.4,
        "macro_precision": 0.4,
        "macro_recall": 0.5,
        "macro_ap": 0.6,
        "prediction_seconds": 1.0,
        "rows_per_second": float(len(data)),
    }


def setup_run(
    module: ModuleType,
    *,
    winner: str = "ensemble_FULL",
    failed_cat: bool = False,
) -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame,
    SimpleNamespace,
    list[SimpleNamespace],
]:
    """Setup run."""
    frames = spatial_frames(module.TRAIN_GROUP_COL)
    all_rows = pd.concat([frames["train"], frames["test"]])
    cleaned = all_rows.assign(year=[2020, 2021] * 7)
    module.clean_data.return_value = cleaned
    module.load.return_value = frames
    predictor = SimpleNamespace(
        model_best=winner,
        class_labels=["a", "b"],
        predict_proba=Mock(side_effect=fake_probabilities),
        set_model_best=Mock(),
        clone=Mock(),
        events=[],
    )
    predictor.student_source = SimpleNamespace(
        model_best=winner,
        class_labels=["a", "b"],
        predict_proba=Mock(side_effect=fake_probabilities),
        set_model_best=Mock(),
    )
    configure_training(module, predictor)
    configure_distillation(module, predictor, failed_cat)
    deployed_predictors = []

    def export(
        source: SimpleNamespace, name: str, path: Path
    ) -> dict[str, object]:
        """Export."""
        check(
            source
            is (
                predictor.student_source
                if not name.endswith("FULL")
                else predictor
            ),
            (
                "source is (predictor.student_source if not "
                "name.endswith('FULL') else predictor)"
            ),
        )
        path.mkdir(parents=True, exist_ok=False)
        (path / "model.bin").write_bytes(b"model")
        shutil.copyfile(
            Path(source.path) / "supported_years.json",
            path / "supported_years.json",
        )
        loaded = SimpleNamespace(
            model_best=name,
            class_labels=["a", "b"],
            predict_proba=fake_probabilities,
        )
        deployed_predictors.append(loaded)
        return {"predictor": loaded, "load_seconds": 0.25}

    module.export_model.side_effect = export
    module.evaluate.side_effect = mock_evaluation
    return (frames, cleaned, predictor, deployed_predictors)


def file_state(directory: Path) -> dict[str, tuple[bytes, int]]:
    """Record mock file contents and modification times."""
    files = (path for path in directory.rglob("*") if path.is_file())
    return {
        path.relative_to(directory).as_posix(): (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in files
    }


def configure_training(module: ModuleType, predictor: SimpleNamespace) -> None:
    """Configure training."""

    def train(
        train_data: pd.DataFrame,
        predictor_kwargs: dict[str, str],
        fit_kwargs: dict[str, int],
        random_state: int,
        *,
        selection_data: pd.DataFrame,
    ) -> dict[str, object]:
        """Train."""
        check("label" in train_data, "'label' in train_data")
        check(
            fit_kwargs["num_bag_folds"] == 5,
            "fit_kwargs['num_bag_folds'] == 5",
        )
        check(random_state == 42, "random_state == 42")
        check(
            set(selection_data.index) == {111, 112},
            "The reserved spatial fold is passed for selection.",
        )
        source = Path(predictor_kwargs["path"]).resolve()
        source.mkdir(parents=True)
        (source / "teacher.bin").write_bytes(b"frozen teacher")
        predictor.path = str(source)
        predictor.events.append("train")
        return {
            "predictor": predictor,
            "teacher_model": predictor.model_best,
            "winner_original": "ensemble"
            if predictor.model_best == "ensemble_FULL"
            else "base",
            "refit_map": {"base": "base_FULL"},
            "records": [
                row
                for row in candidate_records(predictor.model_best)
                if isinstance(row["role"], str)
                and row["role"].startswith("teacher_")
            ],
        }

    def clone(*, path: Path) -> str:
        """Clone."""
        source = Path(predictor.path)
        check(
            json.loads((source / "supported_years.json").read_text())
            == [2020, 2021],
            (
                "json.loads((source / "
                "'supported_years.json').read_text()) == [2020, 2021]"
            ),
        )
        predictor.events.append("clone")
        predictor.frozen_state = file_state(source)
        return str(shutil.copytree(source, path))

    module.train_teachers.side_effect = train
    predictor.clone.side_effect = clone


def configure_distillation(
    module: ModuleType, predictor: SimpleNamespace, failed_cat: bool
) -> None:
    """Configure distillation."""

    def distill(
        teacher_dir: Path,
        train_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        *,
        num_cpus: int,
        num_gpus: float,
    ) -> list[dict[str, str | None]]:
        """Distill."""
        check(
            num_cpus > 0 and num_gpus >= 0,
            "Distillation receives a resolved resource budget",
        )
        directory = Path(teacher_dir).resolve()
        check(
            (directory / "teacher.bin").is_file(),
            "(directory / 'teacher.bin').is_file()",
        )
        check(
            "_spatial_fold_xyzxyzxyz" not in train_data,
            "'_spatial_fold_xyzxyzxyz' not in train_data",
        )
        check(
            set(train_data.index) == set(range(101, 111)),
            "set(train_data.index) == set(range(101, 111))",
        )
        check(
            set(validation_data.index) == {111, 112},
            "set(validation_data.index) == {111, 112}",
        )
        predictor.events.append("distill")
        predictor.student_source.path = str(directory)
        (directory / "students.bin").write_bytes(b"students in clone only")
        return [
            {**row, "source_dir": str(directory)}
            for row in candidate_records(
                predictor.model_best, failed_cat=failed_cat
            )
            if isinstance(row["role"], str)
            and row["role"].startswith("student_")
        ]

    def load(path: Path) -> SimpleNamespace:
        """Load."""
        return (
            predictor
            if Path(path).name == "autogluon"
            else predictor.student_source
        )

    module.distill_students.side_effect = distill
    module.TabularPredictor.load.side_effect = load


def test_stacking_entry_distills_only_winner(
    train_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Run the entry with real selection over a fake predictor."""
    frames, _, predictor, _ = setup_run(train_module)
    names = [name for _, name in teacher_models.TEACHER_L2_MODELS]
    full_names = {name: f"{name}_FULL" for name in ["base", *names]}
    winner = full_names[names[1]]
    selection_data = (
        frames["train"]
        .loc[[111, 112]]
        .drop(columns=[train_module.TRAIN_GROUP_COL])
    )
    original_fit = train_module.train_teachers.side_effect
    original_clone = predictor.clone.side_effect
    original_distill = train_module.distill_students.side_effect
    predictor.label = "label"
    predictor.model_best = names[0]
    predictor.model_info = Mock(return_value={})
    predictor.model_names = Mock(return_value=list(full_names.values()))
    predictor.model_failures = Mock(return_value=pd.DataFrame())
    predictor.refit_full = Mock(return_value=full_names)
    predictor.leaderboard = Mock(
        return_value=pd.DataFrame(
            {
                "model": ["base", *names],
                "stack_level": [1, 2, 2, 2],
                "can_infer": [True] * 4,
                "score_val": [0.6, 0.8, 0.7, 0.65],
            }
        )
    )
    # pylint: disable-next=protected-access
    predictor._trainer = SimpleNamespace(
        get_base_model_names=Mock(return_value=["base_FULL"])
    )

    def fit(
        data: pd.DataFrame,
        predictor_options: dict[str, object],
        fitting_options: dict[str, object],
        seed: int,
    ) -> SimpleNamespace:
        """Write the fake predictor using teacher rows only."""
        check(
            set(data.index) == set(range(101, 111)), "Fit uses teacher rows."
        )
        original_fit(
            data,
            predictor_options,
            fitting_options,
            seed,
            selection_data=selection_data,
        )
        return predictor

    def score(
        *, data: pd.DataFrame, models: list[str], as_multiclass: bool
    ) -> dict[str, pd.DataFrame]:
        """Score the reserved fold before the independent test."""
        if predictor.events == ["train"]:
            pd.testing.assert_frame_equal(
                data, selection_data.drop(columns=["label"])
            )
        else:
            check(
                predictor.events == ["train", "clone", "distill"]
                and winner not in models,
                "Only score losing teachers after distillation.",
            )
            pd.testing.assert_frame_equal(
                data, frames["test"].drop(columns=["label"])
            )
        check(as_multiclass, "Scoring uses multiclass probability columns.")
        return {
            model: pd.DataFrame(
                [[1.0, 0.0], [0.0, 1.0]]
                if model == winner
                else [[0.0, 1.0], [1.0, 0.0]],
                index=data.index,
                columns=["a", "b"],
            )
            for model in models
        }

    def save_default(model: str, *, save_trainer: bool) -> None:
        """Simulate the persisted selection on the fake source."""
        check(save_trainer, "Save the trainer with the selected default.")
        predictor.model_best = model

    def clone(*, path: Path) -> str:
        """Observe the saved default when creating the student copy."""
        check(predictor.model_best == winner, "Clone the selected FULL model.")
        return original_clone(path=path)

    def distill(
        teacher_dir: Path,
        train_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        *,
        num_cpus: int,
        num_gpus: float,
    ) -> list[dict[str, object]]:
        """Capture just the two student roles used by the entry."""
        check(
            predictor.model_best == winner,
            "Distill from the selected FULL model.",
        )
        return [
            row
            for row in original_distill(
                teacher_dir,
                train_data,
                validation_data,
                num_cpus=num_cpus,
                num_gpus=num_gpus,
            )
            if row["role"] in {"student_gbm", "student_nn_torch"}
        ]

    monkeypatch.setattr(teacher_models, "run_autogluon", fit)
    train_module.train_teachers.side_effect = teacher_models.train_teachers
    predictor.predict_proba_multi = Mock(side_effect=score)
    predictor.set_model_best.side_effect = save_default
    predictor.clone.side_effect = clone
    train_module.distill_students.side_effect = distill
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )

    pd.testing.assert_frame_equal(
        train_module.train_teachers.call_args.kwargs["selection_data"],
        selection_data,
    )
    predictor.set_model_best.assert_called_once_with(winner, save_trainer=True)
    predictor.clone.assert_called_once()
    train_module.distill_students.assert_called_once()
    assert_complete_manifest(tmp_path, 4, winner)


def _teacher_comparison_fixture(
    module: ModuleType, *, unavailable: bool = False
) -> SimpleNamespace:
    """Return a frozen teacher with validation and test results."""
    models = teacher_models.TEACHER_L2_MODELS
    weighted, winner, neural = (name for _, name in models)
    winner_full = f"{winner}_FULL"
    frames, _, predictor, _ = setup_run(module, winner=winner_full)
    original_fit = module.train_teachers.side_effect
    original_distill = module.distill_students.side_effect
    predictor.label = "label"

    def fit(
        train_data: pd.DataFrame,
        predictor_kwargs: dict[str, object],
        fit_kwargs: dict[str, object],
        random_state: int,
        *,
        selection_data: pd.DataFrame,
    ) -> dict[str, object]:
        """Return three ordered validation results."""
        workflow = original_fit(
            train_data,
            predictor_kwargs,
            fit_kwargs,
            random_state,
            selection_data=selection_data,
        )
        candidates = [
            {
                "teacher_kind": kind,
                "original_model": name,
                "model": f"{name}_FULL",
                "original_score_val": 0.7,
                "fit_status": "success",
                "refit_status": "success",
                "validation_status": "success",
                "validation_macro_f1": 0.8 if name == winner else 0.6,
                "validation_accuracy": 0.9 if name == winner else 0.7,
                "base_models": ["base_FULL"],
                "selected": name == winner,
                "error": "",
            }
            for kind, name in models
        ]
        if unavailable:
            candidates[2].update(
                model=None,
                original_score_val=None,
                fit_status="failed",
                refit_status="skipped",
                validation_status="skipped",
                validation_macro_f1=None,
                validation_accuracy=None,
                base_models=[],
                error="RuntimeError: fixture fit failed",
            )
        workflow.update(teacher_candidates=candidates, winner_original=winner)
        workflow["records"].append(
            {
                "role": "teacher_l2",
                "model": winner_full,
                "original_model": winner,
                "status": "ready",
                "error": "",
            }
        )
        return workflow

    def distill(
        teacher_dir: Path,
        train_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        *,
        num_cpus: int,
        num_gpus: float,
    ) -> list[dict[str, object]]:
        """Supply two students from the existing clone fixture."""
        return [
            row
            for row in original_distill(
                teacher_dir,
                train_data,
                validation_data,
                num_cpus=num_cpus,
                num_gpus=num_gpus,
            )
            if row["role"] in {"student_gbm", "student_nn_torch"}
        ]

    def predict(
        *, data: pd.DataFrame, models: list[str], as_multiclass: bool
    ) -> dict[str, pd.DataFrame]:
        """Score distinct predictions on the independent test."""
        pd.testing.assert_frame_equal(
            data, frames["test"].drop(columns=["label"])
        )
        check(as_multiclass, "Use multiclass probabilities.")
        check(predictor.events[-1] == "distill", "Freeze students first.")
        check(
            models == [f"{weighted}_FULL"]
            if unavailable
            else models == [f"{weighted}_FULL", f"{neural}_FULL"],
            "Score the usable losers together.",
        )
        return {
            name: pd.DataFrame(
                [[1.0, 0.0], [0.0, 1.0]]
                if name == f"{weighted}_FULL"
                else [[0.0, 1.0], [1.0, 0.0]],
                index=data.index,
                columns=["a", "b"],
            )
            for name in models
        }

    module.train_teachers.side_effect = fit
    module.distill_students.side_effect = distill
    predictor.predict_proba_multi = Mock(side_effect=predict)
    return predictor


def test_stacking_reports_all_l2(
    train_module: ModuleType, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Report all L2s and score the reloaded winner."""
    caplog.set_level(logging.INFO)
    predictor = _teacher_comparison_fixture(train_module)
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    report = pd.read_csv(tmp_path / "model_comparison.csv").set_index("role")
    loser_roles = ["teacher_l2_weighted", "teacher_l2_stacking_nntorch"]
    check(len(report) == 6, "Include three L2, one L1 and two student rows.")
    winner = report.loc["teacher_l2"]
    losers = report.loc[loser_roles]
    check(winner["teacher_kind"] == "stacking_lgbm", "Use the selected L2.")
    check(
        winner["macro_f1"] == pytest.approx(0.4),
        "Use reloaded deployment evaluation.",
    )
    check(
        winner["prediction_seconds"] == pytest.approx(1.0),
        "Keep deployment timing.",
    )
    check(
        winner["validation_macro_f1"] == pytest.approx(0.8),
        "Record validation separately.",
    )
    check(losers["macro_f1"].tolist() == [1.0, 0.0], "Score both losers.")
    check(losers["accuracy"].tolist() == [1.0, 0.0], "Report test accuracy.")
    check(losers["sample_count"].tolist() == [2, 2], "Use the same test rows.")
    timing = ["load_seconds", "prediction_seconds", "rows_per_second"]
    check(
        losers[["deployment_path", *timing]].isna().all().all(),
        "Leave individual deployment paths and timings blank for losers.",
    )
    predictor.predict_proba_multi.assert_called_once()
    check("comparison test time" in caplog.text, "Log joint test timing.")
    manifest = json.loads((tmp_path / "deployment_manifest.json").read_text())
    check(
        manifest["teacher_comparison_status"] == "complete", "Compare all L2."
    )
    check(
        [row["teacher_kind"] for row in manifest["teacher_candidates"]]
        == [kind for kind, _ in teacher_models.TEACHER_L2_MODELS],
        "Preserve the teacher order in the manifest.",
    )
    roles = {"teacher_l1", "teacher_l2", "student_gbm", "student_nn_torch"}
    check(
        {row["role"] for row in manifest["models"]} == roles,
        "Deploy four roles.",
    )
    check(
        {path.name for path in (tmp_path / "deploy").iterdir()} == roles,
        "Export only these roles.",
    )
    check(
        {path.name for path in (tmp_path / "results").iterdir()} == roles,
        "Only deployed models receive detailed reports.",
    )
    check(
        train_module.TabularPredictor.load.call_count == 2,
        "Load each source once.",
    )


def test_stacking_comparison_partial(
    train_module: ModuleType, tmp_path: Path
) -> None:
    """Preserve deployment success when an L2 comparison is missing."""
    _teacher_comparison_fixture(train_module, unavailable=True)
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    report = pd.read_csv(tmp_path / "model_comparison.csv").set_index("role")
    failed_role = "teacher_l2_stacking_nntorch"
    check(failed_role in report.index, "Keep the unsuccessful L2 row.")
    failed = report.loc[failed_role]
    check(failed["test_status"] == "skipped", "Skip the unavailable model.")
    metrics = ["validation_macro_f1", "macro_f1", "accuracy", "sample_count"]
    check(failed[metrics].isna().all(), "Leave unavailable metrics blank.")
    check(
        failed["error"] == "RuntimeError: fixture fit failed",
        "Retain the error.",
    )
    manifest = json.loads((tmp_path / "deployment_manifest.json").read_text())
    check(manifest["status"] == "complete", "Deployment remains complete.")
    check(
        manifest["teacher_comparison_status"] == "partial",
        "Comparison is partial.",
    )


@pytest.mark.parametrize(
    ("cli_cpus", "cli_gpus", "expected"),
    [
        (6, 0, {"num_cpus": 6, "num_gpus": 0}),
        (-1, -1, {"num_cpus": 12, "num_gpus": 3}),
    ],
)
def test_run_task_shares_resolved_resources(
    train_module: ModuleType,
    tmp_path: Path,
    cli_cpus: int,
    cli_gpus: int,
    expected: dict[str, int],
) -> None:
    """Forward explicit or detected CLI resources to both stages."""
    setup_run(train_module)
    resolve_resources = sys.modules["model0.models"].resolve_fit_resources
    resolve_resources.side_effect = lambda options: options | expected
    supplied = [
        *arguments({"NUM_CPUS": "-1", "NUM_GPUS": "-1"}),
        "--num-cpus",
        str(cli_cpus),
        "--num-gpus",
        str(cli_gpus),
    ]
    train_module.run_task(
        train_module.parse_args(supplied), [2020, 2021], "tree", tmp_path
    )
    train_module.distill_students.assert_called_once()
    check(
        train_module.distill_students.call_args.kwargs == expected,
        "The student stage receives the resolved resources",
    )
    fit_options = train_module.train_teachers.call_args.args[2]
    check(
        {name: fit_options[name] for name in expected} == expected,
        "The teacher stage uses the same resolved resources",
    )
    resolve_resources.assert_called_once()
    requested = resolve_resources.call_args.args[0]
    check(
        (requested["num_cpus"], requested["num_gpus"]) == (cli_cpus, cli_gpus),
        "Resource resolution uses the last CLI values",
    )


@pytest.mark.parametrize("winner", ["base_FULL", "ensemble_FULL"])
def test_run_task_exports_and_tests_each_required_candidate(
    train_module: ModuleType, tmp_path: Path, winner: str
) -> None:
    """Test run task exports and tests each required candidate."""
    frames, _, predictor, deployed_predictors = setup_run(
        train_module, winner=winner
    )
    config = train_module.parse_args(arguments())
    before = deepcopy(config)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    train_module.run_task(config, [2020, 2021], "tree", run_dir)
    train_module.clean_data.assert_called_once_with(
        target_level="genus",
        year=[2020, 2021],
        bounding_box={"lon_min": -10, "lon_max": 40},
        lifeform="tree",
        exclude_taxa=["Excluded"],
        keep_ratio=0.0,
        rules={
            "max_coordinate_uncertainty_in_meters": 10,
            "minimum_records": 3,
            "strict_lifeform_filter": True,
        },
    )
    train_data, predictor_kwargs, fit_kwargs = (
        train_module.train_teachers.call_args.args[:3]
    )
    check(
        set(train_data.index) == set(range(101, 111)),
        "set(train_data.index) == set(range(101, 111))",
    )
    check(
        "sample_weight" not in predictor_kwargs,
        "'sample_weight' not in predictor_kwargs",
    )
    check(fit_kwargs["num_bag_folds"] == 5, "fit_kwargs['num_bag_folds'] == 5")
    check(
        train_module.load.call_args.kwargs["train_fold_count"] == 6,
        "train_module.load.call_args.kwargs['train_fold_count'] == 6",
    )
    count = 4 if winner == "base_FULL" else 5
    comparisons = pd.read_csv(run_dir / "model_comparison.csv")
    check(len(comparisons) == count, "len(comparisons) == count")
    check(
        set(comparisons["status"]) == {"success"},
        "set(comparisons['status']) == {'success'}",
    )
    check(
        set(comparisons["sample_count"]) == {2},
        "set(comparisons['sample_count']) == {2}",
    )
    check(
        set(comparisons["prediction_seconds"]) == {1.0},
        "set(comparisons['prediction_seconds']) == {1.0}",
    )
    assert_complete_manifest(run_dir, count, winner)
    check(
        train_module.evaluate.call_count == count,
        "train_module.evaluate.call_count == count",
    )
    check(
        len(deployed_predictors) == count, "len(deployed_predictors) == count"
    )
    assert_evaluation_calls(
        train_module, deployed_predictors, predictor, frames["test"]
    )
    for row in comparisons.to_dict("records"):
        check(
            (run_dir / "results" / row["role"] / "test_metrics.csv").exists(),
            (
                "(run_dir / 'results' / row['role'] / "
                "'test_metrics.csv').exists()"
            ),
        )
        check(
            json.loads(
                (
                    run_dir / "deploy" / row["role"] / "supported_years.json"
                ).read_text()
            )
            == [2020, 2021],
            (
                "json.loads((run_dir / 'deploy' / row['role'] / "
                "'supported_years.json').read_text()) == [2020, 2021]"
            ),
        )
    check(
        (run_dir / "split_manifest.csv").is_file(),
        "(run_dir / 'split_manifest.csv').is_file()",
    )
    assert_source_isolation(train_module, predictor, run_dir, comparisons)
    check(config == before, "config == before")


def assert_source_isolation(
    module: ModuleType,
    predictor: SimpleNamespace,
    run_dir: Path,
    comparisons: pd.DataFrame,
) -> None:
    """Assert source isolation."""
    predictor.set_model_best.assert_not_called()
    predictor.student_source.set_model_best.assert_not_called()
    check(
        predictor.events == ["train", "clone", "distill"],
        "predictor.events == ['train', 'clone', 'distill']",
    )
    check(
        file_state(run_dir / "autogluon") == predictor.frozen_state,
        "file_state(run_dir / 'autogluon') == predictor.frozen_state",
    )
    check(
        module.TabularPredictor.load.call_count == 2,
        "module.TabularPredictor.load.call_count == 2",
    )
    check(
        {
            str(Path(call.args[0]).resolve())
            for call in module.TabularPredictor.load.call_args_list
        }
        == {
            str((run_dir / "autogluon").resolve()),
            str((run_dir / "distillation").resolve()),
        },
        (
            "{str(Path(call.args[0]).resolve()) for call in "
            "module.TabularPredictor.load.call_args_list} == "
            "{str((run_dir / 'autogluon').resolve()), "
            "str((run_dir / 'distillation').resolve())}"
        ),
    )
    check(
        all(
            Path(row["source_dir"]).name
            == (
                "autogluon"
                if row["role"].startswith("teacher_")
                else "distillation"
            )
            for row in comparisons.to_dict("records")
        ),
        (
            "all((Path(row['source_dir']).name == ('autogluon' if "
            "row['role'].startswith('teacher_') else "
            "'distillation') for row in "
            "comparisons.to_dict('records')))"
        ),
    )


def assert_evaluation_calls(
    module: ModuleType,
    deployed_predictors: list[SimpleNamespace],
    source: SimpleNamespace,
    data: pd.DataFrame,
) -> None:
    """Assert evaluation calls."""
    for call, deployed in zip(
        module.evaluate.call_args_list, deployed_predictors, strict=True
    ):
        check(
            call.kwargs["predictor"] is deployed,
            "call.kwargs['predictor'] is deployed",
        )
        check(deployed is not source, "deployed is not source")
        check(
            call.kwargs["context"]["split_name"] == "test",
            "call.kwargs['context']['split_name'] == 'test'",
        )
        pd.testing.assert_frame_equal(call.kwargs["data"], data)


def assert_complete_manifest(run_dir: Path, count: int, winner: str) -> None:
    """Assert complete manifest."""
    manifest = json.loads((run_dir / "deployment_manifest.json").read_text())
    check(manifest["status"] == "complete", "manifest['status'] == 'complete'")
    check(
        manifest["teacher_model"] == winner,
        "manifest['teacher_model'] == winner",
    )
    check(
        manifest["default_model"] == winner,
        "manifest['default_model'] == winner",
    )
    check(len(manifest["models"]) == count, "len(manifest['models']) == count")


def test_failed_student_is_reported_and_not_exported(
    train_module: ModuleType, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Test failed student is reported and not exported."""
    caplog.set_level(logging.INFO)
    setup_run(train_module, failed_cat=True)
    run_dir = tmp_path / "partial"
    run_dir.mkdir()
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", run_dir
    )
    report = pd.read_csv(
        run_dir / "model_comparison.csv", keep_default_na=False
    )
    failed = report.loc[report["role"] == "student_cat"].iloc[0]
    check(failed["status"] == "failed", "failed['status'] == 'failed'")
    check("CatBoost" in failed["error"], "'CatBoost' in failed['error']")
    check(
        not (run_dir / "deploy" / "student_cat").exists(),
        "not (run_dir / 'deploy' / 'student_cat').exists()",
    )
    manifest = json.loads((run_dir / "deployment_manifest.json").read_text())
    check(manifest["status"] == "partial", "manifest['status'] == 'partial'")
    check(
        train_module.export_model.call_count == 4,
        "train_module.export_model.call_count == 4",
    )
    check(
        "Run completed:" not in caplog.text,
        "'Run completed:' not in caplog.text",
    )


def test_deployment_prediction_mismatch_is_not_published(
    train_module: ModuleType, tmp_path: Path
) -> None:
    """Test deployment prediction mismatch is not published."""
    setup_run(train_module)
    original_export = train_module.export_model.side_effect

    def export(
        source: SimpleNamespace, name: str, path: Path
    ) -> dict[str, object]:
        """Export."""
        result = original_export(source, name, path)
        if name == "nn_torch":

            def different(
                data: pd.DataFrame, *, as_multiclass: bool = True
            ) -> pd.DataFrame:
                """Different."""
                return fake_probabilities(data, as_multiclass=as_multiclass)[
                    ["b", "a"]
                ]

            result["predictor"].predict_proba = different
        return result

    train_module.export_model.side_effect = export
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    report = pd.read_csv(tmp_path / "model_comparison.csv")
    check(
        report.loc[report["role"] == "student_nn_torch", "status"].item()
        == "failed",
        (
            "report.loc[report['role'] == 'student_nn_torch', "
            "'status'].item() == 'failed'"
        ),
    )
    check(
        not (
            tmp_path / "deploy" / "student_nn_torch" / "supported_years.json"
        ).exists(),
        (
            "not (tmp_path / 'deploy' / 'student_nn_torch' / "
            "'supported_years.json').exists()"
        ),
    )


def test_export_failure_does_not_hide_other_results(
    train_module: ModuleType, tmp_path: Path
) -> None:
    """Test export failure does not hide other results."""
    setup_run(train_module)
    original_export = train_module.export_model.side_effect

    def export(
        source: SimpleNamespace, name: str, path: Path
    ) -> dict[str, object]:
        """Export."""
        if name == "nn_torch":
            path.mkdir(parents=True)
            (path / "supported_years.json").write_text("[1999]")
            message = "deployment write failed"
            raise OSError(message)
        return original_export(source, name, path)

    train_module.export_model.side_effect = export
    run_dir = tmp_path / "partial"
    run_dir.mkdir()
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", run_dir
    )
    report = pd.read_csv(
        run_dir / "model_comparison.csv", keep_default_na=False
    )
    check(len(report) == 5, "len(report) == 5")
    check(
        report.loc[report["role"] == "student_nn_torch", "status"].item()
        == "failed",
        (
            "report.loc[report['role'] == 'student_nn_torch', "
            "'status'].item() == 'failed'"
        ),
    )
    check(
        report.loc[report["role"] == "student_cat", "status"].item()
        == "success",
        (
            "report.loc[report['role'] == 'student_cat', "
            "'status'].item() == 'success'"
        ),
    )
    check(
        not (
            run_dir / "deploy" / "student_nn_torch" / "supported_years.json"
        ).exists(),
        (
            "not (run_dir / 'deploy' / 'student_nn_torch' / "
            "'supported_years.json').exists()"
        ),
    )


def test_existing_deployment_directory_is_not_cleaned(
    train_module: ModuleType, tmp_path: Path
) -> None:
    """Test existing deployment directory is not cleaned."""
    setup_run(train_module)
    existing = tmp_path / "deploy" / "teacher_l1"
    existing.mkdir(parents=True)
    (existing / "supported_years.json").write_text("[1998]")
    before = file_state(existing)
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    check(file_state(existing) == before, "file_state(existing) == before")
    report = pd.read_csv(tmp_path / "model_comparison.csv").set_index("role")
    check(
        report.loc["teacher_l1", "status"] == "failed",
        "report.loc['teacher_l1', 'status'] == 'failed'",
    )
    check(
        report.loc["student_cat", "status"] == "success",
        "report.loc['student_cat', 'status'] == 'success'",
    )


@pytest.mark.parametrize(
    "failure_stage", ["years", "clone", "load", "distill"]
)
def test_stage_exception_marks_run_failed_without_deploying(
    train_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_stage: str,
) -> None:
    """Test stage exception marks run failed without deploying."""
    _, _, predictor, _ = setup_run(train_module)
    failure = RuntimeError(f"planned {failure_stage} failure")
    if failure_stage == "years":
        monkeypatch.setattr(
            train_module, "write_supported_years", Mock(side_effect=failure)
        )
    elif failure_stage == "clone":
        predictor.clone.side_effect = failure
    elif failure_stage == "load":
        train_module.TabularPredictor.load.side_effect = failure
    else:
        train_module.distill_students.side_effect = failure
    config = train_module.parse_args(arguments({"MODEL_ROOT": str(tmp_path)}))
    train_module.run_logged_task(config, [2020, 2021], "tree")
    directories = list(tmp_path.iterdir())
    check(len(directories) == 1, "len(directories) == 1")
    run_dir = directories[0]
    manifest = json.loads((run_dir / "deployment_manifest.json").read_text())
    check(manifest["status"] == "failed", "manifest['status'] == 'failed'")
    check(
        failure_stage in manifest["error"],
        "failure_stage in manifest['error']",
    )
    check(
        failure_stage in (run_dir / "log").read_text(),
        "failure_stage in (run_dir / 'log').read_text()",
    )
    check(
        not (run_dir / "deploy").exists(), "not (run_dir / 'deploy').exists()"
    )
    check(
        not (run_dir / "model_comparison.csv").exists(),
        "not (run_dir / 'model_comparison.csv').exists()",
    )
    train_module.export_model.assert_not_called()
    if failure_stage != "years":
        check(
            (run_dir / "autogluon" / "supported_years.json").is_file(),
            "(run_dir / 'autogluon' / 'supported_years.json').is_file()",
        )


def test_clone_refuses_existing_directory_without_overwriting(
    train_module: ModuleType, tmp_path: Path
) -> None:
    """Test clone refuses existing directory without overwriting."""
    setup_run(train_module)
    clone_dir = tmp_path / "distillation"
    clone_dir.mkdir()
    (clone_dir / "existing.bin").write_bytes(b"preserve")
    before = file_state(clone_dir)
    with pytest.raises(FileExistsError):
        train_module.run_task(
            train_module.parse_args(arguments()),
            [2020, 2021],
            "tree",
            tmp_path,
        )
    check(file_state(clone_dir) == before, "file_state(clone_dir) == before")
    train_module.distill_students.assert_not_called()
    train_module.export_model.assert_not_called()


def test_logged_failure_keeps_log_closes_handler_and_runs_next(
    train_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test logged failure keeps log closes handler and runs next."""
    config = train_module.parse_args(arguments({"MODEL_ROOT": str(tmp_path)}))
    paths = iter([tmp_path / "one", tmp_path / "two"])

    def directory(_root: Path) -> Path:
        """Directory."""
        path = next(paths)
        path.mkdir()
        return path

    handler_count = len(logging.getLogger().handlers)
    monkeypatch.setattr(train_module, "prepare_run_directory", directory)
    monkeypatch.setattr(
        train_module,
        "run_task",
        Mock(side_effect=[RuntimeError("planned"), None]),
    )
    train_module.run_logged_task(config, [2020], "tree")
    train_module.run_logged_task(config, [2020], "herb")
    check(
        "planned" in (tmp_path / "one" / "log").read_text(),
        "'planned' in (tmp_path / 'one' / 'log').read_text()",
    )
    check(
        (tmp_path / "two" / "log").exists(),
        "(tmp_path / 'two' / 'log').exists()",
    )
    check(
        len(logging.getLogger().handlers) == handler_count,
        "len(logging.getLogger().handlers) == handler_count",
    )


def test_timestamp_collision_preserves_existing_files(
    train_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test timestamp collision preserves existing files."""
    monkeypatch.setattr(
        train_module,
        "datetime",
        SimpleNamespace(
            now=lambda: datetime(2026, 11, 11, 12, 30, tzinfo=timezone.utc)
        ),
    )
    first = train_module.prepare_run_directory(tmp_path)
    sentinel = first / "existing"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        train_module.prepare_run_directory(tmp_path)
    check(sentinel.read_text() == "keep", "sentinel.read_text() == 'keep'")


def test_supported_years_are_atomic_sorted_and_unique(
    train_module: ModuleType, tmp_path: Path
) -> None:
    """Test supported years are atomic sorted and unique."""
    train_module.write_supported_years(tmp_path, [np.int64(2022), 2020, 2022])
    check(
        json.loads((tmp_path / "supported_years.json").read_text())
        == [2020, 2022],
        (
            "json.loads((tmp_path / "
            "'supported_years.json').read_text()) == [2020, 2022]"
        ),
    )
    check(
        not list(tmp_path.glob("*.tmp.json")),
        "not list(tmp_path.glob('*.tmp.json'))",
    )


@pytest.mark.parametrize(
    "years", [[], [True], [False], [2020.0], ["2020"], [None], [0], [-1]]
)
def test_supported_years_retain_existing_validation(
    train_module: ModuleType, tmp_path: Path, years: list[object]
) -> None:
    """Test supported years retain existing validation."""
    with pytest.raises((TypeError, ValueError)):
        train_module.write_supported_years(tmp_path, years)
    check(not list(tmp_path.iterdir()), "not list(tmp_path.iterdir())")


def test_supported_years_preserve_old_file_on_publish_failure(
    train_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test supported years preserve old file on publish failure."""
    final = tmp_path / "supported_years.json"
    final.write_text("[2018]", encoding="utf-8")
    monkeypatch.setattr(
        Path, "replace", Mock(side_effect=OSError("publish failed"))
    )
    with pytest.raises(OSError, match="publish failed"):
        train_module.write_supported_years(tmp_path, [2020])
    check(final.read_text() == "[2018]", "final.read_text() == '[2018]'")
    check(
        not list(tmp_path.glob("*.tmp.json")),
        "not list(tmp_path.glob('*.tmp.json'))",
    )


def configure_candidate_failure(
    module: ModuleType, failure: Exception, stage: str
) -> None:
    """Inject one candidate error at a public dependency boundary."""
    if stage == "export":
        original_export = module.export_model.side_effect

        def export(
            source: SimpleNamespace, name: str, path: Path
        ) -> dict[str, object]:
            """Fail the first teacher and leave later exports usable."""
            if name == "base_FULL":
                raise failure
            return original_export(source, name, path)

        module.export_model.side_effect = export
    elif stage == "predict":
        _, _, predictor, _ = setup_run(module)
        predictor.predict_proba.side_effect = failure
    else:
        module.evaluate.side_effect = failure


@pytest.mark.parametrize("error_type", RECOVERABLE_ERROR_TYPES)
def test_known_candidate_error_records_failure_and_continues(
    train_module: ModuleType, tmp_path: Path, error_type: type[Exception]
) -> None:
    """Continue candidates after each listed recoverable error."""
    setup_run(train_module)
    failure = error_type("planned known candidate failure")
    configure_candidate_failure(train_module, failure, "export")
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    report = pd.read_csv(tmp_path / "model_comparison.csv").set_index("role")
    check(report.loc["teacher_l1", "status"] == "failed", "Known error status")
    check(report.loc["student_cat", "status"] == "success", "Later candidate")
    check(train_module.export_model.call_count == 5, "Every export attempted")
    check(
        type(failure).__name__ in report.loc["teacher_l1", "error"],
        "Failure retains its concrete exception type",
    )


@pytest.mark.parametrize("error_type", UNKNOWN_ERROR_TYPES)
@pytest.mark.parametrize("stage", ["export", "predict", "evaluate"])
def test_unknown_candidate_error_escapes_without_failure_publication(
    train_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error_type: type[Exception],
    stage: str,
) -> None:
    """Propagate unknown errors before failure publication."""
    setup_run(train_module)
    failure = error_type("planned unknown candidate failure")
    configure_candidate_failure(train_module, failure, stage)
    log = Mock()
    monkeypatch.setattr(train_module, "logger", log)
    with pytest.raises(
        error_type, match="planned unknown candidate failure"
    ) as caught:
        train_module.run_task(
            train_module.parse_args(arguments()),
            [2020, 2021],
            "tree",
            tmp_path,
        )
    check(caught.value is failure, "Propagate the original candidate error")
    check(train_module.export_model.call_count == 1, "Stop later candidates")
    check(
        not (tmp_path / "model_comparison.csv").exists(),
        "Unknown errors cannot publish candidate failures",
    )
    check(
        not (tmp_path / "deployment_manifest.json").exists(),
        "Unknown errors cannot publish a failed manifest",
    )
    log.exception.assert_not_called()


@pytest.mark.parametrize("error_type", RECOVERABLE_ERROR_TYPES)
def test_known_task_error_records_failure_and_main_continues(
    train_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error_type: type[Exception],
) -> None:
    """Continue the next task after each listed recoverable error."""
    config = train_module.parse_args(
        arguments(
            {"MODEL_ROOT": str(tmp_path), "MODEL_GROUPS": '["tree","herb"]'}
        )
    )
    monkeypatch.setattr(train_module, "parse_args", Mock(return_value=config))
    run = Mock(side_effect=[error_type("planned known task failure"), None])
    monkeypatch.setattr(train_module, "run_task", run)
    train_module.main()
    check(run.call_count == 2, "Main continues the next task")
    first_directory = run.call_args_list[0].args[3]
    manifest = json.loads(
        (first_directory / "deployment_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    check(manifest["status"] == "failed", "Known task failure is recorded")
    check(
        "planned known task failure"
        in (first_directory / "log").read_text(encoding="utf-8"),
        "Known task error retains its log",
    )


@pytest.mark.parametrize(
    "error_type", [*UNKNOWN_ERROR_TYPES, KeyboardInterrupt, SystemExit]
)
def test_unknown_task_error_escapes_and_main_stops(
    train_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error_type: type[BaseException],
) -> None:
    """Stop later tasks and preserve the original unknown error."""
    config = train_module.parse_args(
        arguments(
            {"MODEL_ROOT": str(tmp_path), "MODEL_GROUPS": '["tree","herb"]'}
        )
    )
    monkeypatch.setattr(train_module, "parse_args", Mock(return_value=config))
    failure = error_type("planned unknown task failure")
    run = Mock(side_effect=failure)
    log = Mock()
    monkeypatch.setattr(train_module, "run_task", run)
    monkeypatch.setattr(train_module, "logger", log)
    with pytest.raises(
        error_type, match="planned unknown task failure"
    ) as caught:
        train_module.main()
    check(caught.value is failure, "Propagate the original task error")
    check(run.call_count == 1, "Stop the next main task")
    check(len(list(tmp_path.iterdir())) == 1, "No later output directory")
    run_dir = run.call_args.args[3]
    check(
        not (run_dir / "deployment_manifest.json").exists(),
        "Unknown failures cannot publish failed manifests",
    )
    log.exception.assert_not_called()
    check(
        not any(
            isinstance(item, logging.FileHandler)
            for item in logging.getLogger().handlers
        ),
        "Detach the task file handler before propagation",
    )


@pytest.mark.parametrize("failure_stage", ["formatter", "attach", "task"])
@pytest.mark.parametrize("known_error", [True, False])
def test_handler_is_closed_after_setup_or_task_failure(
    train_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_stage: str,
    known_error: bool,
) -> None:
    """Close the handler after logger setup or task failure."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    handler = logging.FileHandler(run_dir / "log", encoding="utf-8")
    failure = (
        RuntimeError("planned handler failure")
        if known_error
        else TypeError("planned handler failure")
    )
    run = Mock(side_effect=failure if failure_stage == "task" else None)
    log = Mock()
    monkeypatch.setattr(
        train_module, "prepare_run_directory", Mock(return_value=run_dir)
    )
    monkeypatch.setattr(logging, "FileHandler", Mock(return_value=handler))
    monkeypatch.setattr(train_module, "run_task", run)
    monkeypatch.setattr(train_module, "logger", log)
    root = logging.getLogger()
    remove = Mock(wraps=root.removeHandler)
    monkeypatch.setattr(root, "removeHandler", remove)
    if failure_stage == "formatter":
        monkeypatch.setattr(handler, "setFormatter", Mock(side_effect=failure))
    elif failure_stage == "attach":
        original_add = root.addHandler

        def attach(item: logging.Handler) -> None:
            """Fail after attaching the handler to the root logger."""
            original_add(item)
            if item is handler:
                raise failure

        monkeypatch.setattr(root, "addHandler", attach)
    config = train_module.parse_args(arguments({"MODEL_ROOT": str(tmp_path)}))
    manifest_path = run_dir / "deployment_manifest.json"
    if known_error:
        train_module.run_logged_task(config, [2020], "tree")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        check(
            manifest
            == {
                "status": "failed",
                "error": f"{type(failure).__name__}: {failure}",
            },
            "Publish the actual failure type and message in the manifest",
        )
        log.exception.assert_called_once()
    else:
        with pytest.raises(
            TypeError, match="planned handler failure"
        ) as caught:
            train_module.run_logged_task(config, [2020], "tree")
        check(caught.value is failure, "Keep handler setup error identity")
        check(
            not manifest_path.exists(),
            "Unknown handler errors cannot publish a failed manifest",
        )
        log.exception.assert_not_called()
    remove.assert_called_once_with(handler)
    check(handler.stream is None, "Close the existing file stream")
    check(handler not in root.handlers, "Remove an attached file handler")
    check(
        run.call_count == int(failure_stage == "task"),
        "Skip task on setup failure",
    )


def test_probability_comparison_failure_is_runtime_error_with_original_cause(
    train_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wrap a probability mismatch and retain its assertion cause."""
    setup_run(train_module)
    original_export = train_module.export_model.side_effect
    original_compare = pd.testing.assert_frame_equal
    failures: list[BaseException] = []
    causes: list[AssertionError] = []

    def different(
        data: pd.DataFrame, *, as_multiclass: bool = True
    ) -> pd.DataFrame:
        """Change deployment probabilities for the first teacher."""
        return fake_probabilities(data, as_multiclass=as_multiclass) + 0.1

    def export(
        source: SimpleNamespace, name: str, path: Path
    ) -> dict[str, object]:
        """Keep every other candidate available after the mismatch."""
        result = original_export(source, name, path)
        if name == "base_FULL":
            result["predictor"].predict_proba = different
        return result

    def compare(
        left: pd.DataFrame,
        right: pd.DataFrame,
        *,
        check_dtype: bool,
        check_exact: bool,
        rtol: float,
        atol: float,
    ) -> None:
        """Observe and rethrow the original pandas comparison error."""
        try:
            original_compare(
                left,
                right,
                check_dtype=check_dtype,
                check_exact=check_exact,
                rtol=rtol,
                atol=atol,
            )
        except AssertionError as error:
            causes.append(error)
            raise

    def capture_failure(message: str, role: str) -> None:
        """Observe the active error at the public logger boundary."""
        check(message == "Deployment/test failed for %s", "Candidate log")
        check(role == "teacher_l1", "Only the mismatched candidate fails")
        error = sys.exc_info()[1]
        if error is None:
            pytest.fail("Candidate failure must retain its active error.")
        failures.append(error)

    log = Mock()
    log.exception.side_effect = capture_failure
    train_module.export_model.side_effect = export
    monkeypatch.setattr(train_module, "logger", log)
    monkeypatch.setattr(pd.testing, "assert_frame_equal", compare)
    train_module.run_task(
        train_module.parse_args(arguments()), [2020, 2021], "tree", tmp_path
    )
    check(len(failures) == 1, "Log exactly one model failure")
    check(len(causes) == 1, "Observe exactly one real probability assertion")
    failure = failures[0]
    check(isinstance(failure, RuntimeError), "Normalize probability errors")
    check(
        failure.__cause__ is causes[0],
        "Retain the original pandas assertion object as the cause",
    )
    report = pd.read_csv(tmp_path / "model_comparison.csv").set_index("role")
    check(report.loc["teacher_l1", "status"] == "failed", "Mismatch status")
    check(report.loc["student_cat", "status"] == "success", "Later candidate")
    check(train_module.export_model.call_count == 5, "Continue all candidates")
    check(train_module.evaluate.call_count == 4, "Evaluate usable candidates")
