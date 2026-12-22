"""Test a prepared training pair and frozen deployment contracts."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import sys
from types import ModuleType
from types import SimpleNamespace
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

MAIN_PATH = Path(__file__).resolve().parents[2] / "model0" / "train.py"
TEST_REPORT_NAMES = {
    "metrics_csv_path": "test_metrics.csv",
    "prediction_csv_path": "test_predictions.csv",
    "per_class_csv_path": "test_per_class_metrics.csv",
    "confusion_matrix_csv_path": "test_confusion_matrix.csv",
    "top_confusion_pairs_csv_path": "test_top_confusion_pairs.csv",
    "family_confusion_matrix_csv_path": "test_confusion_matrix_family.csv",
    "genus_confusion_matrix_csv_path": "test_confusion_matrix_genus.csv",
    "species_confusion_matrix_csv_path": "test_confusion_matrix_species.csv",
}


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


def arguments(overrides: dict[str, str] | None = None) -> list[str]:
    """Build the training flags supplied by the shell launcher."""
    values = {
        "RUN_DIR": "output with spaces",
        "RANDOM_STATE": "42",
        "NUM_CPUS": "15",
        "NUM_GPUS": "1",
        "MEMORY_LIMIT": "250",
        "TIME_LIMIT": "null",
        "EVAL_METRIC": "f1_macro",
    }
    return [
        token
        for key, value in (values | (overrides or {})).items()
        for token in (f"--{key.lower().replace('_', '-')}", value)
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
    monkeypatch.setitem(sys.modules, "datapreparation", None)
    exports = {
        "model0.models": {
            "train_teachers": Mock(),
            "export_model": Mock(),
            "resolve_fit_resources": Mock(side_effect=dict),
            "RECOVERABLE_ERRORS": RECOVERABLE_ERROR_TYPES,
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


FEATURES = [f"A{i:02d}" for i in range(64)]
TARGETS = ["Poaceae", "Artemisia", "background"]


def spatial_frames(fold_count: int = 3) -> dict[str, pd.DataFrame]:
    """Build two tables with a distinct holdout year."""
    folds = np.repeat(np.arange(fold_count), 3)
    rows = len(folds) + 3
    frame = pd.DataFrame(
        {
            "id": [f"{i:04d}" for i in range(1, rows + 1)],
            "year": [2019] * (rows - 6) + [2020] * 3 + [2021] * 3,
            "decimalLatitude": 50.0,
            "decimalLongitude": 10.0,
            "family": ["Poaceae", "Asteraceae", "Plantaginaceae"]
            * (fold_count + 1),
            "genus": ["Poa", "Artemisia", "Plantago"] * (fold_count + 1),
            "species": ["Poa annua", "Artemisia", "Plantago major"]
            * (fold_count + 1),
            "lifeform": "herb",
            **{name: np.arange(rows, dtype=float) for name in FEATURES},
            "ECO_NAME": "test",
            "BIOME_NAME": "biome",
            "REALM": "realm",
            "target": TARGETS * (fold_count + 1),
        }
    )
    return {
        "train": frame.iloc[:-3].assign(spatial_fold=folds),
        "test": frame.iloc[-3:].copy(),
    }


def write_pair(run_dir: Path, frames: dict[str, pd.DataFrame]) -> None:
    """Write only the two inputs available at training time."""
    data_dir = run_dir / "data"
    data_dir.mkdir(parents=True)
    for split, data in frames.items():
        data.to_parquet(data_dir / f"{split}.parquet", index=False)


@pytest.mark.parametrize("missing", arguments()[::2])
def test_parser_requires_each_training_option(
    train_module: ModuleType, missing: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Require every launcher option, including the time limit."""
    supplied = arguments()
    index = supplied.index(missing)
    del supplied[index : index + 2]
    with pytest.raises(SystemExit) as caught:
        train_module.parse_args(supplied)
    check(caught.value.code == 2, f"Missing {missing} should fail parsing")
    check(missing in capsys.readouterr().err.splitlines()[-1], "Missing flag")


def test_parser_preserves_literal_values_and_does_not_mutate(
    train_module: ModuleType,
) -> None:
    """Parse just the path and model settings."""
    supplied = arguments()
    before = supplied.copy()
    parsed = train_module.parse_args(supplied)
    check(
        parsed
        == {
            "RUN_DIR": Path("output with spaces"),
            "RANDOM_STATE": 42,
            "NUM_CPUS": 15,
            "NUM_GPUS": 1,
            "MEMORY_LIMIT": 250.0,
            "TIME_LIMIT": None,
            "EVAL_METRIC": "f1_macro",
        },
        "Unexpected training configuration",
    )
    check(supplied == before, "Parser modified input")


@pytest.mark.parametrize(
    "suffix",
    [
        ["--unknown", "1"],
        ["--num-c", "1"],
        ["--num-cpus", "bad"],
        ["--time-limit", "None"],
        ["--year", "[[2024]]"],
        ["--target-level", "genus"],
        ["--target-taxon", "Poa"],
        ["--model-groups", '["tree"]'],
        ["--model-root", "output"],
        ["--test-size", "0.25"],
    ],
)
def test_parser_rejects_native_syntax_errors(
    train_module: ModuleType, suffix: list[str]
) -> None:
    """Reject malformed, abbreviated and preparation-only arguments."""
    with pytest.raises(SystemExit) as caught:
        train_module.parse_args(arguments() + suffix)
    check(caught.value.code == 2, "Invalid flag accepted")


def test_parser_last_flag_wins_and_can_read_argv(
    train_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep numeric CLI conversions and last-value semantics."""
    supplied = [*arguments(), "--time-limit", "0.5", "--num-gpus", "0"]
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *supplied])
    parsed = train_module.parse_args()
    check(parsed["NUM_GPUS"] == 0, "CPU override lost")
    check(parsed["TIME_LIMIT"] == pytest.approx(0.5), "Time override lost")


def test_train_from_pair_only(
    train_module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep taxonomy, holdout years and groups out of model features."""
    frames, _, _ = setup_run(train_module, tmp_path)
    supplied = arguments({"RUN_DIR": str(tmp_path)})
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *supplied])
    train_module.main()
    teacher, predictor_kwargs, fit_kwargs = (
        train_module.train_teachers.call_args.args[:3]
    )
    check(
        predictor_kwargs["label"] == "target"
        and predictor_kwargs["groups"] == "spatial_fold",
        "roles",
    )
    check(fit_kwargs["num_bag_folds"] == 2, "holdout")
    check(
        teacher.columns.tolist() == [*FEATURES, "target", "spatial_fold"],
        "teacher isolation",
    )
    check(
        teacher.index.tolist()
        == ["0001", "0002", "0003", "0004", "0005", "0006"],
        "teacher rows",
    )
    _, student, validation = train_module.distill_students.call_args.args
    pd.testing.assert_frame_equal(
        student, teacher.drop(columns="spatial_fold")
    )
    check(validation.columns.tolist() == [*FEATURES, "target"], "validation")
    check(validation.index.tolist() == ["0007", "0008", "0009"], "holdout IDs")
    call = train_module.evaluate.call_args.kwargs
    test = call["data"]
    check(test.columns.tolist() == [*FEATURES, "target"], "test isolation")
    ctx = call["context"]
    check(ctx["y_name"] == "target", "evaluation label")
    check(
        list(ctx["evaluation_years"]) == [2019, 2020, 2021], "observed union"
    )
    test_rows = frames["test"].set_index("id")
    pd.testing.assert_series_equal(ctx["year_values"], test_rows["year"])
    ranks = ["target", "family", "genus", "species"]
    pd.testing.assert_frame_equal(ctx["test_taxonomy"], test_rows[ranks])
    pd.testing.assert_frame_equal(
        ctx["teacher_taxonomy"],
        frames["train"].set_index("id").loc[teacher.index, ranks],
    )
    check(
        "Run completed:"
        in (tmp_path / "train.log").read_text(encoding="utf-8"),
        "Missing successful training log",
    )
    check(not (tmp_path / "log").exists(), "Created a legacy task log")
    deploy_dir = tmp_path / "deploy" / "student_nn_torch"
    check(
        json.loads((deploy_dir / "supported_years.json").read_text())
        == [2019],
        "teacher only",
    )


def test_training_log_isolates_autogluon_output(
    capsys: pytest.CaptureFixture[str],
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep AutoGluon output on the console and in the training log."""
    # The module binds stderr on import. Pytest closes its setup stream.
    train_module = request.getfixturevalue("train_module")
    clean_log = tmp_path / "clean.log"
    clean_log.write_bytes(b"prepared")
    config = train_module.parse_args(arguments({"RUN_DIR": str(tmp_path)}))
    ag_logger = logging.getLogger("autogluon")
    # A previous AutoGluon fit with verbosity=0 suppresses warnings.
    ag_logger.setLevel(logging.WARNING)

    def emit_output(_config: dict[str, object], _run_dir: Path) -> None:
        """Emit a message through the real AutoGluon logger."""
        ag_logger.warning("fitting teacher")

    monkeypatch.setattr(train_module, "run_task", emit_output)
    train_module.run_logged_task(config, tmp_path)
    console = capsys.readouterr().err
    check("Logging error" not in console, console)
    check(console.count("fitting teacher") == 1, console)
    ag_logger.warning("after training")
    output = (tmp_path / "train.log").read_text(encoding="utf-8")
    check(output.count("fitting teacher") == 1, "Expected one AutoGluon log")
    check("after training" not in output, "Leaked task handler")
    check(clean_log.read_bytes() == b"prepared", "Changed the cleaning log")


@pytest.mark.parametrize("missing", ["public", "internal", "deployment"])
def test_missing_model_target(
    train_module: ModuleType, tmp_path: Path, missing: str
) -> None:
    """Fail on dropped labels in the source or the exported copy."""
    _, predictor, _ = setup_run(train_module, tmp_path)
    if missing == "public":
        predictor.student_source.class_labels = ["Poaceae", "background"]
    elif missing == "internal":
        del predictor.student_source.class_labels_internal_map["Artemisia"]
    else:
        original_export = train_module.export_model.side_effect

        def export(
            source: SimpleNamespace, name: str, path: Path
        ) -> dict[str, SimpleNamespace]:
            """Simulate a clone that retains a zero-filled label."""
            package = original_export(source, name, path)
            if name == "nn_torch":
                del package["predictor"].class_labels_internal_map["Artemisia"]
            return package

        train_module.export_model.side_effect = export
    train_module.run_task(train_module.parse_args(arguments()), tmp_path)
    manifest = json.loads((tmp_path / "deployment_manifest.json").read_text())
    student = next(
        row for row in manifest["models"] if row["role"] == "student_nn_torch"
    )
    check(manifest["status"] == "partial", "Missing class marked complete")
    check(student["status"] == "failed", "Incomplete candidate published")
    deploy_dir = tmp_path / "deploy" / "student_nn_torch"
    check(
        "Artemisia" in student["error"]
        and not (deploy_dir / "supported_years.json").exists(),
        "missing target",
    )


def test_dropped_teacher_target_stops_before_cloning(
    train_module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Block a zero-filled class before publishing teacher years."""
    _, predictor, _ = setup_run(train_module, tmp_path)
    del predictor.class_labels_internal_map["Artemisia"]
    supplied = arguments({"RUN_DIR": str(tmp_path)})
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *supplied])
    with pytest.raises(SystemExit) as caught:
        train_module.main()
    check(caught.value.code != 0, "Dropped teacher target ignored")
    manifest = json.loads((tmp_path / "deployment_manifest.json").read_text())
    check(
        manifest["status"] == "failed" and "Artemisia" in manifest["error"],
        "Missing target not identified",
    )
    check(
        not (tmp_path / "autogluon" / "supported_years.json").exists(),
        "Published an incomplete teacher",
    )
    check(not (tmp_path / "distillation").exists(), "Cloned a bad teacher")
    check(not (tmp_path / "deploy").exists(), "Published a bad teacher")


def test_all_candidates_failed_keeps_diagnostics_and_exits(
    train_module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report a failed run when no usable model remains."""
    _, predictor, _ = setup_run(train_module, tmp_path)

    def load_incomplete_source(path: str) -> SimpleNamespace:
        """Simulate a failure discovered only after source reload."""
        if Path(path).name == "autogluon":
            predictor.class_labels = ["Poaceae", "background"]
            return predictor
        predictor.student_source.class_labels = ["Artemisia", "background"]
        return predictor.student_source

    train_module.TabularPredictor.load.side_effect = load_incomplete_source
    supplied = arguments({"RUN_DIR": str(tmp_path)})
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *supplied])
    with pytest.raises(SystemExit) as caught:
        train_module.main()
    check(caught.value.code != 0, "No usable deployment must fail the run")
    manifest = json.loads((tmp_path / "deployment_manifest.json").read_text())
    check(manifest["status"] == "failed", "No candidate succeeded")
    report = pd.read_csv(tmp_path / "model_comparison.csv").set_index("role")
    errors = {row["role"]: row["error"] for row in manifest["models"]}
    check(errors == report["error"].to_dict(), "Lost candidate errors")
    check("Artemisia" in errors["teacher_l1"], "Missing L1 diagnosis")
    check("Artemisia" in errors["teacher_l2"], "Missing L2 diagnosis")
    check("Poaceae" in errors["student_nn_torch"], "Missing NN diagnosis")
    check(
        not list(tmp_path.glob("deploy/*/supported_years.json")),
        "Unusable deployments published supported years",
    )


def test_loader_failure_stops_training(
    train_module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record broken input and exit with nonzero status."""
    frames = spatial_frames()
    frames["train"] = frames["train"].drop(columns="A63")
    write_pair(tmp_path, frames)
    supplied = arguments({"RUN_DIR": str(tmp_path)})
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *supplied])
    with pytest.raises(SystemExit) as caught:
        train_module.main()
    check(caught.value.code != 0, "Bad input exited successfully")
    manifest = json.loads((tmp_path / "deployment_manifest.json").read_text())
    check(
        manifest["status"] == "failed" and "A63" in manifest["error"],
        "Missing feature failure not recorded",
    )
    train_module.train_teachers.assert_not_called()


def test_descending_fold_ids_survive_validation_holdout(
    train_module: ModuleType, tmp_path: Path
) -> None:
    """Hold out fold five and preserve descending IDs."""
    frames = spatial_frames(6)
    frames["train"] = frames["train"].iloc[::-1]
    setup_run(train_module, tmp_path, frames=frames)
    train_module.run_task(train_module.parse_args(arguments()), tmp_path)
    teacher, _, fit = train_module.train_teachers.call_args.args[:3]
    check(fit["num_bag_folds"] == 5, "Unexpected bag count")
    check(
        teacher["spatial_fold"].unique().tolist() == [4, 3, 2, 1, 0],
        "Teacher folds changed",
    )
    manifest = pd.read_csv(tmp_path / "split_manifest.csv", dtype={"id": str})
    holdout = manifest.loc[manifest["split"] == "student_validation"]
    check(set(holdout["id"]) == {"0016", "0017", "0018"}, "Holdout rows")
    check(set(holdout["spatial_fold"]) == {5}, "Wrong validation fold")


def fake_probabilities(
    data: pd.DataFrame, *, as_multiclass: bool = True, model: str | None = None
) -> pd.DataFrame:
    """Fake probabilities."""
    check(data.columns.tolist() == FEATURES, "Deployment input leaked")
    check(as_multiclass, "as_multiclass")
    check(
        model is None or isinstance(model, str),
        "model is None or isinstance(model, str)",
    )
    return pd.DataFrame(
        [[0.6, 0.3, 0.1]] * len(data), columns=TARGETS, index=data.index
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
        check(data.columns.tolist() == FEATURES, "Deployment input leaked")
        check(
            model is None or isinstance(model, str),
            "model is None or isinstance(model, str)",
        )
        values = torch.rand((len(data), 3), device=device).cpu().numpy()
        calls.append(values.copy())
        if len(calls) == 2:
            if outcome == "exception":
                message = "prediction failed"
                raise RuntimeError(message)
            if outcome == "mismatch":
                values += 0.01
        return pd.DataFrame(values, index=data.index, columns=TARGETS)

    _, predictor, _ = setup_run(train_module, tmp_path)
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
    train_module.run_task(train_module.parse_args(arguments()), tmp_path)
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
    winner: str, *, failed_nn: bool = False
) -> list[dict[str, str | None]]:
    """Return the L1 comparison, weighted teacher and default NN."""
    records: list[dict[str, str | None]] = [
        {"role": "teacher_l1", "original_model": "base", "model": "base_FULL"},
        {"role": "teacher_l2", "original_model": "ensemble", "model": winner},
        {
            "role": "student_nn_torch",
            "original_model": "nn_torch",
            "model": "nn_torch",
        },
    ]
    for record in records:
        record.update(status="ready", error="", teacher_model=winner)
    if failed_nn:
        records[-1].update(status="failed", model=None, error="NN unavailable")
    return records


def mock_evaluation(
    *,
    predictor: SimpleNamespace,
    data: pd.DataFrame,
    context: dict[str, object],
    output_dir: Path,
) -> dict[str, object]:
    """Return the eight report paths of a completed evaluation."""
    del predictor
    deployment_path = output_dir.parent.parent / "deploy" / output_dir.name
    check(
        not (deployment_path / "supported_years.json").exists(),
        "not (deployment_path / 'supported_years.json').exists()",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        name: output_dir / pattern
        for name, pattern in TEST_REPORT_NAMES.items()
    }
    for path in paths.values():
        path.write_text("value\n1\n", encoding="utf-8")
    year_values = context["year_values"]
    if not isinstance(year_values, pd.Series):
        pytest.fail("Evaluation years must remain a labelled series.")
    check(
        year_values.index.equals(data.index),
        "context['year_values'].index.equals(data.index)",
    )
    return {
        **paths,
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
    run_dir: Path,
    *,
    frames: dict[str, pd.DataFrame] | None = None,
    winner: str = "ensemble_FULL",
    failed_nn: bool = False,
) -> tuple[
    dict[str, pd.DataFrame],
    SimpleNamespace,
    list[SimpleNamespace],
]:
    """Setup run."""
    if frames is None:
        frames = spatial_frames()
    write_pair(run_dir, frames)
    predictor = SimpleNamespace(
        model_best=winner,
        class_labels=TARGETS.copy(),
        class_labels_internal_map={
            "Poaceae": 0,
            "Artemisia": 1,
            "background": 2,
        },
        predict_proba=Mock(side_effect=fake_probabilities),
        set_model_best=Mock(),
        clone=Mock(),
        events=[],
    )
    predictor.student_source = SimpleNamespace(
        model_best=winner,
        class_labels=TARGETS.copy(),
        class_labels_internal_map=predictor.class_labels_internal_map.copy(),
        predict_proba=Mock(side_effect=fake_probabilities),
        set_model_best=Mock(),
    )
    configure_training(module, predictor)
    configure_distillation(module, predictor, failed_nn)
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
            class_labels=source.class_labels.copy(),
            class_labels_internal_map=source.class_labels_internal_map.copy(),
            predict_proba=fake_probabilities,
        )
        deployed_predictors.append(loaded)
        return {"predictor": loaded, "load_seconds": 0.25}

    module.export_model.side_effect = export
    module.evaluate.side_effect = mock_evaluation
    return (frames, predictor, deployed_predictors)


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
        _train_data: pd.DataFrame,
        predictor_kwargs: dict[str, str],
        _fit_kwargs: dict[str, int],
        random_state: int,
    ) -> dict[str, object]:
        """Train."""
        check(random_state == 42, "random_state == 42")
        source = Path(predictor_kwargs["path"]).resolve()
        source.mkdir(parents=True)
        (source / "teacher.bin").write_bytes(b"frozen teacher")
        predictor.path = str(source)
        predictor.events.append("train")
        return {
            "predictor": predictor,
            "teacher_model": predictor.model_best,
            "winner_original": "ensemble",
            "refit_map": {"base": "base_FULL", "ensemble": "ensemble_FULL"},
            "records": [
                {**row, "model_weights": {"base_FULL": 1.0}}
                if row["role"] == "teacher_l2"
                else row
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
            == [2019],
            (
                "json.loads((source / "
                "'supported_years.json').read_text()) == [2019]"
            ),
        )
        predictor.events.append("clone")
        predictor.frozen_state = file_state(source)
        return str(shutil.copytree(source, path))

    module.train_teachers.side_effect = train
    predictor.clone.side_effect = clone


def configure_distillation(
    module: ModuleType, predictor: SimpleNamespace, failed_nn: bool
) -> None:
    """Configure distillation."""

    def distill(
        teacher_dir: Path,
        _train_data: pd.DataFrame,
        _validation_data: pd.DataFrame,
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
        predictor.events.append("distill")
        predictor.student_source.path = str(directory)
        (directory / "students.bin").write_bytes(b"students in clone only")
        return [
            {**row, "source_dir": str(directory)}
            for row in candidate_records(
                predictor.model_best, failed_nn=failed_nn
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
    setup_run(train_module, tmp_path)
    resolve_resources = sys.modules["model0.models"].resolve_fit_resources
    resolve_resources.side_effect = lambda options: options | expected
    supplied = [
        *arguments({"NUM_CPUS": "-1", "NUM_GPUS": "-1"}),
        "--num-cpus",
        str(cli_cpus),
        "--num-gpus",
        str(cli_gpus),
    ]
    train_module.run_task(train_module.parse_args(supplied), tmp_path)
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


def test_run_task_exports_and_tests_each_required_candidate(
    train_module: ModuleType, tmp_path: Path
) -> None:
    """Test run task exports and tests each required candidate."""
    winner = "ensemble_FULL"
    run_dir = tmp_path / "run"
    frames, predictor, deployed_predictors = setup_run(
        train_module, run_dir, winner=winner
    )
    config = train_module.parse_args(arguments())
    before = deepcopy(config)
    train_module.run_task(config, run_dir)
    teacher = train_module.train_teachers.call_args
    check("selection_data" not in teacher.kwargs, "Holdout sent to teacher")
    predictor_kwargs = teacher.args[1]
    check(
        "sample_weight" not in predictor_kwargs,
        "'sample_weight' not in predictor_kwargs",
    )
    count = 3
    comparisons = pd.read_csv(run_dir / "model_comparison.csv")
    check(len(comparisons) == count, "len(comparisons) == count")
    check(
        set(comparisons["status"]) == {"success"},
        "set(comparisons['status']) == {'success'}",
    )
    check(
        set(comparisons["sample_count"]) == {3},
        "set(comparisons['sample_count']) == {3}",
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
        train_module,
        deployed_predictors,
        predictor,
        frames["test"].set_index("id")[[*FEATURES, "target"]],
    )
    for row in comparisons.to_dict("records"):
        output = run_dir / "results" / row["role"]
        for key, pattern in TEST_REPORT_NAMES.items():
            expected_path = output / pattern
            check(
                Path(row[key]) == expected_path and expected_path.is_file(),
                f"Missing report path {key}",
            )
        check(
            json.loads(
                (
                    run_dir / "deploy" / row["role"] / "supported_years.json"
                ).read_text()
            )
            == [2019],
            (
                "json.loads((run_dir / 'deploy' / row['role'] / "
                "'supported_years.json').read_text()) == [2019]"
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
    roles = {row["role"]: row for row in manifest["models"]}
    check(
        set(roles) == {"teacher_l1", "teacher_l2", "student_nn_torch"},
        "Only the L1 comparison, L2 ensemble and NN student are deployed",
    )
    check(
        roles["teacher_l2"]["model_weights"] == {"base_FULL": 1.0},
        "Preserve the active ensemble weights after refit",
    )
    check(
        "teacher_candidates" not in manifest
        and "teacher_comparison_status" not in manifest,
        "A single teacher has no stacking comparison",
    )


def test_failed_student_is_reported_and_not_exported(
    train_module: ModuleType, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Test failed student is reported and not exported."""
    caplog.set_level(logging.INFO)
    run_dir = tmp_path / "partial"
    setup_run(train_module, run_dir, failed_nn=True)
    train_module.run_task(train_module.parse_args(arguments()), run_dir)
    report = pd.read_csv(
        run_dir / "model_comparison.csv", keep_default_na=False
    )
    failed = report.loc[report["role"] == "student_nn_torch"].iloc[0]
    check(failed["status"] == "failed", "failed['status'] == 'failed'")
    check("NN" in failed["error"], "'NN' in failed['error']")
    check(
        not (run_dir / "deploy" / "student_nn_torch").exists(),
        "not (run_dir / 'deploy' / 'student_nn_torch').exists()",
    )
    manifest = json.loads((run_dir / "deployment_manifest.json").read_text())
    check(manifest["status"] == "partial", "manifest['status'] == 'partial'")
    check(
        train_module.export_model.call_count == 2,
        "train_module.export_model.call_count == 2",
    )
    check(
        "Run completed:" not in caplog.text,
        "'Run completed:' not in caplog.text",
    )


def test_deployment_prediction_mismatch_is_not_published(
    train_module: ModuleType, tmp_path: Path
) -> None:
    """Test deployment prediction mismatch is not published."""
    setup_run(train_module, tmp_path)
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
                    TARGETS[::-1]
                ]

            result["predictor"].predict_proba = different
        return result

    train_module.export_model.side_effect = export
    train_module.run_task(train_module.parse_args(arguments()), tmp_path)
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
    setup_run(train_module, tmp_path / "partial")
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
    train_module.run_task(train_module.parse_args(arguments()), run_dir)
    report = pd.read_csv(
        run_dir / "model_comparison.csv", keep_default_na=False
    )
    check(len(report) == 3, "All three outcomes are reported")
    check(
        report.loc[report["role"] == "student_nn_torch", "status"].item()
        == "failed",
        (
            "report.loc[report['role'] == 'student_nn_torch', "
            "'status'].item() == 'failed'"
        ),
    )
    check(
        report.loc[report["role"] == "teacher_l2", "status"].item()
        == "success",
        (
            "report.loc[report['role'] == 'teacher_l2', "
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
    setup_run(train_module, tmp_path)
    existing = tmp_path / "deploy" / "teacher_l1"
    existing.mkdir(parents=True)
    (existing / "supported_years.json").write_text("[1998]")
    before = file_state(existing)
    train_module.run_task(train_module.parse_args(arguments()), tmp_path)
    check(file_state(existing) == before, "file_state(existing) == before")
    report = pd.read_csv(tmp_path / "model_comparison.csv").set_index("role")
    check(
        report.loc["teacher_l1", "status"] == "failed",
        "report.loc['teacher_l1', 'status'] == 'failed'",
    )
    check(
        report.loc["student_nn_torch", "status"] == "success",
        "report.loc['student_nn_torch', 'status'] == 'success'",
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
    _, predictor, _ = setup_run(train_module, tmp_path)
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
    config = train_module.parse_args(arguments({"RUN_DIR": str(tmp_path)}))
    run_dir = tmp_path
    with pytest.raises(SystemExit) as caught:
        train_module.run_logged_task(config, run_dir)
    check(caught.value.code != 0, "Failed stage must exit nonzero")
    manifest = json.loads((run_dir / "deployment_manifest.json").read_text())
    check(manifest["status"] == "failed", "manifest['status'] == 'failed'")
    check(
        failure_stage in manifest["error"],
        "failure_stage in manifest['error']",
    )
    check(
        str(failure) in (run_dir / "train.log").read_text(encoding="utf-8"),
        "Missing stage failure in training log",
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
    setup_run(train_module, tmp_path)
    clone_dir = tmp_path / "distillation"
    clone_dir.mkdir()
    (clone_dir / "existing.bin").write_bytes(b"preserve")
    before = file_state(clone_dir)
    with pytest.raises(FileExistsError):
        train_module.run_task(
            train_module.parse_args(arguments()),
            tmp_path,
        )
    check(file_state(clone_dir) == before, "file_state(clone_dir) == before")
    train_module.distill_students.assert_not_called()
    train_module.export_model.assert_not_called()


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
    module: ModuleType,
    predictor: SimpleNamespace,
    failure: Exception,
    stage: str,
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
        predictor.predict_proba.side_effect = failure
    else:
        module.evaluate.side_effect = failure


@pytest.mark.parametrize("error_type", RECOVERABLE_ERROR_TYPES)
def test_known_candidate_error_records_failure_and_continues(
    train_module: ModuleType, tmp_path: Path, error_type: type[Exception]
) -> None:
    """Continue candidates after each listed recoverable error."""
    _, predictor, _ = setup_run(train_module, tmp_path)
    failure = error_type("planned known candidate failure")
    configure_candidate_failure(train_module, predictor, failure, "export")
    train_module.run_task(train_module.parse_args(arguments()), tmp_path)
    report = pd.read_csv(tmp_path / "model_comparison.csv").set_index("role")
    check(report.loc["teacher_l1", "status"] == "failed", "Known error status")
    check(
        report.loc["student_nn_torch", "status"] == "success",
        "Later candidate",
    )
    check(train_module.export_model.call_count == 3, "Every export attempted")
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
    _, predictor, _ = setup_run(train_module, tmp_path)
    failure = error_type("planned unknown candidate failure")
    configure_candidate_failure(train_module, predictor, failure, stage)
    log = Mock()
    monkeypatch.setattr(train_module, "logger", log)
    with pytest.raises(
        error_type, match="planned unknown candidate failure"
    ) as caught:
        train_module.run_task(
            train_module.parse_args(arguments()),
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
def test_known_task_error_records_failure_and_exits(
    train_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error_type: type[Exception],
) -> None:
    """Record a recoverable task error and stop with a failure code."""
    config = train_module.parse_args(arguments({"RUN_DIR": str(tmp_path)}))
    monkeypatch.setattr(train_module, "parse_args", Mock(return_value=config))
    run = Mock(side_effect=error_type("planned known task failure"))
    monkeypatch.setattr(train_module, "run_task", run)
    with pytest.raises(SystemExit) as caught:
        train_module.main()
    check(caught.value.code != 0, "Task failure must exit nonzero")
    check(run.call_count == 1, "Unexpected retry")
    manifest = json.loads(
        (tmp_path / "deployment_manifest.json").read_text(encoding="utf-8")
    )
    check(manifest["status"] == "failed", "Known task failure is recorded")
    check(
        "planned known task failure"
        in (tmp_path / "train.log").read_text(encoding="utf-8"),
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
    """Preserve the original unknown error."""
    config = train_module.parse_args(arguments({"RUN_DIR": str(tmp_path)}))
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
    run_dir = run.call_args.args[1]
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
    handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    failure = (
        RuntimeError("planned handler failure")
        if known_error
        else TypeError("planned handler failure")
    )
    run = Mock(side_effect=failure if failure_stage == "task" else None)
    log = Mock()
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
    config = train_module.parse_args(arguments({"RUN_DIR": str(tmp_path)}))
    manifest_path = run_dir / "deployment_manifest.json"
    if known_error:
        with pytest.raises(SystemExit) as caught_exit:
            train_module.run_logged_task(config, run_dir)
        check(caught_exit.value.code != 0, "Nonzero exit on setup failure")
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
            train_module.run_logged_task(config, run_dir)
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
    setup_run(train_module, tmp_path)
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
    train_module.run_task(train_module.parse_args(arguments()), tmp_path)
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
    check(
        report.loc["student_nn_torch", "status"] == "success",
        "Later candidate",
    )
    check(train_module.export_model.call_count == 3, "Continue all candidates")
    check(train_module.evaluate.call_count == 2, "Evaluate usable candidates")
