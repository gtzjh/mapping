from __future__ import annotations

import copy
import importlib.util
import logging
import subprocess
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = PROJECT_ROOT / "model0" / "main_multiclass.py"
CSV_NAMES = (
    "metrics",
    "predictions",
    "per_class_metrics",
    "confusion_matrix",
    "top_confusion_pairs",
)


def _arguments(**overrides: str | list[str]) -> list[str]:
    values = {
        "RANDOM_STATE": "42",
        "TARGET_LEVEL": "genus",
        "EXCLUDE_TAXON": ["Excluded"],
        "TARGET_TAXON": ["Beech", "Grass", "Heather"],
        "YEAR": "[[2020,2021,2022,2023,2024],[2022,2023,2024],[2024]]",
        "MODEL_GROUPS": '["tree",["shrub","herb"]]',
        "BOUNDING_BOX": '{"lon_min":-10,"lon_max":40,"lat_min":35,"lat_max":70}',
        "MAX_COORDINATE_UNCERTAINTY_IN_METERS": "10",
        "MINIMUM_CLASS_RECORDS": "3",
        "STRICT_LIFEFORM_FILTER": "true",
        "SPATIAL_GRID_SIZE": "10000",
        "SPATIAL_CRS": "3035",
        "SPATIAL_BUFFER_DISTANCE": "100",
        "TRAIN_FOLD_COUNT": "8",
        "NUM_CPUS": "16",
        "NUM_GPUS": "1",
        "MEMORY_LIMIT": "128",
        "TIME_LIMIT": "null",
        "EVAL_METRIC": "f1_macro",
        "MODEL_ROOT": "sync/predictors",
    }
    return [
        argument
        for key, value in (values | overrides).items()
        for argument in (
            f"--{key.lower().replace('_', '-')}",
            *(value if isinstance(value, list) else [value]),
        )
    ]


@pytest.fixture(autouse=True)
def _restore_loggers() -> Any:
    root = logging.getLogger()
    states = [
        (target, list(target.handlers), target.level, target.propagate)
        for target in (root, logging.getLogger("autogluon"))
    ]
    original_handlers = {
        handler for _, handlers, _, _ in states for handler in handlers
    }
    for target, _, _, _ in states:
        target.handlers = []
    root.setLevel(logging.INFO)
    yield
    for target, handlers, level, propagate in states:
        for handler in target.handlers:
            if handler not in original_handlers:
                handler.close()
        target.handlers = handlers
        target.setLevel(level)
        target.propagate = propagate


def _load_main_module(monkeypatch, *, failure=None, forbid_yaml=False):
    """Stub all data/training dependencies; no real spatial split or GPU work."""
    state = types.SimpleNamespace(
        cleaner=[], clean=[], split=[], train=[], evaluate=[], predictors=[]
    )
    frames = [
        pd.DataFrame(
            {"species": ["Beech", "Beech", "Oak", "Oak", "Oak"]},
            index=[101, 102, 103, 104, 105],
        ),
        pd.DataFrame(
            {"species": ["Grass", "Grass", "Heather", "Heather", "Heather"]},
            index=[201, 202, 203, 204, 205],
        ),
    ]

    def fail(stage, first):
        if failure == stage and first:
            raise RuntimeError(f"planned {stage} failure")

    class FakeCleaner:
        def __init__(self, **kwargs):
            state.cleaner.append(kwargs)

        def clean(self, **kwargs):
            state.clean.append(kwargs)
            first = kwargs["lifeform"] == "tree"
            logging.getLogger("fake-cleaner").info(f"clean-marker-{kwargs['lifeform']}")
            fail("clean", first)
            frame = frames[0 if first else 1]
            years = kwargs["year"]
            frame["year"] = [years[i % len(years)] for i in range(len(frame))]
            return frame

    def split(**kwargs):
        state.split.append(kwargs)
        frame = kwargs["dataset"]
        fail("split", frame is frames[0])
        labels = frame["species"].drop_duplicates().tolist()
        return {
            "train": pd.DataFrame(
                {
                    "feature": [1, 2, 3],
                    "label": [labels[0], labels[0], labels[1]],
                    kwargs["train_group_col"]: [0, 1, 0],
                },
                index=frame.index[[2, 0, 1]],
            ),
            "test": pd.DataFrame(
                {"feature": [6, 7], "label": labels}, index=frame.index[[4, 3]]
            ),
        }

    class FakePredictor:
        def __init__(self, first):
            self.first, self.saved = first, 0

        def save_space(self):
            self.saved += 1
            fail("cleanup", self.first)

    def train(train_data, predictor_kwargs, fit_kwargs, random_state):
        state.train.append((train_data, predictor_kwargs, fit_kwargs, random_state))
        path = predictor_kwargs["path"]
        path.mkdir(parents=True)
        (path / "model.bin").write_bytes(b"model")
        first = train_data["label"].iloc[0] == "Beech"
        logging.getLogger("fake-trainer").info("train-marker")
        fail("train", first)
        predictor = FakePredictor(first)
        state.predictors.append(predictor)
        return predictor

    class FakeMulticlassEvaluator:
        def __init__(self, *, predictor):
            self.predictor = predictor

        def evaluate(self, **kwargs):
            state.evaluate.append(kwargs)
            fail("evaluation", self.predictor.first and kwargs["split_name"] == "test")
            for key, path in kwargs.items():
                if key.endswith("_csv_path"):
                    path.touch()

    dependencies = {
        "data_clean": {"Cleaner": FakeCleaner},
        "data_loader": {"load_multiclass_dataset": split},
        "models": {"run_autogluon": train},
        "multiclass_evaluator": {"MulticlassEvaluator": FakeMulticlassEvaluator},
    }
    for name, exports in dependencies.items():
        dependency = types.ModuleType(name)
        vars(dependency).update(exports)
        monkeypatch.setitem(sys.modules, name, dependency)
    if forbid_yaml:
        monkeypatch.setitem(sys.modules, "taxon_config", None)
        monkeypatch.setitem(sys.modules, "yaml", None)
    spec = importlib.util.spec_from_file_location(
        "main_multiclass_under_test", MAIN_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ticks = iter(range(100))

    def now():
        return datetime(2026, 10, 10, 1, 2, 3, 123456) + timedelta(seconds=next(ticks))

    monkeypatch.setattr(
        module,
        "datetime",
        types.SimpleNamespace(
            now=now,
            fromtimestamp=datetime.fromtimestamp,
        ),
    )
    module._test = state
    state.frames = frames
    return module


def test_config_preserves_literal_lists_flat_settings_and_no_mutation(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    arguments = _arguments(
        YEAR="[[2024],[2022,2020,2022],[2024],[2022,2020,2022]]",
        MODEL_ROOT="output with spaces/predictors",
    )
    before = arguments.copy()
    globals_before = {
        key: value for key, value in vars(module).items() if key.isupper()
    }
    config = module._parse_args(arguments)
    assert config["YEAR"] == [[2024], [2022, 2020, 2022], [2024], [2022, 2020, 2022]]
    assert config["MODEL_GROUPS"] == ["tree", ["shrub", "herb"]]
    assert config["RANDOM_STATE"] == 42
    assert config["STRICT_LIFEFORM_FILTER"] is True
    assert config["MODEL_ROOT"] == Path("output with spaces/predictors")
    assert config["NUM_CPUS"] == 16
    assert config["NUM_GPUS"] == 1
    assert config["MEMORY_LIMIT"] == 128
    assert config["TIME_LIMIT"] is None
    assert config["TRAIN_FOLD_COUNT"] == 8
    assert config["EXCLUDE_TAXON"] == ["Excluded"]
    assert config["TARGET_TAXON"] == ["Beech", "Grass", "Heather"]
    assert len(config) == 20
    assert (
        not {
            "FIT_KWARGS",
            "MODE",
            "TRAINING_PROFILE",
            "MODE_TRAINING_CONFIG",
        }
        & config.keys()
    )
    assert arguments == before
    assert globals_before == {
        key: value for key, value in vars(module).items() if key.isupper()
    }
    assert not list(tmp_path.iterdir())


def test_cli_requires_all_flags_and_ignores_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    arguments = _arguments()
    starts = [index for index, value in enumerate(arguments) if value.startswith("--")]
    assert len(starts) == 20
    for index, stop in zip(starts, [*starts[1:], len(arguments)]):
        flag = arguments[index]
        monkeypatch.setenv(
            f"MODEL0_{flag[2:].upper().replace('-', '_')}",
            " ".join(arguments[index + 1 : stop]),
        )
    for index, stop in zip(starts, [*starts[1:], len(arguments)]):
        missing = arguments[:index] + arguments[stop:]
        monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *missing])
        with pytest.raises(SystemExit) as error:
            module.main()
        assert error.value.code == 2
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH)])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert not module._test.cleaner
    assert not list(tmp_path.iterdir())


def test_config_has_no_custom_range_checks(monkeypatch):
    module = _load_main_module(monkeypatch)
    config = module._parse_args(
        _arguments(
            TARGET_LEVEL="arbitrary",
            NUM_CPUS="0",
            NUM_GPUS="0",
            TRAIN_FOLD_COUNT="1",
            RANDOM_STATE="-1",
            MINIMUM_CLASS_RECORDS="0",
            SPATIAL_GRID_SIZE="-1",
            TIME_LIMIT="0.5",
            STRICT_LIFEFORM_FILTER="false",
        )
    )
    assert config["TARGET_LEVEL"] == "arbitrary"
    assert config["RANDOM_STATE"] == -1
    assert config["MINIMUM_CLASS_RECORDS"] == 0
    assert config["SPATIAL_GRID_SIZE"] == -1
    assert config["STRICT_LIFEFORM_FILTER"] is False
    assert config["NUM_CPUS"] == 0
    assert config["NUM_GPUS"] == 0
    assert config["MEMORY_LIMIT"] == 128
    assert config["TIME_LIMIT"] == 0.5
    assert config["TRAIN_FOLD_COUNT"] == 1
    assert "FIT_KWARGS" not in config


def test_cli_last_flag_wins_and_none_reads_sys_argv(monkeypatch):
    module = _load_main_module(monkeypatch)
    arguments = _arguments() + [
        "--year",
        "[[2024]]",
        "--num-cpus",
        "32",
        "--model-root",
        "new output",
    ]
    config = module._parse_args(arguments)
    assert config["YEAR"] == [[2024]]
    assert config["NUM_CPUS"] == 32
    assert config["MODEL_ROOT"] == Path("new output")
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *arguments])
    assert module._parse_args() == config


@pytest.mark.parametrize(
    "replacement", [[], ["Grass species", "Beech species", "Grass species"]]
)
def test_taxon_cli_last_flag_wins(monkeypatch, replacement):
    module = _load_main_module(monkeypatch)
    config = module._parse_args(
        _arguments() + ["--target-taxon", *replacement, "--exclude-taxon", *replacement]
    )
    assert config["TARGET_TAXON"] == replacement
    assert config["EXCLUDE_TAXON"] == replacement


def test_main_passes_the_parsed_list_objects_to_each_year_task(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    config = module._parse_args(_arguments(YEAR="[[2024],[2020,2022],[2024]]"))
    monkeypatch.setattr(module, "_parse_args", lambda: config)
    module.main()
    calls = module._test.clean
    assert [call["year"] for call in calls] == [
        years for years in config["YEAR"] for _ in config["MODEL_GROUPS"]
    ]
    for index, call in enumerate(calls):
        assert call["year"] is config["YEAR"][index // len(config["MODEL_GROUPS"])]
        assert call["exclude_taxa"] is config["EXCLUDE_TAXON"]
    for call in module._test.split:
        assert call["target_taxa"] is config["TARGET_TAXON"]


def test_cli_help_unknown_and_malformed_exit_before_tasks(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.append(kwargs))
    for arguments, exit_code in (
        (["--help"], 0),
        (_arguments() + ["--unknown", "1"], 2),
        (_arguments() + ["--num-c", "1"], 2),
        (_arguments(RANDOM_STATE="bad-int"), 2),
        (_arguments(NUM_CPUS="1.5"), 2),
        (_arguments(MEMORY_LIMIT="bad-float"), 2),
        (_arguments(YEAR="[bad-json"), 2),
        (_arguments(MODEL_GROUPS="[bad-json"), 2),
        (_arguments(BOUNDING_BOX="{bad-json"), 2),
        (_arguments(STRICT_LIFEFORM_FILTER="False"), 2),
        (_arguments(TIME_LIMIT="None"), 2),
    ):
        monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *arguments])
        with pytest.raises(SystemExit) as error:
            module.main()
        assert error.value.code == exit_code
    assert not calls
    assert not module._test.cleaner
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "taxa", [[], ["", " Beech ", "NA", "Beech", "Beech", "Grass species"]]
)
def test_taxon_lists_keep_values_order_duplicates_and_overlap(
    monkeypatch, tmp_path, taxa
):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch, forbid_yaml=True)
    config = module._parse_args(
        _arguments(
            YEAR="[[2020]]",
            TARGET_LEVEL="arbitrary",
            EXCLUDE_TAXON=taxa,
            TARGET_TAXON=taxa,
        )
    )
    assert config["EXCLUDE_TAXON"] == taxa
    assert config["TARGET_TAXON"] == taxa
    assert not hasattr(module, "_group_target_taxa")
    monkeypatch.setattr(module, "_parse_args", lambda: config)
    module.main()
    assert len(module._test.clean) == len(module._test.split) == 2
    for call in module._test.clean:
        assert call["exclude_taxa"] is config["EXCLUDE_TAXON"]
    for call in module._test.split:
        if taxa:
            assert call["target_taxa"] is config["TARGET_TAXON"]
        else:
            assert call["target_taxa"] is None


def test_main_config_dataflow_year_alignment_and_outputs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    config = module._parse_args(
        _arguments(
            RANDOM_STATE="7",
            TARGET_LEVEL="species",
            MINIMUM_CLASS_RECORDS="9",
            MAX_COORDINATE_UNCERTAINTY_IN_METERS="20",
            STRICT_LIFEFORM_FILTER="false",
            SPATIAL_GRID_SIZE="3000",
            SPATIAL_CRS="3857",
            SPATIAL_BUFFER_DISTANCE="25",
            TRAIN_FOLD_COUNT="6",
            NUM_CPUS="5",
            MEMORY_LIMIT="32",
            TIME_LIMIT="120",
            EVAL_METRIC="accuracy",
            MODEL_ROOT="configured-output",
        )
    )
    years = [2024, 2020, 2024]
    exclude_taxon = ["Excluded species", "Excluded species"]
    target_taxon = ["Beech species", "Grass species", "Beech species"]
    config["YEAR"] = [years]
    config["EXCLUDE_TAXON"] = exclude_taxon
    config["TARGET_TAXON"] = target_taxon
    before = copy.deepcopy(config)
    monkeypatch.setattr(module, "_parse_args", lambda: config)
    module.main()
    state = module._test
    assert state.cleaner == [{"target_level": "species"}] * 2
    for i, lifeform in enumerate(("tree", ["shrub", "herb"])):
        assert state.clean[i] == {
            "year": years,
            "bounding_box": config["BOUNDING_BOX"],
            "lifeform": lifeform,
            "exclude_taxa": exclude_taxon,
            "max_coordinate_uncertainty_in_meters": 20,
            "minimum_records": 9,
            "strict_lifeform_filter": False,
        }
        split = state.split[i]
        assert state.clean[i]["exclude_taxa"] is exclude_taxon
        assert split["target_taxa"] is target_taxon
        assert split["dataset"] is state.frames[i]
        assert {key: value for key, value in split.items() if key != "dataset"} == {
            "target_level": "species",
            "target_taxa": target_taxon,
            "spatial_grid_size": 3000,
            "spatial_crs": 3857,
            "spatial_buffer_distance": 25,
            "train_fold_count": 6,
            "train_group_col": module.TRAIN_GROUP_COL,
            "random_state": 7,
        }
        train_data, predictor, fit, seed = state.train[i]
        run_dir = config["MODEL_ROOT"] / f"20261010_01020{3 + i}_123456"
        assert predictor == {
            "label": "label",
            "eval_metric": "accuracy",
            "sample_weight": "balance_weight",
            "path": run_dir / "autogluon",
            "groups": module.TRAIN_GROUP_COL,
        }
        assert seed == 7
        assert fit == {
            "num_cpus": 5,
            "num_gpus": 1,
            "memory_limit": 32,
            "time_limit": 120,
            "num_bag_folds": 6,
        }
        assert "year" not in train_data
        assert "train_data" not in fit
        assert train_data is state.evaluate[2 * i]["data"]
        assert state.predictors[i].saved == 1
        assert (run_dir / "autogluon" / "model.bin").read_bytes() == b"model"
        log = (run_dir / "log").read_text(encoding="utf-8")
        assert "Training elapsed seconds (fit and refit)" not in log
        assert log.count("Evaluation elapsed seconds") == 2
        for evaluation in state.evaluate[2 * i : 2 * i + 2]:
            assert evaluation["evaluation_years"] == years
            assert evaluation["y_name"] == "label"
            pd.testing.assert_series_equal(
                evaluation["year_values"],
                state.frames[i].loc[evaluation["data"].index, "year"],
            )
            for name in CSV_NAMES:
                assert (run_dir / f"{evaluation['split_name']}_{name}.csv").is_file()
    assert len(state.train) == 2 and len(state.evaluate) == 4
    assert config == before
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("stage", ["clean", "split", "train", "evaluation", "cleanup"])
def test_failed_round_keeps_outputs_and_continues(monkeypatch, tmp_path, stage):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch, failure=stage)
    config = module._parse_args(_arguments(YEAR="[[2020]]"))
    root = logging.getLogger()
    handlers = list(root.handlers)
    monkeypatch.setattr(module, "_parse_args", lambda: config)
    module.main()
    first, second = sorted(config["MODEL_ROOT"].iterdir())
    text = (first / "log").read_text(encoding="utf-8")
    assert f"planned {stage} failure" in text and "Traceback" in text
    assert "2020" in text and "tree" in text and "42" in text
    assert "Task: years=[2020], lifeform=tree" in text
    assert "Task: years=[2020], lifeform=['shrub', 'herb']" not in text
    assert (second / "test_predictions.csv").is_file()
    second_text = (second / "log").read_text(encoding="utf-8")
    assert "Task: years=[2020], lifeform=['shrub', 'herb']" in second_text
    assert "Task: years=[2020], lifeform=tree" not in second_text
    assert f"planned {stage} failure" not in second_text
    if stage in {"train", "evaluation", "cleanup"}:
        assert (first / "autogluon" / "model.bin").is_file()
    if stage in {"evaluation", "cleanup"}:
        assert (first / "train_metrics.csv").is_file()
    assert root.handlers == handlers


def test_timestamp_collision_preserves_existing_output(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    config = module._parse_args(_arguments(YEAR="[[2020]]"))
    existing = config["MODEL_ROOT"] / "20261010_010203_123456"
    existing.mkdir(parents=True)
    sentinel = existing / "log"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(module, "_parse_args", lambda: config)
    module.main()
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert list(existing.iterdir()) == [sentinel]
    assert len(module._test.train) == 1


@pytest.mark.parametrize("propagate", [True, False])
def test_round_logs_autogluon_once_and_restores_handlers(
    monkeypatch, tmp_path, capsys, propagate
):
    monkeypatch.chdir(tmp_path)
    ag_logger = logging.getLogger("autogluon")
    console_handler = logging.StreamHandler()
    ag_logger.addHandler(console_handler)
    ag_logger.propagate = propagate
    ag_logger.setLevel(15)
    module = _load_main_module(monkeypatch)
    assert ag_logger.handlers == []
    assert ag_logger.propagate is True
    assert ag_logger.level == 15
    console_handler.close()
    config = module._parse_args(_arguments(YEAR="[[2020]]"))
    monkeypatch.setattr(module, "_parse_args", lambda: config)
    train = module.run_autogluon

    def logging_train(*args, **kwargs):
        ag_logger.info("autogluon-unique-marker")
        ag_logger.log(15, "autogluon-detail-marker")
        return train(*args, **kwargs)

    monkeypatch.setattr(module, "run_autogluon", logging_train)
    for _ in range(2):
        module.main()
    run_dirs = list(config["MODEL_ROOT"].iterdir())
    assert len(run_dirs) == 4
    for directory in run_dirs:
        text = (directory / "log").read_text(encoding="utf-8")
        assert text.count("autogluon-unique-marker") == 1
        assert text.count("autogluon-detail-marker") == 1
        (directory / "log").rename(directory / "closed-log")
    stderr = capsys.readouterr().err
    for marker, level in (
        ("autogluon-unique-marker", "INFO"),
        ("autogluon-detail-marker", "Level 15"),
    ):
        lines = [line for line in stderr.splitlines() if marker in line]
        assert len(lines) == 4
        for line in lines:
            suffix = f" {level} {marker}"
            assert line.endswith(suffix)
            datetime.strptime(line.removesuffix(suffix), "%Y-%m-%d %H:%M:%S,%f")
    assert ag_logger.handlers == [] and ag_logger.propagate is True
    assert ag_logger.level == 15


def test_log_timestamps_use_system_local_time(monkeypatch, capsys):
    module = _load_main_module(monkeypatch)
    record = logging.LogRecord("test", logging.INFO, "", 0, "marker", (), None)
    record.created = datetime(2026, 10, 10, 1, 2, 3, tzinfo=UTC).timestamp()
    record.msecs = 123
    expected_time = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
    expected = f"{expected_time},123 INFO marker"
    assert module.LOG_FORMATTER.format(record) == expected
    assert module.root_logger.handlers[0].formatter is module.LOG_FORMATTER
    module.logger.handle(record)
    assert capsys.readouterr().err == f"{expected}\n"


def test_main_runs_ordered_duplicate_tasks_without_subprocess(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch, failure="clean")
    calls = []
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setattr(
        sys, "argv", [str(MAIN_PATH), *_arguments(YEAR="[[2024],[2020,2022],[2024]]")]
    )
    module.main()
    assert [(call["year"], call["lifeform"]) for call in module._test.clean] == [
        ([2024], "tree"),
        ([2024], ["shrub", "herb"]),
        ([2020, 2022], "tree"),
        ([2020, 2022], ["shrub", "herb"]),
        ([2024], "tree"),
        ([2024], ["shrub", "herb"]),
    ]
    assert len(module._test.train) == 3
    assert not calls
    assert "subprocess" not in vars(module)
    assert len(list(Path("sync/predictors").iterdir())) == 6
    assert all(path.is_dir() for path in Path("sync/predictors").iterdir())


def test_main_does_not_spawn_after_parser_errors_failures_or_interrupts(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    calls = []
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setattr(
        sys, "argv", [str(MAIN_PATH), *_arguments(RANDOM_STATE="bad-int")]
    )
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert not module._test.cleaner
    assert not list(tmp_path.iterdir())
    assert not calls

    clean = module.Cleaner.clean
    file_handler = logging.FileHandler
    file_handlers = []

    def track_file_handler(*args, **kwargs):
        handler = file_handler(*args, **kwargs)
        file_handlers.append(handler)
        return handler

    monkeypatch.setattr(logging, "FileHandler", track_file_handler)
    root = logging.getLogger()
    handlers = list(root.handlers)
    ag_handlers = list(module.autogluon_logger.handlers)
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *_arguments(YEAR="[[2024]]")])
    for failure in (RuntimeError, KeyboardInterrupt):

        def fail_clean(self, *, failure=failure, **kwargs):
            data = clean(self, **kwargs)
            if kwargs["lifeform"] == "tree":
                raise failure("planned failure")
            return data

        monkeypatch.setattr(module.Cleaner, "clean", fail_clean)
        if failure is KeyboardInterrupt:
            with pytest.raises(KeyboardInterrupt, match="planned failure"):
                module.main()
        else:
            module.main()
            assert len(module._test.clean) == 2
            assert len(module._test.train) == 1
        assert not calls
        assert all(handler.stream is None for handler in file_handlers)
        assert root.handlers == handlers
        assert module.autogluon_logger.handlers == ag_handlers
    assert len(module._test.clean) == 3
    assert len(file_handlers) == 3


def test_main_reads_sys_argv_and_ignores_conflicting_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    module = _load_main_module(monkeypatch)
    monkeypatch.setenv("MODEL0_RANDOM_STATE", "invalid-stale-value")
    monkeypatch.setenv("MODEL0_YEAR", "invalid-stale-value")
    monkeypatch.setenv("MODEL0_NUM_CPUS", "999")
    monkeypatch.setattr(sys, "argv", [str(MAIN_PATH), *_arguments(YEAR="[[2024]]")])
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: calls.append(args))
    module.main()
    assert len(module._test.train) == 2
    assert all(seed == 42 for _, _, _, seed in module._test.train)
    assert all(fit["num_cpus"] == 16 for _, _, fit, _ in module._test.train)
    assert all(call["year"] == [2024] for call in module._test.clean)
    assert not calls
