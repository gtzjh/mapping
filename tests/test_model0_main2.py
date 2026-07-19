from __future__ import annotations

import importlib.util
import io
import logging
import sys
import types
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN2_PATH = PROJECT_ROOT / "model0" / "main2.py"


def _load_main2_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    clean_result: pd.DataFrame | None = None,
    sparse_result: pd.DataFrame | None = None,
    target_groups: dict[str, tuple[str, ...]] | None = None,
) -> types.ModuleType:
    cleaned_frame = (
        pd.DataFrame({"stage": ["cleaned"]}, index=[1])
        if clean_result is None
        else clean_result
    )
    sampled_frame = (
        pd.DataFrame({"stage": ["sampled"]}, index=[2])
        if sparse_result is None
        else sparse_result
    )
    grouped_taxa = (
        {
            "tree": ("Tree species one", "Tree species two"),
            "shrub": ("Shrub species",),
            "herb": ("Herb species",),
        }
        if target_groups is None
        else target_groups
    )

    cleaner_init_calls: list[dict[str, object]] = []
    clean_calls: list[tuple[int, dict[str, object]]] = []
    sparse_calls: list[tuple[int, dict[str, object]]] = []
    load_calls: list[dict[str, object]] = []
    run_calls: list[dict[str, object]] = []

    class FakeCleaner:
        def __init__(self, **kwargs: object) -> None:
            self.instance_number = len(cleaner_init_calls)
            cleaner_init_calls.append(dict(kwargs))

        def clean(self, **kwargs: object) -> pd.DataFrame:
            clean_calls.append((self.instance_number, dict(kwargs)))
            return cleaned_frame

        def sparse(self, **kwargs: object) -> pd.DataFrame:
            sparse_calls.append((self.instance_number, dict(kwargs)))
            return sampled_frame

    train_data = pd.DataFrame(
        {"feature": [1], "_spatial_fold": [0], "label": ["target"]}
    )
    validation_data = pd.DataFrame({"feature": [2], "label": ["target"]})
    test_data = pd.DataFrame({"feature": [3], "label": ["background"]})

    def fake_load_dataset(**kwargs: object) -> dict[str, object]:
        load_calls.append(dict(kwargs))
        return {
            "train": train_data,
            "val": validation_data,
            "test": {"test_full": test_data},
        }

    class FakePredictor:
        def calibrate_decision_threshold(self, **_kwargs: object) -> float:
            return 0.5

        def save_space(self) -> None:
            return None

    def fake_run_autogluon(**kwargs: object) -> FakePredictor:
        run_calls.append(dict(kwargs))
        return FakePredictor()

    class FakeEvaluator:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def evaluate(self, **_kwargs: object) -> dict[str, float]:
            return {
                "f1": 0.5,
                "precision": 0.5,
                "recall": 0.5,
                "average_precision": 0.5,
            }

    def fake_load_target_taxon(level: str) -> dict[str, tuple[str, ...]]:
        assert level == "species"
        return grouped_taxa

    data_clean2_module = types.ModuleType("data_clean2")
    data_loader_module = types.ModuleType("data_loader")
    evaluator_module = types.ModuleType("evaluator")
    models_module = types.ModuleType("models")
    taxon_config_module = types.ModuleType("taxon_config")
    setattr(data_clean2_module, "Cleaner", FakeCleaner)
    setattr(data_loader_module, "load_dataset", fake_load_dataset)
    setattr(evaluator_module, "Evaluator", FakeEvaluator)
    setattr(models_module, "run_autogluon", fake_run_autogluon)
    setattr(taxon_config_module, "load_target_taxon", fake_load_target_taxon)

    monkeypatch.setitem(sys.modules, "data_clean", types.ModuleType("data_clean"))
    monkeypatch.setitem(sys.modules, "data_clean2", data_clean2_module)
    monkeypatch.setitem(sys.modules, "data_loader", data_loader_module)
    monkeypatch.setitem(sys.modules, "evaluator", evaluator_module)
    monkeypatch.setitem(sys.modules, "models", models_module)
    monkeypatch.setitem(sys.modules, "taxon_config", taxon_config_module)

    spec = importlib.util.spec_from_file_location("model0_main2_under_test", MAIN2_PATH)
    assert spec is not None
    assert spec.loader is not None
    main_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main_module)

    setattr(main_module, "_test_cleaner_init_calls", cleaner_init_calls)
    setattr(main_module, "_test_clean_calls", clean_calls)
    setattr(main_module, "_test_sparse_calls", sparse_calls)
    setattr(main_module, "_test_load_calls", load_calls)
    setattr(main_module, "_test_run_calls", run_calls)
    setattr(main_module, "_test_sampled_frame", sampled_frame)
    return main_module


def test_pipeline_cleans_once_per_land_cover_group_and_checks_each_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main2_module(monkeypatch)
    main_module.RANDOM_STATES = (1, 2)

    main_module.pipeline()

    cleaner_init_calls = cast(
        list[dict[str, object]], main_module._test_cleaner_init_calls
    )
    clean_calls = cast(
        list[tuple[int, dict[str, object]]], main_module._test_clean_calls
    )
    sparse_calls = cast(
        list[tuple[int, dict[str, object]]], main_module._test_sparse_calls
    )
    load_calls = cast(list[dict[str, Any]], main_module._test_load_calls)
    run_calls = cast(list[dict[str, Any]], main_module._test_run_calls)
    sampled_frame = cast(pd.DataFrame, main_module._test_sampled_frame)

    assert not hasattr(main_module, "DATASET_PATH")
    assert not hasattr(main_module, "CONTINENT")
    assert not hasattr(main_module, "RECORD_THRESHOLD")
    assert main_module.MINIMUM_RECORDS == 5
    assert main_module.MAX_COORDINATE_UNCERTAINTY_IN_METERS == 10
    assert main_module.NEGATIVE_SAMPLE_RATIO is None
    assert cleaner_init_calls == [
        {"target_level": "species"},
        {"target_level": "species"},
    ]
    assert clean_calls == [
        (
            0,
            {
                "year": main_module.YEAR,
                "bounding_box": main_module.BOUNDING_BOX,
                "lifeform": "tree",
                "max_coordinate_uncertainty_in_meters": 10,
                "minimum_records": 5,
                "strict_lifeform_filter": False,
            },
        ),
        (
            1,
            {
                "year": main_module.YEAR,
                "bounding_box": main_module.BOUNDING_BOX,
                "lifeform": "rangeland",
                "max_coordinate_uncertainty_in_meters": 10,
                "minimum_records": 5,
                "strict_lifeform_filter": False,
            },
        ),
    ]
    assert sparse_calls == [
        (
            0,
            {
                "target_taxon": "Tree species one",
                "negative_sample_ratio": None,
                "exclude_target_genus": False,
            },
        ),
        (
            0,
            {
                "target_taxon": "Tree species two",
                "negative_sample_ratio": None,
                "exclude_target_genus": False,
            },
        ),
        (
            1,
            {
                "target_taxon": "Shrub species",
                "negative_sample_ratio": None,
                "exclude_target_genus": False,
            },
        ),
        (
            1,
            {
                "target_taxon": "Herb species",
                "negative_sample_ratio": None,
                "exclude_target_genus": False,
            },
        ),
    ]
    assert [call["target_taxon"] for call in load_calls] == [
        "Tree species one",
        "Tree species one",
        "Tree species two",
        "Tree species two",
        "Shrub species",
        "Shrub species",
        "Herb species",
        "Herb species",
    ]
    assert [call["random_state"] for call in load_calls] == [1, 2, 1, 2, 1, 2, 1, 2]
    assert all(call["dataset"] is sampled_frame for call in load_calls)
    assert len(run_calls) == 8


def _run_pipeline_with_log_capture(main_module: types.ModuleType) -> str:
    log_stream = io.StringIO()
    log_handler = logging.StreamHandler(log_stream)
    log_handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    main_module.logger.addHandler(log_handler)
    try:
        main_module.pipeline()
    finally:
        main_module.logger.removeHandler(log_handler)
    return log_stream.getvalue()


def test_pipeline_skips_lifeform_when_clean_returns_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main2_module(
        monkeypatch,
        clean_result=pd.DataFrame(),
        target_groups={"tree": ("Tree species",)},
    )
    main_module.RANDOM_STATES = (0,)

    log_text = _run_pipeline_with_log_capture(main_module)

    sparse_calls = cast(
        list[tuple[int, dict[str, object]]], main_module._test_sparse_calls
    )
    load_calls = cast(list[dict[str, object]], main_module._test_load_calls)
    run_calls = cast(list[dict[str, object]], main_module._test_run_calls)
    assert sparse_calls == []
    assert load_calls == []
    assert run_calls == []
    assert (
        "WARNING Skipping empty cleaned dataset: target_level=species, lifeform=tree"
    ) in log_text


def test_pipeline_skips_lifeform_when_sparse_returns_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    main_module = _load_main2_module(
        monkeypatch,
        sparse_result=pd.DataFrame(),
        target_groups={"tree": ("Tree species",)},
    )
    main_module.RANDOM_STATES = (0,)

    log_text = _run_pipeline_with_log_capture(main_module)

    sparse_calls = cast(
        list[tuple[int, dict[str, object]]], main_module._test_sparse_calls
    )
    load_calls = cast(list[dict[str, object]], main_module._test_load_calls)
    run_calls = cast(list[dict[str, object]], main_module._test_run_calls)
    assert len(sparse_calls) == 1
    assert load_calls == []
    assert run_calls == []
    assert "WARNING Skipping empty sparse dataset: lifeform=tree" in log_text
    assert "target_taxon=Tree species" in log_text
