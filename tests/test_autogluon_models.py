from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any, ClassVar, cast

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class FakeTabularPredictor:
    init_kwargs: ClassVar[list[dict[str, object]]] = []
    fit_kwargs: ClassVar[list[dict[str, object]]] = []
    last_instance: ClassVar[FakeTabularPredictor | None] = None

    def __init__(self, **kwargs: object) -> None:
        self.init_kwargs.append(kwargs)
        FakeTabularPredictor.last_instance = self
        self.class_labels: list[str] = []
        self.class_labels_internal_map: dict[str, int] = {}
        self.problem_type = ""
        self.positive_class = kwargs.get("positive_class")
        self.decision_threshold = 0.5
        self.calibrate_decision_threshold_calls = 0
        self.set_decision_threshold_calls = 0
        self.predict_call_count = 0
        self.predict_proba_call_count = 0

    def fit(self, *args: object, **kwargs: object) -> FakeTabularPredictor:
        if args:
            kwargs["data_train"] = args[0]
        train_data = cast(pd.DataFrame, kwargs["data_train"])
        self.class_labels = train_data["label"].drop_duplicates().tolist()
        self.class_labels_internal_map = {
            label: index for index, label in enumerate(self.class_labels)
        }
        self.problem_type = "binary" if len(self.class_labels) == 2 else "multiclass"
        self.fit_kwargs.append(kwargs)
        return self

    def calibrate_decision_threshold(self, *, metric: object) -> float:
        self.calibrate_decision_threshold_calls += 1
        return 0.42

    def set_decision_threshold(self, threshold: float) -> None:
        self.set_decision_threshold_calls += 1
        self.decision_threshold = threshold

    def predict(self, data: pd.DataFrame) -> pd.Series:
        self.predict_call_count += 1
        return pd.Series(["target"] * len(data), index=data.index, name="label")

    def predict_proba(
        self,
        data: pd.DataFrame,
        *,
        as_multiclass: bool,
    ) -> pd.DataFrame:
        self.predict_proba_call_count += 1
        assert as_multiclass is True
        return pd.DataFrame(
            {
                "background": [0.8, 0.2][: len(data)],
                "target": [0.2, 0.8][: len(data)],
            },
            index=data.index,
        )

    def leaderboard(self) -> pd.DataFrame:
        return pd.DataFrame({"model": ["fake"], "score_val": [1.0]})


def _load_models_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    FakeTabularPredictor.init_kwargs.clear()
    FakeTabularPredictor.fit_kwargs.clear()
    FakeTabularPredictor.last_instance = None
    autogluon_module = types.ModuleType("autogluon")
    tabular_module = types.ModuleType("autogluon.tabular")
    setattr(tabular_module, "TabularPredictor", FakeTabularPredictor)
    monkeypatch.setitem(sys.modules, "autogluon", autogluon_module)
    monkeypatch.setitem(sys.modules, "autogluon.tabular", tabular_module)
    sys.modules.pop("model0.models", None)
    return importlib.import_module("model0.models")


def test_run_autogluon_allows_autogluon_to_infer_binary_and_preserves_positive_class(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )

    predictor = models.run_autogluon(
        train_data=dataset,
        results_dir=tmp_path,
        positive_class="target",
    )

    assert predictor is FakeTabularPredictor.last_instance
    assert "problem_type" not in FakeTabularPredictor.init_kwargs[-1]
    assert predictor.problem_type == "binary"
    assert FakeTabularPredictor.init_kwargs[-1]["eval_metric"] == "average_precision"
    assert FakeTabularPredictor.init_kwargs[-1]["positive_class"] == "target"
    assert FakeTabularPredictor.init_kwargs[-1]["sample_weight"] == "balance_weight"
    assert FakeTabularPredictor.init_kwargs[-1]["groups"] is None


def test_run_autogluon_allows_autogluon_to_infer_multiclass_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1, 2],
            "label": ["class_a", "class_b", "class_c"],
        }
    )

    predictor = models.run_autogluon(
        train_data=dataset,
        results_dir=tmp_path,
        eval_metric="f1_macro",
        positive_class=None,
    )

    assert predictor is FakeTabularPredictor.last_instance
    assert "problem_type" not in FakeTabularPredictor.init_kwargs[-1]
    assert predictor.problem_type == "multiclass"
    assert FakeTabularPredictor.init_kwargs[-1]["eval_metric"] == "f1_macro"
    assert FakeTabularPredictor.init_kwargs[-1]["positive_class"] is None
    assert FakeTabularPredictor.init_kwargs[-1]["sample_weight"] == "balance_weight"
    assert len(FakeTabularPredictor.fit_kwargs) == 1


def test_run_autogluon_rejects_problem_type_argument(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1, 2],
            "label": ["class_a", "class_b", "class_c"],
        }
    )

    with pytest.raises(TypeError, match=r"unexpected keyword argument 'problem_type'"):
        models.run_autogluon(
            train_data=dataset,
            results_dir=tmp_path,
            problem_type="multiclass",
            eval_metric="f1_macro",
        )

    assert FakeTabularPredictor.init_kwargs == []
    assert FakeTabularPredictor.fit_kwargs == []


def test_run_autogluon_rejects_num_bag_folds_argument(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )

    with pytest.raises(TypeError, match=r"unexpected keyword argument 'num_bag_folds'"):
        models.run_autogluon(
            train_data=dataset,
            results_dir=tmp_path,
            num_bag_folds=5,
        )

    assert FakeTabularPredictor.init_kwargs == []
    assert FakeTabularPredictor.fit_kwargs == []


def test_run_autogluon_uses_spatial_groups_and_does_not_use_validation_tuning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "_spatial_fold": [0, 1],
            "label": ["target", "background"],
        }
    )

    predictor = models.run_autogluon(
        train_data=dataset,
        results_dir=tmp_path,
        group="_spatial_fold",
        positive_class="target",
    )

    assert predictor is not None
    assert predictor.calibrate_decision_threshold_calls == 0
    assert predictor.set_decision_threshold_calls == 0
    assert predictor.decision_threshold == 0.5
    assert predictor.predict_call_count == 0
    assert predictor.predict_proba_call_count == 0
    assert FakeTabularPredictor.init_kwargs[-1]["groups"] == "_spatial_fold"
    assert "num_bag_folds" not in FakeTabularPredictor.fit_kwargs[-1]
    data_train = FakeTabularPredictor.fit_kwargs[-1]["data_train"]
    assert isinstance(data_train, pd.DataFrame)
    assert list(data_train.columns) == ["feature", "_spatial_fold", "label"]
    assert FakeTabularPredictor.init_kwargs[-1]["learner_kwargs"] == {
        "random_state": 42,
    }
    assert FakeTabularPredictor.fit_kwargs[-1]["ag_args_ensemble"] == {
        "fold_fitting_strategy": "sequential_local",
        "model_random_seed": 42,
        "vary_seed_across_folds": True,
    }
    assert FakeTabularPredictor.init_kwargs[-1]["path"] == tmp_path / "autogluon"


def test_run_autogluon_forwards_random_state_to_autogluon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "_spatial_fold": [0, 1],
            "label": ["target", "background"],
        }
    )

    models.run_autogluon(
        train_data=dataset,
        results_dir=tmp_path,
        group="_spatial_fold",
        random_state=123,
    )

    assert FakeTabularPredictor.init_kwargs[-1]["learner_kwargs"] == {
        "random_state": 123,
    }
    assert FakeTabularPredictor.fit_kwargs[-1]["ag_args_ensemble"] == {
        "fold_fitting_strategy": "sequential_local",
        "model_random_seed": 123,
        "vary_seed_across_folds": True,
    }


def test_run_autogluon_is_keyword_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "_spatial_fold": [0, 1],
            "label": ["target", "background"],
        }
    )

    with pytest.raises(TypeError):
        models.run_autogluon(dataset, tmp_path)


def test_run_autogluon_rejects_removed_evaluation_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "_spatial_fold": [0, 1],
            "label": ["target", "background"],
        }
    )

    with pytest.raises(TypeError):
        models.run_autogluon(
            train_data=dataset,
            test_data=dataset,
            results_dir=tmp_path,
        )


def test_run_autogluon_rejects_missing_spatial_groups_before_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )

    with pytest.raises(
        ValueError,
        match=r"Training data must contain group column '_spatial_fold'\.",
    ):
        models.run_autogluon(
            train_data=dataset,
            results_dir=tmp_path,
            group="_spatial_fold",
            positive_class="target",
        )

    assert FakeTabularPredictor.fit_kwargs == []


def test_run_autogluon_group_none_does_not_require_group_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = cast(Any, _load_models_module(monkeypatch))
    dataset = pd.DataFrame(
        {
            "feature": [0, 1],
            "label": ["target", "background"],
        }
    )

    predictor = models.run_autogluon(
        train_data=dataset,
        results_dir=tmp_path,
        group=None,
        positive_class="target",
    )

    assert predictor is FakeTabularPredictor.last_instance
    assert FakeTabularPredictor.init_kwargs[-1]["groups"] is None
    data_train = FakeTabularPredictor.fit_kwargs[-1]["data_train"]
    assert isinstance(data_train, pd.DataFrame)
    assert list(data_train.columns) == ["feature", "label"]
