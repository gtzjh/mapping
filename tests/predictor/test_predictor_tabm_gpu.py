# Copyright (c) 2026 mapping contributors.
"""GPU 候选的 CPU 数值检查；不加载模型、不训练网络、不使用显卡."""

from types import SimpleNamespace
from unittest.mock import Mock

from autogluon.common.features.feature_metadata import FeatureMetadata
from autogluon.core.calibrate.temperature_scaling import (
    apply_temperature_scaling,
)
from autogluon.core.utils.utils import normalize_pred_probas
from autogluon.tabular.models import TabMModel
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
import torch

from predictor.processor import interpolate
from predictor.processor import predict_child
from predictor.processor import prepare_child
from predictor.processor import transform_features


def make_source_contract():
    return {
        "feature_names": tuple(f"A{i:02d}" for i in range(64)),
        "dtype": "int8",
        "nodata": -128,
        "valid_lulc": (2, 11),
    }


def fitted_child(training, names):
    qt = QuantileTransformer(
        n_quantiles=min(20, len(training)), output_distribution="normal"
    ).fit(training)
    transformed = qt.transform(training)
    imp = SimpleImputer(add_indicator=True).fit(transformed)
    width = imp.transform(transformed).shape[1]
    mask = torch.ones(width, dtype=torch.bool)
    impl = SimpleNamespace(
        cat_col_names_=[],
        task_type_="multiclass",
        has_num_cols=True,
        num_prep_=SimpleNamespace(
            named_steps={"qt": SimpleNamespace(normalizer_=qt), "imp": imp}
        ),
        device_=torch.device("cpu"),
        model_=torch.nn.Linear(width, 4),
        num_col_mask_=mask,
        config={},
        n_classes_=4,
    )
    child = SimpleNamespace(
        model=impl,
        features=[f"A{i:02d}" for i in range(64)],
        get_preprocessor=Mock(return_value=None),
        preprocess=Mock(side_effect=lambda frame: frame.loc[:, names]),
    )
    return child, qt, imp


def fitted_state(training, names):
    child, qt, imp = fitted_child(training, names)
    state = prepare_child(child, source_contract=make_source_contract())
    child.get_preprocessor.assert_called_once_with()
    child.preprocess.assert_called_once()
    assert list(child.preprocess.call_args.args[0].columns) == child.features
    assert state["features"] == names
    return state, qt, imp


@pytest.mark.parametrize("unsupported", ["generator", "categorical"])
def test_prepare_child_rejects_unsupported_public_preprocessing(unsupported):
    child, _, _ = fitted_child(np.arange(6).reshape(3, 2), ["A00", "A01"])
    if unsupported == "generator":
        child.get_preprocessor.return_value = object()
    else:
        child.preprocess.side_effect = lambda frame: frame.loc[
            :, ["A00", "A01"]
        ].astype({"A00": "category"})
    with pytest.raises(RuntimeError, match="不支持"):
        prepare_child(child, source_contract=make_source_contract())
    if unsupported == "generator":
        child.preprocess.assert_not_called()


@pytest.mark.parametrize("categorical", [False, True])
def test_real_tabm_public_preprocessing_keeps_fitted_order_and_subset(
    tmp_path, categorical
):
    names = ["A02", "A00", "A01"]
    training = pd.DataFrame(
        {
            "A02": [0.0, 1.0, 2.0],
            "A00": [0.0, 1.0, 0.0],
            "A01": [3.0, 4.0, 5.0],
            "A03": [1.0, 1.0, 1.0],
        }
    )
    child = TabMModel(
        path=str(tmp_path), name="public-preprocess", problem_type="multiclass"
    )
    metadata = FeatureMetadata(
        type_map_raw={name: "float" for name in training},
        type_group_map_special={"bool": ["A00"]},
    )
    child.initialize(
        X=training, y=pd.Series([0, 1, 2]), feature_metadata=metadata
    )
    prepared = child.preprocess(
        training, is_train=True, bool_to_cat=categorical
    )
    assert list(prepared.columns) == names
    reference, qt, imp = fitted_child(training[names].to_numpy(), names)
    child.model = reference.model
    expected = imp.transform(qt.transform(training[names].to_numpy()))
    snapshot = (qt.quantiles_.copy(), imp.statistics_.copy())
    if categorical:
        with pytest.raises(RuntimeError, match="不支持"):
            prepare_child(child, source_contract=make_source_contract())
    else:
        state = prepare_child(child, source_contract=make_source_contract())
        assert state["features"] == names
        values = np.zeros((3, 64), dtype=np.float32)
        values[:, [2, 0, 1]] = training[names].to_numpy()
        np.testing.assert_allclose(
            transform_features(state, values).numpy(),
            expected,
            rtol=0,
            atol=1e-6,
        )
    np.testing.assert_array_equal(qt.quantiles_, snapshot[0])
    np.testing.assert_array_equal(imp.statistics_, snapshot[1])


def test_interpolation_matches_duplicate_quantiles_and_endpoints():
    quantiles = np.array(
        [[0, 0, 1, 1, 1, 2], [-3, -2, -2, 0, 1, 1]], dtype=np.float64
    )
    refs = np.linspace(0, 1, quantiles.shape[1])
    values = np.array(
        [[-1, 0, 0.5, 1, 1.5, 2, 3], [-4, -3, -2, -1, 0, 1, 2]],
        dtype=np.float64,
    )
    actual = interpolate(
        torch.from_numpy(values),
        torch.from_numpy(quantiles),
        torch.from_numpy(refs),
    ).numpy()
    expected = np.stack(
        [np.interp(x, q, refs) for x, q in zip(values, quantiles)]
    )
    np.testing.assert_array_equal(actual, expected)


def test_transform_matches_sklearn_with_reorder_bounds_and_missing_values():
    rng = np.random.default_rng(42)
    training = rng.normal(size=(100, 3)).astype(np.float32)
    training[:20, 0] = 0
    training[:5, 1] = np.nan
    state, qt, imp = fitted_state(training, ["A02", "A00", "A01"])
    values = rng.normal(size=(40, 64))
    values[:2, :3] = [[-100, 100, 0], [100, -100, 0]]
    values[2, 0] = np.nan
    values[3, 2] = qt.quantiles_[0, 0]
    values[4, 2] = qt.quantiles_[-1, 0]
    expected = imp.transform(
        qt.transform(values[:, [2, 0, 1]].astype(np.float32))
    )
    state["num_mask"][1] = False
    expected = expected[:, state["num_mask"].numpy()]
    actual = transform_features(state, values).numpy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
@pytest.mark.filterwarnings(
    "ignore:Skipping features without any observed values:UserWarning"
)
def test_empty_training_feature_is_dropped_before_indicator_and_mask():
    training = np.array(
        [[0, np.nan], [1, np.nan], [2, np.nan]], dtype=np.float32
    )
    state, qt, imp = fitted_state(training, ["A00", "A01"])
    values = np.zeros((3, 64), dtype=np.float32)
    values[:, :2] = [[0.5, 2], [2, 0], [-1, np.nan]]
    expected = imp.transform(qt.transform(values[:, :2]))
    actual = transform_features(state, values).numpy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("average_logits", [False, True])
@pytest.mark.parametrize("calibrated", [False, True])
def test_probability_reduction_and_batches_match_original_order(
    average_logits, calibrated
):
    rng = np.random.default_rng(7)
    state, qt, imp = fitted_state(
        rng.normal(size=(50, 2)).astype(np.float32), ["A00", "A01"]
    )
    state["average_logits"] = average_logits
    state["network"] = lambda x, _: torch.stack(
        (torch.cat((x, -x), 1), torch.cat((-x, x), 1) * 2), 1
    )
    values = rng.normal(size=(17, 64)).astype(np.float32)
    prepared = torch.from_numpy(imp.transform(qt.transform(values[:, :2])))
    logits = state["network"](prepared, None)
    reduced = (
        logits.mean(1)
        if average_logits
        else torch.log(logits.softmax(-1).mean(1) + 1e-30)
    )
    expected = reduced.softmax(-1).numpy()
    if calibrated:
        state["normalize"] = True
        state["temperature_scalar"] = 1.3
        expected = apply_temperature_scaling(
            normalize_pred_probas(expected, "multiclass").astype(np.float32),
            1.3,
            "multiclass",
        )
    actual = predict_child(state, values, batch_size=6)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    assert actual.dtype == np.float32
