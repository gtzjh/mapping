# Copyright (c) 2026 mapping contributors.
"""检查选定折的函数式接入，不加载真实权重或使用GPU."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from autogluon.common.features.feature_metadata import FeatureMetadata
from autogluon.core.calibrate.temperature_scaling import (
    apply_temperature_scaling,
)
from autogluon.core.models import BaggedEnsembleModel
from autogluon.core.utils.utils import normalize_pred_probas
from autogluon.tabular import TabularPredictor
from autogluon.tabular.models import TabMModel
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from test_predictor_gpu_window import allow_fake_cuda
from test_predictor_gpu_window import make_encoding_contract
from test_predictor_gpu_window import make_fitted_child
from test_predictor_gpu_window import make_source_contract
import torch

from predictor import pipeline as mp
from predictor import processor as tabm_gpu
from predictor.processor import interpolate
from predictor.processor import predict_child
from predictor.processor import prepare_child
from predictor.processor import transform_features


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


def test_selected_frame_keeps_feature_order_index_and_all_classes():
    probabilities = torch.tensor(
        [[0.2, 0.8], [0.7, 0.3], [0.4, 0.6], [0.9, 0.1], [0.3, 0.7]]
    )
    batch_sizes = []
    result_dtypes = []

    def forward(features, _categories):
        start = sum(batch_sizes)
        batch_sizes.append(len(features))
        product = features @ torch.ones((64, 2))
        result_dtypes.append(product.dtype)
        logits = probabilities[start : start + len(features)].log()
        return (logits + product.float() * 0).unsqueeze(1)

    network = Mock(side_effect=forward)
    columns = make_source_contract()["feature_names"]
    training = np.tile(np.linspace(-2.0, 2.0, 80)[:, None], (1, 64))
    fitted, _, _ = fitted_child(training, list(columns))
    fitted.model.model_ = network
    state = tabm_gpu.prepare_child(
        fitted, source_contract=make_source_contract()
    )
    state.update(
        labels=["Alnus", "background"],
        classes=2,
        batch_size=2,
        precision="fp16",
    )
    data = pd.DataFrame(
        np.stack(
            [np.linspace(-1.5, 1.5, 64) + row * 0.01 for row in range(5)]
        ),
        columns=columns,
        index=pd.Index([19, 7, 42, 3, 21]),
    )
    expected_features = tabm_gpu.transform_features(state, data.to_numpy())
    assert expected_features.shape == (5, 64)
    assert len(torch.unique(expected_features[0])) == 64
    result = tabm_gpu.predict_proba(
        state, data.loc[:, list(reversed(data.columns))]
    )
    assert result.index.equals(data.index)
    assert list(result.columns) == state["labels"]
    np.testing.assert_allclose(
        result.to_numpy(), probabilities, rtol=0, atol=1e-6
    )
    assert batch_sizes == [2, 2, 1]
    observed = torch.cat([item.args[0] for item in network.call_args_list])
    torch.testing.assert_close(observed, expected_features)
    assert result_dtypes == [torch.float16] * 3


def test_window_callback_preserves_mask_raw_argmax_and_quantization():
    values = np.ones((64, 1, 5), dtype=np.int8)
    values[:, 0, 2] = 0
    values[:, 0, 3] = -128
    lulc = np.array([[2, 11, 2, 2, 2]], dtype=np.int8)
    predictor = SimpleNamespace(
        predict_proba=Mock(side_effect=AssertionError("unused"))
    )

    def probabilities(data, **_kwargs):
        return pd.DataFrame(
            np.tile([0.49999, 0.50001], (len(data), 1)),
            index=data.index,
            columns=["Alnus", "background"],
        )

    result = mp.process_window(
        predictor,
        values,
        lulc,
        {
            "target_lulc": 2,
            "class_codes": {"Alnus": 1, "background": 0},
            "batch_size": 1,
            "predict_proba_fn": probabilities,
            "source_contract": make_source_contract(),
            "encoding_contract": make_encoding_contract(),
        },
    )
    np.testing.assert_array_equal(result[:, 0, 1:4], np.full((3, 3), -32768))
    np.testing.assert_array_equal(result[:2, 0, [0, 4]], np.full((2, 2), 5000))
    np.testing.assert_array_equal(result[-1, 0, [0, 4]], [0, 0])
    predictor.predict_proba.assert_not_called()


def test_loader_uses_only_selected_existing_child(monkeypatch):
    fitted = make_fitted_child()
    fitted.name = "S1F6"
    bag = SimpleNamespace(
        models=list(range(8)), load_child=Mock(return_value=fitted)
    )
    predictor = SimpleNamespace(
        path="sync/predictors/stamp/autogluon/",
        class_labels=["Alnus", "background"],
        features=lambda: make_source_contract()["feature_names"],
    )
    load = Mock(return_value=bag)
    monkeypatch.setattr(BaggedEnsembleModel, "load", load)
    allow_fake_cuda(monkeypatch)
    state = tabm_gpu.load_selected(
        predictor,
        {
            "model_timestamp": "stamp",
            "model": "existing_bag",
            "child_index": 5,
            "child": "S1F6",
            "precision": "fp16",
            "batch_size": 32768,
            "labels": predictor.class_labels,
        },
        source_contract=make_source_contract(),
    )
    load.assert_called_once_with(
        str(Path(predictor.path) / "models" / "existing_bag")
    )
    bag.load_child.assert_called_once_with(5)
    assert state["metadata"]["inference_child"] == "S1F6"
    assert state["labels"] == predictor.class_labels


def make_selected_files(tmp_path):
    model_dir = tmp_path / "sync/predictors/stamp/autogluon"
    model_dir.mkdir(parents=True)
    (model_dir / "supported_years.json").write_text("[2024]", encoding="utf-8")
    bag_path = model_dir / "models/existing_bag"
    (bag_path / "S1F6").mkdir(parents=True)
    (bag_path / "model.pkl").write_bytes(b"bag")
    (bag_path / "S1F6/model.pkl").write_bytes(b"child")
    labels = ["Alnus", "Betula", "Fagus", "background"]
    selection = {
        "model_timestamp": "stamp",
        "model": "existing_bag",
        "child_index": 0,
        "child": "S1F6",
        "precision": "fp32",
        "batch_size": 6,
        "labels": labels,
    }
    selection_path = tmp_path / "selected.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    source = tmp_path / "input/2024/33N/tile.tif"
    source.parent.mkdir(parents=True)
    values = np.ones((65, 2, 2), dtype=np.int8)
    values[64] = 2
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=65,
        dtype="int8",
        nodata=-128,
        crs="EPSG:32633",
        transform=from_origin(500000, 100000, 10, 10),
    ) as dataset:
        dataset.descriptions = (
            *make_source_contract()["feature_names"],
            "LULC",
        )
        dataset.write(values)
    return model_dir, labels, selection_path


def make_selected_backend(model_dir, labels, monkeypatch):
    predictor = SimpleNamespace(
        path=str(model_dir),
        problem_type="multiclass",
        class_labels=labels,
        features=lambda: make_source_contract()["feature_names"],
        persist=Mock(),
        model_names=Mock(),
        unpersist=Mock(),
        model_best="existing_bag",
    )
    model_load = Mock(return_value=predictor)
    monkeypatch.setattr(TabularPredictor, "load", model_load)
    network = Mock(
        side_effect=lambda features, _categories: torch.zeros(
            (len(features), 3, 4)
        )
    )
    fitted = make_fitted_child(network=network)
    fitted.name = "S1F6"
    bag = SimpleNamespace(
        models=["S1F6"], load_child=Mock(return_value=fitted)
    )
    monkeypatch.setattr(BaggedEnsembleModel, "load", Mock(return_value=bag))
    return predictor, bag, model_load, network


def test_main_selected_path_avoids_full_ensemble_persistence(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    model_dir, labels, selection_path = make_selected_files(tmp_path)
    monkeypatch.setenv("PREDICTOR_SELECTION", str(selection_path))
    predictor, bag, model_load, network = make_selected_backend(
        model_dir, labels, monkeypatch
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test device")
    allow_fake_cuda(monkeypatch)
    config = {
        "MODEL_DIR": "stamp",
        "INPUT_ROOT": tmp_path / "input",
        "OUTPUT_ROOT": tmp_path / "out",
        "UTM_ZONES": [],
        "MODEL_GROUP": "tree",
        "TARGET_LEVEL": "genus",
        "READ_WINDOW_SIZE": 2,
        "PREDICTION_BATCH_SIZE": 6,
        "PERSIST_MAX_MEMORY": 0.4,
    }
    report = mp.run(
        config,
        options={
            "raw_gpu": False,
            "post_gpu": False,
            "pipeline": False,
            "pinned": False,
            "enable_year_end_audit": False,
        },
        diagnostics={"traceback_delay_seconds": 0},
    )
    output = tmp_path / "out/stamp/2024/33N/tile.tif"
    assert report["errors"] == []
    assert output.is_file()
    with rasterio.open(output) as dataset:
        assert dataset.tags()["inference_model"] == "existing_bag"
        expected = np.array([2500, 2500, 2500, 2500, 1], dtype=np.int16)
        np.testing.assert_array_equal(
            dataset.read(), np.broadcast_to(expected[:, None, None], (5, 2, 2))
        )
    model_load.assert_called_once()
    bag.load_child.assert_called_once_with("S1F6")
    network.assert_called_once()
    assert len(network.call_args.args[0]) == 4
    predictor.persist.assert_not_called()
    predictor.model_names.assert_not_called()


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
