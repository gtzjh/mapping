# Copyright (c) 2026 mapping contributors.
"""检查选定折的函数式接入，不加载真实权重或使用GPU."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from autogluon.core.models import BaggedEnsembleModel
from autogluon.tabular import TabularPredictor
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from test_predictor_gpu_window import allow_fake_cuda
from test_predictor_gpu_window import make_encoding_contract
from test_predictor_gpu_window import make_fitted_child
from test_predictor_gpu_window import make_source_contract
from test_predictor_tabm_gpu import fitted_child
import torch

from predictor import pipeline as mp
from predictor import processor as tabm_gpu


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
