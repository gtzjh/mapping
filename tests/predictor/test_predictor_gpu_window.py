# Copyright (c) 2026 mapping contributors.
"""GPU窗口通路的CPU张量契约检查；真实CUDA浮点和性能证据由云端另测."""

from functools import partial
import json
from types import SimpleNamespace
from unittest.mock import Mock

from autogluon.core.models import BaggedEnsembleModel
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
import torch

from predictor import processor

CLASS_CODES = {"Alnus": 1, "Betula": 2, "Fagus": 3, "background": 0}


def make_source_contract():
    return {
        "feature_names": tuple(f"A{i:02d}" for i in range(64)),
        "dtype": "int8",
        "nodata": -128,
        "valid_lulc": (2, 11),
    }


def make_encoding_contract():
    return {
        "dtype": "int16",
        "nodata": -32768,
        "scale": 10000,
        "block_size": 1024,
    }


def make_fitted_child(average_logits=False, network=None):
    training = (
        np.random.default_rng(41).normal(size=(80, 3)).astype(np.float32)
    )
    qt = QuantileTransformer(n_quantiles=20, output_distribution="normal").fit(
        training
    )
    imp = SimpleImputer(add_indicator=True).fit(qt.transform(training))
    impl = SimpleNamespace(
        cat_col_names_=[],
        task_type_="multiclass",
        has_num_cols=True,
        num_prep_=SimpleNamespace(
            named_steps={"qt": SimpleNamespace(normalizer_=qt), "imp": imp}
        ),
        device_=torch.device("cpu"),
        model_=torch.nn.Linear(3, 4) if network is None else network,
        num_col_mask_=np.ones(3, dtype=bool),
        config={"average_logits": average_logits},
        n_classes_=4,
    )
    return SimpleNamespace(
        model=impl,
        features=["A02", "A00", "A01"],
        get_preprocessor=lambda: None,
        preprocess=lambda frame: frame.loc[:, ["A02", "A00", "A01"]],
    )


def allow_fake_cuda(monkeypatch):
    original_device = torch.device
    cpu = original_device("cpu")

    def device(value):
        if value == cpu:
            return SimpleNamespace(type="cuda")
        return original_device(value)

    monkeypatch.setattr(torch, "device", device)


def make_state(average_logits=False, calibrated=False, network=None):
    fitted = make_fitted_child(average_logits, network)
    state = processor.prepare_child(
        fitted, source_contract=make_source_contract()
    )

    def default_network(features, _categories):
        return torch.stack(
            (
                torch.cat((features, -features[:, :1]), 1),
                torch.cat((-features, features[:, :1]), 1) * 2,
                torch.cat((features * 0.5, features[:, :1]), 1),
            ),
            1,
        )

    state.update(
        labels=list(CLASS_CODES),
        batch_size=6,
        precision="fp32",
        normalize=calibrated,
        temperature_scalar=1.3 if calibrated else None,
        network=default_network if network is None else network,
    )
    return state


def make_context(state, **options):
    return {
        "processor_state": state,
        "predictor": None,
        "predict_proba_fn": None,
        "class_codes": CLASS_CODES,
        "target_lulc": 2,
        "batch_size": 17,
        "source_contract": make_source_contract(),
        "encoding_contract": make_encoding_contract(),
        "options": options,
    }


def make_window(kind="dense"):
    values = np.random.default_rng(52).integers(
        -127, 128, size=(65, 7, 11), dtype=np.int8
    )
    values[64] = 2
    if kind == "sparse":
        values[64] = 11
        values[64, 0, 1] = values[64, 2, 7] = values[64, 6, 10] = 2
    elif kind == "empty":
        values[64] = -128
    elif kind == "nodata_zero":
        values[3, 0, 0] = -128
        values[64, 0, 1] = 11
        values[:64, 0, 2] = 0
        values[:, 1, 1] = -128
    elif kind == "boundary_view":
        values = values[:, 1:4, 2:7]
    return values


@pytest.mark.parametrize(
    "kind", ["dense", "sparse", "empty", "nodata_zero", "boundary_view"]
)
def test_raw_features_keep_mask_order_float64_formula_and_l2(kind):
    values = make_window(kind)
    expected_positions, expected_features = processor.prepare_features(
        values[:64], values[64], 2, source_contract=make_source_contract()
    )
    positions, features = processor.prepare_gpu_features(
        values, make_state(), 2
    )
    np.testing.assert_array_equal(positions.numpy(), expected_positions)
    np.testing.assert_allclose(
        features.numpy(), expected_features, rtol=0, atol=2e-16
    )
    assert positions.dtype == torch.int64 and features.dtype == torch.float64


@pytest.mark.parametrize("raw_gpu", [False, True])
@pytest.mark.parametrize("post_gpu", [False, True])
@pytest.mark.parametrize(
    "kind", ["dense", "sparse", "empty", "nodata_zero", "boundary_view"]
)
def test_window_keeps_original_encoding_and_optional_reference_contract(
    kind, raw_gpu, post_gpu, monkeypatch
):
    state = make_state()
    values = make_window(kind)
    callback = partial(processor.predict_proba, state)
    expected = processor.process_window(
        None,
        values[:64],
        values[64],
        {
            "target_lulc": 2,
            "class_codes": CLASS_CODES,
            "batch_size": 17,
            "predict_proba_fn": callback,
            "source_contract": make_source_contract(),
            "encoding_contract": make_encoding_contract(),
        },
    )
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda *_args, **_kwargs: pytest.fail("no full-device sync"),
    )
    result = processor.process_gpu_window(
        values, make_context(state, raw_gpu=raw_gpu, post_gpu=post_gpu)
    )
    np.testing.assert_array_equal(result["encoded"], expected)
    assert result["encoded"].dtype == np.int16
    assert result["valid_pixels"] == int((expected[-1] != -32768).sum())


def test_empty_batch_returns_one_probability_column_per_class():
    state = make_state(average_logits=True, calibrated=True)
    features = np.empty((0, 64))
    assert processor.predict_child(state, features, 6, "fp32").shape == (0, 4)
    assert processor.predict_child_gpu(state, features).shape == (0, 4)


@pytest.mark.parametrize("average_logits", [False, True])
@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize("rows", [1, 6, 7, 19])
def test_device_softmax_calibration_batches_match_reference(
    average_logits, calibrated, rows
):
    state = make_state(average_logits, calibrated)
    features = np.random.default_rng(67).normal(size=(rows, 64))
    features[0, 0] = np.nan
    expected = processor.predict_child(state, features, 6, "fp32").astype(
        np.float64
    )
    actual = processor.predict_child_gpu(state, features).double().numpy()
    delta = np.abs(expected - actual)
    numeric = {
        "maximum_probability_difference": float(delta.max()),
        "raw_class_differences": int(
            np.count_nonzero(expected.argmax(1) != actual.argmax(1))
        ),
        "quantized_probability_differences": int(
            np.count_nonzero(
                np.rint(expected * 10000) != np.rint(actual * 10000)
            )
        ),
    }
    assert numeric["maximum_probability_difference"] <= 1e-6, numeric
    assert (
        numeric["raw_class_differences"]
        == numeric["quantized_probability_differences"]
        == 0
    ), numeric
    assert actual.shape == (rows, 4)


@pytest.mark.parametrize("raw_gpu", [False, True])
@pytest.mark.parametrize("post_gpu", [False, True])
@pytest.mark.parametrize("reference_rows", [0, 1, 6, 17, 100])
def test_reference_caps_model_rows_and_keeps_total_valid_count(
    raw_gpu, post_gpu, reference_rows
):
    def forward(features, _categories):
        return torch.stack(
            (
                torch.cat((features, -features[:, :1]), 1),
                torch.cat((-features, features[:, :1]), 1) * 2,
                torch.cat((features * 0.5, features[:, :1]), 1),
            ),
            1,
        )

    network = Mock(side_effect=forward)
    state = make_state(network=network)
    values = make_window()
    positions, features = processor.prepare_features(
        values[:64], values[64], 2, source_contract=make_source_contract()
    )
    result = processor.process_gpu_window(
        values,
        make_context(state, raw_gpu=raw_gpu, post_gpu=post_gpu),
        reference_rows,
    )
    limit = min(len(positions), reference_rows)
    assert sum(len(call.args[0]) for call in network.call_args_list) == limit
    assert result["valid_pixels"] == len(positions)
    np.testing.assert_array_equal(result["positions"], positions[:limit])
    assert result["positions"].dtype == np.int64
    assert (
        result["probabilities"].shape == (limit, 4)
        and result["probabilities"].dtype == np.float64
    )
    expected = processor.predict_child(
        state, features[:limit], 6, "fp32"
    ).astype(np.float64)
    np.testing.assert_allclose(
        result["probabilities"], expected, rtol=0, atol=1e-6
    )


def test_device_encoding_uses_raw_argmax_float64_half_rounding_and_first_ties(
    monkeypatch,
):
    state = make_state()
    values = np.ones((65, 1, 3), dtype=np.int8)
    values[64] = 2
    probabilities = torch.tensor(
        [
            [0.500001, 0.499999, 0, 0],
            [0.499999, 0.500001, 0, 0],
            [0.12505, 0.12515, 0.3749, 0.3749],
        ],
        dtype=torch.float64,
    )
    original_softmax = torch.Tensor.softmax

    def controlled_softmax(tensor, dim, *args, **kwargs):
        if tuple(tensor.shape) == (3, 4):
            return probabilities.clone()
        return original_softmax(tensor, dim, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "softmax", controlled_softmax)
    result = processor.process_gpu_window(
        values, make_context(state, post_gpu=True)
    )
    expected = np.empty((5, 3), dtype=np.int16)
    expected[:4] = np.rint(probabilities.numpy().T * 10000).astype(np.int16)
    expected[4] = [1, 2, 3]
    np.testing.assert_array_equal(result["encoded"].reshape(5, 3), expected)
    assert list(result["encoded"][-1, 0]) == [1, 2, 3]


@pytest.mark.parametrize("raw_gpu", [False, True])
def test_reused_raw_buffer_does_not_alias_previous_device_encoding(raw_gpu):
    state = make_state()
    context = make_context(
        state,
        raw_gpu=raw_gpu,
        post_gpu=True,
        reuse_buffers=True,
        return_device=True,
    )
    first = processor.process_gpu_window(make_window(), context)
    previous = first["encoded"].clone()
    second = processor.process_gpu_window(make_window("empty"), context)
    assert isinstance(first["encoded"], torch.Tensor)
    torch.testing.assert_close(first["encoded"], previous, rtol=0, atol=0)
    assert bool((second["encoded"] == -32768).all())


def test_generic_callback_preserves_cpu_output_and_reference():
    values = make_window("nodata_zero")
    state = make_state()
    context = make_context(None)
    context["predict_proba_fn"] = partial(processor.predict_proba, state)
    result = processor.process_gpu_window(values, context, reference_rows=17)
    assert result["valid_pixels"] == 73
    assert result["probabilities"].shape == (17, 4)
    assert int((result["encoded"][-1] != -32768).sum()) == 17


def test_generic_callback_wrong_index_is_not_silently_accepted():
    context = make_context(None)
    context["predict_proba_fn"] = lambda data, **_kwargs: pd.DataFrame(
        np.tile([0.25] * 4, (len(data), 1)),
        columns=CLASS_CODES,
        index=np.arange(len(data)) + 100,
    )
    with pytest.raises(ValueError, match="index"):
        processor.process_gpu_window(make_window(), context)


@pytest.mark.parametrize("bad", [np.nan, -0.1, 1.1, 0.1])
def test_gpu_probability_validation_rejects_bad_outputs(bad, monkeypatch):
    original_softmax = torch.Tensor.softmax

    def invalid_probabilities(tensor, dim, *args, **kwargs):
        if tensor.ndim == 2:
            return torch.full_like(tensor, bad)
        return original_softmax(tensor, dim, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "softmax", invalid_probabilities)
    with pytest.raises(ValueError, match="设备概率"):
        processor.process_gpu_window(
            make_window(), make_context(make_state(), post_gpu=True)
        )


@pytest.mark.parametrize("raw_gpu", [False, True])
def test_source_lulc_contract_is_kept_on_both_paths(raw_gpu):
    values = make_window()
    values[64, 0, 0] = 7
    with pytest.raises(ValueError, match="LULC"):
        processor.process_gpu_window(
            values, make_context(make_state(), raw_gpu=raw_gpu)
        )


def test_prepare_prediction_routes_callback_to_selected_model(
    tmp_path, monkeypatch
):
    network = Mock(
        side_effect=lambda features, _categories: torch.zeros(
            (len(features), 3, 4)
        )
    )
    fitted = make_fitted_child(network=network)
    fitted.name = "S1F7"
    bag = SimpleNamespace(
        models=["S1F7"], load_child=Mock(return_value=fitted)
    )
    load = Mock(return_value=bag)
    monkeypatch.setattr(BaggedEnsembleModel, "load", load)
    allow_fake_cuda(monkeypatch)
    selection = {
        "model_timestamp": "stamp",
        "model": "TabM_r124_c03_BAG_L1",
        "child": "S1F7",
        "child_index": 0,
        "precision": "fp32",
        "batch_size": 32768,
        "labels": list(CLASS_CODES),
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection), encoding="utf-8")
    monkeypatch.setenv("PREDICTOR_SELECTION", str(path))
    predictor = SimpleNamespace(
        path=str(tmp_path / "stamp" / "autogluon"),
        class_labels=list(CLASS_CODES),
        features=lambda: make_source_contract()["feature_names"],
        persist=Mock(),
    )
    tags = {}
    result = processor.prepare_prediction(
        predictor,
        {},
        tags,
        CLASS_CODES,
        source_contract=make_source_contract(),
    )
    load.assert_called_once()
    bag.load_child.assert_called_once_with("S1F7")
    assert result["processor_state"]["selection"] == selection
    assert tags == result["processor_state"]["metadata"]
    data = pd.DataFrame(
        np.ones((2, 64)), columns=make_source_contract()["feature_names"]
    )
    probabilities = result["predict_proba_fn"](data)
    np.testing.assert_allclose(probabilities.to_numpy(), 0.25, rtol=0, atol=0)
    assert list(probabilities.columns) == list(CLASS_CODES)
    assert network.called
    predictor.persist.assert_not_called()


def test_prepare_prediction_without_selection_keeps_persist_and_none_state(
    monkeypatch,
):
    monkeypatch.delenv("PREDICTOR_SELECTION", raising=False)
    predictor = SimpleNamespace(
        persist=Mock(return_value=["best"]),
        model_names=Mock(return_value=["best"]),
        model_best="best",
    )
    result = processor.prepare_prediction(
        predictor,
        {"PERSIST_MAX_MEMORY": 0.4},
        {},
        CLASS_CODES,
        source_contract=make_source_contract(),
    )
    assert result["predict_proba_fn"] is None
    assert result["processor_state"] is None
    predictor.persist.assert_called_once_with(
        models="best", with_ancestors=True, max_memory=0.4
    )
