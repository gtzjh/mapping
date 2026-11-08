# Copyright (c) 2026 mapping contributors.
"""审核使用实际后端；CPU 张量替身不构成真实 GPU 验收."""

from unittest.mock import Mock

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from test_predictor_gpu_window import make_state
import torch

from predictor import auditor
from predictor import pipeline
from predictor import processor
from predictor import writer


def make_audit_files(tmp_path, size=(2, 2)):
    root = tmp_path / "input"
    source = root / "2024/33N/source.tif"
    source.parent.mkdir(parents=True)
    profile = {
        "driver": "GTiff",
        "width": size[0],
        "height": size[1],
        "count": 65,
        "dtype": "int8",
        "nodata": -128,
        "crs": "EPSG:32633",
        "transform": from_origin(500000, 100000, 10, 10),
    }
    values = np.ones((65, *reversed(size)), dtype=np.int8)
    values[64] = 2
    source_contract = {
        "feature_names": tuple(f"A{i:02d}" for i in range(64)),
        "dtype": "int8",
        "nodata": -128,
        "valid_lulc": (2, 11),
    }
    with rasterio.open(source, "w", **profile) as dataset:
        dataset.descriptions = (*source_contract["feature_names"], "LULC")
        dataset.write(values)
    codes = {"Alnus": 1, "Betula": 2, "Fagus": 3, "background": 0}
    encoded = np.empty((5, *reversed(size)), dtype=np.int16)
    encoded[:4] = np.array([1000, 2000, 3000, 4000], dtype=np.int16)[
        :, None, None
    ]
    encoded[4] = 0
    output = tmp_path / "output.tif"
    tags = writer.build_dataset_tags(
        codes, tmp_path / "model", "genus", "tree"
    )
    with rasterio.open(
        output, "w", **writer.build_output_profile(profile, 4)
    ) as dataset:
        dataset.descriptions = (
            *(f"probability_{label}" for label in codes),
            "predicted_class",
        )
        dataset.scales = (0.0001,) * 4 + (1,)
        dataset.offsets = (0,) * 5
        dataset.update_tags(**tags, source_tile_path="2024/33N/source.tif")
        for band, (label, code) in enumerate(codes.items(), 1):
            dataset.update_tags(band, class_label=label, class_code=str(code))
        dataset.write(encoded)
    return {
        "root": root,
        "source": source,
        "output": output,
        "values": values,
        "encoded": encoded,
        "codes": codes,
        "tags": tags,
        "source_contract": source_contract,
        "encoding_contract": {
            "dtype": "int16",
            "nodata": -32768,
            "scale": 10000,
            "block_size": 1024,
        },
    }


def make_audit_context(files, options):
    logits = torch.log(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    network = Mock(side_effect=lambda x, _: logits.expand(len(x), 1, 4))
    callback = Mock(side_effect=AssertionError("unexpected CPU fallback"))
    audit = {
        "class_codes": files["codes"],
        "dataset_tags": files["tags"],
        "source_contract": files["source_contract"],
        "encoding_contract": files["encoding_contract"],
        "input_root": files["root"],
        "relative_source": "2024/33N/source.tif",
        "output_path": files["output"],
        "window_size": 1024,
        "batch_size": 500000,
        "target_lulc": 2,
        "expected_valid_pixels": int(np.prod(files["values"].shape[1:])),
        "expected_status": "written",
    }
    state = make_state(network=network)
    state["batch_size"] = 65536
    runtime = {
        **audit,
        "processor_state": state,
        "options": {**options, "return_device": True},
        "predict_proba_fn": callback,
    }
    return {
        "audit": audit,
        "runtime": runtime,
        "network": network,
        "fallback": callback,
    }


@pytest.mark.parametrize(
    "options",
    [
        {"raw_gpu": True},
        {"post_gpu": True},
        {"raw_gpu": True, "post_gpu": True},
    ],
)
def test_audit_repredicts_active_gpu_backend_with_capped_rows(
    tmp_path, options
):
    files = make_audit_files(tmp_path)
    prepared = make_audit_context(files, options)
    with (
        rasterio.open(files["source"]) as src,
        rasterio.open(files["output"]) as dst,
    ):
        audit_state = auditor.begin_audit(src, dst, prepared["audit"])
        request = auditor.check_window(
            files["values"], files["encoded"], Window(0, 0, 2, 2), audit_state
        )
        assert request["reference_rows"] == 262144
        reference = processor.predict_reference(
            files["values"], prepared["runtime"], request["reference_rows"]
        )
        assert isinstance(reference["positions"], np.ndarray)
        assert isinstance(reference["probabilities"], np.ndarray)
        np.testing.assert_array_equal(reference["positions"], np.arange(4))
        np.testing.assert_allclose(
            reference["probabilities"],
            np.tile([0.1, 0.2, 0.3, 0.4], (4, 1)),
            rtol=0,
            atol=1e-6,
        )
        auditor.check_reference(
            files["encoded"], reference, request, audit_state
        )
        stage_report = auditor.finish_audit(audit_state)
    assert stage_report["passed"] and stage_report["valid_tree_pixels"] == 4
    assert stage_report["reference_check"]["rows"] == 4
    assert stage_report["reference_check"][
        "raw_argmax_and_quantized_probabilities_passed"
    ]
    prepared["network"].reset_mock()
    report = pipeline.audit_tile(
        files["source"], files["output"], prepared["runtime"]
    )
    assert report["passed"] and report["reference_check"]["rows"] == 4
    assert report["reference_check"][
        "raw_argmax_and_quantized_probabilities_passed"
    ]
    assert (
        sum(len(call.args[0]) for call in prepared["network"].call_args_list)
        == 4
    )
    prepared["fallback"].assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        {"raw_gpu": True},
        {"post_gpu": True},
        {"raw_gpu": True, "post_gpu": True},
    ],
)
def test_audit_caps_reference_rows_with_large_window(tmp_path, options):
    files = make_audit_files(tmp_path, size=(513, 513))
    prepared = make_audit_context(files, options)
    report = pipeline.audit_tile(
        files["source"], files["output"], prepared["runtime"]
    )
    assert report["passed"]
    assert report["valid_tree_pixels"] == 513 * 513
    assert report["reference_check"]["rows"] == 262144
    assert report["reference_check"][
        "raw_argmax_and_quantized_probabilities_passed"
    ]
    assert (
        sum(len(call.args[0]) for call in prepared["network"].call_args_list)
        == 262144
    )
    prepared["fallback"].assert_not_called()
