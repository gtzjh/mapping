"""兼容已有 TabM 折推理导入，唯一实现位于 predictor.processor."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predictor.processor import interpolate
from predictor.processor import is_unrecoverable_cuda_error
from predictor.processor import load_model
from predictor.processor import load_selected
from predictor.processor import log_cuda_memory
from predictor.processor import predict_child
from predictor.processor import predict_child_gpu
from predictor.processor import predict_proba
from predictor.processor import predict_reference
from predictor.processor import prepare_child
from predictor.processor import prepare_features
from predictor.processor import prepare_gpu_features
from predictor.processor import prepare_prediction
from predictor.processor import process_gpu_window
from predictor.processor import process_window
from predictor.processor import run_window
from predictor.processor import transform_features
from predictor.processor import validate_probabilities

__all__ = [
    "log_cuda_memory",
    "is_unrecoverable_cuda_error",
    "load_model",
    "prepare_prediction",
    "run_window",
    "predict_reference",
    "prepare_features",
    "prepare_gpu_features",
    "validate_probabilities",
    "process_window",
    "process_gpu_window",
    "load_selected",
    "predict_proba",
    "prepare_child",
    "interpolate",
    "transform_features",
    "predict_child",
    "predict_child_gpu",
]
