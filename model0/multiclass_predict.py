"""兼容旧影像推理导入和直接脚本入口，唯一实现位于 predictor.pipeline."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predictor.pipeline import audit_tile
from predictor.pipeline import audit_year
from predictor.pipeline import build_dataset_tags
from predictor.pipeline import build_output_profile
from predictor.pipeline import cleanup_task_directory
from predictor.pipeline import close_logging
from predictor.pipeline import diagnostic_stage
from predictor.pipeline import log_cuda_memory
from predictor.pipeline import main
from predictor.pipeline import prepare_prediction
from predictor.pipeline import process_tile
from predictor.pipeline import process_window
from predictor.pipeline import read_windows
from predictor.pipeline import relative_output_path
from predictor.pipeline import run
from predictor.pipeline import run_window_pipeline
from predictor.pipeline import run_year
from predictor.pipeline import run_years
from predictor.pipeline import save_state
from predictor.pipeline import source_identity
from predictor.pipeline import stage_pipeline_output
from predictor.pipeline import validate_source
from predictor.pipeline import validate_startup

__all__ = [
    "audit_tile",
    "audit_year",
    "build_dataset_tags",
    "build_output_profile",
    "cleanup_task_directory",
    "close_logging",
    "diagnostic_stage",
    "log_cuda_memory",
    "main",
    "prepare_prediction",
    "process_tile",
    "process_window",
    "read_windows",
    "relative_output_path",
    "run",
    "run_window_pipeline",
    "run_year",
    "run_years",
    "save_state",
    "source_identity",
    "stage_pipeline_output",
    "validate_source",
    "validate_startup",
]

if __name__ == "__main__":
    main()
