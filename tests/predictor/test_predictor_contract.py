"""冻结接口和生产文件约束的静态契约测试."""

import ast
from importlib import import_module
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
TOML = import_module("tomllib" if sys.version_info >= (3, 11) else "tomli")
CONTRACT = {
    "predictor": [
        (
            "configure_logging(log_path: Path, *, options: dict | None = "
            "None) -> None"
        ),
        "close_logging() -> None",
        (
            "diagnostic_stage(name: str, **details: object) -> "
            "Iterator[dict[str, float]]"
        ),
        "take(queue: Any, stop: Any, done: Any = None) -> Any",
        "put(queue: Any, item: Any, stop: Any, future: Any = None) -> bool",
        (
            "window_timing(stage: str, index: int, window: Any, started: "
            "float, *, finished: float) -> dict"
        ),
        (
            "worker_lifecycle(context: dict, pool_key: str, error_key: "
            "str, done_key: str) -> Iterator[dict]"
        ),
    ],
    "predictor.reader": [
        "load_supported_years(model_dir: Path) -> tuple[int, ...]",
        (
            "discover_input_tiles(input_root: Path, supported_years: "
            "Iterable[int], utm_zones: Iterable[str]) -> list[Path]"
        ),
        "validate_source(dataset: Any) -> None",
        "read_windows(width: int, height: int, window_size: int) -> Iterator",
        "validate_lulc(lulc: np.ndarray) -> None",
        (
            "prepare_inputs(model_path: Path, input_root: Path, "
            "utm_zones: Iterable[str], model_group: str) -> dict"
        ),
        (
            "read_window(dataset: Any, window: Any, *, out: Any = None) "
            "-> np.ndarray"
        ),
        "feed_windows(source: Any, context: dict) -> None",
    ],
    "predictor.writer": [
        (
            "build_dataset_tags(class_codes: dict, model_dir: Path, "
            "target_level: str, model_group: str) -> dict[str, str]"
        ),
        (
            "build_output_profile(source_profile: dict, class_count: "
            "int, options: dict | None = None) -> dict"
        ),
        (
            "configure_output(dataset: Any, class_codes: dict, "
            "dataset_tags: dict, relative_source: str) -> None"
        ),
        (
            "prepare_output(source_profile: dict, class_codes: dict, "
            "model_metadata: dict, options: dict | None = None) -> dict"
        ),
        "write_window(dataset: Any, values: Any, window: Any) -> None",
        "consume_windows(output: Any, context: dict) -> None",
    ],
    "predictor.processor": [
        "load_model(model_path: Path, source_contract: dict) -> tuple",
        (
            "prepare_prediction(predictor: Any, config: dict, "
            "dataset_tags: dict, class_codes: dict, *, source_contract: "
            "dict) -> dict"
        ),
        "prepare_runtime(source_contract: dict, options: dict) -> dict",
        (
            "prepare_features(aef: array, lulc: array, target_lulc: int, "
            "*, source_contract: dict) -> tuple"
        ),
        (
            "prepare_gpu_features(values: Any, state: dict, target_lulc: "
            "int, reuse_buffers: bool = False) -> tuple"
        ),
        (
            "validate_probabilities(result: Any, index: pd.Index, "
            "class_codes: dict) -> array"
        ),
        (
            "process_window(predictor: Any, aef_window: array, "
            "lulc_window: array, context: dict) -> array"
        ),
        "run_window(values: Any, context: dict) -> dict",
        "process_gpu_window(values: Any, context: dict) -> dict",
        (
            "predict_batch(data: Frame, context: dict, *, batch_index: "
            "int) -> array"
        ),
        "log_cuda_memory(stage: str, reset_peak: bool = False) -> None",
        "is_unrecoverable_cuda_error(error: BaseException) -> bool",
    ],
    "predictor.pipeline": [
        "source_identity(tile: Path, input_root: Path) -> dict",
        "save_state(path: Path, value: Any, task_dir: Path) -> None",
        "build_model_identity(model_path: Path, context: dict) -> dict",
        (
            "completion_matches(record: dict, input_identity: dict, "
            "model_identity: dict, output_path: Path) -> bool"
        ),
        (
            "run_year(year: int, tiles: list[Path], context: dict, "
            "state_dir: Path) -> dict"
        ),
        "run_years(tiles: list[Path], context: dict, state_dir: Path) -> dict",
        (
            "relative_output_path(tile_path: Path, input_root: Path, "
            "output_root: Path, run_timestamp: str) -> Path"
        ),
        (
            "stage_pipeline_output(processed: dict, item: dict, workers: "
            "dict) -> dict | None"
        ),
        (
            "run_window_pipeline(source: Any, output: Any, context: "
            "dict, record: dict) -> dict"
        ),
        (
            "process_tile(tile_path: Path, output_path: Path, context: "
            "dict, *, record: dict | None = None) -> tuple[str, str | "
            "None]"
        ),
        "cleanup_task_directory(task_dir: Path, project_root: Path) -> None",
        "validate_startup(config: dict) -> tuple",
        (
            "run(config: dict, *, options: dict | None = None, "
            "diagnostics: dict | None = None) -> dict"
        ),
        "default_config() -> dict",
        "main() -> None",
    ],
}


def test_frozen_public_signatures():
    contract = CONTRACT
    for module, signatures in contract.items():
        path = ROOT / module.replace(".", "/")
        path = (
            path.with_suffix(".py")
            if path.name != "predictor"
            else path / "__init__.py"
        )
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        for signature in signatures:
            expected = ast.parse(f"def {signature}: pass").body[0]
            actual = functions[expected.name]
            assert ast.dump(actual.args) == ast.dump(expected.args)
            assert ast.dump(actual.returns) == ast.dump(expected.returns)


def test_production_limits_and_retired_backend():
    limits = {
        "__init__.py": 169,
        "reader.py": 229,
        "processor.py": 778,
        "writer.py": 171,
        "pipeline.py": 1032,
    }
    assert not (ROOT / "predictor/auditor.py").exists()
    for name, limit in limits.items():
        source = (ROOT / "predictor" / name).read_text(encoding="utf-8-sig")
        assert len(source.splitlines()) <= limit
        assert not re.search(r"#\s*(noqa|ruff:|fmt:|isort:|pylint:)", source)
        assert not any(
            isinstance(node, ast.ClassDef)
            for node in ast.walk(ast.parse(source))
        )
    processing = (ROOT / "predictor/processor.py").read_text(
        encoding="utf-8-sig"
    )
    for marker in (
        "BaggedEnsembleModel",
        "load_selected",
        "predict_child",
        "PREDICTOR_SELECTION",
        "transform_features",
    ):
        assert marker not in processing


def test_tach_exposes_only_frozen_functions():
    contract = CONTRACT
    known = {
        module: {value.split("(")[0] for value in values}
        for module, values in contract.items()
    }
    aliases = {
        "build_dataset_tags",
        "build_output_profile",
        "close_logging",
        "diagnostic_stage",
        "log_cuda_memory",
        "prepare_prediction",
        "process_window",
        "read_windows",
        "validate_source",
    }
    domain = TOML.loads(
        (ROOT / "predictor/tach.domain.toml").read_text(encoding="utf-8-sig")
    )
    interfaces = []
    for item in domain["interfaces"]:
        name = item["from"][0]
        module = (
            "predictor" if name == "<domain_root>" else f"predictor.{name}"
        )
        interfaces.append(dict(item, **{"from": [f"^{module}$"]}))
    for item in interfaces:
        pattern = item["from"][0]
        module = pattern[1:-1].replace(chr(92), "")
        names = {
            name.removeprefix("^").removesuffix("$") for name in item["expose"]
        }
        expected = known[module] | (
            aliases if module == "predictor.pipeline" else set()
        )
        assert names == expected
