"""冻结接口和生产文件约束的静态契约测试."""

import ast
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = {
    "predictor.reader": [
        "load_supported_years(model_dir: Path) -> tuple[int, ...]",
        (
            "discover_input_tiles(input_root: Path, supported_years: "
            "Iterable[int], utm_zones: Iterable[str]) -> list[Path]"
        ),
        "validate_source(dataset: DatasetReaderBase) -> None",
        (
            "read_windows(width: int, height: int, window_size: int) -> "
            "Iterator[Window]"
        ),
        "validate_lulc(lulc: np.ndarray) -> None",
        (
            "prepare_inputs(model_path: Path, input_root: Path, "
            "utm_zones: Iterable[str], model_group: str) -> dict"
        ),
        (
            "read_window(dataset: DatasetReaderBase, window: Win) -> "
            "NDArray[np.generic]"
        ),
        "feed_windows(source: DatasetReaderBase, context: dict) -> None",
        (
            "read_window_into(dataset: DatasetReaderBase, window: Win, out: "
            "Buf) -> Buf"
        ),
    ],
    "predictor.writer": [
        (
            "build_dataset_tags(class_codes: dict, model_dir: Path, "
            "target_level: str, model_group: str) -> dict[str, str]"
        ),
        (
            "build_output_profile(source_profile: dict, class_count: int) -> "
            "dict"
        ),
        (
            "configure_output(dataset: DatasetWriterBase, class_codes: "
            "dict[str, int], dataset_tags: dict[str, str], relative_source: "
            "str) -> None"
        ),
        (
            "prepare_output(source_profile: dict, class_codes: dict[str, "
            "int], model_metadata: dict) -> dict"
        ),
        (
            "write_window(dataset: DatasetWriterBase, values: object, window: "
            "Win) -> None"
        ),
        "consume_windows(output: DatasetWriterBase, context: dict) -> None",
        (
            "set_output_write_options(profile: dict, *, zstd_level: int | "
            "None, write_threads: int | None) -> None"
        ),
    ],
    "predictor.processor": [
        (
            "configure_logging(log_path: Path, *, log_level: int | str, "
            "cuda_synchronize: bool, traceback_delay_seconds: float) -> None"
        ),
        "close_logging() -> None",
        (
            "diagnostic_stage(name: str) -> Generator[dict[str, float], None, "
            "None]"
        ),
        "take(queue: Queue[T], stop: Event) -> T | None",
        "put(queue: Queue[T], item: T, stop: Event) -> bool",
        (
            "window_timing(stage: str, index: int, window: Window, started: "
            "float, *, finished: float) -> dict[str, int | float | "
            "list[float]]"
        ),
        (
            "worker_lifecycle(context: dict, pool_key: str, error_key: str, "
            "done_key: str) -> Generator[dict, None, None]"
        ),
        (
            "load_model(model_path: Path, source_contract: dict) -> "
            "tuple[TabularPredictor, dict[str, int]]"
        ),
        (
            "prepare_prediction(predictor: TabularPredictor, config: dict, "
            "dataset_tags: dict[str, str], class_codes: dict[str, int], *, "
            "source_contract: dict) -> dict"
        ),
        "prepare_runtime(source_contract: dict, options: dict) -> dict",
        (
            "prepare_features(aef: NDArray[np.generic], lulc: "
            "NDArray[np.generic], target_lulc: int, *, source_contract: dict) "
            "-> tuple[NDArray[np.intp], NDArray[np.float64]]"
        ),
        (
            "prepare_gpu_features(values: object, state: dict, target_lulc: "
            "int, reuse_buffers: bool) -> tuple[Tensor, Tensor]"
        ),
        (
            "validate_probabilities(result: object, index: pd.Index, "
            "class_codes: dict[str, int]) -> NDArray[np.float64]"
        ),
        (
            "process_window(predictor: TabularPredictor, aef_window: "
            "NDArray[np.generic], lulc_window: NDArray[np.generic], context: "
            "dict) -> NDArray[np.generic]"
        ),
        (
            "run_window(values: NDArray[np.generic] | Tensor, context: dict) "
            "-> dict"
        ),
        (
            "process_gpu_window(values: NDArray[np.generic] | Tensor, "
            "context: dict) -> dict"
        ),
        (
            "predict_batch(data: Frame, context: dict, *, batch_index: int, "
            "batch_start: int) -> NDArray[np.float64]"
        ),
        "log_cuda_memory(stage: str, reset_peak: bool) -> None",
        "is_unrecoverable_cuda_error(error: BaseException) -> bool",
        (
            "take_until_drained(queue: Queue[T], stop: Event, done: Event) -> "
            "T | None"
        ),
        (
            "put_with_future(queue: Queue[T], item: T, stop: Event, future: "
            "Future[R]) -> bool"
        ),
        "_run_seeded(seed: int, action: Callable[[], T]) -> T",
        (
            "_batch_seed(*, source_relative: str | None, window_index: int | "
            "None, window_geometry: Sequence[int | float] | None, "
            "batch_index: int, batch_start: int, batch_rows: int, "
            "seed_protocol: str, base_seed: int) -> int"
        ),
        "drain_device_events(state: dict) -> None",
        "begin_diagnostic_timer(begin_logged: bool) -> bool",
        "finish_diagnostic_timer(owned: bool, started: float) -> float",
        (
            "_host_frame(features: NDArray[np.float64] | Tensor, context: "
            "dict, *, batch_start: int, batch_size: int, window_rows: int) -> "
            "Frame"
        ),
        "stops_inference(error: BaseException) -> bool",
        (
            "select_failure(primary: BaseException | None, errors: "
            "list[BaseException]) -> BaseException | None"
        ),
        "merge_stage_metrics(target: dict, metrics: dict) -> None",
        (
            "_need(valid: object, message: str, exception: type[Exception]) "
            "-> None"
        ),
    ],
    "predictor.predict": [
        "source_identity(tile: Path, input_root: Path) -> dict",
        "save_state(path: Path, value: object, task_dir: Path) -> None",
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
            "run_window_pipeline(source: DatasetReaderBase, output: "
            "DatasetWriterBase, context: dict, record: dict) -> dict"
        ),
        (
            "process_tile(tile_path: Path, output_path: Path, context: dict) "
            "-> tuple[str, str | None]"
        ),
        "cleanup_task_directory(task_dir: Path, project_root: Path) -> None",
        "validate_startup(config: dict) -> tuple",
        "run(config: dict) -> dict",
        "default_config() -> dict",
        "main() -> None",
        (
            "process_tile_with_record(tile_path: Path, output_path: Path, "
            "context: dict, *, record: dict) -> tuple[str, str | None]"
        ),
        (
            "_load_for_startup(model_path: Path, source_contract: dict) -> "
            "tuple[processor.TabularPredictor, dict[str, int]]"
        ),
        (
            "_close(resource: str, dataset: DatasetReaderBase | "
            "DatasetWriterBase) -> float"
        ),
    ],
}


def _check_signature(
    module: str, functions: dict[str, ast.FunctionDef], signature: str
) -> None:
    """比较冻结函数的参数、关键字限制和返回类型."""
    expected = ast.parse(f"def {signature}: pass").body[0]
    if not isinstance(expected, ast.FunctionDef) or expected.returns is None:
        pytest.fail(f"Invalid reference signature {signature!r}")
    actual = functions.get(expected.name)
    if actual is None:
        pytest.fail(f"{module} lacks the required function {signature}")
    if (
        actual.returns is None
        or ast.dump(actual.args) != ast.dump(expected.args)
        or ast.dump(actual.returns) != ast.dump(expected.returns)
    ):
        pytest.fail(
            f"{module}.{actual.name}: expected {signature}; "
            f"got {ast.unparse(actual.args)} -> "
            f"{ast.unparse(actual.returns) if actual.returns else None}"
        )


def test_frozen_public_signatures() -> None:
    """核对清单内全部函数的冻结签名."""
    for module, signatures in CONTRACT.items():
        path = (ROOT / module.replace(".", "/")).with_suffix(".py")
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        for signature in signatures:
            _check_signature(module, functions, signature)


def test_production_limits_and_retired_backend() -> None:
    """检查生产文件的行数、语法和退役标记."""
    limits = {
        "__init__.py": 169,
        "reader.py": 229,
        "processor.py": 1290,
        "writer.py": 171,
        "predict.py": 1174,
    }
    if (ROOT / "predictor/auditor.py").exists():
        pytest.fail("The retired predictor/auditor.py still exists")
    for name, limit in limits.items():
        source = (ROOT / "predictor" / name).read_text(encoding="utf-8-sig")
        lines = len(source.splitlines())
        if lines > limit:
            pytest.fail(f"{name} has {lines} lines; maximum is {limit}")
        suppression = re.search(
            r"#\s*(noqa|ruff:|fmt:|isort:|pylint:)", source
        )
        if suppression is not None:
            pytest.fail(f"{name} contains a suppression: {suppression[0]}")
        classes = [
            n.name
            for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.ClassDef)
        ]
        if classes:
            pytest.fail(f"{name} defines forbidden classes {classes}")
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
        if marker in processing:
            pytest.fail(f"Retired marker {marker!r} appears in processor.py")


def _allowed_context_nodes(tree: ast.Module) -> set[ast.AST]:
    """定位唯一导入与两个公开生成器的装饰器."""
    imports = [
        node.names[0]
        for node in tree.body
        if isinstance(node, ast.Import)
        and len(node.names) == 1
        and node.names[0].name == "contextlib"
        and node.names[0].asname is None
    ]
    if len(imports) != 1:
        pytest.fail(
            f"processor.py has {len(imports)} plain contextlib imports"
        )
    allowed: set[ast.AST] = set(imports)
    names = {"diagnostic_stage", "worker_lifecycle"}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in names:
            continue
        matches = [
            decorator.value
            for decorator in node.decorator_list
            if isinstance(decorator, ast.Attribute)
            and decorator.attr == "contextmanager"
            and isinstance(decorator.value, ast.Name)
            and decorator.value.id == "contextlib"
        ]
        if len(matches) != 1:
            pytest.fail(f"{node.name} has {len(matches)} contextmanagers")
        allowed.update(matches)
        names.remove(node.name)
    if names:
        pytest.fail(f"Missing public context managers {sorted(names)}")
    return allowed


def _uses_contextlib(node: ast.AST) -> bool:
    """识别直接名称、导入及别名引用."""
    if isinstance(node, ast.Call) and node.args:
        func = node.func
        name = (
            func.id
            if isinstance(func, ast.Name)
            else getattr(func, "attr", None)
        )
        module = node.args[0]
        return (
            name in {"import_module", "__import__"}
            and isinstance(module, ast.Constant)
            and isinstance(module.value, str)
            and module.value.partition(".")[0] == "contextlib"
        )
    if isinstance(node, ast.Name):
        return node.id == "contextlib"
    if isinstance(node, ast.ImportFrom) and node.module:
        return node.module.split(".")[0] == "contextlib"
    if isinstance(node, ast.alias):
        return (
            node.name.split(".")[0] == "contextlib"
            or node.asname == "contextlib"
        )
    return isinstance(node, ast.Attribute) and node.attr == "contextlib"


def _check_fixed_tree(path: Path, *, production: bool) -> None:
    """核对单个文件全部函数形参及每个受限语法节点."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    allowed = (
        _allowed_context_nodes(tree) if path.name == "processor.py" else set()
    )
    for node in ast.walk(tree):
        if _uses_contextlib(node) and node not in allowed:
            pytest.fail(
                f"{path.name} has a forbidden reference: {ast.unparse(node)}"
            )
        if not production and isinstance(node, ast.Assert):
            pytest.fail(f"{path.name}:{node.lineno} contains an assert")
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
        ):
            continue
        args = node.args
        if args.vararg or args.kwarg:
            pytest.fail(f"{path.name}:{node.lineno} has variadic parameters")
        if production and (
            args.defaults or any(arg is not None for arg in args.kw_defaults)
        ):
            pytest.fail(f"{path.name}:{node.lineno} has a default parameter")


def test_fixed_interfaces_and_contextlib_scope() -> None:
    """核对生产与测试源码的固定接口和上下文管理器使用范围."""
    for name in ("__init__", "predict", "processor", "reader", "writer"):
        _check_fixed_tree(ROOT / "predictor" / f"{name}.py", production=True)
    for name in (
        "contract",
        "core",
        "native",
        "window_io",
        "year_pipeline",
        "gpu_window",
    ):
        _check_fixed_tree(
            Path(__file__).with_name(f"test_predictor_{name}.py"),
            production=False,
        )
