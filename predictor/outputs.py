"""统一栅格编码、产品路径、元数据及成对发布."""

from collections.abc import Callable
import errno
from functools import partial
import json
import logging
from pathlib import Path
from uuid import uuid4

import rasterio
from rasterio.io import DatasetWriterBase

OUTPUT_DTYPE, OUTPUT_NODATA, OUTPUT_BLOCK_SIZE = "uint8", 255, 1024
PROBABILITY_SCALE_FACTOR = 254
MAX_CLASS_CODE = OUTPUT_NODATA - 1
RULE = (
    "argmax before probability quantization; first model class wins exact ties"
)
logger = logging.getLogger(__name__)


def encoding_contract() -> dict:
    """返回本次输出使用的编码、比例和分块大小."""
    return {
        "dtype": OUTPUT_DTYPE,
        "nodata": OUTPUT_NODATA,
        "scale": PROBABILITY_SCALE_FACTOR,
        "block_size": OUTPUT_BLOCK_SIZE,
    }


def class_codes(labels: list[str]) -> dict[str, int]:
    """按原生模型顺序生成类别码, 为背景和 NoData 保留固定值."""
    count = len(labels) - ("background" in labels)
    if count > MAX_CLASS_CODE:
        message = (
            f"Class codes exceed capacity of {MAX_CLASS_CODE} "
            "non-background classes"
        )
        raise ValueError(message)
    ids = iter(range(1, count + 1))
    return {
        label: 0 if label == "background" else next(ids) for label in labels
    }


def paths(dest: Path) -> tuple[Path, Path]:
    """从逻辑输出路径派生类别图和概率图."""
    return (
        dest.with_name(f"{dest.stem}_class.tif"),
        dest.with_name(f"{dest.stem}_prob.tif"),
    )


def temporary_paths(dest: Path) -> tuple[Path, Path]:
    """临时产品与正式文件保持在同一目录."""
    classes, probabilities = paths(dest)
    return classes.with_suffix(".tmp.tif"), probabilities.with_suffix(
        ".tmp.tif"
    )


def record_paths(dest: Path) -> dict[str, str]:
    """记录逻辑路径和两个正式产品路径."""
    classes, probabilities = paths(dest)
    return {
        "output": str(dest),
        "class_output": str(classes),
        "prob_output": str(probabilities),
    }


def pair_exists(dest: Path) -> bool:
    """检测任一正式产品占用目标路径的情况."""
    return any(path.exists() or path.is_symlink() for path in paths(dest))


def completion_matches(record: dict, dest: Path) -> bool:
    """验证两条记录路径和产品的完整性."""
    classes, probabilities = paths(dest)
    if (record.get("class_output"), record.get("prob_output")) != (
        str(classes),
        str(probabilities),
    ):
        return False
    if record.get("status") == "written":
        return classes.is_file() and probabilities.is_file()
    return (
        record.get("status") == "empty"
        and record.get("valid_pixels") == 0
        and not pair_exists(dest)
    )


def dataset_tags(
    codes: dict, model_dir: Path, model_group: str
) -> dict[str, str]:
    """生成两份产品共用的分类规则、映射和模型来源标签."""
    rows = [
        {"label": label, "code": code, "probability_band": band}
        for band, (label, code) in enumerate(codes.items(), 1)
    ]
    return {
        "model_group": model_group,
        "model_dir": model_dir.as_posix(),
        "classification_rule": RULE,
        "class_mapping": json.dumps(rows, ensure_ascii=False),
        "probability_scale_factor": str(PROBABILITY_SCALE_FACTOR),
        "probability_valid_range": f"0 {PROBABILITY_SCALE_FACTOR}",
    }


def configure_bands(
    dataset: DatasetWriterBase,
    codes: dict[str, int],
    tags: dict[str, str],
    relative_source: str,
) -> None:
    """按产品的波段数设置描述、比例和元数据."""
    dataset.update_tags(**tags, source_tile_path=relative_source)
    dataset.offsets = (0,) * dataset.count
    if dataset.count == 1:
        dataset.descriptions = ("predicted_class",)
        dataset.scales = (1,)
        return
    dataset.descriptions = tuple(f"probability_{label}" for label in codes)
    dataset.scales = (1 / PROBABILITY_SCALE_FACTOR,) * len(codes)
    for band, (label, code) in enumerate(codes.items(), 1):
        dataset.update_tags(band, class_label=label, class_code=str(code))


def open_product(
    path: Path, profile: dict, handles: list
) -> DatasetWriterBase:
    """创建临时产品并立即登记句柄以保证异常时清理."""
    dataset = rasterio.open(path, "w", **profile)
    handles.append(("output", dataset))
    return dataset


def _restore_pair(
    installed: list[Path], backups: dict[Path, Path], primary: BaseException
) -> None:
    for target in reversed(installed):
        _recover(
            partial(target.unlink, missing_ok=True),
            primary,
            f"Failed to remove new output {target}",
        )
    for target, backup in backups.items():
        if backup.exists() or backup.is_symlink():
            _recover(
                partial(backup.replace, target),
                primary,
                f"Failed to restore {target} from {backup}",
            )


def _recover(
    operation: Callable[[], object], primary: BaseException, message: str
) -> None:
    try:
        operation()
    except OSError as error:
        primary.add_note(f"{message}: {error}")


def _backup_targets(existing: list[Path], backups: dict[Path, Path]) -> None:
    for target in existing:
        backup = target.with_name(f".{target.name}.{uuid4().hex}.bak")
        backups[target] = backup
        target.replace(backup)


def _install_products(dest: Path, installed: list[Path]) -> None:
    for temporary, target in zip(
        temporary_paths(dest), paths(dest), strict=True
    ):
        installed.append(target)
        temporary.replace(target)


def _discard_backup(backup: Path) -> None:
    try:
        backup.unlink(missing_ok=True)
    except OSError:
        logger.exception(
            "Could not remove backup after publication: %s", backup
        )


def _replace_pair(dest: Path, overwrite: bool, *, empty: bool) -> None:
    targets = paths(dest)
    existing = [path for path in targets if path.exists() or path.is_symlink()]
    if existing and not overwrite:
        raise FileExistsError(
            errno.EEXIST, "Output already exists", existing[0]
        )
    for target in existing:
        if not target.is_file():
            raise OSError(errno.EINVAL, "Output is not a file", target)
    backups: dict[Path, Path] = {}
    installed: list[Path] = []
    try:
        _backup_targets(existing, backups)
        if not empty:
            _install_products(dest, installed)
    except BaseException as error:
        _restore_pair(installed, backups, error)
        raise
    for backup in backups.values():
        _discard_backup(backup)


def publish(dest: Path, overwrite: bool) -> None:
    """发布已关闭的两份栅格, 捕获失败后恢复原有文件."""
    _replace_pair(dest, overwrite, empty=False)


def discard_empty(dest: Path, overwrite: bool) -> None:
    """移除本次空图的临时文件, 允许覆盖时清理旧产品."""
    for temporary in temporary_paths(dest):
        temporary.unlink(missing_ok=True)
    _replace_pair(dest, overwrite, empty=True)
