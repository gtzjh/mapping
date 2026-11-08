"""记录模型身份和抽样，并提供分阶段审核接口."""

from collections.abc import Iterable
from contextlib import suppress
from hashlib import sha256
import json
import logging
from pathlib import Path
import random
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def build_model_identity(model_path: Path, context: dict) -> dict:
    """计算所用模型文件摘要并记录推理配置."""
    sel = context.get("processor_state")
    sel = None if sel is None else dict(sel["selection"])
    models = model_path / "models"
    candidates = (*model_path.iterdir(), models / "trainer.pkl")
    paths = {p for p in candidates if p.is_file()}
    if sel is not None:
        paths |= {
            (bag := models / sel["model"]) / "model.pkl",
            bag / sel["child"] / "model.pkl",
        }
    else:
        pending, visited = [context["predictor"].model_best], set()
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            pending.extend(
                context["predictor"]
                .model_info(name)
                .get("stacker_info", {})
                .get("base_model_names", [])
            )
            paths.add(models / name / "model.pkl")
            paths.update(p for p in (models / name).rglob("*") if p.is_file())
    hashes = {}
    for path in sorted(paths):
        digest = sha256()
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        hashes[path.relative_to(model_path).as_posix()] = digest.hexdigest()
    return dict(
        **{k: dict(context[k]) for k in ("class_codes", "dataset_tags")},
        model_path=str(model_path.resolve()),
        selection=sel,
        labels=list(context["class_codes"]),
        source_files_sha256=hashes,
    )


def completion_matches(
    record: dict, input_identity: dict, model_identity: dict, output_path: Path
) -> bool:
    """核对完成记录、输入模型身份和输出存在状态."""
    if not record or record.get("input_identity") != input_identity:
        return False
    if record.get("model_identity") != model_identity:
        return False
    if record.get("status") == "written":
        return bool(output_path.is_file())
    empty = record.get("status") == "empty" and record.get("valid_pixels") == 0
    return empty and not output_path.exists()


def select_year_samples(
    year: int, tiles: Iterable[Path], manifest_path: Path | str
) -> dict:
    """读取固定清单，或为各 UTM 区保存最多五个随机样本."""
    if (path := Path(manifest_path)).exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ps, rng = sorted(map(Path, tiles)), random.Random(42 + year)
    zones = sorted({p.parent.name for p in ps})
    groups = ([p for p in ps if p.parent.name == z] for z in zones)
    samples = [str(p) for g in groups for p in rng.sample(g, min(5, len(g)))]
    result = {"year": year, "seed": 42 + year, "samples": samples}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    return result


def prepare_year_audit(
    year: int,
    tiles: Iterable[Path],
    state_dir: Path,
    ctx: dict,
    *,
    errors: list,
) -> tuple:
    """按年度开关准备样本，并将抽样错误保留在年度报告中."""
    base = dict(results=[], sampled=0, audited=0, passed=0, failed=0)
    if not ctx["enable_year_end_audit"]:
        return None, {**base, "audit_seconds": 0.0}
    try:
        path = state_dir / "audit_samples.json"
        return select_year_samples(year, tiles, path), base
    # Record sample errors so later years can run.
    except Exception as exc:
        with suppress(Exception):
            logger.exception(
                "Could not prepare audit samples for year %s", year
            )
        errors.append({"stage": "audit_samples", "error": str(exc)})
        return None, {**base, "failed": 1, "error": str(exc)}


def _check(condition: Any, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _check_metadata(source: Any, output: Any, context: dict) -> None:
    classes = context["class_codes"]
    encoding = context["encoding_contract"]
    count = len(classes) + 1
    attrs = {
        key: getattr(source, key)
        for key in "crs transform width height".split()
    }
    descriptions = (
        *(f"probability_{name}" for name in classes),
        "predicted_class",
    )
    attrs.update(
        count=count,
        dtypes=(encoding["dtype"],) * count,
        nodatavals=(encoding["nodata"],) * count,
        scales=(1 / encoding["scale"],) * (count - 1) + (1,),
        offsets=(0,) * count,
        descriptions=descriptions,
        block_shapes=[(encoding["block_size"],) * 2] * count,
    )
    valid = all(getattr(output, key) == value for key, value in attrs.items())
    _check(
        valid and output.compression.value.lower() == "zstd", "元数据不一致"
    )
    tags = {
        **context["dataset_tags"],
        "source_tile_path": context["relative_source"],
    }
    _check(tags.items() <= output.tags().items(), "输出路径或模型标签不一致")
    for index, (label, code) in enumerate(classes.items(), 1):
        expected = {"class_label": label, "class_code": str(code)}
        _check(
            expected.items() <= output.tags(index).items(),
            "概率标签或编码不一致",
        )


def _check_encoded(
    encoded: Any, mask: Any, codes: Any, encoding: dict
) -> None:
    nodata, scale = encoding["nodata"], encoding["scale"]
    np.testing.assert_array_equal(encoded[-1] != nodata, mask)
    _check((encoded[:, ~mask] == nodata).all(), "非预测像元须为NoData")
    probabilities, labels = encoded[:-1, mask], encoded[-1, mask]
    valid = ((probabilities >= 0) & (probabilities <= scale)).all()
    valid &= np.isin(labels, codes).all()
    sums = abs(probabilities.sum(0, dtype=np.int64) - scale)
    _check(valid and (sums <= len(codes) / 2).all(), "概率或类别错误")
    bands = np.bincount(codes, weights=np.arange(len(codes))).astype(np.intp)
    chosen = probabilities[bands[labels], np.arange(labels.size)]
    _check((chosen == probabilities.max(0)).all(), "类别未指向量化最大概率")


def begin_audit(source: Any, output: Any, context: dict) -> dict:
    """核对输出元数据并创建本次审核状态."""
    empty = context.get("expected_status", "written") == "empty"
    if not empty:
        _check_metadata(source, output, context)
    digest = (
        sha256() if context.get("compute_pixel_sha256") and not empty else None
    )
    return dict(
        source_contract=dict(context["source_contract"]),
        encoding_contract=dict(context["encoding_contract"]),
        class_codes=dict(context["class_codes"]),
        target_lulc=context["target_lulc"],
        batch_size=context["batch_size"],
        expected_valid_pixels=context["expected_valid_pixels"],
        empty=empty,
        valid_pixels=0,
        reference_requested=False,
        reference_check=None,
        pixel_hash=digest,
    )


def check_window(
    values: Any, encoded: Any, window: Any, state: dict
) -> dict | None:
    """检查窗口像元并返回首次有效窗口的参考重推请求."""
    source = state["source_contract"]
    features, lulc = values[:-1], values[-1]
    valid_lulc = (source["nodata"], *source["valid_lulc"])
    _check(np.isin(lulc, valid_lulc).all(), "源影像包含不允许的LULC值")
    mask = (features != source["nodata"]).all(0) & (features != 0).any(0)
    mask &= lulc == state["target_lulc"]
    state["valid_pixels"] += int(mask.sum())
    if state["empty"]:
        return None
    if (digest := state["pixel_hash"]) is not None:
        digest.update(encoded.tobytes())
    encoding = state["encoding_contract"]
    codes = np.array(
        list(state["class_codes"].values()), dtype=encoding["dtype"]
    )
    _check_encoded(encoded, mask, codes, encoding)
    if state["reference_requested"] or not mask.any():
        return None
    state["reference_requested"] = True
    return dict(window=window, reference_rows=min(state["batch_size"], 262144))


def check_reference(
    encoded: Any, reference: dict, request: dict, state: dict
) -> None:
    """比较原始概率的类别和量化结果，并记录参考审核."""
    encoding = state["encoding_contract"]
    codes = np.array(
        list(state["class_codes"].values()), dtype=encoding["dtype"]
    )
    positions, probabilities = (
        reference["positions"],
        reference["probabilities"],
    )
    stored = encoded.reshape(len(codes) + 1, -1)[:, positions]
    np.testing.assert_array_equal(stored[-1], codes[probabilities.argmax(1)])
    np.testing.assert_array_equal(
        stored[:-1], np.rint(probabilities.T * encoding["scale"])
    )
    state["reference_check"] = dict(
        window=list(map(int, request["window"].flatten())),
        rows=len(positions),
        raw_argmax_and_quantized_probabilities_passed=True,
    )


def finish_audit(state: dict) -> dict:
    """核对有效像元总数并返回审核报告."""
    count = state["valid_pixels"]
    matches = count == state["expected_valid_pixels"]
    _check(
        matches and bool(count) != state["empty"],
        "有效像元数或空结果状态与记录不符",
    )
    result = dict(
        passed=True,
        valid_tree_pixels=count,
        reference_check=state["reference_check"],
    )
    digest = state["pixel_hash"]
    return {
        **result,
        **({"pixel_sha256": digest.hexdigest()} if digest else {}),
    }
