"""
清洗 GBIF occurrence download 产生的 geolocations 数据。

本脚本假定：
- `step4_GBIF_download.py` 已经将所有下载任务的压缩包保存到 `.cache/GBIF_downloads`；
- 每次运行全量扫描所有 zip，完成去重后覆盖写出 `data/GBIF_occurrences.parquet`。
"""

import logging
import zipfile
from hashlib import blake2b
from pathlib import Path
from typing import Iterable, Set, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOWNLOAD_CACHE_DIR = PROJECT_ROOT / ".cache" / "GBIF_downloads"
OUTPUT_FILE_PATH = PROJECT_ROOT / "data" / "GBIF_occurrences.parquet"

ARCHIVE_CHUNK_SIZE = 50_000
YEAR_MIN = 2017
YEAR_MAX = 2025
MAX_COORDINATE_UNCERTAINTY = 30.0

OUTPUT_COLUMNS = [
    "record_id",
    "speciesKey",
    "latitude",
    "longitude",
    "location",
    "year",
    "coordinateUncertaintyInMeters",
    "class",
    "order",
    "family",
    "genus",
    "species",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
logger = logging.getLogger(__name__)


def find_archive_member(archive_path: Path) -> str:
    """找到 SIMPLE_CSV 压缩包中的主数据文件。"""
    with zipfile.ZipFile(archive_path, "r") as archive:
        candidate_names = [
            member
            for member in archive.namelist()
            if not member.endswith("/") and member.lower().endswith((".txt", ".csv"))
        ]
    if not candidate_names:
        raise FileNotFoundError(f"压缩包中未找到可解析的数据文件: {archive_path}")
    candidate_names.sort()
    return candidate_names[0]


def iter_archive_chunks(archive_path: Path) -> Iterable[pd.DataFrame]:
    """按 chunk 迭代读取 SIMPLE_CSV 压缩包内容。"""
    member_name = find_archive_member(archive_path)
    with zipfile.ZipFile(archive_path, "r") as archive:
        with archive.open(member_name, "r") as file:
            yield from pd.read_csv(
                file,
                sep="\t",
                keep_default_na=False,
                encoding="utf-8",
                dtype=str,
                chunksize=ARCHIVE_CHUNK_SIZE,
            )


def normalize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """将下载结果标准化为 GBIF_occurrences 输出格式（不依赖 batch 元数据）。"""
    if len(chunk) == 0:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    rename_map = {
        "decimalLatitude": "latitude",
        "decimalLongitude": "longitude",
        "country": "location",
        "countryCode": "countryCode",
    }
    normalized = chunk.rename(columns=rename_map).copy()

    for column_name in ["speciesKey", "latitude", "longitude", "year", "coordinateUncertaintyInMeters"]:
        if column_name not in normalized.columns:
            normalized[column_name] = pd.NA

    if "location" not in normalized.columns:
        normalized["location"] = normalized.get("countryCode")
    normalized["location"] = normalized["location"].replace("", pd.NA).fillna(
        normalized.get("countryCode")
    )

    for taxonomy_column in ["class", "order", "family", "genus", "species"]:
        if taxonomy_column not in normalized.columns:
            normalized[taxonomy_column] = ""
        normalized[taxonomy_column] = (
            normalized[taxonomy_column].where(normalized[taxonomy_column].notna(), "").astype(str)
        )

    normalized["speciesKey"] = pd.to_numeric(normalized["speciesKey"], errors="coerce")
    normalized["latitude"] = pd.to_numeric(normalized["latitude"], errors="coerce")
    normalized["longitude"] = pd.to_numeric(normalized["longitude"], errors="coerce")
    normalized["year"] = pd.to_numeric(normalized["year"], errors="coerce")
    normalized["coordinateUncertaintyInMeters"] = pd.to_numeric(
        normalized["coordinateUncertaintyInMeters"],
        errors="coerce",
    )

    normalized = normalized.dropna(
        subset=["speciesKey", "latitude", "longitude", "year", "coordinateUncertaintyInMeters"]
    )
    normalized["speciesKey"] = normalized["speciesKey"].astype(int)
    normalized["year"] = normalized["year"].astype(int)

    normalized = normalized.loc[
        (normalized["year"] >= YEAR_MIN)
        & (normalized["year"] <= YEAR_MAX)
        & (normalized["coordinateUncertaintyInMeters"] >= 0)
        & (normalized["coordinateUncertaintyInMeters"] < MAX_COORDINATE_UNCERTAINTY)
    ]

    if "basisOfRecord" in normalized.columns:
        normalized["basisOfRecord"] = normalized["basisOfRecord"].astype(str).str.upper()
        normalized = normalized.loc[normalized["basisOfRecord"] == "HUMAN_OBSERVATION"]
    if "occurrenceStatus" in normalized.columns:
        normalized["occurrenceStatus"] = normalized["occurrenceStatus"].astype(str).str.upper()
        normalized = normalized.loc[normalized["occurrenceStatus"] == "PRESENT"]
    if "hasGeospatialIssues" in normalized.columns:
        normalized["hasGeospatialIssues"] = normalized["hasGeospatialIssues"].astype(str).str.upper()
        normalized = normalized.loc[normalized["hasGeospatialIssues"].isin({"FALSE", "0"})]

    normalized = normalized.drop_duplicates(subset=["speciesKey", "latitude", "longitude", "year"])
    normalized = normalized.loc[
        :,
        [
            "speciesKey",
            "latitude",
            "longitude",
            "location",
            "year",
            "coordinateUncertaintyInMeters",
            "class",
            "order",
            "family",
            "genus",
            "species",
        ],
    ].copy()
    normalized.insert(0, "record_id", pd.NA)
    return normalized.reset_index(drop=True)


def collect_all_zips() -> list[Path]:
    """收集缓存目录下所有 zip 文件。"""
    if not DOWNLOAD_CACHE_DIR.exists():
        return []
    return sorted(DOWNLOAD_CACHE_DIR.glob("*.zip"))


def deduplicate(
    records: pd.DataFrame,
    seen_keys: Set[Tuple[int, float, float, int]],
) -> pd.DataFrame:
    """基于 (speciesKey, latitude, longitude, year) 去重。"""
    if len(records) == 0:
        return records

    keep_mask = []
    for row in records.to_dict(orient="records"):
        try:
            key = (
                int(row["speciesKey"]),
                float(row["latitude"]),
                float(row["longitude"]),
                int(row["year"]),
            )
        except (TypeError, ValueError):
            keep_mask.append(False)
            continue
        if key in seen_keys:
            keep_mask.append(False)
            continue
        seen_keys.add(key)
        keep_mask.append(True)

    return records.loc[keep_mask].reset_index(drop=True)


def _ensure_record_id(records: pd.DataFrame) -> pd.DataFrame:
    """为记录生成稳定的短 hash (`record_id`) 并保证唯一性。"""
    if len(records) == 0:
        return records

    content_columns = [
        "speciesKey",
        "latitude",
        "longitude",
        "location",
        "year",
        "coordinateUncertaintyInMeters",
        "class",
        "order",
        "family",
        "genus",
        "species",
    ]
    stable_hash = pd.util.hash_pandas_object(records[content_columns], index=False).astype("uint64")
    records = records.copy()
    records["record_id"] = stable_hash.map(lambda value: f"{int(value):016x}")

    duplicated_mask = records["record_id"].duplicated(keep=False)
    if not duplicated_mask.any():
        return records

    logger.warning("检测到 record_id 碰撞，开始对碰撞记录升级摘要以消解冲突")
    collision_records = records.loc[duplicated_mask, content_columns].astype(str)
    collision_row_text = collision_records.agg("\u001f".join, axis=1)
    upgraded = collision_row_text.map(lambda text: blake2b(text.encode("utf-8"), digest_size=16).hexdigest())
    records.loc[duplicated_mask, "record_id"] = upgraded

    if records["record_id"].duplicated().any():
        raise RuntimeError("record_id 仍存在重复，无法保证唯一索引")
    return records


def main() -> None:
    """执行 GBIF_occurrences 清洗全流程。"""
    OUTPUT_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    zip_files = collect_all_zips()
    if not zip_files:
        logger.warning("未在缓存目录 %s 中找到任何 zip 文件，跳过清洗", DOWNLOAD_CACHE_DIR)
        return

    logger.info("发现 zip 文件数量: %s", len(zip_files))

    seen_keys: Set[Tuple[int, float, float, int]] = set()
    all_records: list[pd.DataFrame] = []

    for zip_path in zip_files:
        logger.info("处理压缩包: %s", zip_path.name)
        try:
            for chunk in iter_archive_chunks(zip_path):
                normalized = normalize_chunk(chunk)
                deduped = deduplicate(normalized, seen_keys)
                if len(deduped) > 0:
                    all_records.append(deduped)
        except Exception as exc:  # pragma: no cover - 外部文件错误
            logger.error("处理压缩包失败(%s): %s", zip_path, exc)

    if not all_records:
        logger.warning("所有压缩包中均未得到有效记录，输出文件将为空")
        OUTPUT_FILE_PATH.write_text("", encoding="utf-8")
        return

    result = pd.concat(all_records, ignore_index=True)
    result = _ensure_record_id(result)
    result.to_parquet(OUTPUT_FILE_PATH, index=False)
    logger.info("写出 GBIF_occurrences.parquet: %s 条记录", len(result))


def after_read():
    """读取 GBIF_occurrences.parquet 并进行后处理。"""
    result = pd.read_parquet(OUTPUT_FILE_PATH)
    print(result)


if __name__ == "__main__":
    # main()
    after_read()

