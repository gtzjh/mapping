"""
状态码说明 (status):
    0: 请求失败，发生错误（如网络错误、认证错误等）
    1: 成功提取到必需的 GSE embedding 特征；附加特征允许缺失
    2: 请求成功，但缺少必需的 GSE embedding 特征
"""

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import ee
import pandas as pd
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_fixed


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE_PATH = PROJECT_ROOT / "data" / "geolocations.csv"
OUTPUT_FILE_PATH = PROJECT_ROOT / "data" / "GSE.csv"
PROGRESS_LOG_PATH = PROJECT_ROOT / ".logs" / "step5_fetch_GSE_progress.csv"

VALID_YEAR_MIN = 2017
VALID_YEAR_MAX = 2024
GSE_SAMPLE_SCALE = 10
MIN_REQUEST_INTERVAL_SECONDS = 1.1
GEE_PROJECT = os.getenv("EE_PROJECT", "mygee-459107")
GEE_PROXY = os.getenv("EE_PROXY", "http://localhost:7890")
MAX_WORKERS = 10

EMBEDDING_FEATURE_COLUMNS = [f"A{i:02d}" for i in range(64)]
EXTRA_FEATURE_COLUMNS = ["landsat_evi_p95", "landsat_bai", "dynamic_world_label"]
FEATURE_COLUMNS = EMBEDDING_FEATURE_COLUMNS + EXTRA_FEATURE_COLUMNS
BAND_TO_COLUMN = {
    "EVI_p95": "landsat_evi_p95",
    "BAI": "landsat_bai",
    "label_mode": "dynamic_world_label",
}

NON_RETRYABLE_ERROR_KEYWORDS = (
    "auth",
    "credential",
    "permission",
    "forbidden",
    "project",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

CSV_WRITE_LOCK = Lock()


def _build_status_result(sample_id, status, error_message="", error_type=""):
    """构造统一的单样本结果。"""
    result = {
        "sample_id": sample_id,
        "status": status,
        "error_message": error_message,
        "error_type": error_type,
    }
    result.update({column: None for column in FEATURE_COLUMNS})
    return result


def _select_feature_values(source, columns):
    """按给定列提取特征值，确保输出列稳定。"""
    return {column: source.get(column) for column in columns}


def _build_no_data_result(row, year, reason):
    """构造无数据结果。"""
    return _build_status_result(
        sample_id=row["sample_id"],
        status=2,
        error_message=f"无数据 (sample_id={row['sample_id']}, year={year}): {reason}",
        error_type="NoData",
    )


def _build_exception_result(row, year, exc, prefix):
    """构造异常结果。"""
    return _build_status_result(
        sample_id=row["sample_id"],
        status=0,
        error_message=f"{prefix} (sample_id={row['sample_id']}, year={year}): {type(exc).__name__} - {exc}",
        error_type=type(exc).__name__,
    )


def _can_persist_result(result):
    """仅当请求未失败时，允许写入输出和进度。"""
    return result.get("status") != 0


def _extract_sample_properties(sampled):
    """从采样结果中提取属性字典。"""
    features = sampled.get("features", [])
    if not features:
        return None
    return features[0].get("properties", {})


def _is_retryable_exception(exc):
    """判断异常是否适合重试。"""
    if isinstance(exc, (TypeError, ValueError)):
        return False
    message = str(exc).lower()
    return not any(keyword in message for keyword in NON_RETRYABLE_ERROR_KEYWORDS)


def _build_masked_constant_image(values, band_names):
    """构造全掩码的占位影像，保证空数据时波段结构稳定。"""
    return ee.Image.constant(values).rename(band_names).updateMask(ee.Image.constant(0))


def _build_merged_image(row):
    """构造单个点位对应的 67 波段合并影像。"""
    year = int(row["year"])
    point = ee.Geometry.Point([float(row["longitude"]), float(row["latitude"])])

    gse_collection = (
        ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        .filterDate(f"{year - 1}-12-01", f"{year}-12-01")
        .filterBounds(point)
    )
    gse_image = ee.Image(
        ee.Algorithms.If(
            gse_collection.size().gt(0),
            gse_collection.first(),
            _build_masked_constant_image([0] * len(EMBEDDING_FEATURE_COLUMNS), EMBEDDING_FEATURE_COLUMNS),
        )
    )

    evi_collection = (
        ee.ImageCollection("LANDSAT/COMPOSITES/C02/T1_L2_8DAY_EVI")
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(point)
        .select("EVI")
    )
    evi_image = ee.Image(
        ee.Algorithms.If(
            evi_collection.size().gt(0),
            evi_collection.reduce(ee.Reducer.percentile([95])).rename("EVI_p95"),
            _build_masked_constant_image(0, "EVI_p95"),
        )
    )

    bai_collection = (
        ee.ImageCollection("LANDSAT/COMPOSITES/C02/T1_L2_ANNUAL_BAI")
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(point)
        .select("BAI")
    )
    bai_image = ee.Image(
        ee.Algorithms.If(
            bai_collection.size().gt(0),
            bai_collection.first(),
            _build_masked_constant_image(0, "BAI"),
        )
    )

    dynamic_world_collection = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(point)
        .select("label")
    )
    dynamic_world_image = ee.Image(
        ee.Algorithms.If(
            dynamic_world_collection.size().gt(0),
            dynamic_world_collection.reduce(ee.Reducer.mode()).rename("label_mode"),
            _build_masked_constant_image(0, "label_mode"),
        )
    )

    merged_image = (
        gse_image.addBands(evi_image).addBands(bai_image).addBands(dynamic_world_image)
    )
    return merged_image, point


def _has_any_feature_values(properties):
    """判断采样结果中是否至少包含一个有效的目标特征值。"""
    if properties is None:
        return False
    if any(properties.get(column) is not None for column in EMBEDDING_FEATURE_COLUMNS):
        return True
    return any(properties.get(band_name) is not None for band_name in BAND_TO_COLUMN)


@retry(
    retry=retry_if_exception(_is_retryable_exception),
    stop=stop_after_attempt(3),
    wait=wait_fixed(1.0),
    reraise=True,
)
def _extract_features(row):
    """提取单个点位的全部特征。"""
    year = int(row["year"])
    merged_image, point = _build_merged_image(row)
    sampled = merged_image.sample(
        region=point,
        scale=GSE_SAMPLE_SCALE,
        geometries=False,
        dropNulls=False,
    ).getInfo()
    properties = _extract_sample_properties(sampled)
    if not _has_any_feature_values(properties):
        return _build_no_data_result(row, year, "全部目标波段为空")

    result = _build_status_result(sample_id=row["sample_id"], status=1)
    result.update(_select_feature_values(properties, EMBEDDING_FEATURE_COLUMNS))
    for band_name, column_name in BAND_TO_COLUMN.items():
        result[column_name] = properties.get(band_name)
    return result


def process_row(row, output_file, log_file, data_columns, log_columns):
    """处理单个样本点并写入 CSV。"""
    started_at = time.monotonic()

    try:
        result = _extract_features(row)
    except Exception as exc:
        result = _build_exception_result(row, int(row["year"]), exc, "处理异常")

    status = result.get("status", 0)
    can_persist = _can_persist_result(result)
    if status == 1 and can_persist:
        logging.info("sample_id = %s, 必需 GSE 特征提取成功", row["sample_id"])
        output_row = row.copy()
        output_row.update(_select_feature_values(result, FEATURE_COLUMNS))
        with CSV_WRITE_LOCK:
            pd.DataFrame([output_row], columns=data_columns).to_csv(
                output_file,
                mode="a",
                header=False,
                index=False,
                encoding="utf-8",
            )
    elif status == 2 and can_persist:
        logging.warning(
            "sample_id = %s, 缺少必需 GSE 特征: %s",
            row["sample_id"],
            result.get("error_message", ""),
        )
    else:
        logging.warning(
            "sample_id = %s, 请求错误: %s",
            row["sample_id"],
            result.get("error_message", "未知错误"),
        )

    if can_persist:
        with CSV_WRITE_LOCK:
            pd.DataFrame([{"sample_id": row["sample_id"], "status": status}], columns=log_columns).to_csv(
                log_file,
                mode="a",
                header=False,
                index=False,
                encoding="utf-8",
            )

    elapsed = time.monotonic() - started_at
    if elapsed < MIN_REQUEST_INTERVAL_SECONDS:
        time.sleep(MIN_REQUEST_INTERVAL_SECONDS - elapsed)


def _initialize_output_files(data_columns, log_columns):
    """初始化输出文件和进度日志。"""
    pd.DataFrame(columns=data_columns).to_csv(OUTPUT_FILE_PATH, index=False, encoding="utf-8")
    pd.DataFrame(columns=log_columns).to_csv(PROGRESS_LOG_PATH, index=False, encoding="utf-8")
    logging.info("已初始化 CSV 文件: %s 和 %s", OUTPUT_FILE_PATH, PROGRESS_LOG_PATH)


def _load_processed_samples():
    """读取断点续传日志，返回已处理样本集合。"""
    if not PROGRESS_LOG_PATH.exists() or PROGRESS_LOG_PATH.stat().st_size == 0:
        return None

    try:
        log_df = pd.read_csv(PROGRESS_LOG_PATH, encoding="utf-8")
        processed_samples = set(log_df[log_df["status"].isin([1, 2])]["sample_id"].tolist())
        logging.info("检测到日志文件，自动续跑，已处理 %s 个样本", len(processed_samples))
        return processed_samples
    except Exception as exc:
        logging.warning("读取日志文件失败: %s，将重置输出并从头开始处理", exc)
        return None


def _filter_valid_years(df):
    """过滤有效年份并将 year 规范为整型。"""
    numeric_years = pd.to_numeric(df["year"], errors="coerce")
    valid_mask = numeric_years.between(VALID_YEAR_MIN, VALID_YEAR_MAX)
    filtered_df = df.loc[valid_mask].copy()
    filtered_df.loc[:, "year"] = numeric_years.loc[valid_mask].astype(int)
    return filtered_df


def main():
    """主处理流程。"""
    df = pd.read_csv(INPUT_FILE_PATH, encoding="utf-8")

    if "sample_id" not in df.columns:
        df["sample_id"] = range(len(df))
        logging.info("自动生成 sample_id 列: 0 到 %s", len(df) - 1)

    OUTPUT_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    data_columns = list(df.columns) + FEATURE_COLUMNS
    log_columns = ["sample_id", "status"]

    processed_samples = _load_processed_samples()
    resume_mode = processed_samples is not None
    if not resume_mode:
        processed_samples = set()
        _initialize_output_files(data_columns, log_columns)

    df_to_process = _filter_valid_years(df)
    if resume_mode:
        before_count = len(df_to_process)
        df_to_process = df_to_process.loc[~df_to_process["sample_id"].isin(processed_samples)].copy()
        logging.info("过滤已处理样本: %s -> %s", before_count, len(df_to_process))
    else:
        logging.info("未检测到可用日志文件，从头开始处理")

    if df_to_process.empty:
        logging.info("所有样本已处理完成，退出程序")
        return

    rows_to_process = df_to_process.to_dict("records")
    max_workers = MAX_WORKERS
    
    logging.info("待处理样本数: %s，使用并行处理模式，worker=%s", len(rows_to_process), max_workers)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                process_row,
                row,
                output_file=OUTPUT_FILE_PATH,
                log_file=PROGRESS_LOG_PATH,
                data_columns=data_columns,
                log_columns=log_columns,
            )
            for row in rows_to_process
        ]
        for future in futures:
            future.result()
    '''
    for row in rows_to_process:
        process_row(
            row,
            output_file=OUTPUT_FILE_PATH,
            log_file=PROGRESS_LOG_PATH,
            data_columns=data_columns,
            log_columns=log_columns,
        )
    '''

    logging.info("✓ 所有样本处理完成")


if __name__ == "__main__":
    os.environ["http_proxy"] = GEE_PROXY
    os.environ["https_proxy"] = GEE_PROXY
    os.environ["HTTP_PROXY"] = GEE_PROXY
    os.environ["HTTPS_PROXY"] = GEE_PROXY

    try:
        ee.Initialize(project=GEE_PROJECT)
    except Exception as exc:
        message = str(exc).lower()
        if not any(keyword in message for keyword in ("auth", "credential", "token")):
            raise
        ee.Authenticate()
        ee.Initialize(project=GEE_PROJECT)
    logging.info("GEE initialized successfully")

    try:
        logging.info("开始处理 GSE 数据")
        main()
        logging.info("✓ 所有数据已写入完成")
    except Exception as exc:
        logging.error("处理数据时出错: %s", exc)
        raise SystemExit(1) from exc

