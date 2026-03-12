"""
状态码说明 (status):
    0: 请求失败，发生错误（如网络错误、API错误等）
    1: 请求成功，成功提取到特征数据
    2: 请求成功，但该区域/时间无卫星影像数据
"""

import logging
import time
from functools import partial
from multiprocessing.dummy import Pool
from pathlib import Path
from threading import Lock

import pandas as pd
import geemap
import ee
from tenacity import retry, stop_after_attempt, wait_fixed


"""项目根目录与文件路径配置"""
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE_PATH = PROJECT_ROOT / "data" / "geolocations.csv"
OUTPUT_FILE_PATH = PROJECT_ROOT / "data" / "GSE.csv"
PROGRESS_LOG_PATH = PROJECT_ROOT / ".logs" / "step5_fetch_GSE_progress.csv"

"""并行工作线程数"""
WORKERS = 10


# =================================================================================================
"""GSE 特征列"""
FEATURE_COLUMNS = [f'A{i:02d}' for i in range(64)]

"""全局文件锁"""
CSV_LOCK = Lock()

"""配置日志"""
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
# =================================================================================================


def _build_status_result(sample_id, status, error_message="", error_type=""):
    """构造统一的单样本结果。"""
    result = {
        'sample_id': sample_id,
        'status': status,
        'error_message': error_message,
        'error_type': error_type,
    }
    result.update({column: None for column in FEATURE_COLUMNS})
    return result


def _normalize_feature_values(properties):
    """提取固定的 64 个 embedding 维度，避免输出列漂移。"""
    return {column: properties.get(column) for column in FEATURE_COLUMNS}


@retry(
    stop=stop_after_attempt(3),
    wait=wait_fixed(1.0)
)
def _extract_features(row):
    """提取单个点位的 GSE 特征。"""
    year = int(row['year'])
    start_date = f"{year-1}-12-1"
    end_date = f"{year}-12-1"
    dataset = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
    point = ee.Geometry.Point([float(row['longitude']), float(row['latitude'])])
    image = dataset.filterDate(start_date, end_date).filterBounds(point).first()

    if image.getInfo() is None:
        return _build_status_result(
            sample_id=row['sample_id'],
            status=2,
            error_message=f"无数据 (sample_id={row['sample_id']}, year={year}): 无卫星影像数据",
            error_type='NoData',
        )

    sampled = image.sample(
        region=point,
        scale=10,
        geometries=False,
    ).getInfo()

    features = sampled.get('features', [])
    if not features:
        return _build_status_result(
            sample_id=row['sample_id'],
            status=2,
            error_message=f"无数据 (sample_id={row['sample_id']}, year={year}): 点位无有效像元",
            error_type='NoData',
        )

    properties = features[0].get('properties', {})
    result = _build_status_result(sample_id=row['sample_id'], status=1)
    result.update(_normalize_feature_values(properties))
    return result


def process_row(row, output_file, log_file, data_columns, log_columns):
    """处理单个样本点并写入 CSV。"""
    started_at = time.monotonic()
    year = int(row['year'])

    try:
        result = _extract_features(row)
    except Exception as e:
        result = _build_status_result(
            sample_id=row['sample_id'],
            status=0,
            error_message=f"处理异常 (sample_id={row['sample_id']}, year={year}): {type(e).__name__} - {str(e)}",
            error_type=type(e).__name__,
        )

    status = result.get('status', 0)
    output_rows = []
    if status == 1:
        logging.info(f"sample_id = {row['sample_id']}, 提取成功")
        output_row = row.copy()
        output_row.update(_normalize_feature_values(result))
        output_rows.append(output_row)
    elif status == 2:
        logging.warning(f"sample_id = {row['sample_id']}, 请求成功但无数据: {result.get('error_message', '')}")
    else:
        logging.warning(f"sample_id = {row['sample_id']}, 请求错误: {result.get('error_message', '未知错误')}")

    with CSV_LOCK:
        if output_rows:
            pd.DataFrame(output_rows, columns=data_columns).to_csv(
                output_file, mode='a', header=False, index=False, encoding='utf-8'
            )
        pd.DataFrame([{'sample_id': row['sample_id'], 'status': status}], columns=log_columns).to_csv(
            log_file, mode='a', header=False, index=False, encoding='utf-8'
        )

    elapsed = time.monotonic() - started_at
    if elapsed < 1.1:
        time.sleep(1.1 - elapsed)


def main():
    # 读取数据
    df = pd.read_csv(INPUT_FILE_PATH, encoding="utf-8")
    
    # 如果没有 sample_id 列，自动生成
    if 'sample_id' not in df.columns:
        df['sample_id'] = range(len(df))
        logging.info(f"自动生成 sample_id 列: 0 到 {len(df)-1}")
    
    # 创建输出目录
    OUTPUT_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # 自动检测是否需要恢复：如果日志文件存在且有效，则进入恢复模式
    resume_mode = PROGRESS_LOG_PATH.exists() and PROGRESS_LOG_PATH.stat().st_size > 0
    
    data_columns = list(df.columns) + FEATURE_COLUMNS
    log_columns = ['sample_id', 'status']

    # 初始化CSV文件（写入表头）
    if not resume_mode:
        # 初始化数据文件表头（基于原始列和GSE特征列）
        pd.DataFrame(columns=data_columns).to_csv(OUTPUT_FILE_PATH, index=False, encoding='utf-8')
        
        # 初始化日志文件表头
        pd.DataFrame(columns=log_columns).to_csv(PROGRESS_LOG_PATH, index=False, encoding='utf-8')
        logging.info(f"已初始化CSV文件: {OUTPUT_FILE_PATH} 和 {PROGRESS_LOG_PATH}")
    
    # 自动检查断点续传
    processed_samples = set()
    if resume_mode:
        try:
            log_df = pd.read_csv(PROGRESS_LOG_PATH, encoding = "utf-8")
            processed_samples = set(log_df[log_df['status'] >= 1]['sample_id'].tolist())
            logging.info(f"检测到日志文件，自动从上次中断处继续，已成功处理 {len(processed_samples)} 个样本")
        except Exception as e:
            logging.warning(f"读取日志文件失败: {e}，将从头开始处理")
            resume_mode = False
    
    # =============================================================================================
    """在循环前先过滤数据: 只保留2017-2024年的有效数据"""
    df_subset = df.copy()
    def is_valid_year(year):
        """检查年份是否有效（2017-2024）"""
        if pd.isna(year) or year == 'Unknown':
            return False
        try:
            year_int = int(year)
            return 2017 <= year_int <= 2024
        except (ValueError, TypeError):
            return False
    # 应用过滤
    df_subset['_valid_year'] = df_subset['year'].apply(is_valid_year)
    df_subset = df_subset[df_subset['_valid_year']].copy()
    df_subset.drop(columns=['_valid_year'], inplace=True)
    # =============================================================================================
    
    # =============================================================================================
    """创建任务列表"""
    # 过滤掉已处理的样本
    if resume_mode:
        df_to_process = df_subset[~df_subset['sample_id'].isin(processed_samples)].copy()
        logging.info(f"过滤已处理样本: {len(df_subset)} -> {len(df_to_process)}")
    else:
        df_to_process = df_subset.copy()
        logging.info(f"未检测到日志文件，从头开始处理")
    
    if len(df_to_process) == 0:
        logging.info("所有样本已处理完成，退出程序")
        return None
    
    # 确保 year 列是整型
    df_to_process['year'] = df_to_process['year'].astype(int)

    rows_to_process = df_to_process.to_dict('records')
    logging.info(f"待处理样本数: {len(rows_to_process)}，按单点并行处理")
    # =============================================================================================
    
    # =============================================================================================
    """单点并行处理（直接写入CSV）"""
    logging.info(f"使用单点并行处理模式 ({WORKERS} 个工作线程)")
    bound_worker = partial(
        process_row,
        output_file=OUTPUT_FILE_PATH,
        log_file=PROGRESS_LOG_PATH,
        data_columns=data_columns,
        log_columns=log_columns,
    )
    with Pool(processes=WORKERS) as pool:
        list(pool.imap_unordered(bound_worker, rows_to_process))
    
    logging.info(f"✓ 所有样本处理完成")
    # =============================================================================================


if __name__ == '__main__':
    """初始化 GEE"""
    geemap.set_proxy(port=7890)
    ee.Authenticate()
    try:
        ee.Initialize(project='mygee-459107')
        logging.info("GEE initialized successfully")
    except Exception as e:
        logging.error(f"GEE Initialization failed: {e}")
        exit(1)
    
    
    """主程序"""
    try:
        logging.info("开始处理GSE数据")
        main()
        logging.info("✓ 所有数据已写入完成")
    except Exception as e:
        logging.error(f"处理数据时出错: {e}")
        exit(1)

