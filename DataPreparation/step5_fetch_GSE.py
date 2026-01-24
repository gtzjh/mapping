import logging, time
from pathlib import Path
from functools import partial
from multiprocessing.dummy import Pool
from threading import Lock

import pandas as pd
import geemap
import ee
from tenacity import retry, stop_after_attempt, wait_fixed


# =================================================================================================
"""
状态码说明 (status):
    0: 请求失败，发生错误（如网络错误、API错误等）
    1: 请求成功，成功提取到特征数据
    2: 请求成功，但该区域/时间无卫星影像数据
"""

"""并行工作线程数"""
WORKERS = 10

"""全局文件锁"""
DATA_LOCK = Lock()
LOG_LOCK = Lock()

"""配置日志"""
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
# =================================================================================================


@retry(
    stop=stop_after_attempt(3),
    wait=wait_fixed(1.0)
)
def _extract_features(lon, lat, year):
    """特征提取模块
    Extract embedding features for a single point.
    
    Args:
        lon: Longitude as float
        lat: Latitude as float
        year: Year as integer
        
    Returns:
        dict: Feature properties including all bands and status
              If error occurs, returns dict with status=0 and error_message
    """
    assert isinstance(lon, float), "`lon` must be a float"
    assert isinstance(lat, float), "`lat` must be a float"
    assert isinstance(year, int), "`year` must be an integer"
    
    try:
        point = ee.Geometry.Point([lon, lat])
        start_date = f"{year-1}-12-1"
        end_date = f"{year}-12-1"
        dataset = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
        image = dataset.filterDate(start_date, end_date).filterBounds(point).first()
        
        # 检查 image 是否为空（该区域/时间无数据）
        if image.getInfo() is None:
            return {
                'status': 2,  # 请求成功但无数据
                'error_message': f"无数据 (lon={lon}, lat={lat}, year={year}): 无卫星影像数据",
                'error_type': 'NoData'
            }
        
        # 使用 reduceRegion 进行单点精确采样
        properties = image.reduceRegion(
            reducer=ee.Reducer.first(),
            geometry=point,
            scale=10,
            bestEffort=False  # 确保不会因为计算资源不足而降低提取的分辨率
        ).getInfo()

        # 添加状态标识
        properties['status'] = 1
        
        return properties
    
    except Exception as e:
        error_msg = f"错误 (lon={lon}, lat={lat}, year={year}): {type(e).__name__} - {str(e)}"
        return {
            'status': 0,
            'error_message': error_msg,
            'error_type': type(e).__name__
        }


def worker(row_dict, output_file, log_file):
    """
    工作线程函数，处理单个样本点的特征提取并直接写入CSV
    
    Args:
        row_dict: dict - 包含原始geolocations.csv中的所有字段（包括sample_id, year等）
        output_file: Path - 输出CSV文件路径
        log_file: Path - 处理日志文件路径
    """
    worker_start = time.monotonic()
    
    # 获取基本信息
    sample_id = row_dict['sample_id']
    year = row_dict['year']
    lon = row_dict['longitude']
    lat = row_dict['latitude']
    
    # 提取特征
    try:
        gse_features = _extract_features(lon, lat, year)
    except Exception as e:
        gse_features = {
            'status': 0,
            'error_message': f"Worker异常: {type(e).__name__} - {str(e)}",
            'error_type': type(e).__name__
        }
    
    # 获取状态码
    status = gse_features.get('status', 0)
    
    # 日志记录
    # 只有 status=1（成功提取到特征数据）时才写入数据文件
    if status == 1:
        logging.info(f"sample_id = {sample_id}, 提取成功")
        result = row_dict.copy()
        result.update(gse_features)
        result.pop('status', None)  # 移除 status 字段
        with DATA_LOCK:
            pd.DataFrame([result]).to_csv(output_file, mode='a', header=False, index=False, encoding='utf-8')
    elif status == 2:
        logging.warning(f"sample_id = {sample_id}, 请求成功但无数据: {gse_features.get('error_message', '')}")
    else:
        logging.warning(f"sample_id = {sample_id}, 请求错误: {gse_features.get('error_message', '未知错误')}")
    
    # 写入日志到CSV（使用日志锁）
    with LOG_LOCK:
        pd.DataFrame([{"sample_id": sample_id, "status": status}]).to_csv(
            log_file, mode='a', header=False, index=False, encoding='utf-8'
        )
    
    # 限制API调用频率
    elapsed = time.monotonic() - worker_start
    if elapsed < 1.1:
        time.sleep(1.1 - elapsed)


def main():
    input_file = Path("data/Geolocations/negative_geolocations.csv")  # 输入文件路径（仅支持.csv格式）
    output_file = Path("data/GSE/negative_data.csv")                  # 输出CSV文件路径
    log_file = Path(".logs/step5_fetch_GSE_negative_progress.csv")             # 处理日志文件路径
    
    # 读取数据
    df = pd.read_csv(input_file, encoding="utf-8")
    
    # 如果没有 sample_id 列，自动生成
    if 'sample_id' not in df.columns:
        df['sample_id'] = range(len(df))
        logging.info(f"自动生成 sample_id 列: 0 到 {len(df)-1}")
    
    # 创建输出目录
    output_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 自动检测是否需要恢复：如果日志文件存在且有效，则进入恢复模式
    resume_mode = log_file.exists() and log_file.stat().st_size > 0
    
    # 初始化CSV文件（写入表头）
    if not resume_mode:
        # 初始化数据文件表头（基于原始列和GSE特征列）
        data_columns = list(df.columns) + [f'A{i:02d}' for i in range(64)]
        pd.DataFrame(columns=data_columns).to_csv(output_file, index=False, encoding='utf-8')
        
        # 初始化日志文件表头
        log_columns = ['sample_id', 'status']
        pd.DataFrame(columns=log_columns).to_csv(log_file, index=False, encoding='utf-8')
        logging.info(f"已初始化CSV文件: {output_file} 和 {log_file}")
    
    # 自动检查断点续传
    processed_samples = set()
    if resume_mode:
        try:
            log_df = pd.read_csv(log_file, encoding = "utf-8")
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

    # 构建任务列表
    tasks = df_to_process.to_dict('records')
    logging.info(f"待处理样本数: {len(tasks)}")
    # =============================================================================================
    
    # =============================================================================================
    """多线程处理（直接写入CSV）"""
    logging.info(f"使用多线程模式 ({WORKERS} 个工作线程)")
    bound_worker = partial(worker, output_file=output_file, log_file=log_file)
    with Pool(processes=WORKERS) as p:
        # 使用map而不是imap_unordered，确保所有任务完成
        # worker函数内部已经直接写入CSV，无需消费返回值
        list(p.imap_unordered(bound_worker, tasks))
    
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
        logging.info(f"✓ 所有数据已批量写入完成")
    except Exception as e:
        logging.error(f"处理数据时出错: {e}")
        exit(1)

