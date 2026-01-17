import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))


import time
import logging
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import pandas as pd
from pygbif import occurrences
import requests
from tenacity import retry, stop_after_attempt, wait_fixed
from fake_useragent import UserAgent


# =================================================================================================
# 配置参数
# GBIF凭证 (请填写你的GBIF账户信息)
GBIF_USER = 'your_username'
GBIF_PASSWORD = 'your_password'
GBIF_EMAIL = 'your_email@example.com'

MAX_WORKERS = 3  # 下载API有速率限制，不宜过高
MAX_CONCURRENT_DOWNLOADS = 3  # 同时进行的下载任务数
DOWNLOAD_CHECK_INTERVAL = 60  # 检查下载状态的间隔（秒）
DOWNLOAD_RETRY = 3  # 下载失败重试次数
GEOLOCATIONS_DIR = "data/Geolocations"
DOWNLOAD_TEMP_DIR = "data/Geolocations/downloads_temp"

Path(GEOLOCATIONS_DIR).mkdir(parents=True, exist_ok=True)
Path(DOWNLOAD_TEMP_DIR).mkdir(parents=True, exist_ok=True)

CSV_LOCK = threading.Lock()
UA = UserAgent()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    force=True
)
logger = logging.getLogger(__name__)
# =================================================================================================


@retry(stop=stop_after_attempt(DOWNLOAD_RETRY), wait=wait_fixed(2))
def submit_download_request(specie_key: int, country_code: str) -> Optional[str]:
    """提交下载请求
    
    Args:
        specie_key: 物种键
        country_code: 国家代码
        
    Returns:
        str: 下载键(download key)，失败返回None
    """
    try:
        # 构建下载查询谓词
        predicate = {
            "type": "and",
            "predicates": [
                {"type": "equals", "key": "TAXON_KEY", "value": str(specie_key)},
                {"type": "equals", "key": "HAS_COORDINATE", "value": "true"},
                {"type": "equals", "key": "BASIS_OF_RECORD", "value": "HUMAN_OBSERVATION"},
                {"type": "equals", "key": "HAS_GEOSPATIAL_ISSUE", "value": "false"},
                {"type": "equals", "key": "OCCURRENCE_STATUS", "value": "PRESENT"},
                {"type": "equals", "key": "COUNTRY", "value": country_code},
                {"type": "greaterThanOrEquals", "key": "YEAR", "value": "2017"},
                {"type": "lessThanOrEquals", "key": "YEAR", "value": "2025"}
            ]
        }
        
        # 提交下载请求
        result = occurrences.download(
            predicate,
            user=GBIF_USER,
            pwd=GBIF_PASSWORD,
            email=GBIF_EMAIL
        )
        
        download_key = result[0] if isinstance(result, list) else result
        logger.info(f"Download submitted: {download_key} (species={specie_key}, country={country_code})")
        return download_key
    
    except Exception as e:
        logger.error(f"Failed to submit download for species {specie_key} in {country_code}: {e}")
        return None


def wait_for_download(download_key: str, specie_key: int, country_code: str, 
                      max_wait_time: int = 3600) -> Optional[str]:
    """等待下载完成
    
    Args:
        download_key: 下载键
        specie_key: 物种键
        country_code: 国家代码
        max_wait_time: 最大等待时间（秒），默认1小时
        
    Returns:
        str: 下载链接，失败返回None
    """
    start_time = time.time()
    
    while time.time() - start_time < max_wait_time:
        # 检查下载状态
        try:
            meta = occurrences.download_meta(download_key)
            status = meta.get('status', 'UNKNOWN')
            download_link = meta.get('downloadLink', None) if status == 'SUCCEEDED' else None
        except Exception as e:
            logger.error(f"Failed to check status for {download_key}: {e}")
            status, download_link = 'ERROR', None
        
        if status == 'SUCCEEDED':
            logger.info(f"Download completed: {download_key} (species={specie_key}, country={country_code})")
            return download_link
        
        elif status in ['FAILED', 'KILLED', 'ERROR']:
            logger.error(f"Download failed: {download_key} (status={status})")
            return None
        
        else:
            logger.info(f"Download in progress: {download_key} (status={status})")
            time.sleep(DOWNLOAD_CHECK_INTERVAL)
    
    logger.error(f"Download timeout: {download_key} (waited {max_wait_time}s)")
    return None


@retry(stop=stop_after_attempt(DOWNLOAD_RETRY), wait=wait_fixed(2))
def download_file(url: str, output_path: str):
    """下载文件
    
    Args:
        url: 下载链接
        output_path: 保存路径
    """
    response = requests.get(url, headers={'User-Agent': UA.random}, timeout=300, stream=True)
    response.raise_for_status()
    
    with open(output_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)


@retry(stop=stop_after_attempt(DOWNLOAD_RETRY), wait=wait_fixed(0.1))
def get_dataset_info(dataset_key: str) -> dict:
    """获取数据集信息"""
    url = f"https://api.gbif.org/v1/dataset/{dataset_key}"
    response = requests.get(url, headers={'User-Agent': UA.random}, timeout=30)
    response.raise_for_status()
    return response.json()


def parse_dwca_file(zip_path: str, specie_key: int, country_code: str) -> List[dict]:
    """解析Darwin Core Archive文件
    
    Args:
        zip_path: ZIP文件路径
        specie_key: 物种键
        country_code: 国家代码
        
    Returns:
        list: 记录列表
    """
    records = []
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            # Darwin Core Archive通常包含occurrence.txt文件
            occurrence_file = None
            for name in z.namelist():
                if 'occurrence' in name.lower() and name.endswith('.txt'):
                    occurrence_file = name
                    break
            
            if not occurrence_file:
                logger.error(f"No occurrence file found in {zip_path}")
                return records
            
            # 读取occurrence.txt (TSV格式)
            with z.open(occurrence_file) as f:
                df = pd.read_csv(f, sep='\t', low_memory=False, keep_default_na=False, encoding='utf-8')
                
                # 筛选有效坐标的记录
                df = df[df['decimalLatitude'].notna() & df['decimalLongitude'].notna()]
                
                # 收集数据集键
                dataset_keys = set(df['datasetKey'].dropna().unique())
                
                # 并行获取数据集信息
                dataset_info_cache = {}
                if dataset_keys:
                    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                        def fetch_dataset_info_with_key(dk):
                            return (dk, get_dataset_info(dk))
                        
                        futures = {executor.submit(fetch_dataset_info_with_key, dk): dk for dk in dataset_keys}
                        for future in as_completed(futures):
                            try:
                                dataset_key, dataset_info = future.result()
                                dataset_info_cache[dataset_key] = dataset_info
                            except Exception as e:
                                dataset_key = futures[future]
                                logger.warning(f"Failed to get dataset info for {dataset_key}: {e}")
                
                # 提取参数（参考step2_fetch.py:138-169）
                seen_records = set()
                for _, row in df.iterrows():
                    # 坐标
                    lat = row.get('decimalLatitude')
                    lon = row.get('decimalLongitude')
                    
                    if pd.isna(lat) or pd.isna(lon):
                        continue
                    
                    # 数据源
                    dataset_key_val = row.get('datasetKey')
                    dataset_title = (dataset_info_cache.get(dataset_key_val) or {}).get('title', 'Unknown')
                    
                    # 年份
                    event_date = row.get('eventDate', None)
                    if event_date and '-' in str(event_date):
                        event_year = str(event_date).split("-")[0]
                    else:
                        event_year = row.get('year', 'Unknown')
                        if pd.isna(event_year):
                            event_year = 'Unknown'
                        else:
                            event_year = str(event_year)
                    
                    # 使用坐标+年份+数据源作为去重键
                    record_key = (lat, lon, event_year, dataset_title)
                    
                    if record_key not in seen_records:
                        seen_records.add(record_key)
                        records.append({
                            'speciesKey': specie_key,
                            'latitude': lat,
                            'longitude': lon,
                            'location': row.get('country', 'Unknown'),
                            'year': event_year,
                            'source': dataset_title,
                            'coordinateUncertaintyInMeters': row.get('coordinateUncertaintyInMeters', None),
                            'individualCount': row.get('individualCount', None),
                            'phylum': row.get('phylum', 'Unknown'),
                            'class': row.get('class', 'Unknown'),
                            'order': row.get('order', 'Unknown'),
                            'family': row.get('family', 'Unknown'),
                            'genus': row.get('genus', 'Unknown'),
                            'species': row.get('species', 'Unknown')
                        })
                
                logger.info(f"Parsed {len(records)} unique records from {occurrence_file}")
    
    except Exception as e:
        logger.error(f"Failed to parse DWCA file {zip_path}: {e}")
    
    return records


def process_download_task(specie_key: int, country_code: str, 
                         output_file_path: str, progress_file: str):
    """处理单个下载任务
    
    Args:
        specie_key: 物种键
        country_code: 国家代码
        output_file_path: 输出文件路径
        progress_file: 进度文件路径
    """
    try:
        # 1. 提交下载请求
        download_key = submit_download_request(specie_key, country_code)
        if not download_key:
            logger.error(f"Failed to submit download for species {specie_key} in {country_code}")
            return
        
        # 2. 等待下载完成
        download_link = wait_for_download(download_key, specie_key, country_code)
        if not download_link:
            logger.error(f"Download failed or timeout for species {specie_key} in {country_code}")
            # 记录进度（即使失败也记录，避免重复尝试）
            with CSV_LOCK:
                with open(progress_file, 'a', encoding='utf-8') as f:
                    f.write(f"{specie_key},{country_code}\n")
            return
        
        # 3. 下载文件
        temp_zip_path = f"{DOWNLOAD_TEMP_DIR}/{download_key}.zip"
        download_file(download_link, temp_zip_path)
        logger.info(f"Downloaded file: {temp_zip_path}")
        
        # 4. 解析DWCA文件
        records = parse_dwca_file(temp_zip_path, specie_key, country_code)
        
        # 5. 保存数据
        if records:
            df = pd.DataFrame(records)
            with CSV_LOCK:
                file_exists = Path(output_file_path).exists()
                df.to_csv(output_file_path, mode='a', header=not file_exists, index=False)
            logger.info(f"Saved {len(records)} records for species {specie_key} in {country_code}")
        else:
            logger.info(f"No valid records for species {specie_key} in {country_code}")
        
        # 6. 清理临时文件
        try:
            Path(temp_zip_path).unlink()
        except:
            pass
        
        # 7. 记录进度
        with CSV_LOCK:
            with open(progress_file, 'a', encoding='utf-8') as f:
                f.write(f"{specie_key},{country_code}\n")
    
    except Exception as e:
        logger.error(f"Error processing species {specie_key} in {country_code}: {e}")


def main():
    """根据物种-国家组合，使用occurrences.download()下载观测记录"""
    
    # 显示使用的GBIF账户信息
    logger.info(f"Using GBIF account: {GBIF_USER} ({GBIF_EMAIL})")
    
    # 读取step1进度文件
    progress_file = f'{GEOLOCATIONS_DIR}/progress.csv'
    if not Path(progress_file).exists():
        logger.error(f"Progress file not found: {progress_file}")
        logger.error("Please run step1_search.py first")
        return None
    
    df_step1 = pd.read_csv(progress_file, keep_default_na=False, encoding='utf-8')
    df_with_data = df_step1[df_step1['has_data'] == 1]
    logger.info(f"Found {len(df_with_data)} species-country records with data")
    
    if len(df_with_data) == 0:
        logger.warning("No data found in step1 progress file")
        return None
    
    # 加载下载进度
    progress_download = f'{GEOLOCATIONS_DIR}/progress_download.csv'
    if not Path(progress_download).exists():
        with open(progress_download, 'w', encoding='utf-8') as f:
            f.write("specie_key,code\n")
        processed_set = set()
    else:
        df_progress = pd.read_csv(progress_download, keep_default_na=False, encoding='utf-8')
        processed_set = set(zip(df_progress['specie_key'], df_progress['code'])) if len(df_progress) > 0 else set()
        logger.info(f"Already processed: {len(processed_set)} combinations")
    
    output_file_path = f'{GEOLOCATIONS_DIR}/geolocations_download.csv'
    
    # 准备待处理任务
    tasks = []
    for _, row in df_with_data.iterrows():
        specie_key = row['specie_key']
        code = row['code']
        if (specie_key, code) not in processed_set:
            tasks.append((specie_key, code))
    
    logger.info(f"Remaining tasks: {len(tasks)}")
    if len(tasks) == 0:
        logger.info("All tasks completed")
        return None
    
    # 串行或低并发处理（下载API有速率限制）
    start_time = time.monotonic()
    completed_count = 0
    total_tasks = len(tasks)
    
    logger.info(f"Starting downloads with max {MAX_CONCURRENT_DOWNLOADS} concurrent tasks")
    
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_DOWNLOADS) as executor:
        futures = [
            executor.submit(process_download_task, specie_key, code, output_file_path, progress_download)
            for specie_key, code in tasks
        ]
        
        for future in as_completed(futures):
            try:
                future.result()
                completed_count += 1
                
                if completed_count % 10 == 0 or completed_count == total_tasks:
                    elapsed = time.monotonic() - start_time
                    avg = elapsed / completed_count
                    remaining = avg * (total_tasks - completed_count)
                    logger.info(
                        f"Progress: {completed_count}/{total_tasks} ({completed_count/total_tasks*100:.1f}%) | "
                        f"Elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min) | Avg: {avg:.2f}s | "
                        f"Remaining: {remaining:.1f}s ({remaining/60:.1f} min)"
                    )
            except Exception as e:
                logger.error(f"Task failed: {e}")
                completed_count += 1
    
    total_time = time.monotonic() - start_time
    if completed_count > 0:
        avg_time = total_time / completed_count
        logger.info(
            f"Completed {completed_count}/{total_tasks} tasks in {total_time:.1f}s ({total_time/60:.1f} min) | "
            f"Avg: {avg_time:.2f}s/task"
        )
    else:
        logger.info(f"No tasks completed in {total_time:.1f}s ({total_time/60:.1f} min)")


if __name__ == "__main__":
    main()
