"""获取负样本观测记录"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import os, time, random, logging, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from pygbif import occurrences
import requests
from tenacity import retry, stop_after_attempt, wait_fixed
from fake_useragent import UserAgent


# =================================================================================================
# 使用本地代理
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'

# 配置参数
MAX_WORKERS = 3
WAIT = 0
BATCH_SIZE = 300
PROJECT_ROOT = Path(__file__).resolve().parent.parent
GEOLOCATIONS_DIR = PROJECT_ROOT / "data" / "Geolocations"
FETCH_RETRY = 3

Path(GEOLOCATIONS_DIR).mkdir(parents=True, exist_ok=True)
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


def load_fetched_progress():
    """加载进度"""
    progress_fetch = f'{GEOLOCATIONS_DIR}/negative_progress_fetch.csv'
    if not Path(progress_fetch).exists():
        return set()
    df_progress_fetch = pd.read_csv(progress_fetch, keep_default_na=False, encoding='utf-8')
    if len(df_progress_fetch) == 0:
        return set()
    return set(zip(df_progress_fetch['specie_key'], df_progress_fetch['code']))


@retry(stop=stop_after_attempt(FETCH_RETRY), wait=wait_fixed(0.1))
def fetch_occurrences_page(specie_key, code, offset):
    """获取单页数据"""
    result = occurrences.search(
        taxonKey=specie_key,
        hasCoordinate=True,
        basisOfRecord="HUMAN_OBSERVATION",
        year="2017,2025",
        hasGeospatialIssue=False,
        occurrenceStatus="present",
        limit=BATCH_SIZE,
        country=code,
        offset=offset,
        proxies=None,
        timeout=30,
        headers={'User-Agent': UA.random}
    )
    if result is None or 'results' not in result:
        raise ValueError(f"Invalid API response for specie_key={specie_key}, offset={offset}")
    return result


@retry(stop=stop_after_attempt(FETCH_RETRY), wait=wait_fixed(0.1))
def get_dataset_info(dataset_key):
    """获取数据集信息"""
    url = f"https://api.gbif.org/v1/dataset/{dataset_key}"
    response = requests.get(url, headers={'User-Agent': UA.random}, timeout=30)
    response.raise_for_status()
    return response.json()


def process_species(specie_key, code, output_file_path, progress_file):
    """处理单个物种：获取观测记录并保存"""

    # time.sleep(random.uniform(6.0, 12.0))
    if not pd.notna(specie_key):
        logger.warning(f"Invalid species key: {specie_key}")
        return
    
    try:
        # 分页获取所有数据
        all_results = []
        offset = 0
        while offset <= 100000:
            _start_time = time.monotonic()
            data = fetch_occurrences_page(specie_key, code, offset)
            results = data['results']
            all_results.extend(results)
            offset += BATCH_SIZE
            
            if len(results) < BATCH_SIZE:
                break

            logger.info(f"Fetched {len(results)} occurrences for species {specie_key} in {code} in offset: {offset}")
            
            _elapsed_time = time.monotonic() - _start_time
            if _elapsed_time < WAIT:
                time.sleep(WAIT - _elapsed_time)
        
        if not all_results:
            logger.info(f"No data for species {specie_key} in {code}")
            with CSV_LOCK:
                with open(progress_file, 'a', encoding='utf-8') as f:
                    f.write(f"{specie_key},{code}\n")
            return
        
        # 筛选记录
        dataset_keys = set()
        valid_results = []
        for result in all_results:
            # 筛选有坐标的记录
            if 'decimalLatitude' in result and 'decimalLongitude' in result:
                # 筛选坐标不确定性 coordinateUncertaintyInMeters < 30 的记录
                uncertainty = result.get('coordinateUncertaintyInMeters')
                if uncertainty is not None and uncertainty >= 30:
                    continue
                
                if 'datasetKey' in result:
                    dataset_keys.add(result['datasetKey'])
                valid_results.append(result)
        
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
        
        # 去重并构建数据（按物种键+坐标+年份+数据源去重）
        seen_records = set()
        records = []
        for result in valid_results:
            # 坐标
            lat = result['decimalLatitude']
            lon = result['decimalLongitude']
            # 数据源
            dataset_title = (dataset_info_cache.get(result.get('datasetKey')) or {}).get('title', 'Unknown')
            # 年份
            event_date = result.get('eventDate', None)
            if event_date and '-' in str(event_date):
                event_year = str(event_date).split("-")[0]
            else:
                event_year = 'Unknown'

            # 使用 物种键+坐标+年份 作为去重键
            record_key = (specie_key, lat, lon, event_year)
            
            if record_key not in seen_records:
                seen_records.add(record_key)
                records.append({
                    'speciesKey': specie_key,
                    'latitude': lat,
                    'longitude': lon,
                    'location': result.get('country', 'Unknown'),
                    'year': event_year,
                    'source': dataset_title,
                    'coordinateUncertaintyInMeters': result.get('coordinateUncertaintyInMeters', None),
                    'individualCount': result.get('individualCount', None),
                    'phylum': result.get('phylum', 'Unknown'),
                    'class': result.get('class', 'Unknown'),
                    'order': result.get('order', 'Unknown'),
                    'family': result.get('family', 'Unknown'),
                    'genus': result.get('genus', 'Unknown'),
                    'species': result.get('species', 'Unknown')
                })
        
        # 保存数据和进度（原子操作，避免数据写入后进度未记录导致重复）
        with CSV_LOCK:
            # 先写入数据（如果有）
            if records:
                df = pd.DataFrame(records)
                file_exists = Path(output_file_path).exists()
                df.to_csv(output_file_path, mode='a', header=not file_exists, index=False)
            
            # 再写入进度（必须在同一个锁内，确保原子性）
            with open(progress_file, 'a', encoding='utf-8') as f:
                f.write(f"{specie_key},{code}\n")
        
        # 日志输出（在锁外，减少锁持有时间）
        if records:
            logger.info(f"Got {len(records)} records for species {specie_key} in {code}")
    
    except Exception as e:
        logger.error(f"Error for species {specie_key}: {e}")


def main():
    """根据物种-国家组合获取观测记录"""
    # 读取step1进度文件
    progress_search = f'{GEOLOCATIONS_DIR}/negative_progress_search.csv'
    if not Path(progress_search).exists():
        logger.error(f"Progress file not found: {progress_search}")
        logger.error("Please run step1 first")
        return None
    
    df_step1 = pd.read_csv(progress_search, keep_default_na=False, encoding='utf-8')
    df_with_data = df_step1[df_step1['has_data'] == 1]
    logger.info(f"Found {len(df_with_data)} species-country records with data")
    
    if len(df_with_data) == 0:
        logger.warning("No data found in step1 `progress_search.csv` file")
        return None
    
    # 加载上次查找的进度
    progress_fetched = f'{GEOLOCATIONS_DIR}/negative_progress_fetch.csv'
    if not Path(progress_fetched).exists():
        with open(progress_fetched, 'w', encoding='utf-8') as f:
            f.write("specie_key,code\n")
        processed_set = set()
    else:
        processed_set = load_fetched_progress()
        logger.info(f"Already processed: {len(processed_set)} combinations")
    
    output_file_path = f'{GEOLOCATIONS_DIR}/negative_geolocations.csv'

    # =============================================================================================
    # 并发处理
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

    start_time = time.monotonic()
    completed_count = 0
    total_tasks = len(tasks)
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(process_species, specie_key, code, output_file_path, progress_fetched)
            for specie_key, code in tasks
        ]
        
        for future in as_completed(futures):
            try:
                future.result()
                completed_count += 1
                
                if completed_count % 500 == 0 or completed_count == total_tasks:
                    elapsed = time.monotonic() - start_time
                    avg = elapsed / completed_count
                    remaining = avg * (total_tasks - completed_count)
                    logger.info(
                        f"\nProgress: {completed_count}/{total_tasks} ({completed_count/total_tasks*100:.1f}%) | "
                        f"Elapsed: {elapsed:.1f}s | Avg: {avg:.2f}s | Remaining: {remaining:.1f}s\n"
                    )
            except Exception as e:
                logger.error(f"Task failed: {e}")
                completed_count += 1
    
    total_time = time.monotonic() - start_time
    if completed_count > 0:
        avg_time = total_time / completed_count
        logger.info(
            f"\nCompleted {completed_count}/{total_tasks} tasks in {total_time:.1f}s ({total_time/60:.1f} min) | "
            f"Avg: {avg_time:.2f}s/task"
        )
    else:
        logger.info(f"\nNo tasks completed in {total_time:.1f}s ({total_time/60:.1f} min)")
    # =============================================================================================


if __name__ == "__main__":
    main()