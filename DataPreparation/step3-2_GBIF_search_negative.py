"""查询负样本"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import logging
import threading
import time
from itertools import product
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from pygbif import occurrences
from tenacity import retry, stop_after_attempt, wait_fixed
from fake_useragent import UserAgent

from utils.Proxy import get_proxies


# =================================================================================================
MAX_WORKERS = 100                              # 线程池最大工作线程数，使用代理时可以设置较大值
WAIT = 0.1  # 不使用代理时每次执行fetch_occurrences_page()后距离下一次执行需要间隔的最小时间，只有在MAX_WORKERS=1时生效
ISO_CODE_PATH = "data/ISO_3166-1_alpha-2.csv"  # ISO国家代码文件
DF_PATH = "data/list_species.csv"  # 加载物种数据库 CSV 文件
GEOLOCATIONS_DIR = "data/Geolocations"         # 地理位置数据目录
USE_PROXY = False                              # 是否使用代理
FETCH_RETRY = 6                                # 获取观测记录的重试次数：最好在3以上，不建议超过5

"""创建存储目录"""
Path(GEOLOCATIONS_DIR).mkdir(parents=True, exist_ok=True)

"""使用代理的时候不需要等待"""
if USE_PROXY:
    WAIT = 0

"""配置 logging 输出到控制台"""
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    force=True
)
logger = logging.getLogger(__name__)

"""伪请求头"""
UA = UserAgent()

"""线程锁和进度缓存"""
CSV_LOCK = threading.Lock()
PROGRESS_CACHE = set()  # 用于缓存已写入的记录，避免重复
# =================================================================================================


def get_queries():
    """生成所有需要查询的物种-国家组合。
    
    通过加载所有物种清单，筛选出与【致敏物种】同属但非致敏的物种，再与ISO国家代码列表生成笛卡尔积，
    用于后续批量查询GBIF数据库中每个物种在各个国家的观测记录。
    """
    # 加载【所有物种】数据（包含genusKey）
    all_species_df = pd.read_csv(DF_PATH, encoding="utf-8")

    # 加载【致敏物种】数据
    allergenic_species_df = pd.read_csv("data/allergen_data_speciesKey.csv", encoding="utf-8")
    
    # 获取【致敏物种】的speciesKey集合
    allergenic_species_set = set(allergenic_species_df["speciesKey"].tolist())
    
    # 获取【致敏物种】的genusKey集合
    allergenic_genus_set = set(allergenic_species_df["genusKey"].tolist())

    # 筛选出与【致敏物种】【同属】的所有物种
    same_genus_df = all_species_df[all_species_df["genusKey"].isin(allergenic_genus_set)]
    
    # 从同属物种中排除【致敏物种】，得到负样本
    negative_species_list = [
        species_key for species_key in same_genus_df["speciesKey"].tolist()
        if species_key not in allergenic_species_set
    ]

    # 加载国家或地区代码
    country_code_list = pd.read_csv(ISO_CODE_PATH, encoding='utf-8', keep_default_na=False)['Code'].tolist()

    # 使用 itertools.product 创建物种和国家代码的笛卡尔积，每个组合保存为元组
    # 转换为 set 再转回 list 确保完全去重
    query_data = list(set(product(negative_species_list, country_code_list)))

    return query_data


def load_fetched_progress():
    """从进度文件加载已完成的查询记录。
    
    读取 negative_progress_search.csv 文件并提取已处理的物种-国家组合，
    返回集合用于快速判断某个组合是否已被处理，避免重复请求。
    
    Returns:
        set of tuple: 已处理的 (specie_key, country_code) 组合集合。
            使用 zip() 向量化提取，性能优于 iterrows()。
    
    Note:
        要求 negative_progress_search.csv 文件必须存在且包含 'specie_key' 和 'code' 列。
    """
    progress_file = f'{GEOLOCATIONS_DIR}/negative_progress_search.csv'
    df_progress = pd.read_csv(progress_file, encoding='utf-8', keep_default_na=False)
    
    # 使用 zip() 向量化提取，比 iterrows() 快数十倍    
    return set(zip(df_progress['specie_key'], df_progress['code']))


@retry(
    stop=stop_after_attempt(FETCH_RETRY),
    wait=wait_fixed(1)
)
def search_occurrences(species_key, country_code):
    """检查指定物种在指定国家是否存在观测记录。
    
    向GBIF API发起搜索请求，仅获取第一页数据（不翻页），
    用于快速判断该物种-国家组合是否存在有效的观测记录。
    
    Args:
        species_key (int): GBIF物种分类键值。
        country_code (str): ISO 3166-1 alpha-2国家代码（如'US', 'CN'）。
    
    Returns:
        bool: 如果存在观测记录返回 True，否则返回 False。
    
    Note:
        - 使用 @retry 装饰器自动重试，最多重试 FETCH_RETRY 次
        - 查询条件：2017-2025年、有坐标、人类观测、无地理问题
        - 根据 USE_PROXY 设置决定是否使用代理
    
    Raises:
        requests.exceptions.RequestException: 网络请求失败（重试次数耗尽后）
    """
    data = occurrences.search(
        taxonKey=species_key,
        hasCoordinate=True,
        basisOfRecord="HUMAN_OBSERVATION",
        year="2017,2025",
        hasGeospatialIssue=False,
        occurrenceStatus="present",
        limit=300,
        country=country_code,
        offset=0,
        proxies=get_proxies() if USE_PROXY else None,
        timeout=30,
        headers={'User-Agent': UA.random}
    )

    # 直接返回是否有数据
    return len(data.get('results', [])) > 0


def save_progress(progress_file, specie_key, country_code, has_data):
    """保存进度到negative_progress_search.csv文件（使用内存缓存防止重复写入）
    
    Args:
        progress_file: 进度文件路径
        specie_key: 物种键
        country_code: 国家代码
        has_data: 是否有数据 (True/False)
    """
    global PROGRESS_CACHE
    
    # 将布尔值转换为 1 或 0
    has_data_value = 1 if has_data else 0
    
    # 使用线程锁确保并发安全
    with CSV_LOCK:
        # 检查缓存中是否已存在，避免重复写入
        key = (specie_key, country_code)
        if key not in PROGRESS_CACHE:
            # 写入文件
            with open(progress_file, 'a', encoding='utf-8') as f:
                f.write(f"{specie_key},{country_code},{has_data_value}\n")
            # 更新缓存
            PROGRESS_CACHE.add(key)


def process_query(specie_key, country_code, progress_file):
    """处理单个查询任务
    
    Args:
        specie_key: 物种键
        country_code: 国家代码
        progress_file: 进度文件路径
    
    Returns:
        tuple: (specie_key, country_code, success, error_message)
    """
    try:
        # 发起请求查看是否有数据
        has_data = search_occurrences(specie_key, country_code)
        
        # 保存进度：将结果写入到negative_progress_search.csv中
        save_progress(progress_file, specie_key, country_code, has_data)
        
        # 写入到日志中
        logger.info(f"Species key: {specie_key} in {country_code} has data: {has_data}")
        
        # 如果需要等待（不使用代理且MAX_WORKERS=1时），则等待
        if WAIT > 0 and MAX_WORKERS == 1:
            time.sleep(WAIT)
        
        return (specie_key, country_code, True, None)
        
    except Exception as e:
        # 捕获所有异常，记录日志但继续处理下一个
        logger.error(f"Failed to fetch species key {specie_key} in {country_code}: {e}")
        return (specie_key, country_code, False, str(e)) 


def main():
    global PROGRESS_CACHE
    
    # 加载需要请求的参数组合
    list_queries = get_queries()
    logger.info(f"Total queries: {len(list_queries)}")
    
    # 加载进度
    progress_file = f'{GEOLOCATIONS_DIR}/negative_progress_search.csv'
    if not Path(progress_file).exists():
        # 不存在进度文件则新建
        with open(progress_file, 'w') as f:
            f.write("specie_key,code,has_data\n")
        set_progress = set()
    else: 
        # 存在进度文件则加载
        set_progress = load_fetched_progress()
        logger.info(f"Already fetched: {len(set_progress)}")
    
    # 初始化进度缓存，防止重复写入
    PROGRESS_CACHE = set_progress.copy()
    
    # 筛选未处理的参数组合：使用集合运算直接剔除已完成的记录
    list_queries = list(set(list_queries) - set_progress)
    logger.info(f"Remaining: {len(list_queries)}")

    # 使用多线程遍历所有参数组合
    success_count = 0
    failed_count = 0
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交所有任务
        future_to_query = {
            executor.submit(process_query, specie_key, country_code, progress_file): (specie_key, country_code)
            for specie_key, country_code in list_queries
        }
        
        # 处理完成的任务
        for future in as_completed(future_to_query):
            specie_key, country_code = future_to_query[future]
            try:
                _, _, success, _ = future.result()
                if success:
                    success_count += 1
                else:
                    failed_count += 1
            except Exception as e:
                logger.error(f"Unexpected error processing {specie_key} in {country_code}: {e}")
                failed_count += 1
    
    logger.info(f"All queries completed. Success: {success_count}, Failed: {failed_count}")
    return None


if __name__ == "__main__":
    main()

