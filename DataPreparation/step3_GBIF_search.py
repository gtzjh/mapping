"""
查询所有目标物种的speciesKey
所有结果保存到同一个进度文件

使用小象代理，选择 30并发/s，大约3天内可以爬完
一定要在读取的csv的时候设置 `, keep_default_na=False, encoding='utf-8'`，否则 NA 会被当成空值
"""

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
MAX_WORKERS = 10                                  # 线程池最大工作线程数，使用代理时可以设置较大值
USE_PROXY = False                                   # 是否使用代理
FETCH_RETRY = 6                                    # 获取观测记录的重试次数：最好在3以上，不建议超过5
WAIT = 0.1                                         # 不使用代理时的间隔时间，只有在MAX_WORKERS=1时生效

ISO_CODE_PATH = "data/ISO_3166-1_alpha-2.csv"      # ISO国家代码文件
DF_PATH = "data/list_species.csv"                  # 加载所有物种数据库 CSV 文件
ALLERGEN_PATH = "data/allergen_data_explicit.csv"  # 过敏原物种数据库 CSV 文件
PROGRESS_FILE = ".logs/step3_progress_search.csv"  # 进度文件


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
    """生成所有需要查询的物种-国家组合（过敏属下全部 speciesKey）。
    
    通过 allergen_data_explicit.csv 确定致敏物种（EXPLICIT=1），
    提取这些致敏物种对应的属名，再从 list_species.csv 中筛选该属下的全部 speciesKey，
    与 ISO 国家代码列表生成笛卡尔积，
    用于后续批量查询 GBIF 数据库中每个物种在各个国家的观测记录。
    
    Returns:
        list of tuple: 元组列表，每个元组包含 (species_key, country_code)。
            - species_key (int): GBIF物种键值
            - country_code (str): ISO 3166-1 alpha-2国家代码
    
    Example:
        >>> queries = get_queries()
        >>> print(len(queries))
        5000
    """
    # 读取过敏原数据，筛选 EXPLICIT=1 的致敏物种并提取其属名（species_name 首词）
    allergen_df = pd.read_csv(ALLERGEN_PATH, encoding="utf-8", keep_default_na=False)
    allergenic_species_df = allergen_df.loc[allergen_df["EXPLICIT"] == 1, ["species_name"]].copy()
    allergenic_species_df["genus"] = allergenic_species_df["species_name"].str.split().str[0]
    allergenic_genera = set(allergenic_species_df["genus"].dropna().tolist())
    logger.info(f"Allergenic genera selected: {len(allergenic_genera)}")

    # 从 list_species.csv 中筛选上述属名下的全部 speciesKey
    all_species_df = pd.read_csv(DF_PATH, encoding="utf-8", keep_default_na=False)
    selected_species_keys = set(
        all_species_df.loc[all_species_df["genus"].isin(allergenic_genera), "speciesKey"].dropna().tolist()
    )
    logger.info(f"SpeciesKeys under allergenic genera: {len(selected_species_keys)}")

    # 加载国家或地区代码
    code_list = pd.read_csv(ISO_CODE_PATH, encoding='utf-8', keep_default_na=False)['Code'].tolist()

    # 使用 itertools.product 创建物种和国家代码的笛卡尔积，每个组合保存为元组
    # 转换为 set 再转回 list 确保完全去重
    combined_data = list(set(product(selected_species_keys, code_list)))

    return combined_data


def load_fetched_progress():
    """从进度文件加载已完成的查询记录。
    
    读取进度文件并提取已处理的物种-国家组合，
    返回集合用于快速判断某个组合是否已被处理，避免重复请求。
    
    Returns:
        set of tuple: 已处理的 (specie_key, country_code) 组合集合。
            使用 zip() 向量化提取，性能优于 iterrows()。
    
    Note:
        要求进度文件必须存在且包含 'specie_key' 和 'code' 列。
    """
    progress_file = PROGRESS_FILE
    df_progress = pd.read_csv(progress_file, encoding='utf-8', keep_default_na=False)
    
    # 使用 zip() 向量化提取，比 iterrows() 快数十倍    
    return set(zip(df_progress['specie_key'], df_progress['code']))


@retry(
    stop=stop_after_attempt(FETCH_RETRY),
    wait=wait_fixed(0.2)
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

    # 简化逻辑：直接返回是否有数据
    return len(data.get('results', [])) > 0


def save_progress(progress_file, specie_key, country_code, has_data):
    """保存进度到 PROGRESS_FILE文件（使用内存缓存防止重复写入）
    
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
        
        # 保存进度：将结果写入到 PROGRESS_FILE中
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
    progress_file = PROGRESS_FILE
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
