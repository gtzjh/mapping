"""
查询全量候选物种在欧洲各国的 GBIF 观测记录是否存在
所有结果保存到同一个进度文件

工作流程：
  1. 从 candidate_species.parquet 中读取全部候选物种的 speciesKey
  2. 从 ISO_3166-1_alpha-2.csv 中筛选 North America 和 Europe 的国家代码
  3. 对 (speciesKey × 国家代码) 做笛卡尔积，生成所有查询任务
  4. 与进度文件 step3_progress_search.csv 做差集，跳过已完成的任务（支持断点续跑）
  5. 使用 ThreadPoolExecutor 多线程并发向 GBIF occurrences.search API 发起请求，
     查询条件：2017-2024 年、有坐标、人类观测、无地理问题、occurrenceStatus=present
  6. 每个 (speciesKey, 国家) 组合仅判断「有无记录」（has_data = 1/0），不翻页
  7. 结果通过线程锁追加写入进度文件，防止并发写入冲突和重复行
  8. 任务分批提交到线程池（每批 BATCH_SIZE 条），避免一次性创建百万 Future 对象爆内存

注意：
  1. 读取 CSV 时必须设置 keep_default_na=False, encoding='utf-8'，否则 NA 会被当成空值
"""

from pathlib import Path

import logging
import threading
import time
from itertools import product, islice
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from pygbif import occurrences
from tenacity import retry, stop_after_attempt, wait_fixed

from utils.Proxy import get_proxies


# =================================================================================================
YEARS = "2017,2024"   # 年份跨度
MAX_WORKERS = 400     # 线程池最大工作线程数，使用代理时可以设置较大值
BATCH_SIZE = 4000    # 每批提交到线程池的任务数，控制内存中 Future 对象的上限
USE_PROXY = True      # 是否使用代理
FETCH_RETRY = 5       # 获取观测记录的重试次数：最好在3以上，不建议超过5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / ".logs"
ISO_CODE_PATH = DATA_DIR / "ISO_3166-1_alpha-2.csv"      # ISO国家代码文件
DF_PATH = DATA_DIR / "candidate_species.parquet"         # 加载候选物种数据库 Parquet 文件
PROGRESS_FILE = LOG_DIR / "step3_progress_search.csv"    # 进度文件

# 配置 logging 输出到控制台
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    force=True
)
logger = logging.getLogger(__name__)

# 线程锁和进度缓存
CSV_LOCK = threading.Lock()
PROGRESS_CACHE = set()  # 用于缓存已写入的记录，避免重复
# =================================================================================================


def get_queries():
    """生成所有需要查询的物种-国家组合（全量物种 × 北美/欧洲）。
    
    从 candidate_species.parquet 中取全部 speciesKey，
    与 ISO 国家代码列表中 North America 和 Europe 的国家生成笛卡尔积，
    用于后续批量查询 GBIF 数据库中每个物种在各个国家的观测记录。
    
    Returns:
        list of tuple: 元组列表，每个元组包含 (species_key, country_code)。
            - species_key (int): GBIF物种键值
            - country_code (str): ISO 3166-1 alpha-2国家代码
    """
    all_species_df = pd.read_parquet(DF_PATH, columns=["speciesKey"])
    # dropna 后列可能被推断为 float64，显式转为 int 保持与进度文件类型一致
    selected_species_keys = set(all_species_df["speciesKey"].dropna().astype(int).tolist())
    logger.info(f"Total speciesKeys: {len(selected_species_keys)}")

    iso_df = pd.read_csv(ISO_CODE_PATH, encoding='utf-8', keep_default_na=False)
    code_list = iso_df.loc[
        iso_df['Continent'].isin(['Europe']),
        'Code'
    ].tolist()
    logger.info(f"Countries: {len(code_list)}")

    # selected_species_keys 是 set，code_list 来自唯一列，笛卡尔积结果本身无重复
    list_queries = list(product(selected_species_keys, code_list))

    '''
    # 保存到 csv 文件
    query_df = pd.DataFrame(list_queries, columns=["specie_key", "code"])
    query_df["has_data"] = 1
    query_df.to_csv(".logs/step3_progress_search_v2.csv", index=False, encoding="utf-8")
    '''

    return list_queries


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
    df_progress = pd.read_csv(PROGRESS_FILE, encoding='utf-8', keep_default_na=False)
    # 使用 zip() 向量化提取，比 iterrows() 快数十倍
    return set(zip(df_progress['specie_key'], df_progress['code']))


@retry(
    stop=stop_after_attempt(FETCH_RETRY),
    wait=wait_fixed(0.2)
)
def search_occurrences(species_key, country_code):
    """检查指定物种在指定国家是否存在观测记录。
    
    向GBIF API发起搜索请求，仅获取第一条数据（不翻页），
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
        year=YEARS,
        hasGeospatialIssue=False,
        occurrenceStatus="present",
        limit=10,
        country=country_code,
        offset=0,
        proxies=get_proxies() if USE_PROXY else None,
        timeout=30,
    )

    return len(data.get('results', [])) > 0


def save_progress(specie_key, country_code, has_data):
    """保存进度到 PROGRESS_FILE 文件（使用内存缓存防止重复写入）
    
    Args:
        specie_key: 物种键
        country_code: 国家代码
        has_data: 是否有数据 (True/False)
    """
    global PROGRESS_CACHE

    has_data_value = 1 if has_data else 0

    # 使用线程锁确保并发安全
    with CSV_LOCK:
        key = (specie_key, country_code)
        if key not in PROGRESS_CACHE:
            with open(PROGRESS_FILE, 'a', encoding='utf-8') as f:
                f.write(f"{specie_key},{country_code},{has_data_value}\n")
            PROGRESS_CACHE.add(key)


def process_query(specie_key, country_code):
    """处理单个查询任务
    
    Args:
        specie_key: 物种键
        country_code: 国家代码
    
    Returns:
        bool: 成功返回 True，失败返回 False
    """
    try:
        has_data = search_occurrences(specie_key, country_code)
        save_progress(specie_key, country_code, has_data)
        logger.info(f"Species key: {specie_key} in {country_code} has data: {has_data}")

        # 单线程且不使用代理时适当限速
        if not USE_PROXY and MAX_WORKERS == 1:
            time.sleep(0.1)

        return True

    except Exception as e:
        logger.error(f"Failed to fetch species key {specie_key} in {country_code}: {e}")
        return False


def main():
    global PROGRESS_CACHE
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    list_queries = get_queries()
    logger.info(f"Total queries: {len(list_queries)}")

    if not PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
            f.write("specie_key,code,has_data\n")
        set_progress = set()
    else:
        set_progress = load_fetched_progress()
        logger.info(f"Already fetched: {len(set_progress)}")

    PROGRESS_CACHE = set_progress.copy()

    list_queries = list(set(list_queries) - set_progress)
    logger.info(f"Remaining: {len(list_queries)}")

    success_count = 0
    failed_count = 0

    it = iter(list_queries)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        while True:
            batch = list(islice(it, BATCH_SIZE))
            if not batch:
                break

            future_to_query = {
                executor.submit(process_query, specie_key, country_code): (specie_key, country_code)
                for specie_key, country_code in batch
            }

            for future in as_completed(future_to_query):
                specie_key, country_code = future_to_query[future]
                try:
                    if future.result():
                        success_count += 1
                    else:
                        failed_count += 1
                except Exception as e:
                    logger.error(f"Unexpected error processing {specie_key} in {country_code}: {e}")
                    failed_count += 1

    logger.info(f"All queries completed. Success: {success_count}, Failed: {failed_count}")


if __name__ == "__main__":
    main()
