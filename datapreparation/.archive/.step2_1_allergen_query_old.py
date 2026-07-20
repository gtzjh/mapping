"""
用途：
  从 www.allergen.org 查询候选植物物种的致敏蛋白记录。
流程：
  1. 读取 sync/step1_3_combine_species/candidate_species.parquet 中的 species 列。
  2. 跳过进度文件中已经完成的物种。
  3. 并行请求 Allergen.org 搜索页、详情页及动态 isoallergen 详情，解析致敏蛋白字段。
  4. 增量写入 allergen_data.csv，并在成功处理物种后记录进度。
  5. 运行结束后按 allergen_name 去重。
参考文档：
  Allergen.org search.php、viewallergen.php 与 isodetails2.php 页面结构。
输入目录与命名：
  sync/step1_3_combine_species/candidate_species.parquet。
输出目录与命名：
  sync/step2_1_allergen_query/allergen_data.csv；
  sync/step2_1_allergen_query/step2_1_allergen_query_progress.csv；
  日志写入 sync/step2_1_allergen_query/step2_1_allergen_query.log。
需配置参数：
  MAX_WORKERS、USE_PROXY、CANDIDATE_SPECIES_PATH、ALLERGEN_OUTPUT_PATH。
重要说明：
  使用隧道代理更稳定；进度文件用于断点续传。
"""

import logging
import re
import time
import os
from pathlib import Path

import requests
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_fixed
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from fake_useragent import UserAgent

from utils.Proxy import get_proxies


# =================================================================================================
# 全局变量
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "sync"
OUTPUT_DIR = DATA_DIR / "step2_1_allergen_query"
LOG_DIR = OUTPUT_DIR
CANDIDATE_SPECIES_PATH = (
    DATA_DIR / "step1_3_combine_species" / "candidate_species.parquet"
)
ALLERGEN_OUTPUT_PATH = OUTPUT_DIR / "allergen_data.csv"

MAX_WORKERS = 10    # 最大并行线程数量
UA = UserAgent()    # 随机User-Agent
USE_PROXY = True   # 是否使用代理
PROGRESS_FILE = OUTPUT_DIR / "step2_1_allergen_query_progress.csv"

# 存储数据的dict
DATA_DICT = dict(
    {
        "allergen_name": None,
        "biochemical_name": None,
        "molecular_mass": None,
        "allergenicity": None,
        "allergenicity_reference": None,
        "route_of_allergen_exposure": None,
        "created": None,
        "last_updated": None,
        "url": None,
        "species_name": None,
    }
)
# =================================================================================================


# =================================================================================================
# 创建logger
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# 创建格式化器
formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
)

# 创建文件处理器（写入日志文件）
file_handler = logging.FileHandler(
    LOG_DIR / "step2_1_allergen_query.log", mode="a", encoding="utf-8"
)
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(formatter)

# 创建控制台处理器（输出到控制台）
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(formatter)

# 添加处理器到logger
logger.addHandler(file_handler)
logger.addHandler(console_handler)
# =================================================================================================


# =================================================================================================
@retry(stop=stop_after_attempt(10), wait=wait_fixed(3), reraise=True)
def _fetch_allergen_list(species_name):
    """获取致敏蛋白列表"""

    url = f"https://allergen.org/search.php?allergensource={species_name}"

    # 生成随机 User-Agent
    headers = {"User-Agent": UA.random}

    # 发送请求获取页面
    response = requests.get(
        url, timeout=60, headers=headers, proxies=get_proxies() if USE_PROXY else None
    )

    # 确保状态码为200
    if response.status_code != 200:
        raise Exception(f"Failed to fetch {url}, status code: {response.status_code}")

    # A one-result search is redirected directly to its allergen detail page.
    response_url = getattr(response, "url", "")
    if re.search(r"/viewallergen\.php\?aid=\d+(?:&|$)", response_url):
        return [response_url]

    # 解析HTML
    soup = BeautifulSoup(response.text, "html.parser")

    # 查找 "Search Results:" 文本并提取数字
    page_title = soup.find("p", class_="page_title")
    if not page_title:
        raise ValueError(f"Search results title not found in {url}")

    # 使用正则表达式提取数字
    match = re.search(r"Search Results:\s*(\d+)", page_title.text)
    if not match:
        raise ValueError(f"Search results count not found in {url}")

    results_count = int(match.group(1))

    # 如果搜索结果为0，返回None
    if results_count == 0:
        return None

    # 提取所有allergen链接
    allergen_links = []
    links = soup.find_all("a", href=re.compile(r"viewallergen\.php\?aid=\d+"))

    for link in links:
        href = link.get("href")
        # 如果是相对路径，转换为完整URL
        if href.startswith("viewallergen.php"):
            href = f"https://allergen.org/{href}"
        allergen_links.append(href)

    if not allergen_links:
        raise ValueError(
            f"Search reported {results_count} results but no allergen detail links were found in {url}"
        )

    return allergen_links


def get_allergen_list(species_name):
    """输入植物学名获取其致敏蛋白种类"""
    try:
        return _fetch_allergen_list(species_name)
    except Exception as e:
        logger.error(
            f"Failed to fetch allergen list after 6 retries for species: {species_name}, Error: {e}"
        )
        raise


# =================================================================================================


# =================================================================================================
@retry(stop=stop_after_attempt(6), wait=wait_fixed(6), reraise=True)
def _fetch_isoallergen_details(iso_id, headers):
    """请求动态加载的单个 isoallergen 详情片段。"""
    url = "https://allergen.org/isodetails2.php"
    response = requests.post(
        url,
        data={"IsoID": iso_id},
        timeout=60,
        headers=headers,
        proxies=get_proxies() if USE_PROXY else None,
    )

    if response.status_code != 200:
        raise Exception(
            f"Failed to fetch {url} for IsoID {iso_id}, status code: {response.status_code}"
        )

    return response.text


def _extract_isoallergen_fields(isoallergen_html):
    """提取 isoallergen 详情片段中的致敏性和暴露途径字段。"""
    soup = BeautifulSoup(isoallergen_html, "html.parser")
    allergenicity = None
    route_of_exposure = None

    for row in soup.find_all("tr"):
        th = row.find("th")
        td = row.find("td")
        if not th or not td:
            continue

        field_name = th.get_text(strip=True).rstrip(":")
        if field_name == "Allergenicity":
            allergenicity = td.get_text(" ", strip=True)
        elif field_name == "Route of allergen exposure":
            route_of_exposure = td.get_text(" ", strip=True)

    return allergenicity, route_of_exposure


def _merge_allergenicity_texts(allergenicity_texts):
    """按发现顺序合并非空且不重复的致敏性文本。"""
    unique_texts = []
    for text in allergenicity_texts:
        if text and text not in unique_texts:
            unique_texts.append(text)
    return "\n".join(unique_texts) if unique_texts else None


@retry(stop=stop_after_attempt(6), wait=wait_fixed(6), reraise=True)
def _fetch_protein_data(allergen_url, species_name):
    """内部函数：带重试机制的获取致敏蛋白信息"""

    # 生成随机 User-Agent
    headers = {"User-Agent": UA.random}

    # 发送请求获取页面
    response = requests.get(
        allergen_url,
        timeout=60,
        headers=headers,
        proxies=get_proxies() if USE_PROXY else None,
    )

    # 确保状态码为200
    if response.status_code != 200:
        raise Exception(
            f"Failed to fetch {allergen_url}, status code: {response.status_code}"
        )

    # 解析HTML
    soup = BeautifulSoup(response.text, "html.parser")

    # 初始化数据字典
    allergen_data = DATA_DICT.copy()
    allergen_data["url"] = allergen_url
    allergen_data["species_name"] = species_name

    # 找到表格
    table = soup.find("table")
    if not table:
        raise Exception(f"No table found in {allergen_url}")

    # 遍历表格的所有行
    rows = table.find_all("tr")
    for row in rows:
        th = row.find("th")
        td = row.find("td")

        if not th or not td:
            continue

        # 获取字段名（去除冒号和空格）
        field_name = th.get_text(strip=True).rstrip(":")

        # 根据字段名提取相应的数据
        if field_name == "Allergen name":
            name_span = td.find("span", class_="name")
            allergen_data["allergen_name"] = (
                name_span.get_text(strip=True) if name_span else td.get_text(strip=True)
            )

        elif field_name == "Biochemical name":
            allergen_data["biochemical_name"] = td.get_text(strip=True)

        elif field_name == "Molecular mass":
            allergen_data["molecular_mass"] = td.get_text(strip=True)

        elif field_name == "Allergenicity":
            allergen_data["allergenicity"] = td.get_text(strip=True)

        elif field_name == "Allergenicity reference":
            # 提取第一个PubMed链接
            link = td.find("a", href=re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/\d+"))
            if link:
                allergen_data["allergenicity_reference"] = link.get("href")
            else:
                allergen_data["allergenicity_reference"] = None

        elif field_name == "Route of allergen exposure":
            allergen_data["route_of_allergen_exposure"] = td.get_text(strip=True)

        elif field_name == "Created":
            allergen_data["created"] = td.get_text(strip=True)

        elif field_name == "Last Updated":
            allergen_data["last_updated"] = td.get_text(strip=True)

    allergenicity_texts = [allergen_data["allergenicity"]]
    isoallergen_routes = []
    isoallergen_table = soup.find("table", id="isotable")
    if isoallergen_table:
        for row in isoallergen_table.find_all("tr", id=True):
            iso_id = row.get("id")
            isoallergen_html = _fetch_isoallergen_details(iso_id, headers)
            isoallergenicity, isoallergen_route = _extract_isoallergen_fields(
                isoallergen_html
            )
            allergenicity_texts.append(isoallergenicity)
            if isoallergen_route:
                isoallergen_routes.append(isoallergen_route)

    allergen_data["allergenicity"] = _merge_allergenicity_texts(allergenicity_texts)
    if not allergen_data["route_of_allergen_exposure"] and isoallergen_routes:
        allergen_data["route_of_allergen_exposure"] = isoallergen_routes[0]

    return allergen_data


def get_protein(allergen_url, species_name):
    """获取每一种致敏蛋白的信息"""
    try:
        return _fetch_protein_data(allergen_url, species_name)
    except Exception as e:
        logger.error(
            f"Failed to fetch protein data after 6 retries for URL: {allergen_url}, Error: {e}"
        )
        raise


# =================================================================================================


# =================================================================================================
def process_species(species_name):
    """处理单个物种的致敏蛋白数据，返回protein_data列表"""
    results = []
    allergen_data = get_allergen_list(species_name)
    if allergen_data:
        for allergen_url in allergen_data:
            protein_data = get_protein(allergen_url, species_name)
            if protein_data:
                results.append(protein_data)
    return results


# =================================================================================================


# =================================================================================================
def load_completed_species(progress_file: str) -> set[str]:
    """Load the set of species already processed in a previous run.

    Args:
        progress_file: Path to the progress CSV file.

    Returns:
        Set of species names that have been completed.
    """
    if not os.path.exists(progress_file):
        return set()
    df = pd.read_csv(progress_file, encoding="utf-8")
    return set(df["species"].tolist())


def record_species_progress(
    species_name: str, progress_file: str, lock: threading.Lock
) -> None:
    """Append a completed species to the progress CSV in a thread-safe manner.

    Args:
        species_name: The species that finished processing.
        progress_file: Path to the progress CSV file.
        lock: Threading lock to guard the file write.
    """
    with lock:
        pd.DataFrame({"species": [species_name]}).to_csv(
            progress_file, mode="a", header=False, index=False, encoding="utf-8"
        )


# =================================================================================================


if __name__ == "__main__":
    # CSV输出文件路径
    output_file = ALLERGEN_OUTPUT_PATH
    logger.info(f"Output file: {output_file}")

    # 定义CSV文件的header
    # 确保与前面数据保存的顺序一致
    csv_columns = list(DATA_DICT.keys())

    # 检查CSV文件是否存在，如果不存在则创建并写入header
    if not os.path.exists(output_file):
        logger.info(f"CSV file does not exist, creating: {output_file}")
        df_header = pd.DataFrame(columns=csv_columns)
        df_header.to_csv(output_file, index=False, encoding="utf-8")
        logger.info(f"Created CSV file with header: {output_file}")
    else:
        logger.info(f"CSV file already exists: {output_file}")

    # 初始化断点续传进度文件
    if not os.path.exists(PROGRESS_FILE):
        pd.DataFrame(columns=["species"]).to_csv(
            PROGRESS_FILE, index=False, encoding="utf-8"
        )
        logger.info(f"Created progress file: {PROGRESS_FILE}")

    # 创建线程锁，用于保护CSV文件写入
    csv_lock = threading.Lock()
    progress_lock = threading.Lock()

    # 迭代处理物种列表
    species_df = pd.read_parquet(CANDIDATE_SPECIES_PATH, columns=["species"])
    all_species = species_df.drop_duplicates(subset=["species"])["species"].tolist()

    completed_species = load_completed_species(PROGRESS_FILE)
    species_list = [s for s in all_species if s not in completed_species]
    logger.info(
        f"Total species: {len(all_species)}, completed: {len(completed_species)}, remaining: {len(species_list)}"
    )

    # 计时
    start_time = time.time()

    # 并行处理
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交所有任务
        futures = {
            executor.submit(process_species, species_name): species_name
            for species_name in species_list
        }

        # 使用tqdm显示进度
        for future in tqdm(as_completed(futures), total=len(futures), smoothing=0.05):
            species_name = futures[future]
            try:
                results = future.result()  # 获取该物种的所有protein_data

                # 如果有结果，立即写入CSV文件
                if results:
                    with csv_lock:  # 使用锁保证线程安全
                        df_batch = pd.DataFrame(results)
                        df_batch.to_csv(
                            output_file,
                            mode="a",
                            header=False,
                            index=False,
                            encoding="utf-8",
                        )

                # 无论是否有结果，请求成功则记录进度
                record_species_progress(species_name, PROGRESS_FILE, progress_lock)
            except Exception as e:
                logger.error(f"Error processing species {species_name}: {e}")
                continue

    # 去重
    df_all = pd.read_csv(output_file, encoding="utf-8")
    df_deduplicated = df_all.drop_duplicates(subset=["allergen_name"])
    df_deduplicated.to_csv(output_file, index=False, encoding="utf-8")

    # 计时
    end_time = time.time()
    total_time = end_time - start_time
    logger.info(
        f"Average time per species: {total_time / len(species_list):.2f} seconds"
    )
