"""
从 www.allergen.org 网站爬取每一种植物的致敏蛋白的数据
可能由于这个网站非常落后，所以不用代理的情况下开超线程也能爬取，只要每次请求都随机切换User-Agent即可
"""


import logging
import re
import time
import os

import requests
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_fixed
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from fake_useragent import UserAgent


# =================================================================================================
# 全局变量
MAX_WORKERS = 100  # 最大并行线程数量
UA = UserAgent()  # 随机User-Agent

# 存储数据的dict
DATA_DICT = dict({
    'allergen_name': None,
    'biochemical_name': None,
    'molecular_mass': None,
    'allergenicity': None,
    'allergenicity_reference': None,
    'route_of_allergen_exposure': None,
    'created': None,
    'last_updated': None,
    'url': None,
    'species_name': None
})
# =================================================================================================


# =================================================================================================
# 创建logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# 创建格式化器
formatter = logging.Formatter(
    '%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# 创建文件处理器（写入日志文件）
file_handler = logging.FileHandler(
    os.path.join(".logs/", 'step2_allergen_query.log'),
    mode='a',
    encoding='utf-8'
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
@retry(
    stop=stop_after_attempt(6),
    wait=wait_fixed(6),
    reraise=True
)
def _fetch_allergen_list(species_name):
    """获取致敏蛋白列表"""

    url = f"https://allergen.org/search.php?allergensource={species_name}"
    
    # 生成随机 User-Agent
    headers = {'User-Agent': UA.random}
    
    # 发送请求获取页面
    response = requests.get(url, timeout=60, headers=headers)
    
    # 确保状态码为200
    if response.status_code != 200:
        raise Exception(f"Failed to fetch {url}, status code: {response.status_code}")
    
    # 解析HTML
    soup = BeautifulSoup(response.text, 'html.parser')
    
    # 查找 "Search Results:" 文本并提取数字
    page_title = soup.find('p', class_='page_title')
    if not page_title:
        return None
    
    # 使用正则表达式提取数字
    match = re.search(r'Search Results:\s*(\d+)', page_title.text)
    if not match:
        return None
    
    results_count = int(match.group(1))
    
    # 如果搜索结果为0，返回None
    if results_count == 0:
        return None
    
    # 提取所有allergen链接
    allergen_links = []
    links = soup.find_all('a', href=re.compile(r'viewallergen\.php\?aid=\d+'))
    
    for link in links:
        href = link.get('href')
        # 如果是相对路径，转换为完整URL
        if href.startswith('viewallergen.php'):
            href = f"https://allergen.org/{href}"
        allergen_links.append(href)
    
    return allergen_links if allergen_links else None


def get_allergen_list(species_name):
    """输入植物学名获取其致敏蛋白种类"""
    try:
        return _fetch_allergen_list(species_name)
    except Exception as e:
        logger.error(f"Failed to fetch allergen list after 3 retries for species: {species_name}, Error: {e}")
        return None
# =================================================================================================


# =================================================================================================
@retry(
    stop=stop_after_attempt(6),
    wait=wait_fixed(6),
    reraise=True
)
def _fetch_protein_data(allergen_url, species_name):
    """内部函数：带重试机制的获取致敏蛋白信息"""
    
    # 生成随机 User-Agent
    headers = {'User-Agent': UA.random}
    
    # 发送请求获取页面
    response = requests.get(allergen_url, timeout=60, headers=headers)
    
    # 确保状态码为200
    if response.status_code != 200:
        raise Exception(f"Failed to fetch {allergen_url}, status code: {response.status_code}")
    
    # 解析HTML
    soup = BeautifulSoup(response.text, 'html.parser')
    
    # 初始化数据字典
    allergen_data = DATA_DICT.copy()
    allergen_data['url'] = allergen_url
    allergen_data['species_name'] = species_name
    
    # 找到表格
    table = soup.find('table')
    if not table:
        raise Exception(f"No table found in {allergen_url}")
    
    # 遍历表格的所有行
    rows = table.find_all('tr')
    for row in rows:
        th = row.find('th')
        td = row.find('td')
        
        if not th or not td:
            continue
        
        # 获取字段名（去除冒号和空格）
        field_name = th.get_text(strip=True).rstrip(':')
        
        # 根据字段名提取相应的数据
        if field_name == 'Allergen name':
            name_span = td.find('span', class_='name')
            allergen_data['allergen_name'] = name_span.get_text(strip=True) if name_span else td.get_text(strip=True)
        
        elif field_name == 'Biochemical name':
            allergen_data['biochemical_name'] = td.get_text(strip=True)
        
        elif field_name == 'Molecular mass':
            allergen_data['molecular_mass'] = td.get_text(strip=True)
        
        elif field_name == 'Allergenicity':
            allergen_data['allergenicity'] = td.get_text(strip=True)
        
        elif field_name == 'Allergenicity reference':
            # 提取第一个PubMed链接
            link = td.find('a', href=re.compile(r'pubmed\.ncbi\.nlm\.nih\.gov/\d+'))
            if link:
                allergen_data['allergenicity_reference'] = link.get('href')
            else:
                allergen_data['allergenicity_reference'] = None
        
        elif field_name == 'Route of allergen exposure':
            allergen_data['route_of_allergen_exposure'] = td.get_text(strip=True)
        
        elif field_name == 'Created':
            allergen_data['created'] = td.get_text(strip=True)
        
        elif field_name == 'Last Updated':
            allergen_data['last_updated'] = td.get_text(strip=True)
    
    return allergen_data


def get_protein(allergen_url, species_name):
    """获取每一种致敏蛋白的信息"""
    try:
        return _fetch_protein_data(allergen_url, species_name)
    except Exception as e:
        logger.error(f"Failed to fetch protein data after 6 retries for URL: {allergen_url}, Error: {e}")
        return None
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


if __name__ == "__main__":
    # CSV输出文件路径
    output_file = "data/allergen_data.csv"
    logger.info(f"Output file: {output_file}")

    # 定义CSV文件的header
    # 确保与前面数据保存的顺序一致
    csv_columns = list(DATA_DICT.keys())
    
    # 检查CSV文件是否存在，如果不存在则创建并写入header
    if not os.path.exists(output_file):
        logger.info(f"CSV file does not exist, creating: {output_file}")
        df_header = pd.DataFrame(columns=csv_columns)
        df_header.to_csv(output_file, index=False, encoding='utf-8')
        logger.info(f"Created CSV file with header: {output_file}")
    else:
        logger.info(f"CSV file already exists: {output_file}")
    
    # 创建线程锁，用于保护CSV文件写入
    csv_lock = threading.Lock()

    # 迭代处理物种列表
    species_df = pd.read_csv("data/list_species.csv", encoding="utf-8")
    species_list = species_df.drop_duplicates(subset=["species"])["species"].tolist()
    logger.info(f"Total species to process: {len(species_list)}")
    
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
        for future in tqdm(as_completed(futures), total=len(futures)):
            species_name = futures[future]
            try:
                results = future.result()  # 获取该物种的所有protein_data
                
                # 如果有结果，立即写入CSV文件
                if results:
                    with csv_lock:  # 使用锁保证线程安全
                        df_batch = pd.DataFrame(results)
                        df_batch.to_csv(output_file, mode='a', header=False, index=False, encoding='utf-8')
            except Exception as e:
                logger.error(f"Error processing species {species_name}: {e}")
    
    # 去重
    df_all = pd.read_csv(output_file, encoding='utf-8')
    df_deduplicated = df_all.drop_duplicates(subset=["allergen_name"])
    df_deduplicated.to_csv(output_file, index=False, encoding='utf-8')
    
    # 计时
    end_time = time.time()
    total_time = end_time - start_time
    logger.info(f"Average time per species: {total_time / len(species_list):.2f} seconds")