"""生成致敏物种 speciesKey 映射表。

步骤：
1. 读取 `data/allergen_data.csv`
2. 使用 DeepSeek 判断 `allergenicity` 是否存在明确致敏证据，写入 `EXPLICIT`（0/1）
3. 将带 `EXPLICIT` 的结果写到 `data/allergen_data_explicit.csv`
4. 筛选 `EXPLICIT == 1` 的 `species_name` 列表
5. 从 `data/candidate_species.parquet` 中匹配并导出到 `data/allergen_data_speciesKey.csv`
"""

import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "data" / ".logs"
ALLERGEN_DATA_PATH = DATA_DIR / "allergen_data.csv"
SPECIES_CATALOG_PATH = DATA_DIR / "candidate_species.parquet"
EXPLICIT_OUTPUT_PATH = DATA_DIR / "allergen_data_explicit.csv"
SPECIES_KEY_OUTPUT_PATH = DATA_DIR / "allergen_data_speciesKey.csv"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-reasoner"
DEEPSEEK_API_KEY = "sk-0c7e9bffb7ab45e8aa605a23d0cf6ec2"

OUTPUT_COLUMNS = ["family", "genus", "speciesKey", "species"]

# =================================================================================================
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE_PATH = LOG_DIR / "step2_2_fetch_allergenic_speciesKey.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE_PATH, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ],
    force=True,
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
# =================================================================================================

def _extract_binary_label(raw_content: str) -> int:
    """从模型返回文本中提取 0/1 标签。"""
    text = raw_content.strip()
    if text in {"0", "1"}:
        return int(text)

    match = re.search(r"\b([01])\b", text)
    if match:
        return int(match.group(1))

    return 0


def classify_explicit_with_deepseek(allergenicity_text: Any, client: Any) -> int:
    """判断 allergenicity 是否为明确致敏证据。

    返回：
        1: 明确存在致敏证据
        0: 不明确或不存在明确证据
    """
    if pd.isna(allergenicity_text):
        return 0

    user_prompt = f"""请判断以下文本是否包含“明确的致敏证据”。
文本：
{str(allergenicity_text)}

判定规则：
- 仅当文本明确表达有实验/临床/IgE结合等致敏证据时返回 1
- 其余情况返回 0

输出要求：
- 只能输出一个数字：0 或 1
- 不要输出任何额外内容
"""

    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": "你是一位资深的致敏蛋白研究者。"},
                {"role": "user", "content": user_prompt},
            ],
            stream=False,
        )
        content = response.choices[0].message.content or ""
        return _extract_binary_label(content)
    except Exception as exc:  # noqa: BLE001
        logger.error("DeepSeek classification failed: %s", exc)
        return 0


def main() -> None:
    """执行数据处理主流程。"""
    # 初始化 DeepSeek 客户端
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

    # 读取致敏蛋白原始数据
    allergen_df = pd.read_csv(ALLERGEN_DATA_PATH, encoding="utf-8")

    # 使用 DeepSeek 对 allergenicity 判定 EXPLICIT(0/1)
    explicit_values: list[int] = []
    for _, row in allergen_df.iterrows():
        allergen_name = row.get("allergen_name")
        allergenicity_text = row.get("allergenicity")
        explicit_label = classify_explicit_with_deepseek(allergenicity_text, client)
        explicit_values.append(explicit_label)
        logger.info(
            f"Allergen: {allergen_name} | Explicit: {explicit_label} | Allergenicity: {allergenicity_text}"
        )
    allergen_df["EXPLICIT"] = explicit_values

    # 统计 EXPLICIT=1 的记录数及其占比
    explicit_one_count = int((allergen_df["EXPLICIT"] == 1).sum())
    total_count = len(allergen_df)
    explicit_one_ratio = (explicit_one_count / total_count) if total_count else 0.0
    logger.info("EXPLICIT == 1 rows: %s", explicit_one_count)
    logger.info("EXPLICIT == 1 ratio: %.2f%%", explicit_one_ratio * 100)

    # 保存带 EXPLICIT 的数据表
    allergen_df.to_csv(EXPLICIT_OUTPUT_PATH, index=False, encoding="utf-8")

    # 提取 EXPLICIT=1 对应的物种名列表
    allergenic_species_list = (
        allergen_df[allergen_df["EXPLICIT"] == 1]["species_name"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    # 读取物种目录并匹配目标物种的 speciesKey 信息
    species_catalog_df = pd.read_parquet(SPECIES_CATALOG_PATH, columns=OUTPUT_COLUMNS)
    species_key_df = (
        species_catalog_df[species_catalog_df["species"].isin(allergenic_species_list)][OUTPUT_COLUMNS]
        .reset_index(drop=True)
    )

    # 保存目标致敏植物的 speciesKey 结果表
    species_key_df.to_csv(SPECIES_KEY_OUTPUT_PATH, index=False, encoding="utf-8")

    # 输出本次处理统计信息
    logger.info(f"Processed rows: {len(allergen_df)}")
    logger.info(f"EXPLICIT == 1 species count: {len(allergenic_species_list)}")
    logger.info(f"Saved speciesKey rows: {len(species_key_df)}")


if __name__ == "__main__":
    main()
