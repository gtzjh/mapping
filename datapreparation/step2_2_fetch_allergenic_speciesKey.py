"""生成致敏物种 speciesKey 映射表。

用途：
从 Allergen.org 过敏原记录中筛选 Airway 暴露记录，使用 GPT custom provider
判断是否有明确临床相关致敏证据，并生成致敏物种 speciesKey 映射表。

核心流程：
1. 读取 `sync/step2_1_allergen_query/allergen_data.csv`
2. 筛选 `route_of_allergen_exposure == "Airway"` 的记录
3. 使用 GPT/custom provider 结合固定示例和记录上下文判断是否存在明确致敏证据，写入 `EXPLICIT`（0/1）
4. 将 Airway 且带 `EXPLICIT` 的结果写到 `sync/step2_2_fetch_allergenic_speciesKey/allergen_data_explicit.csv`
5. 筛选 `EXPLICIT == 1` 的 `species_name` 列表
6. 从 `sync/step1_3_combine_species/candidate_species.parquet` 中匹配并导出到 `sync/step2_2_fetch_allergenic_speciesKey/allergen_data_speciesKey.csv`

参考文档：
- Allergen.org 过敏原记录字段
- OpenAI-compatible Responses API

输入：
- `sync/step2_1_allergen_query/allergen_data.csv`
- `sync/step1_3_combine_species/candidate_species.parquet`

输出：
- `sync/step2_2_fetch_allergenic_speciesKey/allergen_data_explicit.csv`
- `sync/step2_2_fetch_allergenic_speciesKey/allergen_data_speciesKey.csv`
- `sync/step2_2_fetch_allergenic_speciesKey/step2_2_fetch_allergenic_speciesKey.log`

需配置参数：
- `GPT_BASE_URL`、`GPT_MODEL`、`GPT_API_KEY`
- `GPT_REASONING_EFFORT`、`GPT_DISABLE_RESPONSE_STORAGE`
- `AIRWAY_ROUTE_VALUE`

注意：
要筛选出 route_of_allergen_exposure 是 Airway 的记录才是致敏植物
"""

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "sync"
OUTPUT_DIR = DATA_DIR / "step2_2_fetch_allergenic_speciesKey"
LOG_DIR = OUTPUT_DIR
ALLERGEN_DATA_PATH = DATA_DIR / "step2_1_allergen_query" / "allergen_data.csv"
SPECIES_CATALOG_PATH = DATA_DIR / "step1_3_combine_species" / "candidate_species.parquet"
EXPLICIT_OUTPUT_PATH = OUTPUT_DIR / "allergen_data_explicit.csv"
SPECIES_KEY_OUTPUT_PATH = OUTPUT_DIR / "allergen_data_speciesKey.csv"
GPT_BASE_URL = "https://xingwan.store/v1"
GPT_MODEL = "gpt-5.5"
GPT_API_KEY = "sk-lZco8hD3ACT9omGxSdGdrAkb2TWtdKlFyqHEEOgeEp7zl7vL"
GPT_WIRE_API = "responses"
GPT_DISABLE_RESPONSE_STORAGE = True
GPT_REASONING_EFFORT = "xhigh"
ROUTE_OF_ALLERGEN_EXPOSURE_COLUMN = "route_of_allergen_exposure"
AIRWAY_ROUTE_VALUE = "Airway"

OUTPUT_COLUMNS = ["family", "genus", "speciesKey", "species"]
PROMPT_RECORD_COLUMNS = (
    "species_name",
    "allergen_name",
    "biochemical_name",
    "allergenicity",
    "allergenicity_reference",
    "route_of_allergen_exposure",
)
GPT_SYSTEM_PROMPT = """You are an evidence reviewer for clinically relevant inhalant plant allergens.

Your task is to assess Allergen.org allergenicity records and decide whether a plant allergen has explicit clinically relevant allergenic evidence. You are familiar with IgE binding, patient sera, ELISA, immunoblot, ImmunoCAP/CAP, SPT, pollinosis, and inhalant allergen evidence chains.

Use a conservative standard. Return 1 only when the text clearly provides evidence from patients, allergic subjects, or clinically relevant samples involving IgE, skin testing, diagnosis, or symptoms. Return 0 when evidence is missing, when only a reference link is provided, when the text only states speculation, homology, or protein function, or when it is unclear whether the evidence comes from clinically relevant samples."""
CLINICAL_EVIDENCE_EXAMPLES = """Fixed examples:

Example 1:
- species_name: Artemisia sieversiana
- allergen_name: Art si 1
- biochemical_name: Defensin-like protein with polyproline-rich domain, Art v 1-like
- allergenicity: 14 of 18 pollen allergic subjects from China had positive IgE binding to recombinant protein by ELISA
- allergenicity_reference: Not provided
- route_of_allergen_exposure: Airway
Correct output: 1
Rationale: The text reports IgE binding in allergic subjects using ELISA, which is clinically relevant allergenic evidence.

Example 2:
- species_name: Artemisia desertorum
- allergen_name: Art d 5
- biochemical_name: Polcalcin
- allergenicity: Sera from 95 patients from Northern China allergic to Artemisia pollen (symptoms + SPT to A. desertorum and/or ImmunoCAP to A. vulgaris) were tested by ImmunoCAP. Of those, 24 sera (25%) had IgE to rArt d 5.0101.
- allergenicity_reference: Not provided
- route_of_allergen_exposure: Airway
Correct output: 1
Rationale: The text includes patient symptoms, SPT/ImmunoCAP context, and patient-sera IgE evidence, so it is explicit clinically relevant evidence.

Example 3:
- species_name: Syringa vulgaris
- allergen_name: Syr v 3
- biochemical_name: Polcalcin
- allergenicity: Not provided
- allergenicity_reference: Not provided
- route_of_allergen_exposure: Airway
Correct output: 0
Rationale: The allergenicity field does not provide clinically relevant allergenic evidence.

Example 4:
- species_name: Triticum aestivum
- allergen_name: Tri a 30
- biochemical_name: Tetrameric alpha-amylase inhibitor CM3
- allergenicity: Not provided
- allergenicity_reference: https://pubmed.ncbi.nlm.nih.gov/21557753
- route_of_allergen_exposure: Airway
Correct output: 0
Rationale: A reference link alone, without an evidence description, is not enough to classify the record as having explicit allergenic risk."""

# =================================================================================================
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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


def _get_response_value(item: Any, name: str) -> Any:
    """从 Responses API 对象或 dict 中读取字段。"""
    if isinstance(item, Mapping):
        return item.get(name)

    return getattr(item, name, None)


def _extract_response_text(response: Any) -> str:
    """从 Responses API 返回对象中提取文本。"""
    output_text = _get_response_value(response, "output_text")
    if isinstance(output_text, str):
        return output_text

    text_parts: list[str] = []
    output_items = _get_response_value(response, "output")
    if not isinstance(output_items, list):
        return ""

    for output_item in output_items:
        content_items = _get_response_value(output_item, "content")
        if not isinstance(content_items, list):
            continue

        for content_item in content_items:
            text = _get_response_value(content_item, "text")
            if isinstance(text, str):
                text_parts.append(text)

    return "\n".join(text_parts)


def _format_prompt_value(value: Any) -> str:
    """将记录字段转换为 prompt 中的保守文本。"""
    if pd.isna(value):
        return "Not provided"

    text = str(value).strip()
    if not text:
        return "Not provided"

    return text


def _format_allergen_record(allergen_record: Mapping[str, Any]) -> str:
    """将过敏原记录格式化为 prompt 输入。"""
    return "\n".join(
        f"- {column}: {_format_prompt_value(allergen_record.get(column))}"
        for column in PROMPT_RECORD_COLUMNS
    )


def _build_classification_prompt(allergen_record: Mapping[str, Any]) -> str:
    """构建 GPT 致敏证据判定 prompt。"""
    record_text = _format_allergen_record(allergen_record)
    return f"""Task type: binary evidence classification.

Decide whether the record below contains explicit clinically relevant allergenic evidence, and output the EXPLICIT label.

Return 1 only when:
- The allergenicity text clearly describes evidence from patients, allergic subjects, pollinosis patients, or clinically relevant samples.
- The evidence can include specific IgE, IgE binding, ImmunoCAP/CAP, ELISA, immunoblot, SPT, patient-sera reactions, a clear allergy diagnosis, or symptoms linked with testing results.
- The evidence is related to the allergen indicated by allergen_name and biochemical_name.

Return 0 when:
- The allergenicity field is empty, not provided, or does not describe actual evidence.
- The record only provides an allergenicity_reference, PubMed link, protein name, molecular mass, source species, or exposure route.
- The text only states speculation, homology, potential cross-reactivity, or protein function, without confirming clinically relevant IgE, skin-test, or diagnostic evidence.
- The text is ambiguous or the evidence boundary is unclear. If uncertain, always output 0.

{CLINICAL_EVIDENCE_EXAMPLES}

Record to classify:
{record_text}

Output requirements:
- Output exactly one digit: 0 or 1
- Do not output explanations, punctuation, JSON, or any extra content
"""


def classify_explicit_with_gpt(
    allergen_record: Mapping[str, Any], client: Any
) -> int:
    """判断 allergenicity 是否为明确临床相关致敏证据。

    返回：
        1: 明确存在致敏证据
        0: 不明确或不存在明确证据
    """
    allergenicity_text = allergen_record.get("allergenicity")
    if pd.isna(allergenicity_text) or not str(allergenicity_text).strip():
        return 0

    user_prompt = _build_classification_prompt(allergen_record)

    try:
        response = client.responses.create(
            model=GPT_MODEL,
            instructions=GPT_SYSTEM_PROMPT,
            input=user_prompt,
            store=not GPT_DISABLE_RESPONSE_STORAGE,
            reasoning={"effort": GPT_REASONING_EFFORT},
        )
        content = _extract_response_text(response)
        return _extract_binary_label(content)
    except Exception as exc:  # noqa: BLE001
        logger.error("GPT classification failed: %s", exc)
        return 0


def main() -> None:
    """执行数据处理主流程。"""
    # 初始化 GPT custom provider Responses API 客户端
    client = OpenAI(api_key=GPT_API_KEY, base_url=GPT_BASE_URL)

    # 读取致敏蛋白原始数据
    allergen_df = pd.read_csv(ALLERGEN_DATA_PATH, encoding="utf-8")
    original_row_count = len(allergen_df)
    if ROUTE_OF_ALLERGEN_EXPOSURE_COLUMN not in allergen_df.columns:
        raise ValueError(
            f"Required column missing from {ALLERGEN_DATA_PATH}: "
            f"{ROUTE_OF_ALLERGEN_EXPOSURE_COLUMN}"
        )
    allergen_df = allergen_df[
        allergen_df[ROUTE_OF_ALLERGEN_EXPOSURE_COLUMN] == AIRWAY_ROUTE_VALUE
    ].copy()
    logger.info("Original allergen rows: %s", original_row_count)
    logger.info("Airway allergen rows: %s", len(allergen_df))

    # 使用 GPT custom provider 对 allergenicity 判定 EXPLICIT(0/1)
    explicit_values: list[int] = []
    for _, row in allergen_df.iterrows():
        allergen_name = row.get("allergen_name")
        allergenicity_text = row.get("allergenicity")
        allergen_record = {
            column: row.get(column)
            for column in PROMPT_RECORD_COLUMNS
        }
        explicit_label = classify_explicit_with_gpt(allergen_record, client)
        explicit_values.append(explicit_label)
        logger.info(
            "Allergen: %s | Explicit: %s | Allergenicity: %s",
            allergen_name,
            explicit_label,
            allergenicity_text,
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
        species_catalog_df[
            species_catalog_df["species"].isin(allergenic_species_list)
        ][OUTPUT_COLUMNS]
        .reset_index(drop=True)
    )

    # 保存目标致敏植物的 speciesKey 结果表
    species_key_df.to_csv(SPECIES_KEY_OUTPUT_PATH, index=False, encoding="utf-8")

    # 输出本次处理统计信息
    logger.info("Processed rows: %s", len(allergen_df))
    logger.info("EXPLICIT == 1 species count: %s", len(allergenic_species_list))
    logger.info("Saved speciesKey rows: %s", len(species_key_df))


if __name__ == "__main__":
    main()
