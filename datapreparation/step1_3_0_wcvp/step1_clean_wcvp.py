"""清洗 WCVP 接受名并按目标生活型拆分数据.

用途：
  清洗 WCVP 名录中的接受名，并按生活型拆分为已分类与未分类两部分。
流程：
  读取 sync/step1_3_0_wcvp/wcvp_names.csv；保留 accepted taxa；
  选取 family/genus/taxon_name/lifeform_description；
  按目标生活型关键词拆分；写出两份 CSV。
参考文档：
  datapreparation/step1_3_0_wcvp/README.md；
  datapreparation/step1_3_0_wcvp/README_WCVP.xlsx。
输入目录与命名：
  sync/step1_3_0_wcvp/wcvp_names.csv。
输出目录与命名：
  sync/step1_3_0_wcvp/classified_lifeform_from_wcvp.csv；
  sync/step1_3_0_wcvp/unclassified_lifeform_from_wcvp.csv。
需配置参数：
  WCVP_NAMES_PATH、WCVP_OUTPUT_DIR、VALID_TAXON_STATUSES、
  TARGET_LIFEFORM_KEYWORDS。
重要说明：
  WCVP 原始文件使用管道符分隔，读取时保持 QUOTE_NONE 行为。
"""

import csv
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "sync" / "step1_3_0_wcvp"
WCVP_NAMES_PATH = DATA_DIR / "wcvp_names.csv"
WCVP_OUTPUT_DIR = DATA_DIR

VALID_TAXON_STATUSES: tuple[str, str] = (
    "Accepted",
    # Other statuses: Synonym, Provisionally Accepted, Artificial
    # Hybrid,
    # Local Biotype.
)
TARGET_LIFEFORM_KEYWORDS: tuple[str, ...] = (
    "tree",
    "shrub",
    "subshrub",
    "annual",
    "biennial",
    "perennial",
    "geophyte",
    "helophyte",
    "hydrophyte",
    "hydroannual",
    "hydroperennial",
    "hydrogeophyte",
    "herbaceous",
    "grass",
    "bamboo",
)


def matches_target_lifeform(lifeform_description: object) -> bool:
    """判断生活型描述是否命中目标关键词.

    Args:
        lifeform_description: 原始的 `lifeform_description` 字段值。

    Returns:
        是否包含任一目标生活型关键词。
    """
    if pd.isna(lifeform_description):
        return False

    normalized_description = str(lifeform_description).strip().lower()
    if not normalized_description:
        return False

    return any(
        keyword in normalized_description
        for keyword in TARGET_LIFEFORM_KEYWORDS
    )


def split_target_lifeforms(
    cleaned_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """将数据拆分为目标生活型与未知生活型两部分.

    Args:
        cleaned_df: 已完成基础清洗的 WCVP 数据。

    Returns:
        `(target_df, unknown_df)`:
            - `target_df` 为生活型描述命中任一目标关键词的记录；
            - `unknown_df` 为生活型描述为空或未命中目标关键词的记录。

    Raises:
        KeyError: 当缺少 `lifeform_description` 列时抛出。
    """
    if "lifeform_description" not in cleaned_df.columns:
        raise KeyError("输入数据中缺少 lifeform_description 列。")

    categorized_df = cleaned_df.copy()
    categorized_df["is_target_lifeform"] = categorized_df[
        "lifeform_description"
    ].apply(matches_target_lifeform)

    target_df = categorized_df.loc[categorized_df["is_target_lifeform"]].copy()
    unknown_df = categorized_df.loc[
        ~categorized_df["is_target_lifeform"]
    ].copy()
    return target_df, unknown_df


if __name__ == "__main__":
    if not WCVP_NAMES_PATH.exists():
        raise FileNotFoundError(f"未找到数据文件: {WCVP_NAMES_PATH}")

    wcvp_df = pd.read_csv(
        WCVP_NAMES_PATH,
        sep="|",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        low_memory=False,
    )

    if "taxon_status" not in wcvp_df.columns:
        raise KeyError("WCVP 数据中缺少 taxon_status 列。")

    cleaned_df = wcvp_df.loc[
        wcvp_df["taxon_status"].isin(VALID_TAXON_STATUSES)
    ].copy()

    cleaned_df = cleaned_df[
        ["family", "genus", "taxon_name", "lifeform_description"]
    ]

    cleaned_df.dropna(subset=["family", "genus", "taxon_name"], inplace=True)

    lifeform_counts = (
        cleaned_df["lifeform_description"]
        .value_counts(dropna=False)
        .sort_values(ascending=False)
    )
    print(lifeform_counts.to_string())

    classified_lifeform_df, unclassified_lifeform_df = split_target_lifeforms(
        cleaned_df
    )
    print(f"classified_lifeform_df rows: {len(classified_lifeform_df)}")

    output_dir = WCVP_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # 明确生活型的物种
    classified_lifeform_output_path = (
        output_dir / "classified_lifeform_from_wcvp.csv"
    )
    classified_lifeform_df = classified_lifeform_df.drop(
        columns=["is_target_lifeform"], errors="ignore"
    )
    classified_lifeform_df.to_csv(classified_lifeform_output_path, index=False)

    # 未能确定生活型的物种
    unclassified_lifeform_output_path = (
        output_dir / "unclassified_lifeform_from_wcvp.csv"
    )
    unclassified_lifeform_df = unclassified_lifeform_df.drop(
        columns=["is_target_lifeform"], errors="ignore"
    )
    unclassified_lifeform_df.to_csv(
        unclassified_lifeform_output_path, index=False
    )

    print(f"unclassified_lifeform_df rows: {len(unclassified_lifeform_df)}")
    print(
        f"saved classified_lifeform_df to: {classified_lifeform_output_path}"
    )
    print(
        "saved unclassified_lifeform_df to: "
        f"{unclassified_lifeform_output_path}"
    )
