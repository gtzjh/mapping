"""清洗 WCVP 接受名并按目标生活型拆分数据.

读取 sync/step1_3_0_wcvp/wcvp_names.csv。以管道符分隔字段并保留引号。
保留指定分类状态及名称完整的记录。根据生活型描述中的关键词拆分记录。
将结果写到同一目录的 classified_lifeform_from_wcvp.csv 和
unclassified_lifeform_from_wcvp.csv。两份 CSV 均保留原始行序。

可通过 WCVP_NAMES_PATH 和 WCVP_OUTPUT_DIR 调整输入文件及输出目录。
VALID_TAXON_STATUSES 指定保留的分类状态。TARGET_LIFEFORM_KEYWORDS
指定生活型关键词。数据说明见输入目录的 README.md 和 README_WCVP.xlsx。
"""

import csv
from pathlib import Path
import sys
from types import ModuleType
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from typings import pandas_missing
else:
    pandas_missing = pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "sync" / "step1_3_0_wcvp"
# WCVP 原始名录的路径。
WCVP_NAMES_PATH = DATA_DIR / "wcvp_names.csv"
# 两份分类结果的输出目录。
WCVP_OUTPUT_DIR = DATA_DIR

# 保留的分类状态。默认仅保留接受名。
VALID_TAXON_STATUSES: tuple[str, ...] = ("Accepted",)
# 在小写生活型描述中按子串匹配的关键词。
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
    if pandas_missing.isna(lifeform_description):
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
            - `target_df` 为生活型描述命中任一目标关键词的记录。
            - `unknown_df` 为生活型描述为空或未命中目标关键词的记录。
    """
    categorized_df = cleaned_df.copy()
    categorized_df["is_target_lifeform"] = categorized_df[
        "lifeform_description"
    ].apply(matches_target_lifeform)

    target_df = categorized_df.loc[categorized_df["is_target_lifeform"]].copy()
    unknown_df = categorized_df.loc[
        ~categorized_df["is_target_lifeform"]
    ].copy()
    return target_df, unknown_df


def _write_line(text: str) -> None:
    """向当前标准输出写一行。无控制台时直接返回."""
    # 内置 print 从 sys 模块的原始字典获取输出流。
    namespace = vars(ModuleType)["__dict__"].__get__(sys)
    if "stdout" not in namespace:
        message = "lost sys.stdout"
        raise RuntimeError(message)
    stream = namespace["stdout"]
    if stream is not None:
        stream.write(text)
        stream.write("\n")


def main() -> None:
    """读取 WCVP 名录并将已分类和未知生活型分别写入 CSV."""
    wcvp_df = pd.read_csv(
        WCVP_NAMES_PATH,
        sep="|",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        low_memory=False,
    )

    if "taxon_status" not in wcvp_df.columns:
        message = "WCVP 数据中缺少 taxon_status 列。"
        raise KeyError(message)

    cleaned_df = wcvp_df.loc[
        wcvp_df["taxon_status"].isin(VALID_TAXON_STATUSES)
    ].copy()

    cleaned_df = cleaned_df[
        ["family", "genus", "taxon_name", "lifeform_description"]
    ]

    cleaned_df = cleaned_df.dropna(subset=["family", "genus", "taxon_name"])

    lifeform_counts = (
        cleaned_df["lifeform_description"]
        .value_counts(dropna=False)
        .sort_values(ascending=False)
    )
    _write_line(f"{lifeform_counts.to_string()}")

    classified_lifeform_df, unclassified_lifeform_df = split_target_lifeforms(
        cleaned_df
    )
    _write_line(f"classified_lifeform_df rows: {len(classified_lifeform_df)}")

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

    _write_line(
        f"unclassified_lifeform_df rows: {len(unclassified_lifeform_df)}"
    )
    _write_line(
        f"saved classified_lifeform_df to: {classified_lifeform_output_path}"
    )
    _write_line(
        "saved unclassified_lifeform_df to: "
        f"{unclassified_lifeform_output_path}"
    )


if __name__ == "__main__":
    main()
