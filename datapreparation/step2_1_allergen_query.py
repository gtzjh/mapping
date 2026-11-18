"""筛选 Allergen.org 联表中的 Airway 过敏原.

用途：
  从 Allergen.org 联表中筛选经呼吸道暴露的过敏原，供 step2_2 使用。
核心流程：
  1. 读取固定 CSV，优先采用非空的 IsoAllergenExposure；
     否则采用 Exposure。
  2. 将暴露编码解析为数值，仅保留编码 2（Airway）；
     空值、异常值及其他编码均排除。
  3. 将联表字段转换为旧版 allergen_data.csv 的兼容字段并写出结果。
参考文档：
  Allergen.org 导出字段；暴露编码为 0=Unknown、1=Food、2=Airway、
  3=Contact、4=Injection。
输入目录与命名：
  sync/step2_1_allergen_query/jointtable_2026-07-20_15-20.csv。
输出目录与命名：
  sync/step2_1_allergen_query/allergen_data.csv。
需配置参数：
  INPUT_PATH、OUTPUT_PATH、INPUT_ENCODING。
重要说明：
  IsoAllergenExposure 去除空白后非空时才覆盖 Exposure；
  输出暴露方式统一为 Airway。
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 固定输入：Allergen.org 下载的联表 CSV。
INPUT_PATH = (
    PROJECT_ROOT
    / "sync"
    / "step2_1_allergen_query"
    / "jointtable_2026-07-20_15-20.csv"
)
# 固定输出：供 step2_2_fetch_allergenic_speciesKey.py 读取的兼容 CSV。
OUTPUT_PATH = (
    PROJECT_ROOT / "sync" / "step2_1_allergen_query" / "allergen_data.csv"
)
# 输入 CSV 的字符编码；latin-1 可无损读取当前 Allergen.org 导出文件。
INPUT_ENCODING = "latin-1"

REQUIRED_COLUMNS = {
    "AllergenID",
    "Name",
    "BioNames",
    "MolecularMass",
    "Allergenicity",
    "AllergenicityRef",
    "Exposure",
    "DateAdded",
    "DateUpdated",
    "IsoName",
    "IsoAllergenicity",
    "IsoAllergenicityRef",
    "IsoAllergenExposure",
    "IsoDateAdded",
    "IsoDateUpdated",
    "Species",
}
OUTPUT_COLUMNS = [
    "allergen_name",
    "biochemical_name",
    "molecular_mass",
    "allergenicity",
    "allergenicity_reference",
    "route_of_allergen_exposure",
    "created",
    "last_updated",
    "url",
    "species_name",
]
AIRWAY_EXPOSURE_CODE = 2
AIRWAY_ROUTE_VALUE = "Airway"
ALLERGEN_URL_TEMPLATE = (
    "https://allergen.org/viewallergen.php?aid={allergen_id}"
)


def _nonempty_values(values: pd.Series) -> pd.Series:
    """将空白和缺失值标准化为缺失值，保留去除首尾空白的文本."""
    normalized = values.astype("string").str.strip()
    return normalized.mask(normalized.eq(""))


def _prefer_isoallergen_values(
    isoallergen_values: pd.Series, allergen_values: pd.Series
) -> pd.Series:
    """在 isoallergen 字段非空时优先使用它，否则回退到过敏原字段."""
    isoallergen_values = _nonempty_values(isoallergen_values)
    allergen_values = _nonempty_values(allergen_values)
    return isoallergen_values.fillna(allergen_values)


def _validate_required_columns(allergen_df: pd.DataFrame) -> None:
    """确认输入联表具有生成兼容输出所需的字段."""
    missing_columns = sorted(REQUIRED_COLUMNS.difference(allergen_df.columns))
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(
            f"Input CSV is missing required columns: {missing_text}"
        )


def select_airway_records(allergen_df: pd.DataFrame) -> pd.DataFrame:
    """筛选 Airway 记录，优先 IsoAllergenExposure，回退 Exposure."""
    _validate_required_columns(allergen_df)
    selected_exposure = _prefer_isoallergen_values(
        allergen_df["IsoAllergenExposure"], allergen_df["Exposure"]
    )
    exposure_codes = pd.to_numeric(selected_exposure, errors="coerce")
    return allergen_df.loc[exposure_codes.eq(AIRWAY_EXPOSURE_CODE)].copy()


def build_compatible_output(allergen_df: pd.DataFrame) -> pd.DataFrame:
    """将 Airway 联表记录映射为 step2_2 使用的旧版字段."""
    output_df = pd.DataFrame(index=allergen_df.index)
    output_df["allergen_name"] = _prefer_isoallergen_values(
        allergen_df["IsoName"], allergen_df["Name"]
    )
    output_df["biochemical_name"] = _nonempty_values(allergen_df["BioNames"])
    output_df["molecular_mass"] = _nonempty_values(
        allergen_df["MolecularMass"]
    )
    output_df["allergenicity"] = _prefer_isoallergen_values(
        allergen_df["IsoAllergenicity"], allergen_df["Allergenicity"]
    )
    output_df["allergenicity_reference"] = _prefer_isoallergen_values(
        allergen_df["IsoAllergenicityRef"], allergen_df["AllergenicityRef"]
    )
    output_df["route_of_allergen_exposure"] = AIRWAY_ROUTE_VALUE
    output_df["created"] = _prefer_isoallergen_values(
        allergen_df["IsoDateAdded"], allergen_df["DateAdded"]
    )
    output_df["last_updated"] = _prefer_isoallergen_values(
        allergen_df["IsoDateUpdated"], allergen_df["DateUpdated"]
    )
    output_df["url"] = allergen_df["AllergenID"].map(
        lambda allergen_id: ALLERGEN_URL_TEMPLATE.format(
            allergen_id=allergen_id
        )
    )
    output_df["species_name"] = _nonempty_values(allergen_df["Species"])
    return output_df.reset_index(drop=True)[OUTPUT_COLUMNS]


def main() -> None:
    """读取固定联表，筛选 Airway 记录并写出兼容 CSV."""
    allergen_df = pd.read_csv(
        INPUT_PATH,
        encoding=INPUT_ENCODING,
        keep_default_na=False,
        dtype="string",
    )
    airway_df = select_airway_records(allergen_df)
    output_df = build_compatible_output(airway_df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Saved {len(output_df)} Airway allergen records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
