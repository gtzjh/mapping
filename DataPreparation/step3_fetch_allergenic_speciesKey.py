"""
根据爬取得到的 allergen_protein_data.csv 文件 从list_species.csv文件中筛选出目标致敏植物
"""

import pandas as pd

allergen_df = pd.read_csv("data/allergen_data.csv", encoding="utf-8")

# 筛选出传播途径是 Airway 的记录
allergen_df = allergen_df[allergen_df["route_of_allergen_exposure"] == "Airway"]

# 去掉 allergenicity 为空的记录
allergen_df = allergen_df.dropna(subset=["allergenicity"])

# 去掉部分异常记录
exclude_terms = [
    "no information found",
    "No data found",
    "see isoallegen records",
    "See isoallergen records",
    "see isoallergen records"
]
for term in exclude_terms:
    allergen_df = allergen_df[~allergen_df["allergenicity"].str.contains(term, case=False, na=False)]

# 去除缺乏明确致敏性证据的蛋白
remove_allergen_list = [
    "Ory s12", "Art v 3", "Hel a 17", "Tri a 14", "Art an 7", "Jug n 1", "Jug n 2"
]
for term in remove_allergen_list:
    allergen_df = allergen_df[~allergen_df["allergen_name"].str.contains(term, case=False, na=False)]

# 对species_name 列去重，使用 groupby 取第一条记录
allergen_df = allergen_df.groupby("species_name", as_index=False).first()

# 转为list
allergenic_species_list = allergen_df["species_name"].tolist()


# 读取 data/list_species.csv 文件
# 从中筛选出符合 allergenic_species_list 的 speciesKey
# 因为一个物种可能有多种异名，每个异名对应不同speciesKey
# 最后生成一张表格如下所示
# ---------------------
# species | speciesKey
# ---------------------
# ……
# ---------------------
# 存储在 data/allergen_data_speckesKey.csv 文件中
list_species_df = pd.read_csv("data/list_species.csv", encoding="utf-8")
list_species_df = list_species_df[list_species_df["species"].isin(allergenic_species_list)]
allergenic_speciesKey_df = list_species_df[["familyKey", "family", "genusKey", "genus", "speciesKey", "species"]].reset_index(drop=True)

print(allergenic_speciesKey_df)

allergenic_speciesKey_df.to_csv("data/allergen_data_speciesKey.csv", index=False, encoding="utf-8")
