from pathlib import Path

import pandas as pd

SELECTED_SPECIES_LIST = (
    "Plantago lanceolata",
    "Dactylis glomerata",
    "Corylus avellana",
    "Holcus lanatus",
    "Alnus glutinosa",
    "Artemisia vulgaris",
    "Daucus carota",
    "Betula pendula",
    "Castanea sativa",
    "Juglans regia",
    "Phleum pratense",
    "Poa pratensis",
    "Lolium perenne",
    "Ambrosia artemisiifolia",
    "Ligustrum vulgare",
    "Prunus avium",
    "Chenopodium album",
    "Amaranthus retroflexus",
    "Syringa vulgaris",
    "Malus domestica",
    "Quercus ilex",
)



def main() -> None:
    parquet_path = Path("data/GBIF_after_GEE/global_2024.parquet")
    df = pd.read_parquet(parquet_path, dtype_backend="pyarrow")
    df.dropna(inplace=True)

    # 计算 URBAN == True 的记录数量和比例
    total_count = len(df)
    urban_true_count = (df["URBAN"] == True).sum()
    urban_true_ratio = urban_true_count / total_count * 100

    print(f"全样本记录数: {total_count}")
    print(f"URBAN == True 的记录数: {urban_true_count}")
    print(f"比例: {urban_true_ratio:.2f}%")
    print()

    # 计算 URBAN == True 且 species 在 SELECTED_SPECIES_LIST 中的记录数
    urban_true_df = df[df["URBAN"] == True]
    selected_species_count = (urban_true_df["species"].isin(SELECTED_SPECIES_LIST)).sum()
    
    print(f"URBAN == True 的记录数: {len(urban_true_df)}")
    print(f"其中 species 在 SELECTED_SPECIES_LIST 中的记录数: {selected_species_count}")
    if len(urban_true_df) > 0:
        selected_ratio = selected_species_count / len(urban_true_df) * 100
        print(f"占 URBAN == True 的比例: {selected_ratio:.2f}%")

if __name__ == "__main__":
    main()
