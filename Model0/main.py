import logging
from pathlib import Path

import pandas as pd

from data_loader import load_data
from models import run_autogluon, run_mymodels

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    YEARS: list[int | tuple[int, ...]] = [
        # 2017, 2018, 2019, 
        # 2020, 2021, 2022, 2023, 2024,
        # (2022, 2023, 2024),
        (2020, 2021, 2022, 2023, 2024),
    ]
    CONTINENTS = (["Europe", "North America"], None)
    RANDOM_STATE = 42

    _log_path = Path("Results/log")
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(_log_path, encoding="utf-8")],
    )

    # =============================================================================================
    # Process each year
    for year in YEARS:
        for continent in CONTINENTS:
            logger.info(f"\n\n\n================================Starting Year(s): {year} | Continent(s): {continent}================================\n")

            if isinstance(year, int):
                year_name = str(year)
            elif isinstance(year, tuple):
                year_name = f"{year[0]}-{year[-1]}"
            else:
                logger.warning(f"Invalid year format: {year}, skipping")
                continue

            base_results_dir = Path(f"Results/{year_name}/")

            try:
                # Load and preprocess data
                '''
                exclude_species_list = [
                    "Parietaria judaica", "Plantago lanceolata", "Poa pratensis",
                    "Phleum pratense", "Dactylis glomerata", "Lolium perenne",
                    'Triticum aestivum',
                    'Betula pendula'
                ]
                '''

                data = load_data(
                    data_path="data/GSE.csv",
                    allergen_path="data/allergen_data_speciesKey.csv",
                    region_shapefile_path="data/GISData/regions/ISO3166A2_4326.shp",
                    filter_continents = continent,
                    target_year=year,
                    max_uncertainty=15.0,
                    # exclude_species=exclude_species_list,
                )

                if isinstance(year, int):
                    input_data = data[data["year"] == year]
                elif isinstance(year, tuple):
                    input_data = data[data["year"].isin(year)]

                '''
                # Remove duplicate geographic records
                input_data = input_data.drop_duplicates(
                    subset=["species", "latitude", "longitude"]
                )
                '''

                logger.info(f"Processing year(s): {year_name} with {len(input_data)} records")

                # Sample input_data for debugging
                species_list = input_data["species"].unique()
                sampled_data = []
                for species in species_list:
                    species_data = input_data[input_data["species"] == species]
                    if len(species_data) >= 30:
                        sampled_species = species_data.sample(n=30, random_state=RANDOM_STATE)
                        sampled_data.append(sampled_species)
                input_data = pd.concat(sampled_data, ignore_index=True) if sampled_data else input_data

                # input_data.to_csv("test.csv", index=False, encoding="utf-8")

                # Run AutoGluon
                logger.info(f"\n==================Starting AutoGluon training for year {year_name} | continent {continent}==================")
                '''
                run_autogluon(
                    input_data=input_data,
                    results_dir=base_results_dir,
                    y_name="species",
                    random_state=RANDOM_STATE,
                )
                '''

            except Exception as exc:
                logger.exception(f"Year {year_name} failed: {type(exc).__name__}: {exc}")

            logger.info(f"\n================================Year {year_name} | continent {continent} completed================================\n\n\n")
        # =============================================================================================
