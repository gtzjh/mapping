import logging
import subprocess
from pathlib import Path
from typing import Any

import yaml
from sklearn.model_selection import train_test_split

from data_loader import load_dataset
from models import run_autogluon


LOG_FILE = Path("Results/log")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
    force=True,
)
logger = logging.getLogger(__name__)


Y_NAME = "label"
RANDOM_STATE = 6
RESULTS_DIR = "Results/"
BOUNDING_BOX = {
    "lon_min": None,
    "lon_max": 50.0,
    "lat_min": None,
    "lat_max": None,
}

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
    train_data, test_data = load_dataset(
        dataset_path=Path("data/GBIF_after_GEE/"),
        year=(2024,),
        continent=("Europe"),
        bounding_box=BOUNDING_BOX,
        selected_species_list=SELECTED_SPECIES_LIST,
        taxonomic_level="genus"
    )
    
    run_autogluon(
        train_data=train_data,
        test_data=test_data,
        results_dir=RESULTS_DIR,
        y_name=Y_NAME,
    )


if __name__ == "__main__":
    main()

    # 实验结束以后，就要启动脚本确保实例在运行，以免被关停
    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(["bash", "./run.sh"], check=True, cwd=repo_root)
