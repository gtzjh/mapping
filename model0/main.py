import logging
import subprocess
from pathlib import Path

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
BOUNDING_BOX = {
    "lon_min": None,
    "lon_max": 50.0,
    "lat_min": None,
    "lat_max": None,
}

SELECTED_SPECIES = (
    "Juniperus oxycedrus",
    "Juglans regia",
    "Olea europaea",
    "Castanea sativa",
    "Corylus avellana",
    "Quercus ilex",
    "Alnus glutinosa",
    "Plantago lanceolata",
    "Betula pendula",
    "Parietaria judaica",
    "Daucus carota",    
    "Ligustrum vulgare",
    "Syringa vulgaris",
    "Prunus avium",
    "Chenopodium album",
    "Amaranthus retroflexus",
    "Sinapis alba",
    "Papaver somniferum",
    "Brassica rapa",
    "Fagopyrum esculentum",
    "Sorghum halepense",
    # 下面这些是在此前的测试中发现训练、验证和测试集都精度很低，模型没有学到任何东西
    # "Malus domestica",
    # "Dactylis glomerata",
    # "Ambrosia artemisiifolia",
    # "Artemisia vulgaris",
    # "Holcus lanatus",
    # "Phleum pratense",
    # "Poa pratensis",
    # "Lolium perenne",
)


def main() -> None:
    for i in SELECTED_SPECIES:

        results_dir = Path(f"Results/{i.replace(" ", "_")}")
        results_dir.mkdir(parents=True, exist_ok=True)
        
        train_data, val_data, test_data = load_dataset(
            dataset_path=Path("data/GBIF_after_GEE/"),
            year=(2024,),
            continent=("Europe"),
            bounding_box=BOUNDING_BOX,
            selected_species=i,
        )
        
        train_data.to_csv(results_dir / "train.csv", encoding="utf-8")
        val_data.to_csv(results_dir / "val.csv", encoding="utf-8")
        test_data.to_csv(results_dir / "test.csv", encoding="utf-8")

        run_autogluon(
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            results_dir=results_dir,
            y_name=Y_NAME,
        )


if __name__ == "__main__":
    main()

    # 实验结束以后，就要启动脚本确保实例在运行，以免被关停
    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(["bash", "./run.sh"], check=True, cwd=repo_root)
