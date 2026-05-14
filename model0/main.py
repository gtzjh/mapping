import logging
import subprocess
from pathlib import Path

from data_loader import load_dataset
from models import run_autogluon
from taxon_config import load_target_taxon


LOG_FILE = Path("Results/log")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
    force=True,
)
logger = logging.getLogger(__name__)


TARGET_LEVEL = "species"                     # 目标分类级别："species" / "genus" / "family"
DATASET_PATH = Path("data/GBIF_after_GEE/")  # 训练数据目录，需包含 parquet 文件
YEAR = (2024,)                               # 年份筛选，None 表示不限制
CONTINENT = ("Europe",)                      # 大洲筛选，None 表示不限制
Y_NAME = "label"                             # 标签列名
NEGATIVE_SAMPLE_MULTIPLIER = 5               # 负样本目标数 = 正类数 × 该倍数
# 经纬度边界框筛选，None 表示不限制该方向
BOUNDING_BOX = {
    "lon_min": None,
    "lon_max": 50.0,
    "lat_min": None,
    "lat_max": None,
}


def main() -> None:
    for i in load_target_taxon(TARGET_LEVEL):
        results_dir = Path(f"Results/{i.replace(' ', '_')}")
        results_dir.mkdir(parents=True, exist_ok=True)

        train_data, val_data, test_data = load_dataset(
            dataset_path=DATASET_PATH,
            year=YEAR,
            continent=CONTINENT,
            bounding_box=BOUNDING_BOX,
            target_level=TARGET_LEVEL,
            target_taxon=i,
            negative_sample_multiplier=NEGATIVE_SAMPLE_MULTIPLIER,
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
