import logging
import subprocess
from pathlib import Path
from typing import Literal

from data_loader import load_dataset
from evaluator import Evaluator
from models import run_autogluon
from taxon_config import load_target_taxon


LOG_FILE = Path("Results/log")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
    force=True,
)
logger = logging.getLogger(__name__)


# 目标分类级别："species" / "genus" / "family"
TARGET_LEVEL: Literal["species", "genus", "family"] = "species"
DATASET_PATH = Path("data/GBIF_after_GEE/")  # 训练数据目录，需包含 parquet 文件
YEAR = (2024,)                               # 年份筛选，None 表示不限制
CONTINENT = ("Europe",)                      # 大洲筛选，None 表示不限制
Y_NAME = "label"                             # 标签列名
# NEGATIVE_KEEP_RECORDS_PER_GRID = 10        # 每个空间网格最多保留的负样本记录数
# GRID_STEP = 0.1                            # 按网格划分时的网格边长（单位：度）
GRID_STEP_CANDIDATE = (
    # 0.01, 0.05, 0.5
    0.1,
)
BOUNDING_BOX: dict[str, float | None] = {    # 经纬度边界框筛选，None 表示不限制该方向
    "lon_min": -10.000,
    "lon_max": 50.000,
    "lat_min": 35.0000,
    "lat_max": 70.000,
}
NAGATIVE_SAMPLE_RATIO = 10                   # 不同科负样本被下采样到正样本的多少倍

PROBLEM_TYPE = "binary"                      # AutoGluon 训练任务类型
EVAL_METRIC = "average_precision"            # AutoGluon 调参与模型选择指标
PRESETS = "best_quality"                     # AutoGluon 训练预设
TIME_LIMIT = 3600 * 10                       # AutoGluon 最大训练时间（秒）
NUM_CPUS = 100                               # AutoGluon 可使用的 CPU 数量

THRESHOLD_OPTIMIZED_METRIC = "f1"            # 用来做阈值调优的指标
# 空间切分、负采样和 AutoGluon 可接收的随机入口共用随机种子。
RANDOM_STATE = 42


def main() -> None:
    for i in load_target_taxon(TARGET_LEVEL):
        for _grid_step in GRID_STEP_CANDIDATE:  # 对不同的网格大小都做一遍
            logger.info(
                f"============================================ Start: {str(i)} | {str(_grid_step)} ============================================"
            )
            # 结果保存目录
            results_dir = Path(f"Results/{i.replace(' ', '_')}_{str(_grid_step)}")
            results_dir.mkdir(parents=True, exist_ok=True)

            (
                train_data,
                val_data,
                test_inaturalist_data,
                test_non_inaturalist_data,
            ) = load_dataset(
                dataset_path=DATASET_PATH,
                year=YEAR,
                continent=CONTINENT,
                bounding_box=BOUNDING_BOX,
                target_level=TARGET_LEVEL,
                target_taxon=i,
                # negative_keep_records_per_grid=NEGATIVE_KEEP_RECORDS_PER_GRID,
                grid_step=_grid_step,
                random_state=RANDOM_STATE,
                negative_sample_ratio=NAGATIVE_SAMPLE_RATIO,
            )
            logger.info(
                "\n".join(
                    (
                        "Training config:",
                        f"  Target:           {TARGET_LEVEL}: {i}",
                        f"  Year:             {YEAR}",
                        f"  Continent:        {CONTINENT}",
                        f"  Boundary:         {BOUNDING_BOX}",
                        f"  Grid step:        {_grid_step}",
                        f"  Negative_ratio:   {NAGATIVE_SAMPLE_RATIO}",
                        f"  Random_state:     {RANDOM_STATE}",
                        f"  AutoGluon:        problem_type: {PROBLEM_TYPE} / eval_metric: {EVAL_METRIC} / presets: {PRESETS}",
                        f"  Time limit:       {TIME_LIMIT}s",
                        f"  CPUs:             {NUM_CPUS}",
                        f"  Threshold_metric: {THRESHOLD_OPTIMIZED_METRIC}",
                    )
                )
            )

            # 训练
            # 使用完整验证集作为 AutoGluon 调参数据集
            predictor = run_autogluon(
                train_data=train_data,
                val_data=val_data,
                results_dir=results_dir,
                y_name=Y_NAME,
                positive_class=i,
                problem_type=PROBLEM_TYPE,
                eval_metric=EVAL_METRIC,
                presets=PRESETS,
                time_limit=TIME_LIMIT,
                num_cpus=NUM_CPUS,
                random_state=RANDOM_STATE,
            )

            # 评估
            evaluator = Evaluator(
                predictor=predictor,
                positive_class=i,
            )
            # 使用完整验证集通过 AutoGluon 筛选正类决策阈值
            decision_threshold = float(
                predictor.calibrate_decision_threshold(
                    data=val_data,
                    metric=THRESHOLD_OPTIMIZED_METRIC,
                    subsample_size=None,
                    verbose=False,
                )
            )
            logger.info(
                f"Selected decision threshold: {THRESHOLD_OPTIMIZED_METRIC}: {decision_threshold:.6f}"
            )

            # 使用筛选后的阈值评估
            evaluation_splits = (
                ("Train", train_data, "train"),
                ("Validation", val_data, "validation"),
                ("Test iNaturalist", test_inaturalist_data, "test_inaturalist"),
                ("Test non-iNaturalist", test_non_inaturalist_data, "test_non_inaturalist"),
            )
            for split_name, split_data, file_stem in evaluation_splits:
                evaluator.evaluate_split(
                    split_name=split_name,
                    data=split_data,
                    y_name=Y_NAME,
                    decision_threshold=decision_threshold,
                    prediction_csv_path=results_dir / f"{file_stem}_predictions.csv",
                    pr_curve_path=results_dir / f"{file_stem}_pr_curve.jpg",
                    confusion_matrix_path=results_dir / f"{file_stem}_confusion_matrix.jpg",
                    precision_at_k_values=(1, 3, 5),
                )

            # 清除多余的文件释放空间
            predictor.save_space()
            logger.info(f"============================================ Finished: {str(i)} | {str(_grid_step)}  ============================================\n\n\n")


if __name__ == "__main__":
    main()

    # 实验结束以后，就要启动脚本确保实例在运行，以免被关停
    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(["bash", "./run.sh", "80"], check=True, cwd=repo_root)
