"""实验主入口：从 experiments.yml 读取配置并依次执行三阶段流程。

三阶段流程：
1. 数据清洗（clean_data）：加载、年份/不确定性筛选、补充生态区域字段。
2. 数据集组装（assemble_dataset）：可选区域筛选、正负样本拆分与匹配。
3. 实验管道（run_experiment）：划分训练/测试集并调用 AutoGluon 训练。

experiments.yml 格式：
  iterative_params:
    <param_name>: [val1, val2, ...]   # 每个元素对应一次迭代
  fixed_params:
    <param_name>: <value>             # 所有运行共享的固定值

所有迭代参数的笛卡尔积构成完整的实验集合。
"""

import itertools
import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from sklearn.model_selection import train_test_split

from data_clean import clean
from data_loader import load
from models import run_autogluon


logger = logging.getLogger(__name__)
log_path = Path("Results/log")
log_path.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(),
    ],
    force=True,
)


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load experiment configuration from YAML."""
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError("experiments.yml must be a mapping.")
    return config


def _build_runs(
    iterative_params: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Build the Cartesian product of all iterative parameters.

    Args:
        iterative_params: Mapping of param name to list of possible values.

    Returns:
        list[dict[str, Any]]: One dict per run with a concrete value for each
            iterative parameter.
    """
    if not iterative_params:
        return [{}]
    keys = list(iterative_params.keys())
    value_lists = [iterative_params[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]


def _run_id(run_params: dict[str, Any]) -> str:
    """Build a human-readable run identifier from iterative param values."""
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    parts = [timestamp]
    for key, value in run_params.items():
        if isinstance(value, (list, tuple)):
            slug = "_".join(str(v).lower().replace(" ", "_") for v in value)
        else:
            slug = str(value).lower().replace(" ", "_")
        parts.append(f"{key[:3]}_{slug}")
    return "__".join(parts)


def main() -> None:
    """Run all experiments from the Cartesian product of iterative_params."""
    

    # =============================== 读取配置 ===============================
    CONFIG_PATH = Path(__file__).parent / "experiments.yml"
    config = _load_config(CONFIG_PATH)

    raw_iterative_params = config.get("iterative_params")
    raw_fixed_params = config.get("fixed_params")

    if raw_iterative_params is None:
        raw_iterative_params = {}
    if raw_fixed_params is None:
        raw_fixed_params = {}

    if not isinstance(raw_iterative_params, dict):
        raise ValueError("experiments.yml: iterative_params must be a mapping.")
    if not isinstance(raw_fixed_params, dict):
        raise ValueError("experiments.yml: fixed_params must be a mapping.")

    iterative_params: dict[str, list[Any]] = raw_iterative_params
    fixed_params: dict[str, Any] = raw_fixed_params

    # =============================== 构建实验组合 ===============================
    runs = _build_runs(iterative_params)
    logger.info("Total experiments: %s", len(runs))

    # =============================== 执行实验 ===============================
    for run_params in runs:
        params = {**fixed_params, **run_params}
        rid = _run_id(run_params)
        results_dir = Path("Results") / rid

        logger.info("\n\n\n[run_id=%s] START params=%s", rid, run_params)

        try:
            # =============================== 数据清洗 ===============================
            logger.info("==== 阶段 1: 数据清洗 [run_id=%s] ====", rid)
            cleaned = clean(
                target_year=params.get("years"),
                max_uncertainty=float(params.get("max_uncertainty")),
                continents=params.get("continents"),
                region_codes=params.get("filter_region_codes"),
                biome_names=params.get("BIOME_NAME"),
            )
            logger.info("==== 阶段 1: 完成清洗，清洗后数据 %s 条 [run_id=%s] ====", len(cleaned), rid)

            # =============================== 数据集组装 ===============================
            logger.info("==== 阶段 2: 数据集组装 [run_id=%s] ====", rid)
            dataset = load(
                clean_df=cleaned,
                target_species=params.get("target_species"),
                min_species_records=int(params["min_species_records"]),
                match_negative_by=params.get("match_negative_by", "all"),
            )
            # 只保留必要的波段
            band_cols = [f"A{i:02d}" for i in range(64)]
            coord_cols = [c for c in ("longitude", "latitude") if c in dataset.columns]
            keep_cols = [c for c in ["species", *coord_cols, *band_cols] if c in dataset.columns]
            dataset = dataset.loc[:, keep_cols]
            logger.info("==== 阶段 2: 完成数据集组装，数据集 %s 条 [run_id=%s] ====", len(dataset), rid)

            # =============================== 执行实验 ===============================
            logger.info("==== 阶段 3: 执行实验 [run_id=%s] ====", rid)
            y_name: str = params["y_name"]
            random_state = int(params["random_state"])

            train_data, test_data = train_test_split(
                dataset,
                test_size=0.2,
                random_state=random_state,
                shuffle=True,
                stratify=dataset[y_name],
            )
            run_autogluon(
                train_data=train_data,
                test_data=test_data,
                results_dir=results_dir,
                y_name=y_name,
            )
            logger.info("==== 阶段 3: 完成实验 [run_id=%s] ====", rid)

            logger.info("[run_id=%s] DONE", rid)

        except Exception as exc:
            logger.exception("[run_id=%s] FAILED: %s: %s", rid, type(exc).__name__, exc)


if __name__ == "__main__":
    main()
    repo_root = Path(__file__).resolve().parent.parent
    subprocess.run(["bash", "./run.sh"], check=True, cwd=repo_root)
