"""Step 5-3：从 GBIF 下载数据按候选物种筛选，为每行生成稳定 id，再分批导出为清洗后的 parquet（文件名按内容哈希命名）。"""

from pathlib import Path
import logging
import hashlib
import secrets

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "GBIF_spThin"
OUTPUT_DIR = PROJECT_ROOT / "data" / "GBIF_cleaned"
ID_COLUMN = "id"
BATCH_SIZE = 5_000_000  # 导出的文件差不多就是100-200MB之间


LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_candidate_species_keys(project_root: Path) -> set[int]:
    # 从候选物种文件中读取 speciesKey，并统一转为可比较的整数集合。
    candidate_file = project_root / "data" / "candidate_species.parquet"
    candidate_df = pd.read_parquet(candidate_file, columns=["speciesKey"])
    species_keys = (
        # 遇到非法值时转为 NaN，随后丢弃，避免筛选阶段出现类型问题。
        pd.to_numeric(candidate_df["speciesKey"], errors="coerce")
        .dropna()
        .astype("int32")
        .tolist()
    )
    return set(species_keys)


def filter_df_by_species_key(df: pd.DataFrame, candidate_species_keys: set[int]) -> pd.DataFrame:
    # 兼容历史数据中不同命名风格：specieskey / speciesKey。
    species_column = "specieskey" if "specieskey" in df.columns else "speciesKey"
    if species_column not in df.columns:
        raise KeyError("Input dataframe must contain 'specieskey' or 'speciesKey' column.")

    # 将物种键转为数值后按候选集合过滤，只返回命中行的副本。
    species_series = pd.to_numeric(df[species_column], errors="coerce")
    mask = species_series.isin(candidate_species_keys)
    return df.loc[mask].copy()


def add_id_column(df: pd.DataFrame) -> pd.DataFrame:
    # 基于整行内容生成稳定哈希，作为无业务含义的唯一索引列。
    df[ID_COLUMN] = pd.util.hash_pandas_object(df, index=False).astype("uint64")
    return df

def hash_file(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    # 分块计算文件 SHA1，避免一次性读取大文件占用过多内存。
    sha1_hash = hashlib.sha1()
    with file_path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            sha1_hash.update(chunk)
    return sha1_hash.hexdigest()


def export_in_batches(df: pd.DataFrame, output_dir: Path, batch_size: int) -> int:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    # 确保输出目录存在，便于分批落盘。
    output_dir.mkdir(parents=True, exist_ok=True)

    export_count = 0
    for start in range(0, len(df), batch_size):
        end = min(start + batch_size, len(df))
        batch_df = df.iloc[start:end]
        # 先写入临时文件，再按内容哈希重命名，避免并发/中断导致脏文件名。
        random_suffix = secrets.token_hex(6)
        tmp_output_file = output_dir / f".tmp_{start}_{end}_{random_suffix}.parquet"
        batch_df.to_parquet(tmp_output_file, index=False)
        file_hash = hash_file(tmp_output_file)
        output_file = output_dir / f"{file_hash}.parquet"
        if output_file.exists():
            # 同内容批次已存在时删除临时文件，避免重复导出。
            tmp_output_file.unlink()
        else:
            tmp_output_file.replace(output_file)
        export_count += 1
        LOGGER.info("Exported batch %s with %s rows to %s", export_count, len(batch_df), output_file)

    return export_count


def main(batch_size: int = BATCH_SIZE) -> None:
    # 读取数据
    candidate_species_keys = load_candidate_species_keys(PROJECT_ROOT)
    df = pd.read_parquet(TARGET_DIR)

    # 筛选目标物种
    filtered_df = filter_df_by_species_key(df, candidate_species_keys)
    filtered_percent = (1 - len(filtered_df) / len(df)) * 100
    LOGGER.info(f"Filtered down to {len(filtered_df)} rows ({filtered_percent:.2f}% filtered out)")
    
    # 构建索引列
    df_with_id = add_id_column(filtered_df)

    # 导出
    exported_files = export_in_batches(df_with_id, OUTPUT_DIR, batch_size)
    LOGGER.info("Finished exporting %s files to %s", exported_files, OUTPUT_DIR)


if __name__ == "__main__":
    main()
