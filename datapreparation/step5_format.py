# =============================================================================
# 模块目的：为稀疏化后的 GBIF 数据生成稳定 id，并按批次导出 parquet。
# 核心流程：读取 data/GBIF_thinned，删除无用列，压缩文本列，生成 id，分批写出。
# 参考文档：pandas read_parquet/to_parquet 与 hash_pandas_object。
# 输入目录与命名：data/GBIF_thinned/*.parquet，由 step4_spThin.R 生成。
# 输出目录与命名：data/GBIF_formatted/[sha1].parquet，文件名由内容哈希生成。
# 可配置参数：TARGET_DIR、OUTPUT_DIR、ID_COLUMN、BATCH_SIZE、DROP_COLUMNS。
# 重要说明：导出先写临时文件，再按内容哈希重命名，避免重复批次与半写入文件。
# =============================================================================

"""为稀疏化后的 GBIF 数据每行生成稳定 id，再分批导出为 parquet（文件名按内容哈希命名）。"""

from pathlib import Path
import logging
import hashlib
import secrets

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "GBIF_thinned"
OUTPUT_DIR = PROJECT_ROOT / "data" / "GBIF_formatted"
ID_COLUMN = "id"
BATCH_SIZE = 4_000_000  # 导出的文件差不多就是100-200MB之间
DROP_COLUMNS = ["month", "day"]


LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def format_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # 删除配置中指定且实际存在的列，避免后续导出保留无用字段。
    columns_to_drop = [column for column in DROP_COLUMNS if column in df.columns]
    if columns_to_drop:
        df = df.drop(columns=columns_to_drop)
        LOGGER.info("Dropped %s columns: %s", len(columns_to_drop), ", ".join(columns_to_drop))

    # 将文本类 object 列统一转为 category，便于压缩存储并稳定后续导出类型。
    object_columns = df.select_dtypes(include=["object"]).columns.tolist()
    if object_columns:
        df = df.astype({column: "category" for column in object_columns})
        LOGGER.info(
            "Converted %s object columns to category dtype: %s",
            len(object_columns),
            ", ".join(object_columns),
        )

    return df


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
    df = pd.read_parquet(TARGET_DIR)
    LOGGER.info("Loaded %s rows from %s", len(df), TARGET_DIR)

    formatted_df = format_dataframe(df)
    df_with_id = add_id_column(formatted_df)

    exported_files = export_in_batches(df_with_id, OUTPUT_DIR, batch_size)
    LOGGER.info("Finished exporting %s files to %s", exported_files, OUTPUT_DIR)


if __name__ == "__main__":
    main()
