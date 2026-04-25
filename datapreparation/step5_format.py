# =============================================================================
# 模块目的：逐个格式化输入目录下的 GBIF parquet 文件，并按 DATA_SCHEMA 统一列名与数据类型。
# 核心流程：遍历 INPUT_DIR 下的 parquet 文件；只保留 DATA_SCHEMA 中声明的列，按其顺序和类型写出同名文件，并生成稳定 id。
# 参考文档：pandas read_parquet/to_parquet 与 hash_pandas_object。
# 输入目录与命名：默认读取 data/GBIF_clean/*.parquet。
# 输出目录与命名：默认写入 data/GBIF_format/[input_name].parquet，与输入文件一一对应。
# 可配置参数：INPUT_DIR、OUTPUT_DIR、INPUT_FILE_PATTERN、DATA_SCHEMA、ID_COLUMN。
# 重要说明：DATA_SCHEMA 的 key 决定输出列和顺序；不在 key 中的列会被丢弃，缺失的必需列会报错。
# =============================================================================

"""逐个格式化 GBIF parquet 文件，并为每行生成稳定 id。"""

import logging
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 输入 parquet 文件目录；默认处理 step4 生成的清洗结果。
INPUT_DIR = PROJECT_ROOT / "data" / "GBIF_clean"

# 输出 parquet 文件目录；输出文件名与输入文件名一一对应。
OUTPUT_DIR = PROJECT_ROOT / "data" / "GBIF_format"

# 输入目录中需要处理的文件匹配模式。
INPUT_FILE_PATTERN = "*.parquet"

# 稳定记录标识列名。
ID_COLUMN = "id"

# 输出列与 dtype 的统一定义
DATA_SCHEMA = {
    "specieskey": "int32",
    "countryCode": "category",
    "decimalLatitude": "float64",
    "decimalLongitude": "float64",
    "coordinateUncertaintyInMeters": "float64",
    "datasetKey": "string",
    "phylum": "string",
    "class": "string",
    "order": "string",
    "family": "string",
    "genus": "string",
    "species": "string",
    "scientificName": "string",
    "year": "int32",
    ID_COLUMN: "uint64",
}

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def format_dataframe(
    df: pd.DataFrame,
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
) -> pd.DataFrame:
    """格式化单个 DataFrame。

    Args:
        df: 输入数据表。
        data_schema: 输出列名到目标 dtype 的映射。
        id_column: 稳定 id 的输出列名。

    Returns:
        仅保留 data_schema 中声明的输入列，并按 schema 统一 dtype 的数据表。

    Raises:
        ValueError: data_schema 不包含 id_column 时抛出。
        KeyError: 输入数据缺少 data_schema 声明的必需列时抛出。
    """
    # 确保 schema 包含生成的稳定 id 列。
    if id_column not in data_schema:
        raise ValueError(f"DATA_SCHEMA must include the id column: {id_column}")

    # 按 schema 顺序保留输入列，id 列在后续单独追加。
    input_columns = [
        column for column in data_schema.keys() if column != id_column
    ]

    # 输入缺少任何必须列时，直接报错，避免 silently 产出不完整数据。
    missing_columns = [column for column in input_columns if column not in df.columns]
    if missing_columns:
        raise KeyError(
            "Input DataFrame is missing required columns: "
            + ", ".join(missing_columns)
        )

    # 只保留 schema 中声明的列，并按 schema 顺序重排。
    formatted_df = df.loc[:, input_columns].copy()

    # 统一输入列的数据类型。
    formatted_df = formatted_df.astype(
        {column: data_schema[column] for column in input_columns}
    )

    return formatted_df


def add_id_column(
    df: pd.DataFrame,
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
) -> pd.DataFrame:
    """为单个 DataFrame 添加基于行内容的稳定 id 列。

    Args:
        df: 输入数据表。
        data_schema: 输出列名到目标 dtype 的映射。
        id_column: 稳定 id 的输出列名。

    Returns:
        附加稳定 id 列，并按 schema 重新排序后的数据表。

    Raises:
        ValueError: data_schema 不包含 id_column 时抛出。
    """
    # 确保 schema 包含生成的稳定 id 列。
    if id_column not in data_schema:
        raise ValueError(f"DATA_SCHEMA must include the id column: {id_column}")

    # 复制输入数据，避免在原表上追加列。
    df_with_id = df.copy()

    # 基于整行内容生成稳定哈希；先排除可能已存在的 id 列，避免哈希值被污染。
    content_df = df_with_id.drop(columns=[id_column], errors="ignore")
    df_with_id[id_column] = pd.util.hash_pandas_object(
        content_df,
        index=False,
    ).astype(data_schema[id_column])

    # 按 schema 顺序输出，确保列名、列数和顺序稳定。
    return df_with_id.loc[:, list(data_schema.keys())]


def process_file(
    input_file: Path,
    output_file: Path,
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
) -> Path:
    """处理一个 parquet 文件。

    Args:
        input_file: 输入 parquet 文件路径。
        output_file: 输出 parquet 文件路径。
        data_schema: 输出列名到目标 dtype 的映射。
        id_column: 稳定 id 的输出列名。

    Returns:
        已写出的 parquet 文件路径。

    Raises:
        FileNotFoundError: 输入 parquet 文件不存在时抛出。
    """
    # 校验输入文件存在。
    if not input_file.is_file():
        raise FileNotFoundError(f"Input parquet file does not exist: {input_file}")

    # 读取单个 parquet 文件。
    df = pd.read_parquet(input_file)
    LOGGER.info("Loaded %s rows from %s", len(df), input_file)

    # 执行列筛选和类型统一。
    formatted_df = format_dataframe(
        df,
        data_schema=data_schema,
        id_column=id_column,
    )

    # 添加稳定 id 列。
    df_with_id = add_id_column(
        formatted_df,
        data_schema=data_schema,
        id_column=id_column,
    )

    # 创建输出目录并写出单个 parquet 文件。
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_with_id.to_parquet(output_file, index=False)
    LOGGER.info("Wrote %s rows to %s", len(df_with_id), output_file)
    return output_file


def process_directory(
    input_dir: Path = INPUT_DIR,
    output_dir: Path = OUTPUT_DIR,
    input_file_pattern: str = INPUT_FILE_PATTERN,
    data_schema: dict[str, object] = DATA_SCHEMA,
    id_column: str = ID_COLUMN,
) -> list[Path]:
    """遍历输入目录，按文件逐个调用单文件处理流程。

    Args:
        input_dir: 输入 parquet 文件目录。
        output_dir: 输出 parquet 文件目录。
        input_file_pattern: 输入文件匹配模式。
        data_schema: 输出列名到目标 dtype 的映射。
        id_column: 稳定 id 的输出列名。

    Returns:
        已写出的 parquet 文件路径列表。

    Raises:
        NotADirectoryError: 输入目录不存在时抛出。
        FileNotFoundError: 输入目录下没有匹配文件时抛出。
    """
    # 校验输入目录存在。
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    # 按文件名排序，确保处理顺序稳定。
    output_paths: list[Path] = []
    for input_file in sorted(input_dir.glob(input_file_pattern)):
        # 跳过匹配结果中的非文件路径。
        if not input_file.is_file():
            continue

        # 为每个输入文件构造同名输出文件路径。
        output_file = output_dir / input_file.name

        # 逐个处理文件，避免一次性读取整个目录的数据。
        output_paths.append(
            process_file(
                input_file,
                output_file,
                data_schema=data_schema,
                id_column=id_column,
            )
        )

    # 输入目录中没有可处理文件时显式报错。
    if not output_paths:
        raise FileNotFoundError(
            f"No input files matched {input_file_pattern} in {input_dir}"
        )

    # 记录目录处理摘要。
    LOGGER.info(
        "Finished formatting %s files from %s to %s",
        len(output_paths),
        input_dir,
        output_dir,
    )
    return output_paths


def main(
    input_dir: Path = INPUT_DIR,
    output_dir: Path = OUTPUT_DIR,
    data_schema: dict[str, object] = DATA_SCHEMA,
) -> None:
    """使用模块顶部配置的输入目录和输出目录运行。

    Args:
        input_dir: 输入 parquet 文件目录。
        output_dir: 输出 parquet 文件目录。
        data_schema: 输出列名到目标 dtype 的映射。
    """
    # 调用目录级处理入口。
    process_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        data_schema=data_schema,
    )


if __name__ == "__main__":
    main()
