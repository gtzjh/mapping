"""Validate GSE V2 chunk outputs against the legacy GSE.csv file."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNK_DIR_CANDIDATES = [
    PROJECT_ROOT / "data" / "GSE",
]
DEFAULT_GSE_CSV_PATH = PROJECT_ROOT / "data" / "GSE.csv"
EMBEDDING_FEATURE_COLUMNS = [f"A{i:02d}" for i in range(64)]
EXTRA_FEATURE_COLUMNS = [
    "landsat_evi_p95", 
    # "landsat_bai", 
    "dynamic_world_label"
    ]
FEATURE_COLUMNS = EMBEDDING_FEATURE_COLUMNS + EXTRA_FEATURE_COLUMNS
COORDINATE_COLUMNS = ["latitude", "longitude"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare parquet chunk outputs from step5_fetch_GSE_V2.py with data/GSE.csv.",
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=None,
        help="Directory that contains V2 parquet chunk files.",
    )
    parser.add_argument(
        "--gse-csv",
        type=Path,
        default=DEFAULT_GSE_CSV_PATH,
        help="Path to the legacy GSE.csv file.",
    )
    return parser.parse_args()


def resolve_chunks_dir(chunks_dir: Path | None) -> Path:
    """Resolve the chunk directory path."""
    if chunks_dir is not None:
        return chunks_dir

    for candidate in DEFAULT_CHUNK_DIR_CANDIDATES:
        if candidate.exists():
            return candidate
    return DEFAULT_CHUNK_DIR_CANDIDATES[0]


def load_v2_chunk_dataframe(chunks_dir: Path) -> pd.DataFrame:
    """Load the parquet dataset directory into one DataFrame."""
    if not chunks_dir.exists():
        raise FileNotFoundError(f"找不到 parquet 目录: {chunks_dir}")
    if not chunks_dir.is_dir():
        raise NotADirectoryError(f"给定路径不是目录: {chunks_dir}")

    combined_df = pd.read_parquet(chunks_dir)
    return normalize_id_column(combined_df, dataframe_name="V2 parquet 数据")


def load_gse_csv_dataframe(gse_csv_path: Path) -> pd.DataFrame:
    """Load the legacy GSE.csv file."""
    if not gse_csv_path.exists():
        raise FileNotFoundError(f"找不到 GSE.csv 文件: {gse_csv_path}")

    gse_df = pd.read_csv(gse_csv_path, encoding="utf-8")
    return normalize_id_column(gse_df, dataframe_name="GSE.csv")


def normalize_id_column(df: pd.DataFrame, *, dataframe_name: str) -> pd.DataFrame:
    """Normalize the ID column (record_id or sample_id) to a consistent format.
    
    - record_id: kept as string
    - sample_id: converted to int (legacy support)
    """
    normalized_df = df.copy()
    
    if "record_id" in normalized_df.columns:
        normalized_df["record_id"] = normalized_df["record_id"].astype(str)
        normalized_df = normalized_df.dropna(subset=["record_id"]).copy()
        return normalized_df
    
    if "sample_id" in normalized_df.columns:
        normalized_df["sample_id"] = pd.to_numeric(normalized_df["sample_id"], errors="coerce").astype("Int64")
        normalized_df = normalized_df.dropna(subset=["sample_id"]).copy()
        normalized_df["sample_id"] = normalized_df["sample_id"].astype(int)
        return normalized_df
    
    raise ValueError(f"{dataframe_name} 缺少 record_id 或 sample_id 列")


def ensure_feature_columns(df: pd.DataFrame, *, dataframe_name: str) -> None:
    """Ensure that all expected feature columns exist in the DataFrame."""
    missing_columns = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{dataframe_name} 缺少特征列: {missing_columns}")


def resolve_coordinate_value(
    *,
    v2_record: dict[str, Any],
    gse_record: dict[str, Any],
    column_name: str,
) -> Any:
    """Resolve the coordinate value from V2 first, then fallback to legacy data."""
    v2_value = v2_record.get(column_name)
    if not pd.isna(v2_value):
        return v2_value

    gse_value = gse_record.get(column_name)
    if not pd.isna(gse_value):
        return gse_value

    return pd.NA


def are_values_equal(left_value: Any, right_value: Any) -> bool:
    """Compare two values while treating missing values as equal."""
    if pd.isna(left_value) and pd.isna(right_value):
        return True

    if pd.isna(left_value) or pd.isna(right_value):
        return False

    if isinstance(left_value, (int, float)) and isinstance(right_value, (int, float)):
        return math.isclose(float(left_value), float(right_value), rel_tol=1e-3, abs_tol=1e-4)

    return left_value == right_value


def validate_feature_values(v2_df: pd.DataFrame, gse_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare records after matching the intersection of ID values (record_id or sample_id)."""
    id_column = "record_id" if "record_id" in v2_df.columns else "sample_id"
    
    v2_ids = set(v2_df[id_column].tolist())
    gse_ids = set(gse_df[id_column].tolist())
    common_ids = v2_ids & gse_ids

    v2_records = {
        record[id_column]: record
        for record in v2_df.loc[v2_df[id_column].isin(common_ids)].to_dict("records")
    }
    gse_records = {
        record[id_column]: record
        for record in gse_df.loc[gse_df[id_column].isin(common_ids)].to_dict("records")
    }

    mismatch_records: list[dict[str, Any]] = []
    missing_records = [
        {id_column: id_val}
        for id_val in sorted(v2_ids - common_ids)
    ]

    for id_val in tqdm(sorted(common_ids)):
        v2_record = v2_records[id_val]
        gse_record = gse_records[id_val]
        for feature_column in FEATURE_COLUMNS:
            if are_values_equal(v2_record.get(feature_column), gse_record.get(feature_column)):
                continue

            mismatch_records.append(
                {
                    id_column: id_val,
                    "latitude": resolve_coordinate_value(
                        v2_record=v2_record,
                        gse_record=gse_record,
                        column_name="latitude",
                    ),
                    "longitude": resolve_coordinate_value(
                        v2_record=v2_record,
                        gse_record=gse_record,
                        column_name="longitude",
                    ),
                    "feature_column": feature_column,
                    "v2_value": v2_record.get(feature_column),
                    "gse_csv_value": gse_record.get(feature_column),
                }
            )

    mismatch_df = pd.DataFrame(mismatch_records)
    missing_df = pd.DataFrame(missing_records)
    return mismatch_df, missing_df


def print_summary(
    *,
    v2_df: pd.DataFrame,
    gse_df: pd.DataFrame,
    mismatch_df: pd.DataFrame,
    missing_df: pd.DataFrame,
) -> None:
    """Print a concise validation summary."""
    id_column = "record_id" if "record_id" in v2_df.columns else "sample_id"
    
    matched_row_count = len(v2_df) - len(missing_df)
    mismatch_id_count = (
        mismatch_df[id_column].nunique()
        if not mismatch_df.empty and id_column in mismatch_df.columns
        else 0
    )

    print(f"V2 parquet 总行数: {len(v2_df)}")
    print(f"GSE.csv 总行数: {len(gse_df)}")
    print(f"成功匹配 {id_column} 的行数: {matched_row_count}")
    print(f"存在特征差异的 {id_column} 数量: {mismatch_id_count}")
    print(f"总特征差异条数: {len(mismatch_df)}")

    if not mismatch_df.empty:
        print("\n前 300 条特征差异:")
        print(mismatch_df.head(300).to_string(index=False))


def main() -> None:
    """Run the validation workflow."""
    args = parse_args()
    chunks_dir = resolve_chunks_dir(args.chunks_dir)
    v2_df = load_v2_chunk_dataframe(chunks_dir)
    gse_df = load_gse_csv_dataframe(args.gse_csv)

    ensure_feature_columns(v2_df, dataframe_name="V2 parquet 数据")
    ensure_feature_columns(gse_df, dataframe_name="GSE.csv")

    mismatch_df, missing_df = validate_feature_values(v2_df, gse_df)
    print_summary(v2_df=v2_df, gse_df=gse_df, mismatch_df=mismatch_df, missing_df=missing_df)


if __name__ == "__main__":
    main()
