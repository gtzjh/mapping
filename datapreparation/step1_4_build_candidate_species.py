"""基于 WCVP/GIFT 清单生成候选物种表并标准化生活型.

读取 WCVP_INPUT 指定的 CSV 并按 WCVP_INPUT_COLUMNS 选择列。
默认输入为 sync/step1_3_0_wcvp/selected_species_from_wcvp_and_GIFT.csv。
读取时保留合法字符串 NA。仅保留 GBIF 已接受且有 speciesKey 的记录。
按 LIFEFORM_KEYWORDS 映射 tree、shrub、herb 三种生活型。
草本术语集中在 HERB_KEYWORDS。
优先使用 GIFT 描述。未匹配时回退到 WCVP 描述。两者均未匹配的行被过滤。
按原行序和 OUTPUT_COLUMNS 写入 OUTPUT 指定的 Parquet 文件。
默认输出为 sync/step1_3_combine_species/candidate_species.parquet。
同目录的 step1_3_combine_species.log 记录运行过程。
"""

from collections.abc import Callable
from contextlib import ExitStack
import logging
from operator import methodcaller
from pathlib import Path
import sys
import time
from types import TracebackType
from typing import TYPE_CHECKING, TypeVar

import pandas as pd

RowT = TypeVar("RowT")

if TYPE_CHECKING:
    from mypy_extensions import Arg
    from pandas._typing import NDFrameT as TraitRow

    from typings import pandas_csv
    from typings import pandas_missing

    _TraitCallback = Callable[[Arg(RowT, "row")], str | None]
else:
    TraitRow = pd.Series
    pandas_csv = pd
    pandas_missing = pd
    _TraitCallback = Callable[[RowT], str | None]


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# WCVP/GIFT 合并清单的输入路径。
WCVP_INPUT = (
    PROJECT_ROOT
    / "sync"
    / "step1_3_0_wcvp"
    / "selected_species_from_wcvp_and_GIFT.csv"
)
# 保留旧 Pollination 输入路径供兼容使用。
POLL_INPUT = (
    PROJECT_ROOT
    / "sync"
    / ".deprecated"
    / "step1_2_expand_species"
    / "expand_species.parquet"
)
# 候选物种文件及日志的默认目录。
OUTPUT_DIR = PROJECT_ROOT / "sync" / "step1_3_combine_species"
LOG_DIR = OUTPUT_DIR
OUTPUT = OUTPUT_DIR / "candidate_species.parquet"
LOG_FILE = LOG_DIR / "step1_3_combine_species.log"
# 固定输出列顺序和 CSV 所需输入列。
OUTPUT_COLUMNS = ["family", "genus", "species", "speciesKey", "lifeform"]
WCVP_INPUT_COLUMNS = [
    "family",
    "genus",
    "taxon_name",
    "speciesKey",
    "gbif_status",
    "WCVP_TRAIT",
    "GIFT_TRAIT",
]
WCVP_DTYPE_MAP = {
    "family": str,
    "genus": str,
    "taxon_name": str,
    "speciesKey": str,
    "gbif_status": str,
    "WCVP_TRAIT": str,
    "GIFT_TRAIT": str,
}
# 依次列出草本描述、生活史及水生生活型术语。
HERB_KEYWORDS = (
    "herb herbaceous grass bamboo annual biennial perennial "
    "geophyte helophyte hydrophyte hydroannual hydroperennial hydrogeophyte"
)
# 按顺序匹配的生活型关键词。
LIFEFORM_KEYWORDS = {
    "tree": ("tree",),
    "shrub": ("shrub", "subshrub"),
    "herb": tuple(HERB_KEYWORDS.split()),
}
# 按来源优先级调用行对象的 get 方法。保留子类的取值行为。
_TRAIT_GETTERS = (
    methodcaller("get", "GIFT_TRAIT"),
    methodcaller("get", "WCVP_TRAIT"),
)


def _configure_logging() -> None:
    """Configure runtime logging without side effects at import time."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    log_file_path = OUTPUT_DIR / LOG_FILE.name
    file_handler_exists = False

    for handler in root_logger.handlers:
        if (
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename) == log_file_path
        ):
            file_handler_exists = True
            break

    if not file_handler_exists:
        file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    if not any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in root_logger.handlers
    ):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

    root_logger.setLevel(logging.INFO)


def _root_logger() -> logging.Logger:
    """Use the root handlers and initialize defaults when needed."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig()
    return root_logger


def normalize_lifeform_value(value: object) -> str | None:
    """Map a WCVP/GIFT lifeform value to tree, shrub, or herb."""
    if value is None or pandas_missing.isna(value):
        return None

    normalized_value = str(value).strip().lower()
    if not normalized_value:
        return None

    for lifeform, keywords in LIFEFORM_KEYWORDS.items():
        if any(keyword in normalized_value for keyword in keywords):
            return lifeform

    return None


def _for_row_type(
    _row_type: type[TraitRow],
) -> Callable[[_TraitCallback[TraitRow]], _TraitCallback[TraitRow]]:
    """Bind the accepted row class independently of its column types."""
    return lambda callback: callback


@_for_row_type(pd.Series)
def derive_lifeform(row: TraitRow) -> str | None:
    """Derive standardized lifeform, preferring GIFT over WCVP."""
    for get_trait in _TRAIT_GETTERS:
        lifeform = normalize_lifeform_value(get_trait(row))
        if lifeform is not None:
            return lifeform
    return None


def load_wcvp_data(wcvp_path: Path) -> pd.DataFrame:
    """Load and filter WCVP data."""
    _root_logger().info("Loading WCVP data from: %s", wcvp_path)
    wcvp_df = pandas_csv.read_csv(
        wcvp_path,
        usecols=WCVP_INPUT_COLUMNS,
        dtype=WCVP_DTYPE_MAP,
        keep_default_na=False,
    )
    wcvp_df["speciesKey"] = pd.to_numeric(
        wcvp_df["speciesKey"], errors="coerce"
    ).astype("Int64")

    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df[wcvp_df["gbif_status"] == "ACCEPTED"]
    wcvp_after = len(wcvp_df)
    filtered_status = wcvp_before - wcvp_after
    _root_logger().info(
        "Filtered WCVP by gbif_status == ACCEPTED: removed %s rows",
        filtered_status,
    )

    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df.dropna(subset=["speciesKey"])
    wcvp_after = len(wcvp_df)
    filtered_null = wcvp_before - wcvp_after
    _root_logger().info(
        "Dropped WCVP rows with null speciesKey: removed %s rows",
        filtered_null,
    )

    wcvp_df["lifeform"] = wcvp_df.apply(
        lambda row: (
            pd.NA if (value := derive_lifeform(row)) is None else value
        ),
        axis=1,
    )
    wcvp_before = len(wcvp_df)
    wcvp_df = wcvp_df.dropna(subset=["lifeform"])
    filtered_lifeform = wcvp_before - len(wcvp_df)
    _root_logger().info(
        "Dropped WCVP/GIFT rows with unmapped lifeform: removed %s rows",
        filtered_lifeform,
    )

    wcvp_df = wcvp_df.rename(columns={"taxon_name": "species"})
    wcvp_df = wcvp_df[OUTPUT_COLUMNS]

    _root_logger().info("WCVP final count: %s rows", len(wcvp_df))
    return wcvp_df


def _exit_on_error(
    _exc_type: type[BaseException] | None,
    exc: BaseException | None,
    traceback: TracebackType | None,
) -> None:
    """Log the processing failure and exit with its context."""
    if exc is not None and issubclass(type(exc), Exception):
        _root_logger().error(
            "Unexpected error: %s",
            exc,
            exc_info=(type(exc), exc, traceback),
            # 记录发起处理的 main。中间两层是本回调和 ExitStack。
            stacklevel=3,
        )
        sys.exit(1)


def main() -> None:
    """Generate the candidate species table."""
    _configure_logging()
    start_time = time.monotonic()
    with ExitStack() as stack:
        stack.push(_exit_on_error)
        wcvp_df = load_wcvp_data(WCVP_INPUT)
        wcvp_df[OUTPUT_COLUMNS].to_parquet(OUTPUT, index=False)
        _root_logger().info("✓ Candidate species written to: %s", OUTPUT)
        _root_logger().info("Total rows in output: %s", len(wcvp_df))
        _root_logger().info(
            "Total execution time: %.2f seconds", time.monotonic() - start_time
        )


if __name__ == "__main__":
    main()
