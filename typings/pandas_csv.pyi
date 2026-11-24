from pathlib import Path

import pandas as pd

def read_csv(
    filepath_or_buffer: Path,
    *,
    usecols: list[str],
    dtype: dict[str, type[str]],
    keep_default_na: bool,
) -> pd.DataFrame: ...
