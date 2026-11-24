import numpy as np
from numpy.typing import NDArray
import pandas as pd
from pandas.api.extensions import ExtensionArray

# pandas 2.3 preserves sparse masks when checking arbitrary objects.
def isna(
    obj: object,
) -> (
    bool
    | np.bool_
    | NDArray[np.bool_]
    | pd.Series[bool]
    | pd.DataFrame
    | ExtensionArray
): ...
