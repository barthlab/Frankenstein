import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


def is_continuous(data: np.ndarray | pd.Series | list, threshold: int = 5) -> bool:
    """Determines if a data series is likely continuous based on its content.

    This function uses a common heuristic to distinguish between continuous and
    categorical variables that are numerically encoded. The logic is as follows:
    1.  The data must be fundamentally numeric (integers or floats). Any non-numeric
        content automatically disqualifies it.
    2.  If the data is numeric, it must contain more than 5 unique values. This
        threshold is used because numeric columns with a very small number of
        unique values (e.g., star ratings [1, 2, 3, 4, 5] or status codes)
        are typically treated as categorical.

    Parameters
    ----------
    data : np.ndarray or pd.Series
        The input data to analyze. Multi-dimensional arrays will be flattened.

    Returns
    -------
    bool
        True if the data is likely continuous, and False otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>>
    >>> # Returns True for float data with many unique values
    >>> is_continuous(pd.Series([1.1, 2.5, 3.8, 4.9, 5.0, 6.2]))
    True
    >>>
    >>> # Returns True for a 2D array with > 5 unique values
    >>> is_continuous(np.array([[1, 2, 3], [4, 5, 6]]))
    True
    >>>
    >>> # Returns False for numeric data with 5 or fewer unique values
    >>> is_continuous(np.array([1, 2, 3, 4, 1, 2, 3]))
    False
    >>>
    >>> # Returns False for non-numeric data
    >>> is_continuous(pd.Series(['A', 'B', 'C', 'D', 'E', 'F']))
    False
    """
    if isinstance(data, list):
        data = pd.Series(data)
    if isinstance(data, np.ndarray):
        data = pd.Series(data.flatten())

    if not is_numeric_dtype(data):
        return False

    # Check if the number of unique values is greater than the specified threshold
    return data.nunique() > threshold

