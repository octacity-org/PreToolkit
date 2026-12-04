"""Clip outliers in numeric columns to bounds learned from training data."""

import math
import numbers

import pandas as pd

from pretoolkit.base import BasePreprocessor

_METHODS = ("iqr", "quantile")


class OutlierClipper(BasePreprocessor):
    """Clip each numeric column to ``[lower_, upper_]`` learned in ``fit``.

    Values below the lower bound are replaced by the lower bound and values
    above the upper bound by the upper bound. Rows are never dropped, so ``X``
    stays aligned with ``y``.

    Parameters
    ----------
    method : {"iqr", "quantile"}, default "iqr"
        ``"iqr"`` uses ``[Q1 - factor * IQR, Q3 + factor * IQR]``, where
        ``Q1`` and ``Q3`` are the 25th and 75th percentiles and
        ``IQR = Q3 - Q1``. ``"quantile"`` uses the two percentiles given by
        ``quantiles``. Percentiles use pandas' default linear interpolation.
    factor : float, default 1.5
        Multiple of the IQR added beyond the quartiles (``"iqr"`` only).
        Must be ``>= 0``; with ``0`` every value is clipped to ``[Q1, Q3]``.
    quantiles : tuple of (float, float), default (0.01, 0.99)
        Lower and upper quantile (``"quantile"`` only). Must satisfy
        ``0 <= low < high <= 1``.

    All parameters are validated in ``fit``, whichever method is used.

    Non-numeric (including boolean) columns pass through unchanged. Missing
    values are ignored when learning the bounds and stay missing. Clipped
    integer columns are returned as ``float64``, because the bounds are
    usually not whole numbers. A column with no observed values gets NaN
    bounds and is left unchanged.

    The bounds come from the training data only: ``transform`` clips new data
    to the training bounds and never recomputes them.

    Attributes
    ----------
    lower_ : dict
        ``{column: lower bound}`` for each numeric column.
    upper_ : dict
        ``{column: upper bound}`` for each numeric column.

    Examples
    --------
    >>> import pandas as pd
    >>> from pretoolkit import OutlierClipper
    >>> X_train = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 100]})
    >>> clipper = OutlierClipper(method="iqr", factor=1.5).fit(X_train)
    >>> clipper.lower_, clipper.upper_
    ({'x': -3.0}, {'x': 13.0})
    >>> clipper.transform(pd.DataFrame({"x": [-10, 5, 50]}))["x"].tolist()
    [-3.0, 5.0, 13.0]
    """

    def __init__(self, method="iqr", factor=1.5, quantiles=(0.01, 0.99)):
        self.method = method
        self.factor = factor
        self.quantiles = quantiles

    def _fit(self, X, y=None):
        low, high = self._validate_params()
        columns = [
            col
            for col in X.columns
            if pd.api.types.is_numeric_dtype(X[col])
            and not pd.api.types.is_bool_dtype(X[col])
        ]
        numeric = X[columns]
        if self.method == "iqr":
            q1 = numeric.quantile(0.25)
            q3 = numeric.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - self.factor * iqr
            upper = q3 + self.factor * iqr
        else:
            lower = numeric.quantile(low)
            upper = numeric.quantile(high)
        self.lower_ = {col: float(lower[col]) for col in columns}
        self.upper_ = {col: float(upper[col]) for col in columns}

    def _transform(self, X):
        out = X.copy()
        for col, lower in self.lower_.items():
            values = X[col]
            if pd.api.types.is_integer_dtype(values):
                values = values.astype("float64")
            # A NaN bound (all-missing training column) means "no bound".
            out[col] = values.clip(_bound(lower), _bound(self.upper_[col]))
        return out

    def _validate_params(self):
        if self.method not in _METHODS:
            raise ValueError(
                f"Unknown method {self.method!r}; expected one of {list(_METHODS)}."
            )
        if not _is_real(self.factor) or not self.factor >= 0:
            raise ValueError(f"factor must be a number >= 0, got {self.factor!r}.")
        try:
            low, high = self.quantiles
        except (TypeError, ValueError):
            low = high = None
        if not (_is_real(low) and _is_real(high) and 0 <= low < high <= 1):
            raise ValueError(
                "quantiles must be a pair (low, high) with 0 <= low < high <= 1, "
                f"got {self.quantiles!r}."
            )
        return low, high


def _bound(value):
    return None if math.isnan(value) else value


def _is_real(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool)
