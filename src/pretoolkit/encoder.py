"""Encode categorical columns as numbers using categories learned during fitting."""

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

from pretoolkit.base import BasePreprocessor


class CategoricalEncoder(BasePreprocessor):
    """Encode non-numeric columns with one-hot or ordinal encoding.

    Only object, string and category columns are encoded; other columns pass
    through unchanged. Categories are stored in ``categories_`` as
    ``{column: [category, ...]}``. A column listed in ``categories`` uses the
    given list in the given order. Otherwise categories are learned only from
    ``fit`` data: object and string columns use their sorted values; category
    columns keep their declared categories and order, including levels unused
    in ``fit`` data.

    Parameters
    ----------
    method : {"onehot", "ordinal"}, default="onehot"
        ``"onehot"`` replaces each encoded column with one 0/1 column per
        category, named ``<column>_<category>``. ``"ordinal"`` replaces it
        with the position of the category in ``categories_[column]``.
    handle_unknown : {"error", "ignore"}, default="error"
        What ``transform`` does with a category not in ``categories_``:
        ``"error"`` raises a ``ValueError``; ``"ignore"`` encodes it as all
        zeros (one-hot) or ``-1`` (ordinal).
    categories : dict or None, default=None
        Categories, in order, for selected columns, as
        ``{column: [category, ...]}``. For example
        ``{"size": ["S", "M", "L"]}`` gives the ordinal codes ``S=0, M=1,
        L=2`` and the one-hot columns ``size_S, size_M, size_L``. Columns not
        in the dict are handled as described above. ``fit`` raises a
        ``ValueError`` if a key is not a categorical column of ``X``, if a
        list contains a value twice or a missing value, or if the ``fit``
        data contains a value that is not in the column's list.

    Examples
    --------
    >>> import pandas as pd
    >>> X = pd.DataFrame({"size": ["S", "L", "M"]})
    >>> encoder = CategoricalEncoder(
    ...     method="ordinal", categories={"size": ["S", "M", "L"]}
    ... )
    >>> encoder.fit_transform(X)["size"].tolist()
    [0, 2, 1]
    """

    def __init__(self, method="onehot", handle_unknown="error", categories=None):
        self.method = method
        self.handle_unknown = handle_unknown
        self.categories = categories

    def _fit(self, X, y=None):
        if self.method not in ("onehot", "ordinal"):
            raise ValueError(
                f"Unknown method: {self.method!r}. Use 'onehot' or 'ordinal'."
            )
        if self.handle_unknown not in ("error", "ignore"):
            raise ValueError(
                f"Unknown handle_unknown: {self.handle_unknown!r}. "
                "Use 'error' or 'ignore'."
            )

        given = _check_given_categories(self.categories, X)

        categories = {}
        for column in X.columns:
            if _is_categorical(X[column]):
                _check_no_missing(X[column])
                if column in given:
                    _check_covers_values(given[column], X[column])
                    categories[column] = given[column]
                elif isinstance(X[column].dtype, pd.CategoricalDtype):
                    categories[column] = list(X[column].cat.categories)
                else:
                    categories[column] = _sorted_unique(X[column])

        names = _output_columns(X.columns, categories, self.method)
        duplicated = sorted({name for name in names if names.count(name) > 1})
        if duplicated:
            raise ValueError(
                f"One-hot column names collide with other columns: {duplicated}."
            )

        self.categories_ = categories

    def _transform(self, X):
        parts = []
        for column in X.columns:
            if column not in self.categories_:
                parts.append(X[[column]])
                continue

            values = X[column]
            _check_no_missing(values)
            categories = self.categories_[column]
            # Codes are the position in ``categories``; unseen values get -1.
            codes = pd.Index(categories).get_indexer(values).astype(np.int64)
            if self.handle_unknown == "error" and (codes == -1).any():
                unknown = _sorted_unique(values[codes == -1])
                raise ValueError(
                    f"Column {column!r} contains categories not seen in fit: {unknown}."
                )

            if self.method == "onehot":
                onehot = (codes[:, None] == np.arange(len(categories))).astype(np.int64)
                names = [f"{column}_{category}" for category in categories]
                parts.append(pd.DataFrame(onehot, index=X.index, columns=names))
            else:
                parts.append(pd.DataFrame({column: codes}, index=X.index))

        if not parts:
            return X.copy()
        return pd.concat(parts, axis=1)

    def get_feature_names_out(self, input_features=None):
        """Return the output column names, in the order ``transform`` produces."""
        # The base class checks fitted state and ``input_features``.
        columns = super().get_feature_names_out(input_features)
        return _output_columns(columns, self.categories_, self.method)


def _is_categorical(values):
    return (
        is_object_dtype(values)
        or is_string_dtype(values)
        or isinstance(values.dtype, pd.CategoricalDtype)
    )


def _sorted_unique(values):
    unique = list(values.drop_duplicates())
    try:
        return sorted(unique)
    except TypeError:
        # Mixed types such as "a" and 1 cannot be ordered directly; the type
        # name breaks ties like 1 and "1" so the order never depends on rows.
        return sorted(unique, key=lambda value: (str(value), type(value).__name__))


def _check_no_missing(values):
    if values.isna().any():
        raise ValueError(
            f"Column {values.name!r} contains missing values; impute them first "
            "(for example with MissingValueImputer)."
        )


def _check_given_categories(categories, X):
    """Validate the ``categories`` parameter and return a new
    ``{column: list}`` dict; the parameter itself is never modified."""
    if categories is None:
        return {}
    if not isinstance(categories, Mapping):
        raise TypeError(
            "categories must be a dict like {column: [category, ...]} or None, "
            f"got {type(categories).__name__}."
        )

    not_columns = [key for key in categories if key not in X.columns]
    if not_columns:
        raise ValueError(
            f"categories has keys that are not columns of X: {not_columns}."
        )
    not_categorical = [key for key in categories if not _is_categorical(X[key])]
    if not_categorical:
        raise ValueError(
            "categories has keys that are not categorical (object, string or "
            f"category) columns: {not_categorical}."
        )

    given = {}
    for column, values in categories.items():
        if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
            raise TypeError(
                f"categories[{column!r}] must be a list of categories, "
                f"got {type(values).__name__}."
            )
        values = list(values)
        index = pd.Index(values, dtype=object)
        if index.hasnans:
            raise ValueError(f"categories[{column!r}] contains a missing value.")
        if index.has_duplicates:
            duplicated = _sorted_unique(pd.Series(index[index.duplicated()]))
            raise ValueError(
                f"categories[{column!r}] contains duplicate values: {duplicated}."
            )
        given[column] = values
    return given


def _check_covers_values(categories, values):
    missing = pd.Index(categories, dtype=object).get_indexer(values) == -1
    if missing.any():
        not_listed = _sorted_unique(values[missing])
        raise ValueError(
            f"Column {values.name!r} contains values that are not in "
            f"categories[{values.name!r}]: {not_listed}. Add them to the list."
        )


def _output_columns(columns, categories, method):
    names = []
    for column in columns:
        if column in categories and method == "onehot":
            names.extend(f"{column}_{category}" for category in categories[column])
        else:
            names.append(column)
    return names
