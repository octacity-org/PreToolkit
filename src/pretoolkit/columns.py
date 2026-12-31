"""Apply a block to selected columns only, leaving the other columns unchanged."""

from collections.abc import Iterable

import pandas as pd

from pretoolkit.base import BasePreprocessor, _check_dataframe, _clone


class Columns(BasePreprocessor):
    """Apply ``block`` to the columns listed in ``columns``; pass the rest through.

    Parameters
    ----------
    block : BasePreprocessor
        The block to apply, for example ``FeatureScaler()`` or a ``Pipeline``.
        It is never fitted or modified: ``fit`` fits a copy of it and stores
        the copy in ``block_``.
    columns : list
        Names of the columns given to ``block``. They are passed to it in the
        order they have in ``X``.

    Unselected columns are never changed. If the block keeps the names of its
    columns (as the imputer, the scaler and the clipper do), every column
    stays where it was. If the block creates or renames columns (as the
    encoder does), its output columns, in the block's order, take the place
    of the first selected column.

    ``fit_transform`` uses the block's own ``fit_transform``, as ``Pipeline``
    does, so a block whose ``fit_transform`` differs from
    ``fit().transform()`` (such as a cross-fitted target encoder) behaves the
    same inside ``Columns``.

    Both parameters are validated in ``fit``: ``TypeError`` if ``block`` is
    not a block or ``columns`` is not a list of names; ``ValueError`` if
    ``columns`` is empty, repeats a name or names a column that ``X`` lacks,
    or if an output column of the block has the name of an unselected column.

    The block's parameters are reachable as ``block__<param>`` in
    ``get_params``, ``set_params`` and ``GridSearchCV``.

    Attributes
    ----------
    block_ : BasePreprocessor
        The fitted copy of ``block``.
    columns_ : list
        The selected columns, in the order they have in ``X``.

    Examples
    --------
    Scale only ``age``, so the one-hot columns made by the encoder stay 0/1:

    >>> import pandas as pd
    >>> from pretoolkit import CategoricalEncoder, Columns, FeatureScaler, Pipeline
    >>> X = pd.DataFrame({"age": [20.0, 30.0, 40.0], "city": ["Rome", "Oslo", "Rome"]})
    >>> pipe = Pipeline([CategoricalEncoder(), Columns(FeatureScaler(), ["age"])])
    >>> print(pipe.fit_transform(X).round(2))
        age  city_Oslo  city_Rome
    0 -1.22          0          1
    1  0.00          1          0
    2  1.22          0          1
    """

    def __init__(self, block, columns):
        self.block = block
        self.columns = columns

    def fit_transform(self, X, y=None):
        # Same contract as BasePreprocessor.fit, but the block's own
        # fit_transform output is reused instead of calling fit, then transform.
        self.__dict__.pop("feature_names_in_", None)
        X = _check_dataframe(X)
        transformed = self._fit(X, y, fit_transform=True)
        self.feature_names_in_ = list(X.columns)
        return self._combine(X, transformed)

    def _fit(self, X, y=None, fit_transform=False):
        _check_block(self.block)
        selected = _check_columns(self.columns, X)
        block = _clone(self.block)
        transformed = None
        if fit_transform:
            transformed = block.fit_transform(X[selected], y)
        else:
            block.fit(X[selected], y)

        chosen = set(selected)
        unselected = {col for col in X.columns if col not in chosen}
        clashes = [name for name in block.get_feature_names_out() if name in unselected]
        if clashes:
            raise ValueError(
                f"Output columns of {type(block).__name__} have the names of "
                f"unselected columns: {clashes}."
            )
        self.block_ = block
        self.columns_ = selected
        return transformed

    def _transform(self, X):
        return self._combine(X, self.block_.transform(X[self.columns_]))

    def _combine(self, X, transformed):
        """Put the block's output and the unselected columns of ``X`` together."""
        outputs = list(transformed.columns)
        expected = list(self.block_.get_feature_names_out())
        if outputs != expected:
            raise ValueError(
                f"{type(self.block_).__name__} returned the columns {outputs}, "
                f"but its get_feature_names_out() gives {expected}."
            )
        if not transformed.index.equals(X.index):
            raise ValueError(
                f"{type(self.block_).__name__} changed the row index; "
                "a block must return the rows of its input, in the same order."
            )
        parts = [
            transformed[name] if from_block else X[name]
            for from_block, name in _layout(list(X.columns), self.columns_, outputs)
        ]
        out = pd.concat(parts, axis=1)
        out.columns.name = X.columns.name
        return out

    def get_feature_names_out(self, input_features=None):
        """Return the output column names, in output order."""
        names = super().get_feature_names_out(input_features)
        outputs = list(self.block_.get_feature_names_out())
        return [name for _, name in _layout(names, self.columns_, outputs)]

    def get_params(self, deep=True):
        """Return ``block`` and ``columns`` and, if ``deep``, ``block__<param>``."""
        params = {"block": self.block, "columns": self.columns}
        if deep and isinstance(self.block, BasePreprocessor):
            for key, value in self.block.get_params(deep=True).items():
                params[f"block__{key}"] = value
        return params

    def set_params(self, **params):
        """Set ``block``, ``columns`` or ``block__<param>``.

        Everything is validated first: on an unknown parameter a
        ``ValueError`` is raised and nothing changes. When ``block`` and
        ``block__<param>`` are given together, the parameter is set on the
        new block.
        """
        block, columns, nested = self._plan_set_params(params)
        self.block = block
        self.columns = columns
        if nested:
            block.set_params(**nested)
        return self

    def _plan_set_params(self, params):
        """Validate ``set_params`` arguments without changing anything.

        Returns the new ``block``, the new ``columns`` and the parameters to
        set on the block. A nested pipeline is validated recursively.
        """
        params = dict(params)
        block = params.pop("block", self.block)
        columns = params.pop("columns", self.columns)

        nested = {}
        unknown = []
        for key, value in params.items():
            prefix, separator, param = key.partition("__")
            if prefix == "block" and separator and param:
                nested[param] = value
            else:
                unknown.append(key)
        if unknown:
            raise ValueError(
                f"Invalid parameters {unknown} for Columns. Valid parameters: "
                "'block', 'columns' and 'block__<param>'."
            )

        if nested:
            if not isinstance(block, BasePreprocessor):
                raise ValueError(
                    f"Cannot set {['block__' + p for p in nested]}: block is "
                    f"not a BasePreprocessor, got {block!r}."
                )
            plan = getattr(block, "_plan_set_params", None)
            if plan is not None:
                # A nested pipeline checks its own parameters, including those
                # of a step it replaces in the same call.
                plan(nested)
            else:
                valid = block.get_params(deep=True)
                invalid = [f"block__{p}" for p in nested if p not in valid]
                if invalid:
                    raise ValueError(
                        f"{type(block).__name__} has no parameters matching {invalid}."
                    )
        return block, columns, nested


def _check_block(block):
    if isinstance(block, BasePreprocessor):
        return
    hint = ""
    if isinstance(block, type) and issubclass(block, BasePreprocessor):
        hint = f" Pass an instance, for example {block.__name__}()."
    raise TypeError(f"block must be a BasePreprocessor, got {block!r}.{hint}")


def _check_columns(columns, X):
    """Validate ``columns`` and return the selected columns in ``X`` order."""
    if isinstance(columns, (str, bytes)):
        raise TypeError(
            f"columns must be a list of column names, got {columns!r}. "
            f"For a single column, use [{columns!r}]."
        )
    if not isinstance(columns, Iterable):
        raise TypeError(
            f"columns must be a list of column names, got {type(columns).__name__}."
        )
    columns = list(columns)
    if not columns:
        raise ValueError("columns must name at least one column.")
    repeated = [col for col in dict.fromkeys(columns) if columns.count(col) > 1]
    if repeated:
        raise ValueError(f"columns repeats the names {repeated}.")
    missing = [col for col in columns if col not in X.columns]
    if missing:
        raise ValueError(
            f"columns names columns that X does not have: {missing}. "
            f"X has {list(X.columns)}."
        )
    chosen = set(columns)
    return [col for col in X.columns if col in chosen]


def _layout(columns, selected, outputs):
    """Return ``[(from_block, name)]`` for every output column, in order.

    ``columns`` are the input columns, ``selected`` the subset given to the
    block (in input order) and ``outputs`` the block's output columns.
    """
    chosen = set(selected)
    in_place = len(outputs) == len(selected) and set(outputs) == chosen
    layout = []
    for col in columns:
        if col not in chosen:
            layout.append((False, col))
        elif in_place:
            layout.append((True, col))
        elif col == selected[0]:
            layout.extend((True, name) for name in outputs)
    return layout
