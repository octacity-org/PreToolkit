import doctest

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

import pretoolkit.clipper
from pretoolkit import BasePreprocessor, NotFittedError, OutlierClipper

METHODS = ["iqr", "quantile"]


@pytest.fixture
def train():
    """``a``: Q1 = 3, Q3 = 7, IQR = 4, with one large outlier.
    ``b``: an integer column with a low outlier."""
    return pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0],
            "b": [-500, 10, 11, 12, 13, 14, 15, 16, 17],
        }
    )


@pytest.fixture
def xy():
    """~30 rows of numeric data with a few outliers and a balanced binary target."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=["x1", "x2", "x3"])
    X.iloc[[3, 17], 0] = [50.0, -40.0]
    y = np.tile([0, 1], 15)
    return X, y


# --- construction -----------------------------------------------------------


def test_is_a_base_preprocessor():
    assert isinstance(OutlierClipper(), BasePreprocessor)


def test_default_params():
    assert OutlierClipper().get_params() == {
        "method": "iqr",
        "factor": 1.5,
        "quantiles": (0.01, 0.99),
    }


def test_init_stores_invalid_arguments_without_validating():
    block = OutlierClipper(method="bogus", factor=-1, quantiles=(0.9, 0.1))
    assert block.method == "bogus"
    assert block.factor == -1
    assert block.quantiles == (0.9, 0.1)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"method": "bogus"}, "bogus"),
        ({"factor": -0.5}, "factor"),
        ({"factor": float("nan")}, "factor"),
        ({"factor": "1.5"}, "factor"),
        ({"factor": True}, "factor"),
        ({"quantiles": (0.9, 0.1)}, "quantiles"),
        ({"quantiles": (0.5, 0.5)}, "quantiles"),
        ({"quantiles": (-0.1, 0.9)}, "quantiles"),
        ({"quantiles": (0.1, 1.1)}, "quantiles"),
        ({"quantiles": (0.1, 0.5, 0.9)}, "quantiles"),
        ({"quantiles": 0.5}, "quantiles"),
        ({"quantiles": ("a", "b")}, "quantiles"),
        ({"quantiles": (float("nan"), 0.9)}, "quantiles"),
    ],
)
def test_invalid_params_raise_in_fit_and_leave_block_unfitted(train, params, message):
    block = OutlierClipper(**params)
    with pytest.raises(ValueError, match=message):
        block.fit(train)
    assert not block.__sklearn_is_fitted__()
    with pytest.raises(NotFittedError):
        block.transform(train)


@pytest.mark.parametrize("quantiles", [(0.0, 1.0), [0.25, 0.75], (0, 1)])
def test_boundary_and_list_quantiles_are_valid(train, quantiles):
    OutlierClipper(method="quantile", quantiles=quantiles).fit(train)


# --- iqr --------------------------------------------------------------------


def test_iqr_bounds_match_hand_computed_values(train):
    block = OutlierClipper(method="iqr", factor=1.5).fit(train)
    # a: Q1 = 3, Q3 = 7, IQR = 4 -> [3 - 6, 7 + 6]
    # b: Q1 = 11, Q3 = 15, IQR = 4 -> [11 - 6, 15 + 6]
    assert block.lower_ == {"a": -3.0, "b": 5.0}
    assert block.upper_ == {"a": 13.0, "b": 21.0}


def test_iqr_bounds_scale_with_factor(train):
    block = OutlierClipper(method="iqr", factor=3.0).fit(train)
    assert block.lower_["a"] == -9.0
    assert block.upper_["a"] == 19.0


def test_iqr_factor_zero_clips_to_the_quartiles(train):
    block = OutlierClipper(method="iqr", factor=0).fit(train)
    assert block.lower_ == {"a": 3.0, "b": 11.0}
    assert block.upper_ == {"a": 7.0, "b": 15.0}
    out = block.transform(train)
    assert out["a"].tolist() == [3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0, 7.0]


def test_iqr_clips_outliers_and_keeps_inliers(train):
    out = OutlierClipper(method="iqr").fit_transform(train)
    assert out["a"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 13.0]
    assert out["b"].tolist() == [5.0, 10, 11, 12, 13, 14, 15, 16, 17]


# --- quantile ---------------------------------------------------------------


def test_quantile_bounds_match_hand_computed_values(train):
    block = OutlierClipper(method="quantile", quantiles=(0.1, 0.9)).fit(train)
    # Linear interpolation over 9 sorted values (positions 0..8):
    # a: 0.1 -> position 0.8 -> 1 + 0.8 * (2 - 1) = 1.8
    #    0.9 -> position 7.2 -> 8 + 0.2 * (100 - 8) = 26.4
    # b: 0.1 -> -500 + 0.8 * (10 + 500) = -92
    #    0.9 -> 16 + 0.2 * (17 - 16) = 16.2
    assert block.lower_ == pytest.approx({"a": 1.8, "b": -92.0})
    assert block.upper_ == pytest.approx({"a": 26.4, "b": 16.2})


def test_quantile_bounds_match_numpy_percentile(train):
    block = OutlierClipper(method="quantile", quantiles=(0.01, 0.99)).fit(train)
    for col in ["a", "b"]:
        assert block.lower_[col] == pytest.approx(np.percentile(train[col], 1))
        assert block.upper_[col] == pytest.approx(np.percentile(train[col], 99))


def test_quantile_zero_and_one_keep_training_data_unchanged(train):
    block = OutlierClipper(method="quantile", quantiles=(0.0, 1.0)).fit(train)
    assert block.lower_ == {"a": 1.0, "b": -500.0}
    assert block.upper_ == {"a": 100.0, "b": 17.0}
    out = block.transform(train)
    pd.testing.assert_frame_equal(out, train.astype("float64"))


# --- leakage ----------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_test_data_is_clipped_to_the_bounds_learned_in_fit(train, method):
    block = OutlierClipper(method=method).fit(train)
    lower, upper = dict(block.lower_), dict(block.upper_)
    test = pd.DataFrame({"a": [-1e6, 5.0, 1e6], "b": [-1e6, 12, 1e6]})
    out = block.transform(test)
    for col in ["a", "b"]:
        assert out[col].tolist() == [lower[col], test[col][1], upper[col]]
    # transform never recomputes the bounds
    assert block.lower_ == lower
    assert block.upper_ == upper


# --- column handling --------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_boolean_and_text_columns_are_untouched(method):
    X = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0, 100.0],
            "cat": ["x", "y", "z", "x", "y"],
            "flag": [True, False, True, True, False],
            "size": pd.Categorical(["S", "M", "L", "S", "M"]),
        }
    )
    block = OutlierClipper(method=method).fit(X)
    assert list(block.lower_) == ["num"]
    assert list(block.upper_) == ["num"]
    out = block.transform(X)
    for col in ["cat", "flag", "size"]:
        pd.testing.assert_series_equal(out[col], X[col])
    assert list(out.columns) == ["num", "cat", "flag", "size"]


@pytest.mark.parametrize("method", METHODS)
def test_missing_values_ignored_in_fit_and_kept_in_output(method):
    X = pd.DataFrame({"a": [1.0, np.nan, 2.0, 3.0, 4.0, np.nan, 100.0]})
    block = OutlierClipper(method=method).fit(X)
    without_nan = OutlierClipper(method=method).fit(X.dropna())
    assert block.lower_ == without_nan.lower_
    assert block.upper_ == without_nan.upper_
    out = block.transform(X)
    assert out["a"].isna().tolist() == X["a"].isna().tolist()


@pytest.mark.parametrize("method", METHODS)
def test_all_missing_column_gets_nan_bounds_and_stays_unchanged(method):
    X = pd.DataFrame({"empty": [np.nan, np.nan, np.nan], "a": [1.0, 2.0, 3.0]})
    block = OutlierClipper(method=method).fit(X)
    assert np.isnan(block.lower_["empty"])
    assert np.isnan(block.upper_["empty"])
    test = pd.DataFrame({"empty": [np.nan, 5.0], "a": [2.0, 2.0]})
    out = block.transform(test)
    assert np.isnan(out.loc[0, "empty"])
    assert out.loc[1, "empty"] == 5.0


@pytest.mark.parametrize("method", METHODS)
def test_constant_column_clips_everything_to_that_value(method):
    X = pd.DataFrame({"c": [4.0, 4.0, 4.0]})
    block = OutlierClipper(method=method).fit(X)
    assert block.lower_ == {"c": 4.0}
    assert block.upper_ == {"c": 4.0}
    out = block.transform(pd.DataFrame({"c": [-10.0, 4.0, 10.0]}))
    assert out["c"].tolist() == [4.0, 4.0, 4.0]


@pytest.mark.parametrize("method", METHODS)
def test_integer_columns_are_returned_as_float(train, method):
    out = OutlierClipper(method=method).fit_transform(train)
    assert out["b"].dtype == np.float64


def test_nullable_integer_column_is_clipped():
    X = pd.DataFrame({"n": pd.array([1, 2, None, 3, 4, 100], dtype="Int64")})
    out = OutlierClipper(method="iqr", factor=0).fit_transform(X)
    assert out["n"].dtype == np.float64
    assert out["n"].isna().tolist() == [False, False, True, False, False, False]
    assert out["n"].dropna().tolist() == [2.0, 2.0, 3.0, 4.0, 4.0]


@pytest.mark.parametrize("method", METHODS)
def test_transform_returns_new_frame_and_does_not_modify_input(train, method):
    original = train.copy()
    block = OutlierClipper(method=method).fit(train)
    out = block.transform(train)
    assert out is not train
    pd.testing.assert_frame_equal(train, original)


@pytest.mark.parametrize("method", METHODS)
def test_rows_are_never_dropped(train, method):
    out = OutlierClipper(method=method).fit_transform(train)
    assert out.index.equals(train.index)


@pytest.mark.parametrize("method", METHODS)
def test_learned_bounds_are_plain_floats(train, method):
    block = OutlierClipper(method=method).fit(train)
    for value in [*block.lower_.values(), *block.upper_.values()]:
        assert type(value) is float


# --- refit / clone ----------------------------------------------------------


def test_refit_with_new_method_replaces_state(train):
    block = OutlierClipper().fit(train)
    block.set_params(method="quantile", quantiles=(0.0, 1.0)).fit(train)
    assert block.lower_ == {"a": 1.0, "b": -500.0}


def test_clone_of_fitted_block_is_unfitted_copy(train):
    block = OutlierClipper(method="quantile", quantiles=(0.05, 0.95)).fit(train)
    copy = clone(block)
    assert copy.get_params() == block.get_params()
    assert not copy.__sklearn_is_fitted__()
    assert not hasattr(copy, "lower_")


# --- docs -------------------------------------------------------------------


def test_docstring_example_runs():
    result = doctest.testmod(pretoolkit.clipper)
    assert result.attempted > 0
    assert result.failed == 0


# --- scikit-learn compatibility ---------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_cross_val_score_runs_in_sklearn_pipeline(xy, method):
    X, y = xy
    pipe = make_pipeline(OutlierClipper(method=method), LogisticRegression())
    scores = cross_val_score(pipe, X, y, cv=3, error_score="raise")
    assert len(scores) == 3
    assert not np.isnan(scores).any()


def test_grid_search_tunes_factor(xy):
    X, y = xy
    pipe = make_pipeline(OutlierClipper(), LogisticRegression())
    search = GridSearchCV(
        pipe,
        {"outlierclipper__factor": [0.5, 1.5, 3.0]},
        cv=3,
        error_score="raise",
    )
    search.fit(X, y)
    assert search.best_params_["outlierclipper__factor"] in (0.5, 1.5, 3.0)
