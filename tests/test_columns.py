import doctest

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline

import pretoolkit.columns
from pretoolkit import (
    BasePreprocessor,
    CategoricalEncoder,
    Columns,
    FeatureScaler,
    MissingValueImputer,
    NotFittedError,
    Pipeline,
)


class Shift(BasePreprocessor):
    """Subtracts the column means learned in fit, then adds ``offset``."""

    def __init__(self, offset=0.0):
        self.offset = offset

    def _fit(self, X, y=None):
        self.means_ = X.mean()

    def _transform(self, X):
        return X - self.means_ + self.offset


class Rename(BasePreprocessor):
    """Adds ``prefix`` to every column name, like an encoder creating columns."""

    def __init__(self, prefix="r_"):
        self.prefix = prefix

    def _fit(self, X, y=None):
        pass

    def _transform(self, X):
        return X.add_prefix(self.prefix)

    def get_feature_names_out(self, input_features=None):
        names = super().get_feature_names_out(input_features)
        return [self.prefix + name for name in names]


class RememberY(BasePreprocessor):
    def _fit(self, X, y=None):
        self.y_ = y

    def _transform(self, X):
        return X


class Explode(BasePreprocessor):
    def _fit(self, X, y=None):
        raise RuntimeError("boom")

    def _transform(self, X):
        return X


class WrongNames(BasePreprocessor):
    """Renames its columns but does not override get_feature_names_out."""

    def _fit(self, X, y=None):
        pass

    def _transform(self, X):
        return X.add_suffix("_x")


class ResetIndex(BasePreprocessor):
    def _fit(self, X, y=None):
        pass

    def _transform(self, X):
        return X.reset_index(drop=True)


class CrossFit(BasePreprocessor):
    """Like a cross-fitted target encoder: fit_transform gives training rows
    other values than fit().transform() would."""

    def _fit(self, X, y=None):
        self.fitted_ = True

    def _transform(self, X):
        return X

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return X + 1000


@pytest.fixture
def train():
    return pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "city": ["Izmir", "Ankara", "Izmir", "Bursa"],
            "b": [10, 20, 30, 50],
            "flag": [True, False, True, True],
        },
        index=[10, 11, 12, 13],
    )


@pytest.fixture
def xy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "x1": rng.normal(size=30),
            "x2": rng.normal(size=30) * 100,
            "dummy": rng.integers(0, 2, 30),
        }
    )
    y = (X["x1"] + X["x2"] / 100 > 0).astype(int).to_numpy()
    return X, y


# --- construction -----------------------------------------------------------


def test_is_a_base_preprocessor():
    assert isinstance(Columns(Shift(), ["a"]), BasePreprocessor)


def test_init_stores_arguments_unchanged():
    block = Shift()
    columns = ["a", "b"]
    wrapper = Columns(block, columns)
    assert wrapper.block is block
    assert wrapper.columns is columns


def test_init_does_not_validate():
    wrapper = Columns(block="not a block", columns=42)
    assert wrapper.block == "not a block"
    assert wrapper.columns == 42


# --- fit / transform --------------------------------------------------------


def test_selected_columns_match_the_block_alone(train):
    out = Columns(Shift(), ["a", "b"]).fit_transform(train)
    expected = Shift().fit_transform(train[["a", "b"]])
    pd.testing.assert_frame_equal(out[["a", "b"]], expected)


def test_unselected_columns_are_unchanged_bit_for_bit(train):
    out = Columns(Shift(), ["a", "b"]).fit_transform(train)
    for col in ["city", "flag"]:
        pd.testing.assert_series_equal(out[col], train[col], check_exact=True)


def test_columns_keep_their_place_when_names_are_kept(train):
    # "a" and "b" are not next to each other; both stay where they were.
    out = Columns(Shift(), ["b", "a"]).fit_transform(train)
    assert list(out.columns) == ["a", "city", "b", "flag"]


def test_columns_are_given_to_the_block_in_input_order(train):
    wrapper = Columns(Rename(), ["b", "a"]).fit(train)
    assert wrapper.columns_ == ["a", "b"]
    assert wrapper.block_.feature_names_in_ == ["a", "b"]


def test_renamed_columns_take_the_place_of_the_first_selected_column(train):
    out = Columns(Rename(), ["b", "a"]).fit_transform(train)
    assert list(out.columns) == ["r_a", "r_b", "city", "flag"]


def test_encoder_columns_replace_the_encoded_column(train):
    wrapper = Columns(CategoricalEncoder(), ["city"]).fit(train)
    out = wrapper.transform(train)
    assert list(out.columns) == [
        "a",
        "city_Ankara",
        "city_Bursa",
        "city_Izmir",
        "b",
        "flag",
    ]
    assert out["city_Izmir"].tolist() == [1, 0, 1, 0]


def test_transform_uses_what_the_block_learned_from_train(train):
    wrapper = Columns(FeatureScaler(), ["a"]).fit(train)
    new = pd.DataFrame(
        {"a": [100.0], "city": ["Van"], "b": [0], "flag": [False]}, index=[7]
    )
    expected = FeatureScaler().fit(train[["a"]]).transform(new[["a"]])
    pd.testing.assert_series_equal(wrapper.transform(new)["a"], expected["a"])


def test_fit_fits_a_copy_and_leaves_the_users_block_unfitted(train):
    block = Shift(offset=2.0)
    wrapper = Columns(block, ["a"]).fit(train)
    assert wrapper.block is block
    assert not hasattr(block, "feature_names_in_")
    assert wrapper.block_ is not block
    assert wrapper.block_.get_params() == {"offset": 2.0}
    assert wrapper.block_.means_["a"] == pytest.approx(2.5)


def test_one_block_object_in_two_wrappers_shares_no_state(train):
    block = Shift()
    first = Columns(block, ["a"]).fit(train)
    second = Columns(block, ["b"]).fit(train)
    assert list(first.block_.means_.index) == ["a"]
    assert list(second.block_.means_.index) == ["b"]


def test_refit_replaces_the_fitted_block(train):
    wrapper = Columns(Shift(), ["a"]).fit(train)
    first = wrapper.block_
    wrapper.fit(train.assign(a=train["a"] * 10))
    assert wrapper.block_ is not first
    assert wrapper.block_.means_["a"] == pytest.approx(25.0)


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_y_is_passed_to_the_block(train, method):
    y = np.array([0, 1, 0, 1])
    wrapper = Columns(RememberY(), ["a"])
    getattr(wrapper, method)(train, y)
    assert wrapper.block_.y_ is y


def test_transform_returns_new_frame_and_does_not_modify_input(train):
    original = train.copy()
    out = Columns(Shift(), ["a", "b"]).fit(train).transform(train)
    assert out is not train
    pd.testing.assert_frame_equal(train, original)


def test_index_and_dtypes_are_kept(train):
    train = train.assign(size=pd.Categorical(["S", "M", "S", "L"]))
    train.index = [5, 5, 6, 7]  # duplicate labels too
    out = Columns(FeatureScaler(), ["a"]).fit_transform(train)
    pd.testing.assert_index_equal(out.index, train.index)
    for col in ["city", "b", "flag", "size"]:
        assert out[col].dtype == train[col].dtype


def test_fit_transform_uses_the_blocks_fit_transform(train):
    wrapper = Columns(CrossFit(), ["a"])
    out = wrapper.fit_transform(train)
    assert out["a"].tolist() == [1001.0, 1002.0, 1003.0, 1004.0]
    pd.testing.assert_series_equal(out["b"], train["b"])
    # Later transforms use the fitted block's transform.
    assert wrapper.transform(train)["a"].tolist() == [1.0, 2.0, 3.0, 4.0]
    # Inside a Pipeline the block's fit_transform is used as well.
    pipe = Pipeline([Columns(CrossFit(), ["a"])])
    assert pipe.fit_transform(train)["a"].tolist() == [1001.0, 1002.0, 1003.0, 1004.0]


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_fit_and_fit_transform_learn_the_same_state(train, method):
    wrapper = Columns(Shift(), ["b", "a"])
    getattr(wrapper, method)(train)
    assert wrapper.feature_names_in_ == list(train.columns)
    assert wrapper.columns_ == ["a", "b"]
    pd.testing.assert_series_equal(
        wrapper.block_.means_, Shift().fit(train[["a", "b"]]).means_
    )


@pytest.mark.parametrize("block", [Shift(), Rename()])
def test_name_of_the_columns_index_is_kept(train, block):
    train.columns.name = "features"
    wrapper = Columns(block, ["a"])
    assert wrapper.fit_transform(train).columns.name == "features"
    assert wrapper.transform(train).columns.name == "features"


def test_transform_before_fit_raises(train):
    with pytest.raises(NotFittedError):
        Columns(Shift(), ["a"]).transform(train)


def test_input_columns_are_checked(train):
    wrapper = Columns(Shift(), ["a"]).fit(train)
    with pytest.raises(ValueError, match="missing"):
        wrapper.transform(train.drop(columns="city"))


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_failed_refit_leaves_wrapper_unfitted(train, method):
    wrapper = Columns(Shift(), ["a"]).fit(train)
    wrapper.set_params(block=Explode())
    with pytest.raises(RuntimeError, match="boom"):
        getattr(wrapper, method)(train)
    with pytest.raises(NotFittedError):
        wrapper.transform(train)


# --- pipelines --------------------------------------------------------------


def test_pipeline_inside_columns(train):
    inner = Pipeline([Shift(), Rename()])
    wrapper = Columns(inner, ["a", "b"]).fit(train)
    out = wrapper.transform(train)
    assert list(out.columns) == ["r_a", "r_b", "city", "flag"]
    assert out["r_a"].tolist() == [-1.5, -0.5, 0.5, 1.5]
    # The user's pipeline and its steps are not fitted: a deep copy is.
    assert not hasattr(inner, "feature_names_in_")
    assert not hasattr(inner.steps[0], "feature_names_in_")


def test_columns_inside_pipeline_keeps_one_hot_columns_as_0_1():
    X = pd.DataFrame(
        {
            "age": [25.0, np.nan, 35.0, 40.0],
            "city": ["Paris", "London", "Paris", np.nan],
            "salary": [50000.0, 60000.0, np.nan, 80000.0],
        }
    )
    pipe = Pipeline(
        [
            MissingValueImputer(strategy="median"),
            CategoricalEncoder(method="onehot"),
            Columns(FeatureScaler(), columns=["age", "salary"]),
        ]
    )
    out = pipe.fit_transform(X)
    assert list(out.columns) == ["age", "city_London", "city_Paris", "salary"]
    assert pipe.get_feature_names_out() == list(out.columns)
    assert out["city_London"].tolist() == [0, 1, 0, 0]
    assert out["city_Paris"].tolist() == [1, 0, 1, 1]
    assert out["age"].round(2).tolist() == [-1.61, 0.23, 0.23, 1.15]
    assert out["salary"].round(2).tolist() == [-1.15, -0.23, -0.23, 1.61]


# --- invalid arguments ------------------------------------------------------


@pytest.mark.parametrize(
    "block, columns, error, match",
    [
        ("scaler", ["a"], TypeError, "block must be a BasePreprocessor"),
        (FeatureScaler, ["a"], TypeError, r"Pass an instance, for example"),
        (Shift(), "a", TypeError, r"For a single column, use \['a'\]"),
        (Shift(), 3, TypeError, "columns must be a list"),
        (Shift(), [], ValueError, "at least one column"),
        (Shift(), ["a", "b", "a"], ValueError, r"repeats the names \['a'\]"),
        (Shift(), ["a", "nope"], ValueError, r"does not have: \['nope'\]"),
    ],
)
def test_invalid_arguments_raise_in_fit_and_leave_wrapper_unfitted(
    train, block, columns, error, match
):
    wrapper = Columns(block, columns)
    with pytest.raises(error, match=match):
        wrapper.fit(train)
    assert not hasattr(wrapper, "feature_names_in_")


def test_any_iterable_of_names_is_accepted(train):
    out = Columns(Shift(), ("a", "b")).fit_transform(train)
    pd.testing.assert_frame_equal(
        out, Columns(Shift(), ["a", "b"]).fit_transform(train)
    )
    Columns(Shift(), pd.Index(["a"])).fit(train)


def test_output_name_clashing_with_an_unselected_column_raises(train):
    X = train.assign(r_a=0.0)
    with pytest.raises(ValueError, match=r"unselected columns: \['r_a'\]"):
        Columns(Rename(), ["a"]).fit(X)


def test_block_whose_feature_names_do_not_match_its_output_raises(train):
    wrapper = Columns(WrongNames(), ["a"]).fit(train)
    with pytest.raises(ValueError, match="get_feature_names_out"):
        wrapper.transform(train)


def test_block_that_changes_the_row_index_raises(train):
    wrapper = Columns(ResetIndex(), ["a"]).fit(train)
    with pytest.raises(ValueError, match="row index"):
        wrapper.transform(train)


# --- get_feature_names_out --------------------------------------------------


@pytest.mark.parametrize(
    "block, columns",
    [
        (Shift(), ["a", "b"]),
        (Rename(), ["b", "a"]),
        (CategoricalEncoder(), ["city"]),
        (Pipeline([Shift(), Rename()]), ["a"]),
    ],
)
def test_feature_names_match_transform_output(train, block, columns):
    wrapper = Columns(block, columns).fit(train)
    assert wrapper.get_feature_names_out() == list(wrapper.transform(train).columns)
    assert wrapper.get_feature_names_out(list(train.columns)) == list(
        wrapper.transform(train).columns
    )


def test_get_feature_names_out_checks_input_features(train):
    wrapper = Columns(Shift(), ["a"]).fit(train)
    with pytest.raises(ValueError, match="do not match"):
        wrapper.get_feature_names_out(["x", "y"])


def test_get_feature_names_out_before_fit_raises():
    with pytest.raises(NotFittedError):
        Columns(Shift(), ["a"]).get_feature_names_out()


# --- get_params / set_params ------------------------------------------------


def test_get_params_deep_lists_the_blocks_parameters():
    block = Shift(offset=1.0)
    params = Columns(block, ["a"]).get_params()
    assert params == {"block": block, "columns": ["a"], "block__offset": 1.0}


def test_get_params_shallow_returns_only_init_arguments():
    block = Shift()
    assert Columns(block, ["a"]).get_params(deep=False) == {
        "block": block,
        "columns": ["a"],
    }


def test_get_params_with_an_invalid_block_does_not_fail():
    assert Columns("nope", ["a"]).get_params() == {"block": "nope", "columns": ["a"]}


def test_set_params_reaches_into_the_block():
    block = Shift()
    wrapper = Columns(block, ["a"]).set_params(block__offset=3.0)
    assert block.offset == 3.0
    assert wrapper.get_params()["block__offset"] == 3.0


def test_set_params_replaces_block_and_columns():
    wrapper = Columns(Shift(), ["a"])
    new = Rename()
    wrapper.set_params(block=new, columns=["b"])
    assert wrapper.block is new
    assert wrapper.columns == ["b"]


def test_nested_parameter_is_set_on_the_new_block():
    old, new = Shift(), Shift()
    wrapper = Columns(old, ["a"]).set_params(block=new, block__offset=5.0)
    assert wrapper.block is new
    assert new.offset == 5.0
    assert old.offset == 0.0


@pytest.mark.parametrize(
    "params",
    [
        {"nope": 1},
        {"block__nope": 1},
        {"block__offset": 9.0, "nope": 1},
        {"block__": 1},
        {"columns__x": 1},
    ],
)
def test_invalid_set_params_raises_and_changes_nothing(params):
    block = Shift()
    wrapper = Columns(block, ["a"])
    with pytest.raises(ValueError):
        wrapper.set_params(**params)
    assert wrapper.block is block
    assert wrapper.columns == ["a"]
    assert block.offset == 0.0


def test_nested_parameter_of_an_invalid_block_raises():
    with pytest.raises(ValueError, match="not a BasePreprocessor"):
        Columns(Shift(), ["a"]).set_params(block="nope", block__offset=1.0)


def test_nested_pipeline_parameters_are_reachable_and_atomic():
    shift = Shift()
    wrapper = Columns(Pipeline([("shift", shift), ("rename", Rename())]), ["a"])
    assert wrapper.get_params()["block__shift__offset"] == 0.0
    wrapper.set_params(block__shift__offset=2.0)
    assert shift.offset == 2.0
    # An invalid step replacement deep inside fails before anything changes,
    # including the columns set in the same call.
    with pytest.raises(ValueError):
        wrapper.set_params(
            columns=["b"], block__shift__offset=7.0, block__rename="not a block"
        )
    assert wrapper.columns == ["a"]
    assert shift.offset == 2.0


def test_pipeline_validates_a_columns_step_before_changing_anything():
    first, inner = Shift(), Shift()
    pipe = Pipeline([("first", first), ("cols", Columns(inner, ["a"]))])
    assert pipe.get_params()["cols__block__offset"] == 0.0
    # "first" comes before "cols", so without validating the Columns step up
    # front, first.offset would already be changed when "cols" fails.
    with pytest.raises(ValueError, match="not a BasePreprocessor"):
        pipe.set_params(
            first__offset=4.0, cols__block__offset=4.0, cols__block="not a block"
        )
    assert first.offset == 0.0
    assert pipe.named_steps["cols"].block is inner
    assert inner.offset == 0.0


def test_pipeline_can_replace_a_columns_block_and_set_its_new_parameter():
    # Found in review: the parameter used to be checked on the old block.
    pipe = Pipeline([("c", Columns(MissingValueImputer(), ["a"]))])
    pipe.set_params(c__block=FeatureScaler(), c__block__method="minmax")
    block = pipe.named_steps["c"].block
    assert isinstance(block, FeatureScaler)
    assert block.method == "minmax"


def test_parameter_of_a_replaced_block_is_checked_on_the_new_block():
    old = MissingValueImputer()
    pipe = Pipeline([("c", Columns(old, ["a"]))])
    with pytest.raises(ValueError, match="block__strategy"):
        pipe.set_params(c__block=FeatureScaler(), c__block__strategy="mean")
    assert pipe.named_steps["c"].block is old


def test_columns_can_replace_a_step_of_its_pipeline_and_set_its_new_parameter():
    wrapper = Columns(Pipeline([("s", Shift())]), ["a"])
    wrapper.set_params(block__s=Rename(), block__s__prefix="x_")
    step = wrapper.block.named_steps["s"]
    assert isinstance(step, Rename)
    assert step.prefix == "x_"


# --- scikit-learn compatibility ---------------------------------------------


def test_clone_of_fitted_wrapper_is_unfitted_copy(train):
    wrapper = Columns(Shift(offset=1.0), ["a"]).fit(train)
    copy = clone(wrapper)
    assert not hasattr(copy, "feature_names_in_")
    assert not hasattr(copy, "block_")
    assert copy.block is not wrapper.block
    assert copy.get_params(deep=False)["columns"] == ["a"]
    assert copy.get_params()["block__offset"] == 1.0


def test_cross_val_score_runs_in_sklearn_pipeline(xy):
    X, y = xy
    model = make_pipeline(Columns(FeatureScaler(), ["x1", "x2"]), LogisticRegression())
    scores = cross_val_score(model, X, y, cv=3, error_score="raise")
    assert len(scores) == 3
    assert not np.isnan(scores).any()


def test_grid_search_tunes_the_inner_block_and_the_columns(xy):
    X, y = xy
    model = make_pipeline(Columns(FeatureScaler(), ["x1"]), LogisticRegression())
    search = GridSearchCV(
        model,
        {
            "columns__block__method": ["standard", "minmax", "robust"],
            "columns__columns": [["x1"], ["x1", "x2"]],
        },
        cv=3,
        error_score="raise",
    )
    search.fit(X, y)
    best = search.best_estimator_[0]
    assert best.block.method in ("standard", "minmax", "robust")
    assert best.columns in (["x1"], ["x1", "x2"])


def test_grid_search_through_a_pretoolkit_pipeline(xy):
    X, y = xy
    prep = Pipeline([("scale", Columns(FeatureScaler(), ["x1", "x2"]))])
    model = make_pipeline(prep, LogisticRegression())
    search = GridSearchCV(
        model,
        {"pipeline__scale__block__method": ["standard", "minmax"]},
        cv=3,
        error_score="raise",
    )
    search.fit(X, y)
    assert search.best_params_["pipeline__scale__block__method"] in (
        "standard",
        "minmax",
    )


def test_grid_search_swaps_the_inner_block_through_a_pretoolkit_pipeline(xy):
    X, y = xy
    prep = Pipeline([("scale", Columns(FeatureScaler(), ["x1", "x2"]))])
    model = make_pipeline(prep, LogisticRegression())
    search = GridSearchCV(
        model,
        [
            {
                "pipeline__scale__block": [FeatureScaler()],
                "pipeline__scale__block__method": ["minmax", "robust"],
            },
            {
                "pipeline__scale__block": [MissingValueImputer()],
                "pipeline__scale__block__strategy": ["median"],
            },
        ],
        cv=3,
        error_score="raise",
    )
    search.fit(X, y)
    assert len(search.cv_results_["params"]) == 3


# --- documentation ----------------------------------------------------------


def test_docstring_example_runs():
    result = doctest.testmod(pretoolkit.columns, raise_on_error=True)
    assert result.attempted > 0
