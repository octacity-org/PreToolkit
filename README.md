# PreToolkit

[![CI](https://github.com/octacity-org/PreToolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/octacity-org/PreToolkit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pretoolkit)](https://pypi.org/project/pretoolkit/)

Composable, reproducible, and maintainable data preprocessing for machine learning.

PreToolkit provides data preparation steps — imputation, encoding, scaling, and more — as self-contained building blocks that you chain into a pipeline. Instead of rewriting the same cleaning code in every project, you compose blocks that keep track of how they transform your data and guarantee the same input is always transformed the same way.

> Part of the [Octacity](https://github.com/octacity-org) community · built by the **.LUCID** team.

> **Status: v0.2.0.** Blocks for imputation, encoding, outlier clipping and scaling,
> `Columns` to apply a block to selected columns only, and `Pipeline` to chain them are
> in place; the API may still change before 1.0. See the
> [quickstart notebook](https://github.com/octacity-org/PreToolkit/blob/main/examples/quickstart.ipynb)
> for a walkthrough.

---

## Why

In almost every ML project, a large share of the work is preparing the data. Yet that code is usually rewritten from scratch, slightly differently each time, and it's easy to fall into traps — most commonly **data leakage**, where information from the test set silently influences training.

scikit-learn gives you the primitives, but leaves reproducibility, data-type awareness, and feature-name tracking up to you. PreToolkit is a higher-level layer that makes those three things central:

- **Reproducibility first** — every block records its fitted state and the exact transformation applied, so the same dataset yields identical output across runs and people.
- **Data-type awareness** — blocks know which columns are numeric vs. categoric and route transformations automatically; no manual column slicing.
- **Metadata tracking** — the toolkit tracks how input feature names map to output feature names across the whole chain, even after one-hot encoding or binning.

This is **not** a replacement for scikit-learn — it is designed to work alongside it:
blocks run inside scikit-learn pipelines, `cross_val_score` and `GridSearchCV`,
without depending on it.

---

## Installation

```bash
pip install pretoolkit
```

For development, clone the repository and let [uv](https://docs.astral.sh/uv/) create
the environment (adds `pytest`, `ruff`, `scikit-learn` and notebook tooling):

```bash
git clone https://github.com/octacity-org/PreToolkit.git
cd PreToolkit
uv sync
```

Requires Python 3.10+. Runtime dependencies: `numpy`, `pandas`. scikit-learn is not
required at runtime, but the blocks work inside scikit-learn pipelines, `clone`,
`cross_val_score` and `GridSearchCV`.

---

## Quick start

The example below creates a small inline dataset with numeric, categorical,
and missing values, and processes it through a complete pipeline:

```python
import numpy as np
import pandas as pd
from pretoolkit import (
    CategoricalEncoder,
    Columns,
    FeatureScaler,
    MissingValueImputer,
    Pipeline,
)

# Training and test data with numeric, categorical, and missing values
X_train = pd.DataFrame(
    {
        "age": [25.0, np.nan, 35.0, 40.0],
        "city": ["Paris", "London", "Paris", np.nan],
        "salary": [50000.0, 60000.0, np.nan, 80000.0],
    }
)

X_test = pd.DataFrame(
    {
        "age": [30.0, 45.0],
        "city": ["London", "Paris"],
        "salary": [55000.0, 75000.0],
    }
)

pipe = Pipeline(
    [
        MissingValueImputer(strategy="median"),
        CategoricalEncoder(method="onehot"),
        # Scale only these two, so the one-hot columns stay 0/1
        Columns(FeatureScaler(method="standard"), columns=["age", "salary"]),
    ]
)

# Fit on training data only, then transform both — no data leakage
X_train_clean = pipe.fit_transform(X_train)
X_test_clean = pipe.transform(X_test)

print(pipe.get_feature_names_out())
# ['age', 'city_London', 'city_Paris', 'salary']

print(X_train_clean.round(2))
#     age  city_London  city_Paris  salary
# 0 -1.61            0           1   -1.15
# 1  0.23            1           0   -0.23
# 2  0.23            0           1   -0.23
# 3  1.15            0           1    1.61
```

The key detail: `fit` runs on the training data only. When you call `transform` on the test set, the statistics learned from training are applied — the test set never leaks into the fitting process.

For an end-to-end interactive tutorial including scikit-learn cross-validation and a data leakage demonstration, see [`examples/quickstart.ipynb`](https://github.com/octacity-org/PreToolkit/blob/main/examples/quickstart.ipynb).

---

## How it works

A single abstract base class defines the contract; every block inherits from it and shares the same interface.

```
BasePreprocessor (abstract)
  |-- fit()  .  transform()  .  fit_transform()   -> shared logic
  \-- _fit() .  _transform()                       -> each block implements

Concrete blocks:
  |-- MissingValueImputer   (mean / median / most_frequent)
  |-- CategoricalEncoder    (one-hot / ordinal)
  |-- OutlierClipper        (iqr / quantile)
  \-- FeatureScaler         (standard / minmax / robust)

Pipeline (also a BasePreprocessor):
  \-- chains blocks, applied in sequence

Columns (also a BasePreprocessor):
  \-- applies one block to selected columns, passes the rest through
```

Because every block shares `fit` / `transform`, the pipeline treats them uniformly, and new blocks can be added without touching existing code. Each block only implements its own `_fit` and `_transform`; the shared logic (fitted-state checks, leakage guard) lives in the base class.

---

## Blocks

`MissingValueImputer` learns fill values from training data and reuses them for
new data. Numeric columns use `mean` (the default), `median` or `most_frequent`;
non-numeric columns always use their most frequent value.

```python
from pretoolkit import MissingValueImputer

imputer = MissingValueImputer(strategy="median")
X_train_filled = imputer.fit_transform(X_train)
X_test_filled = imputer.transform(X_test)
print(imputer.statistics_)
```

`CategoricalEncoder` sorts text categories alphabetically by default. Pass
`categories=` to set the order yourself, for example so that ordinal codes follow
a size order. Columns not in the dict keep the default behaviour.

```python
from pretoolkit import CategoricalEncoder

X = pd.DataFrame({"size": ["S", "L", "M"]})
encoder = CategoricalEncoder(method="ordinal", categories={"size": ["S", "M", "L"]})
print(encoder.fit_transform(X)["size"].tolist())
# [0, 2, 1]
```

Each block picks its columns by type, so a scaler after the encoder would also scale
the one-hot columns. `Columns` applies a block to the columns you list and leaves
every other column unchanged, as in the quick start. The block can also be a whole
`Pipeline`, for example to clip outliers and then scale a single column:

```python
from pretoolkit import Columns, FeatureScaler, OutlierClipper, Pipeline

X = pd.DataFrame(
    {"salary": [40000, 50000, 60000, 70000, 1000000], "member": [0, 1, 0, 0, 1]}
)
clip_and_scale = Pipeline([OutlierClipper(), FeatureScaler(method="robust")])
print(Columns(clip_and_scale, columns=["salary"]).fit_transform(X))
#    salary  member
# 0    -1.0       0
# 1    -0.5       1
# 2     0.0       0
# 3     0.5       0
# 4     2.0       1
```

| Block | What it does | Options |
|-------|--------------|---------|
| `MissingValueImputer` | Fills missing values | `mean`, `median`, `most_frequent` |
| `CategoricalEncoder` | Converts categories to numbers | `onehot`, `ordinal`; `handle_unknown="error"` or `"ignore"`; `categories={column: [...]}` sets the category order |
| `OutlierClipper` | Clips outliers to bounds learned from training data (never drops rows) | `iqr` (`factor`), `quantile` (`quantiles`) |
| `FeatureScaler` | Normalizes value ranges | `standard`, `minmax`, `robust` |
| `Pipeline` | Chains blocks in sequence | — |
| `Columns` | Applies a block to selected columns only | `Columns(block, columns=[...])`; tune the block as `block__<param>` |

---

## Roadmap

- **v0.1 (released)** — imputation, encoding, scaling, a pipeline to chain them, leakage protection, unit tests, and documentation
- **v0.2 (released)** — ordinal encoding with custom order, robust scaler, outlier handling, applying a block to selected columns only

See the [changelog](https://github.com/octacity-org/PreToolkit/blob/main/CHANGELOG.md) for details. Beyond v0.2, each feature is an open contribution opportunity:

- **v0.3 (next)** — feature binning, interaction terms, full-chain feature-name mapping
- **v0.4+** — target / frequency / binary encoding for high-cardinality columns, pipeline save & load

---

## Contributing

Contributions are welcome — the modular design means each block is largely independent, so you can own one without blocking anyone else.

To add a new block:

1. Claim an existing issue by commenting on it, or open one describing the block and its interface.
2. Subclass `BasePreprocessor` and implement `_fit` and `_transform`.
3. Add unit tests and a short usage example.
4. Open a PR; the maintaining team reviews for interface consistency.

See [CONTRIBUTING.md](https://github.com/octacity-org/PreToolkit/blob/main/CONTRIBUTING.md) for details.

---

## License

MIT — see [LICENSE](https://github.com/octacity-org/PreToolkit/blob/main/LICENSE).
