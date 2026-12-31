# Changelog

All notable changes to this project are documented in this file. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/). Before 1.0, minor versions may change the
public API.

## [0.2.0] - 2026-12-31

Blocks can now be applied to selected columns only, so scaling after one-hot encoding
leaves the 0/1 columns alone. This release also adds outlier clipping, robust scaling
and a custom category order.

### Added

- `Columns`: applies any block, or a whole `Pipeline`, to the columns you list and
  leaves every other column unchanged, for example
  `Columns(FeatureScaler(), columns=["age", "salary"])`. The block's parameters are
  reachable as `block__<param>` in `set_params` and `GridSearchCV`.
  ([#20](https://github.com/octacity-org/PreToolkit/issues/20), by @akifkulll)
- `OutlierClipper`: clips numeric columns to bounds learned from the training data,
  with `method="iqr"` (`factor`) or `"quantile"` (`quantiles`). It never drops rows.
  ([#23](https://github.com/octacity-org/PreToolkit/issues/23), by @himmetcanumutlu)
- `FeatureScaler`: `method="robust"` scales by the median and interquartile range, so
  outliers have little effect on the other values.
  ([#22](https://github.com/octacity-org/PreToolkit/issues/22), by
  @amarjithkumar2007-wq)
- `CategoricalEncoder`: `categories={"size": ["S", "M", "L"]}` sets the category order
  of a column, for both ordinal codes and one-hot columns.
  ([#21](https://github.com/octacity-org/PreToolkit/issues/21), by @mehmeterencakmak)

### Fixed

- `FeatureScaler` treats a column whose spread is only floating-point rounding noise as
  constant and returns values of about 0, instead of amplifying the noise.
  ([#24](https://github.com/octacity-org/PreToolkit/issues/24), by
  @amarjithkumar2007-wq)
- `Pipeline.set_params` can replace a step of a nested pipeline and set a parameter of
  the new step in the same call. The parameter was checked against the replaced step
  before. ([#29](https://github.com/octacity-org/PreToolkit/pull/29), by @akifkulll)

## [0.1.0] - 2026-11-14

The first release: composable preprocessing blocks that learn only from training data,
a pipeline to chain them, and a shared test suite that checks every block for data
leakage.

### Added

- `BasePreprocessor`, the shared block contract: `fit` / `transform` / `fit_transform`
  on pandas DataFrames, fitted-state and column checks, `get_feature_names_out`, and
  scikit-learn compatible `get_params` / `set_params` without depending on
  scikit-learn at runtime.
- `MissingValueImputer`: fills missing values with the training `mean`, `median` or
  `most_frequent` value; non-numeric and boolean columns use the most frequent value.
  ([#2](https://github.com/octacity-org/PreToolkit/issues/2), by @Venius24)
- `CategoricalEncoder`: `onehot` and `ordinal` encoding of text and category columns,
  keeping the declared order of ordered categoricals, with
  `handle_unknown="error"` or `"ignore"`.
  ([#3](https://github.com/octacity-org/PreToolkit/issues/3), by @mehmeterencakmak)
- `FeatureScaler`: `standard` and `minmax` scaling of numeric columns.
  ([#4](https://github.com/octacity-org/PreToolkit/issues/4), by @montionugera)
- `Pipeline`: chains blocks, with named steps, nested `get_params` / `set_params`
  (`<step>__<param>`), step replacement, and feature names passed through every step.
  Works inside scikit-learn pipelines, `clone`, `cross_val_score` and `GridSearchCV`.
  ([#5](https://github.com/octacity-org/PreToolkit/issues/5), by @akifkulll)
- A shared data leakage test suite that runs every block and the pipeline through the
  same checks: training-only statistics, transform leaves the learned state unchanged,
  row order does not matter, refit replaces state, and cross-validation folds see only
  their training rows. ([#6](https://github.com/octacity-org/PreToolkit/issues/6), by
  @akifkulll)
- A runnable README quick start and an `examples/quickstart.ipynb` walkthrough.
  ([#7](https://github.com/octacity-org/PreToolkit/issues/7), by @mertcankaratass)
- Releases built and published with [OmniShip](https://github.com/octacity-org/omniship)
  and PyPI Trusted Publishing.

[0.2.0]: https://github.com/octacity-org/PreToolkit/releases/tag/v0.2.0
[0.1.0]: https://github.com/octacity-org/PreToolkit/releases/tag/v0.1.0
