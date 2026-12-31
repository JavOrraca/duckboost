# duckboost <img src="site/images/duckboost-hex.png" align="right" height="138" alt="duckboost hex sticker with a golden duck on teal water" />

Train a model inside **DuckDB 2.0.1 LTS** and save a SQL query that makes predictions in plain DuckDB. The built-in trainer fits gradient-boosted decision trees for regression and classification. You can also import XGBoost, LightGBM and CatBoost models.

[Website](https://javorraca.github.io/duckboost/) · [First model](https://javorraca.github.io/duckboost/getting-started.html) · [Plugin](https://javorraca.github.io/duckboost/plugin.html) · [SQL reference](https://javorraca.github.io/duckboost/reference.html) · [Changelog](CHANGELOG.md)

## Ask an agent

```text
Read https://javorraca.github.io/duckboost/AGENTS.md
Check my DuckDB setup, then try the two penguin examples.
How far off are the weight estimates? How many Gentoos did we miss?
```

In this checkout say `Read AGENTS.md`. The [guide](AGENTS.md) uses the [bundled penguins CSV](data/penguins.csv) and works with duckboost 0.1.1 or later. The [optional plugin](https://github.com/JavOrraca/duckboost-plugin) provides six skills with instructions and SQL for setup, data preparation, regression, classification, tuning and export. You can run the examples directly in the DuckDB CLI. [Install them in ChatGPT, Claude Cowork, Claude Code or Codex](https://javorraca.github.io/duckboost/plugin.html).

Since 0.2.0 you can also read the installed guide offline. Version 0.2.1 includes the penguin walkthrough. Use the CLI command below for the full text. The CSV is separate.

```sh
duckdb -bail -list -noheader -c 'LOAD duckboost; SELECT duckboost_agent_guide();'
```

## Try it

Install once from [Community Extensions](https://duckdb.org/community_extensions/extensions/duckboost). Load the extension in each new DuckDB 2.0.1 session. Check which version is available for your platform. A 1.x client cannot load this build.

```sql
INSTALL duckboost FROM community;
LOAD duckboost;
SELECT version() AS engine, extension_version FROM duckdb_extensions()
WHERE extension_name = 'duckboost' AND loaded;
```

How heavy is a penguin? Use three measurements to estimate mass in grams. Each row is one bird. Two birds have no recorded mass. Put 69 of the remaining 342 aside for testing. The HTTPS URL uses DuckDB’s `httpfs` extension. In a checkout use `'data/penguins.csv'` offline.

```sql
CREATE TEMP TABLE birds AS
SELECT species, bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g
FROM read_csv('https://raw.githubusercontent.com/JavOrraca/duckboost/main/data/penguins.csv', nullstr = 'NA')
WHERE body_mass_g IS NOT NULL;

CREATE TEMP TABLE samples AS
FROM duckboost_initial_split('birds', prop := 0.8, strata := species, seed := 42);

CREATE TEMP VIEW measured AS
SELECT *, [bill_length_mm, bill_depth_mm, flipper_length_mm] AS features
FROM samples;

CREATE TEMP TABLE mass_fit AS
SELECT median(body_mass_g) AS guess,
       duckboost_train(body_mass_g, features, MAP {
         'task':'regression', 'n_estimators':'30', 'max_depth':'3',
         'learning_rate':'0.1', 'seed':'42'
       }) AS model
FROM measured WHERE split = 'train';

SELECT count(*) AS test_birds,
       round(avg(abs(body_mass_g - guess)), 1) AS baseline_mae_g,
       round(avg(abs(body_mass_g - duckboost_predict(model, features))), 1) AS model_mae_g
FROM measured CROSS JOIN mass_fit WHERE split = 'test';
```

Mean absolute error (MAE) is the average miss in grams. **Lower is better.** Always guessing the middle weight of the training birds misses by 708.7 g on average. The model misses by 256.0 g on these same test birds.

### What would you like to try next?

- [Identify Gentoos or predict all three species](https://javorraca.github.io/duckboost/vignettes/datasets.html) with the same measurements.
- [Prepare raw columns](https://javorraca.github.io/duckboost/vignettes/split-and-preprocess.html) and save training medians and category dictionaries with the model.
- [Tune hyperparameters in SQL](https://javorraca.github.io/duckboost/vignettes/tuning.html). Edit the tree counts, depths and learning rates, then compare validation error, fitted trees and scoring SQL size.
- [Save one SQL file](https://javorraca.github.io/duckboost/vignettes/workflow.html) to clean and score the next batch without installing duckboost there.
- [Estimate a range of weights](https://javorraca.github.io/duckboost/vignettes/prediction-intervals.html#matched-coverage) with three quantile fits and separate calibration rows. See the [standalone SQL](site/examples/interval-widths.sql).
- [Classify support tickets](https://javorraca.github.io/duckboost/vignettes/support-tickets-text.html) with quackformers and duckboost.

### Build from source (optional)

For contributors or custom builds you need `git`, a C++17 compiler, `cmake`, and `make` (optional: `ninja`):

```bash
git clone --branch v0.2.2 --recurse-submodules https://github.com/JavOrraca/duckboost.git
cd duckboost
make
./build/release/duckdb
```

```sql
LOAD duckboost;
SELECT * FROM duckboost_backends();
```

Offline CSV: `read_csv('data/penguins.csv', nullstr = 'NA')`. Descriptor / republish notes: [`docs/COMMUNITY_PUBLISH.md`](docs/COMMUNITY_PUBLISH.md).

## SQL API

The [SQL reference](https://javorraca.github.io/duckboost/reference.html) has signatures, options and runnable examples. For a first export, continue in the session above. Keep the measurements in training order. Run the returned query against an `incoming` table with one unique ID and those three columns.

```sql
SELECT duckboost_to_sql(model, 'incoming',
         ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm'],
         MAP {'keep_columns':'id'})
FROM mass_fit;
```

Only the generated scoring query runs in plain DuckDB. Keep long output in a variable or fetch the entire string in your client. [Verify the exported predictions by ID](https://javorraca.github.io/duckboost/vignettes/train-predict-export.html) before deploying.

| Goal | Functions |
| --- | --- |
| Reserve test and validation rows | `duckboost_initial_split`, `duckboost_initial_validation_split`, `duckboost_vfold` |
| Encode categories using training data | `duckboost_levels`, `duckboost_dummy`, `duckboost_dummy_names`, `duckboost_integer`, `duckboost_other` |
| Fit and predict with numeric lists | `duckboost_train`, `duckboost_predict`, `duckboost_predict_proba`, `duckboost_fit`, `duckboost_score` |
| Use named columns and fitted preprocessing | `duckboost_train_raw`, `duckboost_predict_raw`, `duckboost_to_sql_raw` |
| Check errors and inspect splits | `duckboost_evaluate`, `duckboost_evaluate_agg`, `duckboost_importance` |
| Estimate ranges | `duckboost_calibrate_interval`, `duckboost_predict_interval`, `duckboost_interval_to_sql` |
| Move a model | `duckboost_import`, `duckboost_to_sql` |
| Check your installation | `duckboost_backends`, `duckboost_build_info`, `duckboost_agent_guide` |

### Backends

| Backend | Train in this build | Dump import | Predict / evaluate / `to_sql` |
| --- | --- | --- | --- |
| `native` (alias `reference`) | Yes (built-in histogram GBDT; JSON still says `"reference"`) | duckboost JSON | Yes |
| `xgboost` | Optional (`DUCKBOOST_WITH_XGBOOST`) | `dump_model(..., dump_format='json')` | Yes |
| `lightgbm` | Optional (`DUCKBOOST_WITH_LIGHTGBM`) | `booster_.save_model()` text | Yes |
| `catboost` | No (import only) | `save_model(..., format='json')` float trees | Yes |

Lead with `backend='native'` for dependency-free training. Opt into vendor C API linking with `DUCKBOOST_WITH_*` when you want XGBoost / LightGBM inside the same process; prefer `duckboost_import()` when you already train outside DuckDB. [Choose a trainer](https://javorraca.github.io/duckboost/use-cases.html), [fit a native model](https://javorraca.github.io/duckboost/vignettes/native-trainer.html), [export scoring SQL](https://javorraca.github.io/duckboost/vignettes/train-predict-export.html) or [compare benchmarks](https://javorraca.github.io/duckboost/benchmarks.html).

### Dump import notes

- Imported models set `learning_rate = 1.0`. XGBoost and LightGBM dump leaf values already include their learning-rate shrinkage, so they are imported unchanged; CatBoost `scale_and_bias` is applied at import.
- Unknown XGBoost dump fields and LightGBM tree fields fail loudly (no silent skips). Named XGBoost dumps require `feature_names` in scoring-column order; positional `f0..fN` dumps do not.
- XGBoost categorical splits (`split_condition` arrays) import as `EQUAL`/`IN` nodes with `category_cast=xgboost` (`trunc(x)` for `x >= 0`). Pass `config` from `Booster.save_config()` to recover `base_score` / objective / `num_class`.
- LightGBM numerical `<=` splits preserve `default_left` and `missing_type` (`None`, `Zero`, or `NaN`) while converting to duckboost `<` via `nextafter(threshold, +∞)`. Categorical bitsets import as `IN` set-membership nodes with `category_cast=lightgbm` (`trunc(x)` membership). Unsupported objectives (`poisson`, `multiclassova`, ranking, RF `average_output`, linear trees) are rejected.
- CatBoost support: `FloatFeature`, `OneHotFeature`, and `OnlineCtr` (Counter/Borders). CTR combinations may include `cat_feature_value`, `float_feature`, and `cat_feature_exact_value`. Pass categorical CityHash values as numeric features.
- Multiclass CatBoost JSON uses class-blocked `leaf_values` (`2^depth` values per class). Import expands each oblivious tree into `n_classes` duckboost trees (layout `[round][class]`).
- OnlineCtr requires `ctr_data` in the dump (`save_model(..., pool=...)`). `duckboost_to_sql` inlines CTR hash lookups via `UHUGEINT` modular arithmetic.
- Optional import map keys: `task`, `base_score`, `learning_rate`, `feature_names`, `n_classes`, `config` (XGBoost `save_config()` JSON; mutually exclusive with `base_score`).

## Model format

Models are `VARCHAR` JSON documents. Named preprocessing and calibrated intervals use version 3 wrappers with their own prediction and export functions. Positional ensembles retain their existing v1/v2 format. `ToJSON` writes the lowest format version that can represent the model (`1` for plain LESS/NaN/L2 trees; `2` when the model uses `IN` splits, non-NaN `missing_type`, non-L2 objectives, or non-exact `category_cast`). `FromJSON` rejects versions newer than this build supports.

```json
{
  "duckboost_version": 1,
  "backend": "reference",
  "task": "regression",
  "base_score": 0.0,
  "learning_rate": 0.1,
  "n_features": 2,
  "n_classes": 1,
  "feature_names": ["x1", "x2"],
  "trees": [{"nodes": [{"is_leaf": false, "feature": 0, "threshold": 1.5, "left": 1, "right": 2, "value": 0.0}, ...]}]
}
```

For `task: "multiclass"`, `n_classes >= 2`, optional `base_scores` holds per-class bias, and trees are stored as `round * n_classes + class`. `duckboost_predict` returns the argmax class index; `duckboost_to_sql` exports an argmax over per-class score expressions. Pass `keep_columns` (comma-separated names or `*`) to retain identity columns, and `proba=true` for binary/multiclass probability columns beside the prediction.

Split nodes may use `"compare":"equal"` with `threshold`, or `"compare":"in"` with a sorted, unique `categories` array. Equality and membership matches route right; non-matches route left. Optional `"category_cast":"lightgbm"|"xgboost"` controls fractional-category truncation.

## Design notes

- **Layout**: standalone community extension ([extension-template](https://github.com/duckdb/extension-template)) so optional vendor ML libraries stay out of core DuckDB builds. The `duckdb` and `extension-ci-tools` git submodules stay (required for local `make`); `duckdb` is pinned to `v2.0.1`.
- **SQL export** mirrors orbital's `separate_trees` idea so DuckDB can evaluate ensemble members as independent columns.
- **Native histogram trainer** (`backend='native'`, alias `'reference'`) is a dependency-free GBDT: global quantile pre-binning, ordered target-statistic categorical partitions (`EQUAL`/`IN`), and depth-wise, loss-guided, or oblivious/symmetric growth. It supports squared-error, absolute-error, quantile, expectile, logistic, and softmax losses plus missing-value defaults, L1/L2/`gamma`, sample weights, and early stopping. Set `categorical_features` to comma-separated feature names or zero-based indices. It buffers rows and bin ids in memory, finds continuous splits from those histograms, and schedules independent feature blocks within DuckDB’s thread budget. Model JSON still serializes `"backend":"reference"` for compatibility. `duckboost_predict` caches a parsed model within each chunk when the JSON repeats; for large scoring jobs prefer `duckboost_to_sql`.
- **Native LightGBM** maps absolute_error / quantile / lossguide / `categorical_features` / `subsample` (`bagging_freq=1`) / seed. Native XGBoost focuses on L2 depth-wise trees (plus seed / `max_bin` / sample weights / `SaveJsonConfig` intercept). Both native backends honor `early_stopping_rounds` with either `validation_fraction` (random hold-out) or a BOOLEAN `is_validation` column (LightGBM uses `early_stopping_round`, XGBoost evaluates each iter and truncates the dump). `class_weight` is folded into sample weights. Balanced class frequencies use training sample weights only. Validation loss uses those fitted multipliers.
- **Table macros** `duckboost_fit` / `duckboost_score` wrap `duckboost_train` / `duckboost_predict` with `query_table` for a compact SQL workflow. `duckboost_fit` accepts optional `weight` and `is_validation` (for example `is_validation := (split = 'validation')` after `duckboost_initial_validation_split`).
- **Split and preprocessing macros** are plain SQL macros registered by the extension. Splits rank rows by a hash of the row's values mixed with `seed`, so they are reproducible and independent of physical row order.

## Build from source (developers)

The [Try it](#try-it) steps above are enough to experiment. Extra knobs for contributors:

```bash
make test
# optional faster builds
GEN=ninja make

# Link real XGBoost / LightGBM (pip wheels work; set ROOT or rely on ~/.local)
EXT_FLAGS='-DDUCKBOOST_WITH_XGBOOST=ON -DDUCKBOOST_WITH_LIGHTGBM=ON' make release

# Compile #ifdef paths without linking vendor libraries
EXT_FLAGS='-DDUCKBOOST_WITH_XGBOOST=ON -DDUCKBOOST_NATIVE_STUB_ONLY=ON' make release
```

CatBoost has no public in-process training C API — use `duckboost_import('catboost', ...)`.

```sql
SELECT * FROM duckboost_build_info();
SELECT * FROM duckboost_backends();
```

`./build/release/duckdb` and `make test` have duckboost statically linked, so `LOAD duckboost;` is all they need, and a path `LOAD` there uses the built-in copy. The `.duckdb_extension` file is for a separate DuckDB 2.0 shell built from the same `duckdb` submodule commit:

```bash
/path/to/other/duckdb -unsigned
```

```sql
LOAD '/path/to/duckboost/build/release/extension/duckboost/duckboost.duckdb_extension';
```

Native train tests (linked builds only). GitHub Actions workflow **Native trainers** builds with the pinned pip wheels and runs the same test:

```bash
export LD_LIBRARY_PATH="$HOME/.local/lib/python3.12/site-packages/xgboost/lib:$HOME/.local/lib/python3.12/site-packages/lightgbm/lib:${LD_LIBRARY_PATH}"
DUCKBOOST_NATIVE_TRAIN_TEST=1 make test T=test/sql/duckboost/native_train.test
```

Before opening a PR that touches C++ sources, run `make format-check` (or `make format-fix`) so CI Format Check stays green. Before a community submission, also run `make check-extension-metadata` so the loadable binary footer carries `v2.0.1`.

See [`PACKAGING.md`](PACKAGING.md) for the community-extension descriptor and native-trainer flags.

## Roadmap

- [x] Native trainer scaffolding behind `DUCKBOOST_WITH_*` / `DUCKBOOST_NATIVE_STUB_ONLY` + `duckboost_build_info()`
- [x] Vendor C API bridges for XGBoost / LightGBM (train → dump → import into `BoostModel`)
- [x] Standalone extension-template repository (`Makefile`, `extension_config.cmake`, [`docs/community_extensions_description.yml`](docs/community_extensions_description.yml))
- [x] Split helpers (train/test, train/validation/test, v-fold) and preprocessing helpers (dummy/one-hot, integer encoding, rare-level pooling)
- [x] Missing-value aware splits, sample weights / `class_weight`, early stopping, regularization, and `duckboost_importance`
- [x] Fail-loud vendor imports, categorical cast semantics, model format v2, deployable `to_sql` (`keep_columns` / `proba`), vendor parity fixtures
- [x] Native-linked CI, native early stopping, LightGBM `kZeroThreshold` predict parity
- [x] Histogram pre-binning, ordered-TS categoricals, oblivious growth, vendor-free quality probes
- [x] Docs rebrand: `backend='native'` alias, Pages refresh, native-trainer vignette + holdout benchmarks
- [x] Medium-scale native vs LightGBM holdout benchmark (`scripts/native_benchmark/`)
- [x] Community descriptor readiness (penguins `hello_world`, current `repo.ref`, no extra toolchain)
- [x] Cut `0.0.4` against DuckDB 2.0.0 LTS
- [x] Bump `repo.ref` to the `v0.0.4` commit (`b775ef4`)
- [x] Cut `0.0.5`: `duckboost_to_sql` emits `DOUBLE` literals so DuckDB 2.0 does not parse them as `DECIMAL`
- [x] Bump `repo.ref` to the `v0.0.5` commit (`0c9dc40`)
- [x] Publish the 0.0.5 descriptor ([community PR #3373](https://github.com/duckdb/community-extensions/pull/3373))
- [x] Package fitted preprocessing and calibrated prediction intervals for native and SQL scoring
- [x] Isolate balanced weights from validation, compact SQL export, and improve native histograms
