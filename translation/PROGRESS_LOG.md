# Translation Folder - Implementation Progress Log

## Overview

This document records the implementation of the feature translation pipeline, which documents and implements the complete data flow from raw market data to return predictions across 7 prediction horizons.

---

## Implementation Date

**Started:** December 24, 2025
**Completed:** December 24, 2025

---

## What Was Implemented

### 1. Folder Structure

```
translation/
├── __init__.py
├── PROGRESS_LOG.md          (this file)
├── common/
│   ├── __init__.py
│   ├── aggregators.py       (21KB - tick-to-bar aggregation)
│   ├── operators.py         (33KB - all mathematical operators)
│   └── model.py             (8KB - shared model classes)
├── horizon_1/
│   ├── __init__.py
│   └── signal.py            (36KB - 7 features)
├── horizon_5/
│   ├── __init__.py
│   └── signal.py            (12KB - 8 features)
├── horizon_10/
│   ├── __init__.py
│   └── signal.py            (9KB - 8 features)
├── horizon_30/
│   ├── __init__.py
│   └── signal.py            (12KB - 9 features)
├── horizon_60/
│   ├── __init__.py
│   └── signal.py            (10KB - 10 features)
├── horizon_300/
│   ├── __init__.py
│   └── signal.py            (9KB - 10 features)
└── horizon_600/
    ├── __init__.py
    └── signal.py            (10KB - 10 features)
```

---

### 2. Common Module (`common/`)

#### aggregators.py
Implements tick-to-bar aggregation with detailed documentation:

| Aggregator | Purpose | Output Fields |
|------------|---------|---------------|
| `OrderbookAggregator` | L2 orderbook → secondly bars | bid/ask prices & quantities (levels 1-5) |
| `TradeAggregator` | Raw trades → secondly bars | buy/sell volumes, VWAP, counts |
| `MarkPriceAggregator` | Mark price → secondly bars | mpp (mid-price proxy) |
| `aggregate_all()` | Convenience function | Combined DataFrame |

Key features:
- Ceiling timestamp alignment (no lookahead bias)
- Configurable window size
- Full docstrings with formulas and I/O shapes

#### operators.py
Implements all mathematical transformations:

| Category | Operators |
|----------|-----------|
| **Rolling Statistics** | `rolling_sum`, `rolling_mean`, `rolling_std`, `rolling_zscore`, `rolling_difference`, `rolling_pct_change`, `rolling_rank`, `rolling_shift` |
| **Matrix Operations** | `custom_subtract_matrix`, `custom_add_matrix`, `custom_divide_matrix`, `custom_multiply_matrix` |
| **Scalar Operations** | `custom_add_scalar`, `custom_subtract_scalar`, `custom_multiply_scalar`, `custom_divide_scalar` |
| **Transforms** | `custom_clip`, `custom_abs`, `custom_log`, `custom_signed_log1p`, `custom_signed_power`, `custom_tanh` |
| **Comparison** | `custom_gt_scalar`, `custom_lt_scalar`, `custom_replace_with_null` |

Each operator includes:
- Mathematical formula
- Input/output shape documentation
- Output range/bounds
- Usage examples

#### model.py
Online SGD Linear Regressor for walk-forward training:

| Class | Purpose |
|-------|---------|
| `OnlineSGDBatchedLinearRegressor` | Mini-batch SGD regressor with buffer accumulation |

Key features:
- Mini-batch updates (accumulate samples, update when batch full)
- Optional L2 regularization and bias term
- Thread-safe weight updates
- Walk-forward training pattern (PREDICT first, then TRAIN)

Usage:
```python
from translation.common.model import OnlineSGDBatchedLinearRegressor
model = OnlineSGDBatchedLinearRegressor(d=7, eta=0.001, batch_size=64)
predictions = model.predict(X)
model.train(X, y)
```

---

### 3. Horizon Modules

Each horizon folder contains the signal pipeline:

#### signal.py
- `FEATURE_NAMES`: List of features for this horizon (ordered by importance)
- `FeatureComputer`: Class with `compute_<feature_name>()` methods
- `SignalPipeline`: Main pipeline class with:
  - `aggregate_data()` - Convert tick data to secondly bars
  - `compute_features()` - Compute all features
  - `build_feature_matrix()` - Combine features into matrix
  - `run()` - Execute full pipeline

Note: Model classes are now in `common/model.py` (shared across all horizons)

---

### 4. Features by Horizon

| Horizon | # Features | Features |
|---------|------------|----------|
| **1s** | 7 | orderbook_volume_skew_top1, normalized_changed_in_ob_skew, lob_slope_regression_3lvl_5s, trades_vol_normalised_volume_1, change_in_ob_skew_deep_5s, change_in_ob_skew_deep_600s, lagged_return_predictor_1s |
| **5s** | 8 | + change_in_ob_skew_deep_10s |
| **10s** | 8 | Same as 5s (different ordering) |
| **30s** | 9 | + imbalance_acceleration_60s, sell_buy_imbalance_600s (removes change_in_ob_skew_deep_10s) |
| **60s** | 10 | + imbalance_acceleration_30s |
| **300s** | 10 | Same as 60s |
| **600s** | 10 | + imbalance_acceleration_5s, intraday_return_momentum_1s (removes lob_slope_regression_3lvl_5s) |

---

### 5. Unique Features Across All Horizons (13 total)

1. `orderbook_volume_skew_top1` - All horizons
2. `normalized_changed_in_ob_skew` - All horizons
3. `lob_slope_regression_3lvl_5s` - Horizons 1-300 (NOT 600)
4. `trades_vol_normalised_volume_1` - All horizons
5. `change_in_ob_skew_deep_5s` - All horizons
6. `change_in_ob_skew_deep_10s` - Horizons 5, 10 only
7. `change_in_ob_skew_deep_600s` - All horizons
8. `lagged_return_predictor_1s` - All horizons
9. `imbalance_acceleration_5s` - Horizon 600 only (UNIQUE)
10. `imbalance_acceleration_30s` - Horizons 60, 300, 600
11. `imbalance_acceleration_60s` - Horizons 30, 60, 300, 600
12. `sell_buy_imbalance_600s` - Horizons 30, 60, 300, 600
13. `intraday_return_momentum_1s` - Horizon 600 only (UNIQUE)

---

## Source Files Referenced

- **Feature list:** `/home/limzihui/Desktop/feature_LLM_prompting/value_add_runs/iter1_09122025/step4_value_add/value_add_accepted_features_summary.csv`
- **Feature definitions:** `/home/limzihui/Desktop/feature_LLM_prompting/value_add_09122025/feature_config.json`
- **Operator reference:** `/home/limzihui/Desktop/research/operator_implementation/time_series_operators.py`
- **Aggregator reference:** `/home/limzihui/Desktop/research/aggregators/`

---

## Design Decisions

1. **Hybrid approach**: All files contain both working Python code AND extensive documentation (formulas, I/O shapes, examples)

2. **Per-horizon structure**: Each horizon folder is self-contained with its own complete signal.py (no shared top-level signal file)

3. **Polars-based**: All implementations use Polars DataFrames for performance

4. **No lookahead bias**: Rolling operations use `min_periods=1` and ceiling timestamp alignment

5. **Normalized outputs**: Most features are clipped to [-1, 1] range using z-score normalization

---

## Usage Example

```python
from translation.horizon_1.signal import SignalPipeline

# Create pipeline
pipeline = SignalPipeline()

# Run on raw data
feature_matrix, _ = pipeline.run(orderbook_df, trades_df, mark_price_df)

# feature_matrix has columns: [timestamp, instrument, feature1, feature2, ...]
```

---

## Validation

All modules were validated:
- All imports successful
- Feature counts match expected values per horizon
- All 13 unique features implemented correctly

---

## Update Log

### December 25, 2025
- Renamed `Signal.py` → `signal.py` (lowercase) in all horizon folders
- Renamed `Aggregators.py` → `aggregators.py` and `Operators.py` → `operators.py` in common/
- Consolidated all `model.py` files from horizon folders into `common/model.py`
- Updated all imports to use lowercase module names
- Updated `__init__.py` files to reflect new structure
- All imports verified working

### December 25, 2025 (Model Implementation)
- Replaced placeholder model classes with `OnlineSGDBatchedLinearRegressor`
- Simplified from original Cython implementation (~1100 lines → ~400 lines)
- Removed multi-symbol support (single symbol focus)
- Removed SHM integration, ring buffers, snapshot persistence
- Core functionality retained: mini-batch SGD with optional L2 regularization

#### OnlineSGDBatchedLinearRegressor API

```python
from translation.common.model import OnlineSGDBatchedLinearRegressor

# Initialize
model = OnlineSGDBatchedLinearRegressor(
    d=7,              # Feature dimension
    eta=1e-3,         # Learning rate
    batch_size=256,   # Mini-batch size
    use_bias=True,    # Include bias term
    use_l2=False,     # L2 regularization
    l2_lambda=0.0     # L2 strength
)

# Predict (returns y_hat = X @ weights + bias)
predictions = model.predict(X)

# Train (accumulates samples, updates when batch full)
result = model.train(X, y)
# result = {'samples_added': N, 'updates': M, 'dropped': K}

# Get current state
state = model.get_state()
# Returns: weights, bias, eta, step_count, etc.

# Adjust learning rate
model.set_eta(0.0001)

# Enable L2 regularization
model.set_l2(use_l2=True, l2_lambda=0.01)

# Reset to initial state
model.reset()

# Metrics
mse = OnlineSGDBatchedLinearRegressor.mse_score(y_true, y_pred)
r2 = OnlineSGDBatchedLinearRegressor.r2_score(y_true, y_pred)
```

#### Walk-Forward Training Pattern

```python
# 1. Warmup phase (optional)
model.train(X_warmup, y_warmup)

# 2. Walk-forward loop
for X_batch, y_batch in data_stream:
    # PREDICT first with current weights
    predictions = model.predict(X_batch)

    # TRAIN on that data (updates weights for next iteration)
    model.train(X_batch, y_batch)
```

#### Source Reference
- Original: `/home/limzihui/Desktop/models/sysls/streaming/models/online_sgd_batched_linear_regressor.pyx`
- Usage patterns from: `/home/limzihui/Desktop/models/sysls/model_training/online_walkforward_training.py`
