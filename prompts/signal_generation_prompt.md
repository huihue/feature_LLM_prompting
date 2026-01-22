# SIGNAL PIPELINE GENERATION PROMPT

You are an expert financial engineer. Your task is to create a `signal.py` file from a `feature_definitions.py` file.

---

## FILE STRUCTURE

Each horizon has its own self-contained folder:

```
translation/
├── common/
│   ├── operators.py      # Mathematical operators (rolling, matrix, scalar, transform)
│   └── aggregators.py    # Raw data → 1s bars (OrderbookAggregator, TradeAggregator, etc.)
│
├── horizon_1/
│   ├── feature_definitions.py   # INPUT: Feature DSL definitions
│   └── signal.py                # OUTPUT: You create this
│
├── horizon_5/
│   ├── feature_definitions.py
│   └── signal.py
│
└── ... (horizon_10, horizon_30, horizon_60, horizon_300, horizon_600)
```

**Your task:** Read `feature_definitions.py` and generate `signal.py`

---

## 🎯 BEFORE YOU START (MANDATORY)

**Answer these questions BEFORE generating any code:**

1. **What is the horizon number?**
   - Check the folder name (e.g., `horizon_5` → horizon = 5)
   - OR check the feature_definitions.py header
   - OR extract from context provided

2. **What is the scale factor for this horizon?**
   - Use this mapping: {1: 2000, 5: 1000, 10: 700, 30: 400, 60: 250, 300: 125, 600: 100}
   - Example: horizon_5 → scale_factor = 1000

3. **How many features are in FEATURE_ORDER?**
   - Count the items in `FEATURE_ORDER = [...]` list
   - This determines how many `compute_*()` methods you need

4. **How many @shared definitions are there?**
   - Count `@shared` decorators
   - Each becomes a `_compute_{name}()` method

5. **What operators are used across ALL features?**
   - Scan through all @shared and @feature definitions
   - List every operator function call (rolling_*, custom_*, etc.)
   - These become your imports

**DO NOT proceed until you can answer ALL 5 questions.**

---

## 📋 STEP-BY-STEP GENERATION PROCESS

Follow this exact order:

### Phase 1: Analysis
1. ✅ Read feature_definitions.py completely
2. ✅ Extract horizon number (from folder name or header)
3. ✅ Look up scale factor from mapping
4. ✅ Extract FEATURE_ORDER → this becomes FEATURE_NAMES
5. ✅ List all @shared definitions (names only)
6. ✅ List all @feature definitions (names only)
7. ✅ Identify ALL operators used (for imports)

### Phase 2: Generation (in this order)
8. ✅ Write docstring header with horizon number
9. ✅ Write imports (only operators actually used + EPSILON)
10. ✅ Write Section 1: FEATURE_NAMES (exact copy of FEATURE_ORDER)
11. ✅ Write Section 2: FeatureComputer class
    - `__init__` and `_to_feature_df` (always the same)
    - For each @shared: write `_compute_{name}(self, data)`
    - For each @feature: write `compute_{name}(self, data)`
12. ✅ Write Section 3: SignalPipeline class
    - Set `self.horizon = {actual_number}` (NOT placeholder)
    - Copy standard methods (aggregate_data, compute_features, build_feature_matrix, run)
13. ✅ Write Section 4: TARGET_SCALE_FACTOR = {actual_value} (NOT placeholder)
14. ✅ Write Section 4: compute_target() function (copy template exactly)
15. ✅ Write Section 5: train_and_predict() method (copy template exactly)
16. ✅ Write Section 6: __all__ exports

### Phase 3: Validation
17. ✅ Verify no placeholders remain (`{N}`, `{scale_factor_for_this_horizon}`)
18. ✅ Count compute_*() methods == len(FEATURE_ORDER)
19. ✅ Check all imports are used
20. ✅ Run mental syntax check

---

## ⚠️ KEY REQUIREMENTS (CRITICAL)

The generated `signal.py` file MUST be a **complete, end-to-end pipeline** that:

1. **Processes from raw data to predictions** - NOT just feature computation
2. **Includes training capability** - Uses `common.model.OnlineSGDBatchedLinearRegressor`
3. **Implements walk-forward training** - Predict BEFORE train (no lookahead bias)
4. **Computes targets** - Forward-looking returns with horizon-specific scaling
5. **Returns predictions AND trained model** - Complete with metrics (MSE, R²)

**The signal.py file has 6 SECTIONS (all required):**
1. Feature Names
2. Feature Computation (FeatureComputer class)
3. Signal Pipeline (SignalPipeline class with `run()` method)
4. **Target Computation** (compute_target function)
5. **Walk-Forward Training** (SignalPipeline.train_and_predict() method)
6. Exports

**DO NOT generate a signal.py that only computes features!** It must include sections 4 and 5.

---

## QUICK REFERENCE: TRANSLATION RULES

| Input (feature_definitions.py) | Output (signal.py) |
|--------------------------------|-------------------|
| `@shared def name():` | `def _compute_name(self, data):` |
| `@feature def name():` | `def compute_name(self, data):` |
| `@feature_name` | `self.compute_feature_name(data)` |
| `@shared_name` | `self._compute_shared_name(data)` |
| `column_name` (e.g., `bid_01_qty`) | `self._to_feature_df(data, "bid_01_qty")` |
| `for level in [2, 3]: bid_{level:02d}_qty` | Expand to `bid_02_qty`, `bid_03_qty` |
| Division by sum/total | Add `self.epsilon` to denominator |

---

## DATA FLOW

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                      COMPLETE SIGNAL PIPELINE DATA FLOW                          │
│                                                                                  │
│  ┌──────────┐   ┌───────────┐   ┌──────────┐   ┌────────┐   ┌──────────────┐   │
│  │ Raw Tick │ →│Aggregators│ →│ Features │ →│ Target │ →│ Walk-Forward │   │
│  │   Data   │   │  (1s bars)│   │ (Compute)│   │(Compute)│   │   Training   │   │
│  └──────────┘   └───────────┘   └──────────┘   └────────┘   └──────────────┘   │
│                                                                                  │
│  Input:                    Output:                                               │
│  - orderbook_df           - predictions_df (timestamp, instrument, prediction)   │
│  - trades_df              - trained_model (OnlineSGDBatchedLinearRegressor)      │
│  - mark_price_df          - metrics (MSE, R², samples, updates)                  │
│                                                                                  │
│  Walk-Forward Loop (CRITICAL - No Lookahead):                                    │
│    for each chunk:                                                               │
│      predictions = model.predict(features)  # Predict FIRST                      │
│      model.train(features, targets)         # Then train                         │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## INPUT FORMAT: feature_definitions.py

The feature definitions file uses a Python-like DSL (Domain Specific Language):

```python
"""
Feature Definitions for Horizon {N}
===================================
Total Features: {count}
"""

# SECTION 1: AVAILABLE COLUMNS
ORDERBOOK_COLUMNS = ["bid_01_qty", "ask_01_qty", ...]
TRADE_COLUMNS = ["trades_buy_volume", "trades_sell_volume", ...]
MARK_PRICE_COLUMNS = ["mpp"]

# SECTION 2: SHARED CALCULATIONS (reused by multiple features)
@shared
def deep_skew():
    """Deep orderbook skew using levels 4-5."""
    bid_deep = custom_add_matrix(bid_04_qty, bid_05_qty)
    ask_deep = custom_add_matrix(ask_04_qty, ask_05_qty)
    diff = custom_subtract_matrix(bid_deep, ask_deep)
    total = custom_add_matrix(bid_deep, ask_deep)
    return custom_divide_matrix(diff, custom_add_scalar(total, 1e-10))

# SECTION 3: FEATURE DEFINITIONS
@feature
def orderbook_volume_skew_top1():
    """Top-of-book bid-ask volume imbalance. Output: [-1, 1]"""
    numerator = custom_subtract_matrix(bid_01_qty, ask_01_qty)
    denominator = custom_add_matrix(bid_01_qty, ask_01_qty)
    return custom_divide_matrix(numerator, denominator)

@feature
def normalized_changed_in_ob_skew():
    """Z-scored 1s change in orderbook skew. Output: [-1, 1]"""
    skew = @orderbook_volume_skew_top1  # <-- Reference another feature
    change = rolling_difference(skew, 1)
    scaled = custom_divide_scalar(change, 2)
    zscore = rolling_zscore(scaled, 10)
    return custom_divide_scalar(zscore, 3)

# SECTION 4: FEATURE ORDER
FEATURE_ORDER = ["orderbook_volume_skew_top1", "normalized_changed_in_ob_skew", ...]
```

---

## OUTPUT FORMAT: signal.py

Generate a complete, self-contained signal.py with this **6-SECTION STRUCTURE**:

```python
"""
Signal Pipeline for Horizon {N}
===============================

Complete pipeline: Raw Data → Aggregation → Features → Target → Training → Predictions

Total Features: {count}
Prediction Horizon: {N} seconds

This file implements online walk-forward training with no lookahead bias.
"""

import polars as pl
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# IMPORTS: Only operators actually used by features
# =============================================================================

from common.operators import (
    # Rolling operators
    rolling_mean,
    rolling_zscore,
    rolling_difference,
    rolling_pct_change,
    rolling_rank,
    rolling_shift,
    # Matrix operators (two inputs)
    custom_subtract_matrix,
    custom_add_matrix,
    custom_divide_matrix,
    custom_multiply_matrix,
    # Scalar operators
    custom_add_scalar,
    custom_divide_scalar,
    custom_subtract_scalar,
    custom_multiply_scalar,
    # Transform operators
    custom_clip,
    custom_log,
    custom_signed_log1p,
    custom_signed_power,
    # Constants
    EPSILON,
)

from common.aggregators import aggregate_all
from common.model import OnlineSGDBatchedLinearRegressor


# =============================================================================
# 1. FEATURE NAMES
# =============================================================================

FEATURE_NAMES = [
    "orderbook_volume_skew_top1",
    "normalized_changed_in_ob_skew",
    # ... (copy from FEATURE_ORDER in feature_definitions.py)
]


# =============================================================================
# 2. FEATURE COMPUTATION
# =============================================================================

class FeatureComputer:
    """Translates feature_definitions.py into executable Python methods."""

    def __init__(self):
        self.epsilon = EPSILON

    def _to_feature_df(self, df: pl.DataFrame, col: str) -> pl.DataFrame:
        """Convert aggregated column to operator-compatible format."""
        return df.select([
            pl.col("bucket_ts").alias("timestamp"),
            pl.col("instrument"),
            pl.col(col).alias("value"),
        ])

    # =========================================================================
    # SHARED HELPERS (from @shared definitions)
    # =========================================================================

    def _compute_deep_skew(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Shared: Deep orderbook skew using levels 4-5.

        Translated from:
            @shared
            def deep_skew():
                bid_deep = custom_add_matrix(bid_04_qty, bid_05_qty)
                ask_deep = custom_add_matrix(ask_04_qty, ask_05_qty)
                diff = custom_subtract_matrix(bid_deep, ask_deep)
                total = custom_add_matrix(bid_deep, ask_deep)
                return custom_divide_matrix(diff, custom_add_scalar(total, 1e-10))
        """
        # Step 1: Extract bid/ask quantities for levels 4-5
        bid_04_qty = self._to_feature_df(data, "bid_04_qty")
        bid_05_qty = self._to_feature_df(data, "bid_05_qty")
        ask_04_qty = self._to_feature_df(data, "ask_04_qty")
        ask_05_qty = self._to_feature_df(data, "ask_05_qty")

        # Step 2: Sum deep levels
        bid_deep = custom_add_matrix(bid_04_qty, bid_05_qty)
        ask_deep = custom_add_matrix(ask_04_qty, ask_05_qty)

        # Step 3: Compute skew (bid - ask) / (bid + ask)
        diff = custom_subtract_matrix(bid_deep, ask_deep)
        total = custom_add_matrix(bid_deep, ask_deep)

        # Step 4: Divide with epsilon protection
        total_safe = custom_add_scalar(total, 1e-10)
        return custom_divide_matrix(diff, total_safe)

    # =========================================================================
    # FEATURE METHODS (from @feature definitions)
    # =========================================================================

    def compute_orderbook_volume_skew_top1(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Top-of-book bid-ask volume imbalance.

        Translated from:
            @feature
            def orderbook_volume_skew_top1():
                numerator = custom_subtract_matrix(bid_01_qty, ask_01_qty)
                denominator = custom_add_matrix(bid_01_qty, ask_01_qty)
                return custom_divide_matrix(numerator, denominator)

        Output: [-1, 1] where +1 means strong bid, -1 means strong ask.
        """
        # Step 1: Extract top-of-book quantities
        bid_qty = self._to_feature_df(data, "bid_01_qty")
        ask_qty = self._to_feature_df(data, "ask_01_qty")

        # Step 2: Compute numerator and denominator
        numerator = custom_subtract_matrix(bid_qty, ask_qty)
        denominator = custom_add_matrix(bid_qty, ask_qty)

        # Step 3: Divide with epsilon protection
        denominator_safe = custom_add_scalar(denominator, self.epsilon)
        return custom_divide_matrix(numerator, denominator_safe)

    def compute_normalized_changed_in_ob_skew(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Z-scored 1s change in orderbook skew.

        Translated from:
            @feature
            def normalized_changed_in_ob_skew():
                skew = @orderbook_volume_skew_top1
                change = rolling_difference(skew, 1)
                scaled = custom_divide_scalar(change, 2)
                zscore = rolling_zscore(scaled, 10)
                return custom_divide_scalar(zscore, 3)

        Uses feature reference (@orderbook_volume_skew_top1).
        """
        # Step 1: Get base skew (feature reference)
        skew = self.compute_orderbook_volume_skew_top1(data)

        # Step 2: Compute 1-second change
        change = rolling_difference(skew, lag=1)

        # Step 3: Scale down
        scaled = custom_divide_scalar(change, 2.0)

        # Step 4: Z-score normalization
        zscore = rolling_zscore(scaled, window=10)

        # Step 5: Normalize to [-1, 1]
        return custom_divide_scalar(zscore, 3.0)

    # ... Add more compute_{feature_name} methods for each @feature ...


# =============================================================================
# 3. SIGNAL PIPELINE (Feature Generation Only)
# =============================================================================

class SignalPipeline:
    """
    Complete signal pipeline: Raw Data → Features → Target → Training → Predictions.
    """

    def __init__(self):
        self.feature_computer = FeatureComputer()
        self.feature_names = FEATURE_NAMES
        self.horizon = {N}  # IMPORTANT: Set this to the actual horizon value

    def aggregate_data(
        self,
        orderbook_df: pl.DataFrame,
        trades_df: pl.DataFrame,
        mark_price_df: pl.DataFrame,
        window: str = "1s",
    ) -> pl.DataFrame:
        """Step 1: Aggregate raw tick data to 1-second bars."""
        return aggregate_all(
            orderbook_df=orderbook_df,
            trades_df=trades_df,
            mark_price_df=mark_price_df,
            window=window,
            num_levels=5,
        )

    def compute_features(self, aggregated_data: pl.DataFrame) -> Dict[str, pl.DataFrame]:
        """Step 2: Compute all features from aggregated data."""
        fc = self.feature_computer
        features = {}

        for name in self.feature_names:
            method_name = f"compute_{name}"
            if not hasattr(fc, method_name):
                raise ValueError(f"No compute method for feature: {name}")

            method = getattr(fc, method_name)
            features[name] = method(aggregated_data)

        return features

    def build_feature_matrix(self, features: Dict[str, pl.DataFrame]) -> pl.DataFrame:
        """Step 3: Combine individual features into a single matrix."""
        first_feature = self.feature_names[0]
        result = features[first_feature].rename({"value": first_feature})

        for name in self.feature_names[1:]:
            feat_df = features[name].rename({"value": name})
            result = result.join(
                feat_df,
                on=["timestamp", "instrument"],
                how="left"
            )

        return result.sort(["timestamp", "instrument"])

    def run(
        self,
        orderbook_df: pl.DataFrame,
        trades_df: pl.DataFrame,
        mark_price_df: pl.DataFrame,
    ) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """
        Execute feature generation pipeline: Raw Data → Feature Matrix.

        Returns:
            Tuple of (feature_matrix, aggregated_data)
        """
        # Step 1: Aggregate to 1s bars
        aggregated = self.aggregate_data(orderbook_df, trades_df, mark_price_df)

        # Step 2: Compute features
        features = self.compute_features(aggregated)

        # Step 3: Build feature matrix
        feature_matrix = self.build_feature_matrix(features)

        return feature_matrix, aggregated


# =============================================================================
# 4. TARGET COMPUTATION
# =============================================================================

# Target scale factor for this horizon
# Horizon-specific values: {1: 2000, 5: 1000, 10: 700, 30: 400, 60: 250, 300: 125, 600: 100}
TARGET_SCALE_FACTOR = {scale_factor_for_this_horizon}  # REPLACE with actual value


def compute_target(aggregated_data: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """
    Compute forward-looking target variable.

    Target formula:
        target[t] = (mpp[t+horizon] - mpp[t]) / mpp[t] * scale_factor

    Then shift backwards by horizon to align with current timestamp.

    Args:
        aggregated_data: Aggregated 1s bars with 'mpp' column
        horizon: Prediction horizon in seconds

    Returns:
        DataFrame with columns: [timestamp, instrument, target]
    """
    scale_factor = TARGET_SCALE_FACTOR

    # Compute forward return
    target_df = aggregated_data.select([
        pl.col("bucket_ts").alias("timestamp"),
        pl.col("instrument"),
        pl.col("mpp"),
    ]).sort(["instrument", "timestamp"])

    # Group by instrument and compute target
    target_df = target_df.with_columns([
        # Forward return: (price[t+horizon] - price[t]) / price[t]
        (
            (pl.col("mpp").shift(-horizon) - pl.col("mpp")) / pl.col("mpp") * scale_factor
        ).over("instrument").alias("target")
    ])

    # Shift backwards to align with current timestamp
    # (so target[t] represents the return from t to t+horizon)
    target_df = target_df.with_columns([
        pl.col("target").shift(horizon).over("instrument").alias("target")
    ])

    return target_df.select(["timestamp", "instrument", "target"])


# =============================================================================
# 5. WALK-FORWARD TRAINING (CRITICAL SECTION)
# =============================================================================

class SignalPipeline:  # Re-open class to add training method

    def train_and_predict(
        self,
        orderbook_df: pl.DataFrame,
        trades_df: pl.DataFrame,
        mark_price_df: pl.DataFrame,
        model_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[pl.DataFrame, OnlineSGDBatchedLinearRegressor, Dict[str, Any]]:
        """
        Complete walk-forward training pipeline: Raw Data → Predictions.

        Process:
            1. Generate features from raw data
            2. Compute targets (forward returns)
            3. Initialize model
            4. Walk-forward loop: Predict → Train (NO LOOKAHEAD)
            5. Return predictions and trained model

        Args:
            orderbook_df: Raw orderbook snapshots
            trades_df: Raw trade events
            mark_price_df: Raw mark price updates
            model_params: Optional model configuration

        Returns:
            Tuple of:
                - predictions_df: DataFrame with predictions
                - model: Trained OnlineSGDBatchedLinearRegressor
                - metrics: Dict with training statistics
        """

        # =====================================================================
        # Step 1: Run signal pipeline (raw data → features)
        # =====================================================================

        feature_matrix, aggregated_data = self.run(
            orderbook_df, trades_df, mark_price_df
        )

        # =====================================================================
        # Step 2: Compute targets
        # =====================================================================

        targets = compute_target(aggregated_data, self.horizon)

        # =====================================================================
        # Step 3: Align features and targets
        # =====================================================================

        aligned = feature_matrix.join(
            targets.select(["timestamp", "instrument", "target"]),
            on=["timestamp", "instrument"],
            how="inner"
        ).sort(["timestamp", "instrument"])

        # Drop rows with null values
        initial_count = len(aligned)
        aligned = aligned.drop_nulls()
        dropped_count = initial_count - len(aligned)

        if len(aligned) == 0:
            raise ValueError("No valid samples after alignment and null removal")

        # =====================================================================
        # Step 4: Initialize model
        # =====================================================================

        if model_params is None:
            model_params = {}

        model = OnlineSGDBatchedLinearRegressor(
            feature_names=self.feature_names,
            eta=model_params.get("eta", 1e-3),
            batch_size=model_params.get("batch_size", 256),
            use_bias=True,
            use_l2=model_params.get("use_l2", False),
            l2_lambda=model_params.get("l2_lambda", 0.0),
        )

        # =====================================================================
        # Step 5: Walk-forward training
        # =====================================================================

        chunk_size = model_params.get("chunk_size", 1000)
        n_samples = len(aligned)
        n_chunks = (n_samples + chunk_size - 1) // chunk_size

        predictions_list = []
        total_updates = 0

        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, n_samples)
            chunk = aligned[start_idx:end_idx]

            # Extract features and targets
            features_chunk = chunk.select(self.feature_names).to_numpy()
            targets_chunk = chunk.select("target").to_numpy().flatten()

            # CRITICAL: Predict BEFORE training (walk-forward, no lookahead)
            predictions = model.predict(features_chunk)
            predictions_list.append(predictions)

            # Train with this chunk
            train_result = model.train(features_chunk, targets_chunk)
            total_updates += train_result["updates"]

        # =====================================================================
        # Step 6: Combine predictions
        # =====================================================================

        all_predictions = np.concatenate(predictions_list)

        predictions_df = aligned.select(["timestamp", "instrument", "target"]).with_columns([
            pl.Series("prediction", all_predictions)
        ])

        # =====================================================================
        # Step 7: Compute metrics
        # =====================================================================

        valid_mask = ~np.isnan(all_predictions)
        valid_preds = all_predictions[valid_mask]
        valid_targets = predictions_df["target"].to_numpy()[valid_mask]

        if len(valid_preds) > 0:
            mse = np.mean((valid_preds - valid_targets) ** 2)

            target_var = np.var(valid_targets)
            if target_var > 0:
                r2 = 1 - (mse / target_var)
            else:
                r2 = 0.0
        else:
            mse = float('nan')
            r2 = float('nan')

        metrics = {
            "total_samples": initial_count,
            "samples_trained": len(aligned),
            "samples_dropped": dropped_count,
            "total_updates": total_updates,
            "valid_predictions": len(valid_preds),
            "final_mse": mse,
            "final_r2": r2,
        }

        return predictions_df, model, metrics


# =============================================================================
# 6. EXPORTS
# =============================================================================

__all__ = ["FEATURE_NAMES", "FeatureComputer", "SignalPipeline", "compute_target"]
```

---

## AVAILABLE OPERATORS

Import these from `common.operators`:

### Rolling Operators
| Operator | Signature | Description |
|----------|-----------|-------------|
| `rolling_sum` | `(df, window)` | Sum over window |
| `rolling_mean` | `(df, window)` | Mean over window |
| `rolling_std` | `(df, window)` | Standard deviation |
| `rolling_zscore` | `(df, window)` | Z-score: (x - mean) / std |
| `rolling_difference` | `(df, lag)` | x[t] - x[t-lag] |
| `rolling_pct_change` | `(df, lag)` | (x[t] - x[t-lag]) / x[t-lag] |
| `rolling_rank` | `(df, window)` | Percentile rank [0, 1] |
| `rolling_shift` | `(df, lag)` | x[t-lag] |

### Matrix Operators (Two DataFrames)
| Operator | Signature | Description |
|----------|-----------|-------------|
| `custom_subtract_matrix` | `(df_a, df_b)` | A - B |
| `custom_add_matrix` | `(df_a, df_b)` | A + B |
| `custom_divide_matrix` | `(df_a, df_b)` | A / B |
| `custom_multiply_matrix` | `(df_a, df_b)` | A * B |

### Scalar Operators
| Operator | Signature | Description |
|----------|-----------|-------------|
| `custom_add_scalar` | `(df, scalar)` | x + c |
| `custom_subtract_scalar` | `(df, scalar)` | x - c |
| `custom_multiply_scalar` | `(df, scalar)` | x * c |
| `custom_divide_scalar` | `(df, scalar)` | x / c |

### Transform Operators
| Operator | Signature | Description |
|----------|-----------|-------------|
| `custom_clip` | `(df, limit)` | Clip to [-limit, +limit] |
| `custom_abs` | `(df)` | Absolute value |
| `custom_log` | `(df)` | Natural log |
| `custom_signed_log1p` | `(df)` | sign(x) * log(1 + \|x\|) |
| `custom_signed_power` | `(df, power)` | sign(x) * \|x\|^p |
| `custom_tanh` | `(df)` | Hyperbolic tangent |

---

## TRANSLATION RULES (DETAILED)

### Rule 1: Column Access

Every column name in the DSL must be converted using `_to_feature_df()`:

```python
# DSL
numerator = custom_subtract_matrix(bid_01_qty, ask_01_qty)

# Generated
bid = self._to_feature_df(data, "bid_01_qty")
ask = self._to_feature_df(data, "ask_01_qty")
numerator = custom_subtract_matrix(bid, ask)
```

### Rule 2: Safe Division

Always add epsilon to denominators:

```python
# DSL
return custom_divide_matrix(numerator, denominator)

# Generated (if denominator is a sum/total)
denominator_safe = custom_add_scalar(denominator, self.epsilon)
return custom_divide_matrix(numerator, denominator_safe)
```

**Exception:** If DSL already has epsilon (e.g., `custom_add_scalar(total, 1e-10)`), don't add again.

### Rule 3: Feature Reference

Convert `@feature_name` to method call:

```python
# DSL
skew = @orderbook_volume_skew_top1

# Generated
skew = self.compute_orderbook_volume_skew_top1(data)
```

### Rule 4: Shared Reference

Convert `@shared_name` to helper call:

```python
# DSL
base = @deep_skew

# Generated
base = self._compute_deep_skew(data)
```

### Rule 5: Loop Expansion

Expand loops with f-string column names:

```python
# DSL
bid_cum = bid_01_qty
for level in [2, 3]:
    bid_cum = custom_add_matrix(bid_cum, bid_{level:02d}_qty)

# Generated
bid_cum = self._to_feature_df(data, "bid_01_qty")
bid_02 = self._to_feature_df(data, "bid_02_qty")
bid_cum = custom_add_matrix(bid_cum, bid_02)
bid_03 = self._to_feature_df(data, "bid_03_qty")
bid_cum = custom_add_matrix(bid_cum, bid_03)
```

### Rule 6: Output Normalization

All features must output values in [-1, 1]. Common patterns:

```python
# Z-score normalization (typically [-3, 3])
zscore = rolling_zscore(value, 60)
clipped = custom_clip(zscore, 3.0)
return custom_divide_scalar(clipped, 3.0)

# Rank normalization ([0, 1] -> [-1, 1])
ranked = rolling_rank(value, 100)
centered = custom_subtract_scalar(ranked, 0.5)
return custom_multiply_scalar(centered, 2.0)
```

---

## COMMON MISTAKES TO AVOID

### Mistake 1: Forgetting _to_feature_df()
```python
# WRONG
numerator = custom_subtract_matrix(data["bid_01_qty"], data["ask_01_qty"])

# CORRECT
bid = self._to_feature_df(data, "bid_01_qty")
ask = self._to_feature_df(data, "ask_01_qty")
numerator = custom_subtract_matrix(bid, ask)
```

### Mistake 2: Missing Safe Division
```python
# WRONG
return custom_divide_matrix(numerator, denominator)

# CORRECT
denominator_safe = custom_add_scalar(denominator, self.epsilon)
return custom_divide_matrix(numerator, denominator_safe)
```

### Mistake 3: Wrong Reference Type
```python
# WRONG (treating @shared like @feature)
base = self.compute_deep_skew(data)

# CORRECT (shared uses _compute_ prefix)
base = self._compute_deep_skew(data)
```

### Mistake 4: Not Using Named Parameters for Operators
```python
# Acceptable but less clear
rolling_zscore(scaled, 10)

# Better (explicit)
rolling_zscore(scaled, window=10)
rolling_difference(skew, lag=1)
```

---

## COMPLEX TRANSLATION EXAMPLES

### Example 1: Loop Expansion with F-Strings

**DSL:**
```python
@feature
def cumulative_bid_volume():
    """Sum bid volumes across levels 1-3."""
    cum = bid_01_qty
    for level in [2, 3]:
        cum = custom_add_matrix(cum, bid_{level:02d}_qty)
    return custom_divide_scalar(cum, 1000)
```

**Generated:**
```python
def compute_cumulative_bid_volume(self, data: pl.DataFrame) -> pl.DataFrame:
    """Sum bid volumes across levels 1-3."""
    # Start with level 1
    cum = self._to_feature_df(data, "bid_01_qty")

    # Level 2
    bid_02_qty = self._to_feature_df(data, "bid_02_qty")
    cum = custom_add_matrix(cum, bid_02_qty)

    # Level 3
    bid_03_qty = self._to_feature_df(data, "bid_03_qty")
    cum = custom_add_matrix(cum, bid_03_qty)

    # Normalize
    return custom_divide_scalar(cum, 1000)
```

### Example 2: Nested Feature + Shared References

**DSL:**
```python
@shared
def top_imbalance():
    return custom_divide_matrix(
        custom_subtract_matrix(bid_01_qty, ask_01_qty),
        custom_add_matrix(bid_01_qty, ask_01_qty)
    )

@feature
def imbalance_momentum():
    """Rate of change of imbalance using shared calculation."""
    base = @top_imbalance  # Shared reference
    change = rolling_difference(base, 5)
    norm = rolling_zscore(change, 60)
    return custom_clip(norm, 1.0)
```

**Generated:**
```python
def _compute_top_imbalance(self, data: pl.DataFrame) -> pl.DataFrame:
    """Shared: Top-of-book imbalance."""
    bid = self._to_feature_df(data, "bid_01_qty")
    ask = self._to_feature_df(data, "ask_01_qty")

    numerator = custom_subtract_matrix(bid, ask)
    denominator = custom_add_matrix(bid, ask)
    denominator_safe = custom_add_scalar(denominator, self.epsilon)

    return custom_divide_matrix(numerator, denominator_safe)

def compute_imbalance_momentum(self, data: pl.DataFrame) -> pl.DataFrame:
    """Rate of change of imbalance using shared calculation."""
    # Step 1: Get shared imbalance (CRITICAL: use _compute_ prefix)
    base = self._compute_top_imbalance(data)

    # Step 2: Compute 5-second change
    change = rolling_difference(base, lag=5)

    # Step 3: Z-score normalization
    norm = rolling_zscore(change, window=60)

    # Step 4: Clip to [-1, 1]
    return custom_clip(norm, 1.0)
```

### Example 3: Multiple Feature References

**DSL:**
```python
@feature
def feature_a():
    return rolling_mean(bid_01_qty, 10)

@feature
def feature_b():
    return rolling_mean(ask_01_qty, 10)

@feature
def composite_feature():
    """Combines two other features."""
    a = @feature_a
    b = @feature_b
    ratio = custom_divide_matrix(a, b)
    return custom_clip(ratio, 2.0)
```

**Generated:**
```python
def compute_feature_a(self, data: pl.DataFrame) -> pl.DataFrame:
    bid = self._to_feature_df(data, "bid_01_qty")
    return rolling_mean(bid, window=10)

def compute_feature_b(self, data: pl.DataFrame) -> pl.DataFrame:
    ask = self._to_feature_df(data, "ask_01_qty")
    return rolling_mean(ask, window=10)

def compute_composite_feature(self, data: pl.DataFrame) -> pl.DataFrame:
    """Combines two other features."""
    # CRITICAL: Call both feature methods with (data) argument
    a = self.compute_feature_a(data)
    b = self.compute_feature_b(data)

    # Add epsilon protection for division
    b_safe = custom_add_scalar(b, self.epsilon)
    ratio = custom_divide_matrix(a, b_safe)

    return custom_clip(ratio, 2.0)
```

---

## 🔍 POST-GENERATION VALIDATION

**Run these checks BEFORE submitting your generated code:**

### Critical Value Check
```bash
# These should return 0 results (no placeholders):
grep "{N}" signal.py
grep "{scale_factor_for_this_horizon}" signal.py
grep "REPLACE with actual value" signal.py
```

### Count Validation
```python
# Verify method count matches feature count
feature_count = len(FEATURE_ORDER)
method_count = grep "def compute_" signal.py | wc -l  # Should match feature_count
shared_count = grep "def _compute_" signal.py | wc -l  # Should match @shared count
```

### Import Validation
- [ ] Every operator used in features is imported
- [ ] `EPSILON` is imported
- [ ] `aggregate_all` is imported from `common.aggregators`
- [ ] `OnlineSGDBatchedLinearRegressor` is imported from `common.model`
- [ ] `numpy as np` is imported

### Structure Validation
- [ ] File has exactly 6 sections (check section headers)
- [ ] `self.horizon = <number>` (actual number, not placeholder)
- [ ] `TARGET_SCALE_FACTOR = <number>` (actual number, not placeholder)
- [ ] `train_and_predict()` method exists in SignalPipeline
- [ ] `compute_target()` function exists outside class
- [ ] `__all__` list includes at minimum: FEATURE_NAMES, FeatureComputer, SignalPipeline, compute_target

### Syntax Check
- [ ] All methods have `self` as first parameter (except compute_target)
- [ ] All feature/shared references include `(data)` argument
- [ ] All `_to_feature_df()` calls have correct signature
- [ ] All docstrings use triple quotes
- [ ] No syntax errors (mentally trace through imports and method calls)

---

## VALIDATION CHECKLIST

Before finalizing signal.py, verify ALL 6 SECTIONS are complete:

### Section 1: Feature Names
- [ ] `FEATURE_NAMES` list matches `FEATURE_ORDER` from feature_definitions.py
- [ ] Features are in the same order as feature_definitions.py

### Section 2: Feature Computation
- [ ] All imports from `common.operators` and `common.aggregators` are present
- [ ] Only actually-used operators are imported
- [ ] Each `@shared` has a `_compute_{name}` method
- [ ] Each `@feature` has a `compute_{name}` method
- [ ] All column access uses `_to_feature_df()`
- [ ] All divisions have safe epsilon handling
- [ ] All `@feature_name` references call `self.compute_{name}(data)`
- [ ] All `@shared_name` references call `self._compute_{name}(data)`
- [ ] Loops are expanded correctly

### Section 3: Signal Pipeline
- [ ] `SignalPipeline.__init__()` sets `self.horizon` to correct value
- [ ] `aggregate_data()` method exists and calls `aggregate_all()`
- [ ] `compute_features()` method exists and calls all feature methods
- [ ] `build_feature_matrix()` method exists and combines features
- [ ] `run()` method returns `(feature_matrix, aggregated_data)` tuple

### Section 4: Target Computation
- [ ] `TARGET_SCALE_FACTOR` constant set to correct value for this horizon
- [ ] Only ONE scale factor (not a dictionary of all horizons)
- [ ] `compute_target()` function exists and takes (aggregated_data, horizon)
- [ ] Uses `scale_factor = TARGET_SCALE_FACTOR` (not dictionary lookup)
- [ ] Target formula: `(mpp[t+horizon] - mpp[t]) / mpp[t] * scale_factor`
- [ ] Target is shifted backwards by horizon to align with current timestamp

### Section 5: Walk-Forward Training
- [ ] `train_and_predict()` method exists in `SignalPipeline` class
- [ ] Imports `OnlineSGDBatchedLinearRegressor` from `common.model`
- [ ] Imports `numpy as np`
- [ ] Walk-forward loop: Predict BEFORE train (no lookahead)
- [ ] Returns `(predictions_df, model, metrics)` tuple
- [ ] Metrics include: total_samples, samples_trained, samples_dropped, total_updates, valid_predictions, final_mse, final_r2

### Section 6: Exports
- [ ] `__all__` includes all exported names
- [ ] At minimum: `["FEATURE_NAMES", "FeatureComputer", "SignalPipeline", "compute_target"]`

### General
- [ ] Code is syntactically correct Python
- [ ] All methods have proper docstrings
- [ ] File runs without import errors

---

## ONE-SHOT EXAMPLE

See `translation/horizon_1/feature_definitions.py` (input) and `translation/horizon_1/signal.py` (output) for a complete working example.

The example demonstrates ALL 6 SECTIONS:
1. **Feature Names** - 7 features from FEATURE_ORDER
2. **Feature Computation** - FeatureComputer with shared helpers and feature methods
3. **Signal Pipeline** - SignalPipeline class with run() method
4. **Target Computation** - compute_target() function with horizon-specific scaling
5. **Walk-Forward Training** - train_and_predict() method with no lookahead
6. **Exports** - __all__ with required exports

Feature translation examples in the example:
- Simple features (orderbook_volume_skew_top1)
- Feature reuse (@orderbook_volume_skew_top1)
- Shared calculations (@deep_skew)
- Loop expansion (for level in [2, 3])
- Multiple operator chains
- Z-score and rank normalization

**The horizon_1/signal.py file is 883 lines and includes the complete pipeline.**
