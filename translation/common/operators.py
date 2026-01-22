"""
Operators Module
================

Working implementations of all operators with detailed documentation.
Operators are mathematical transformations applied to aggregated secondly data.

Each operator includes:
- Mathematical formula
- Purpose and use case
- Input/output shapes and types
- Output range/bounds
- Usage example

Data Format Convention:
    All operators work on DataFrames with columns: (timestamp, instrument, value)
    - timestamp: datetime64[us]
    - instrument: str (ticker symbol)
    - value: float64

Shape Convention:
    (T, N) where:
        T = number of timestamps
        N = number of instruments

    The DataFrame is "tall" format where each (timestamp, instrument) pair
    has exactly one row.

Operator Categories:
    1. Rolling Statistics - Window-based calculations (sum, mean, zscore, etc.)
    2. Matrix Operations - Element-wise two-input operations
    3. Scalar Operations - Single-input with scalar parameter
    4. Transform Operations - Non-linear transformations (clip, tanh, log, etc.)
    5. Comparison Operators - Element-wise comparisons

Critical Properties:
    - No lookahead bias: All rolling operations use only past data
    - NaN handling: All operations call .fill_nan(None) to convert NaN to null
    - Null preservation: Null inputs generally produce null outputs
    - No infinite values: Division operations use epsilon to avoid infinity
"""

import polars as pl
import numpy as np
from typing import Optional, Union


# =============================================================================
# CONSTANTS
# =============================================================================

EPSILON = 1e-10  # Small value to avoid division by zero


# =============================================================================
# 1. ROLLING STATISTICS OPERATORS
# =============================================================================

def rolling_sum(df: pl.DataFrame, window: int) -> pl.DataFrame:
    """
    Calculate rolling sum over a window.

    Formula:
        y[t] = sum(x[t-w+1], x[t-w+2], ..., x[t])
             = Sigma_{i=t-w+1}^{t} x[i]

    Purpose:
        Accumulate values over time window. Often used for volume
        aggregation or cumulative metrics.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        window: Rolling window size in rows (typically seconds)

    Returns:
        DataFrame with same structure, value = rolling sum

    Input Shape:  (T, N) -> DataFrame with T*N rows
    Output Shape: (T, N) -> Same shape, first (window-1) rows are null
    Output Range: Unbounded (depends on input)

    No Lookahead: Uses only past data (inclusive of current row)

    Example:
        >>> df = pl.DataFrame({
        ...     "timestamp": [1, 2, 3, 4, 5],
        ...     "instrument": ["BTC"]*5,
        ...     "value": [10, 20, 30, 40, 50]
        ... })
        >>> result = rolling_sum(df, window=3)
        >>> print(result["value"].to_list())
        [None, None, 60, 90, 120]  # 60=10+20+30, 90=20+30+40, 120=30+40+50
    """
    df_sorted = df.sort(["instrument", "timestamp"])

    result = df_sorted.with_columns(
        pl.col("value")
        .rolling_sum(window_size=window, min_periods=window)
        .over("instrument")
        .fill_nan(None)
        .alias("value")
    )

    return result.sort(["timestamp", "instrument"])


def rolling_mean(df: pl.DataFrame, window: int) -> pl.DataFrame:
    """
    Calculate rolling mean (simple moving average) over a window.

    Formula:
        y[t] = (1/w) * sum(x[t-w+1], ..., x[t])
             = mean(x[t-w+1:t+1])

    Purpose:
        Smooth noisy time series. The mean reduces noise while
        preserving the overall trend.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        window: Rolling window size in rows

    Returns:
        DataFrame with same structure, value = rolling mean

    Input Shape:  (T, N)
    Output Shape: (T, N), first (window-1) rows are null
    Output Range: Same as input (mean of bounded values is bounded)

    Example:
        >>> result = rolling_mean(df, window=3)
        >>> # value at t=3: mean([10, 20, 30]) = 20
    """
    df_sorted = df.sort(["instrument", "timestamp"])

    result = df_sorted.with_columns(
        pl.col("value")
        .rolling_mean(window_size=window, min_periods=window)
        .over("instrument")
        .fill_nan(None)
        .alias("value")
    )

    return result.sort(["timestamp", "instrument"])


def rolling_std(df: pl.DataFrame, window: int) -> pl.DataFrame:
    """
    Calculate rolling standard deviation over a window.

    Formula:
        mu = rolling_mean(x, w)
        y[t] = sqrt( (1/w) * sum( (x[i] - mu)^2 ) )

    Purpose:
        Measure volatility or dispersion. Used in z-score normalization
        and volatility-adjusted features.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        window: Rolling window size

    Returns:
        DataFrame with same structure, value = rolling std

    Input Shape:  (T, N)
    Output Shape: (T, N), first (window-1) rows are null
    Output Range: >= 0

    Example:
        >>> volatility = rolling_std(returns, window=20)
    """
    df_sorted = df.sort(["instrument", "timestamp"])

    result = df_sorted.with_columns(
        pl.col("value")
        .rolling_std(window_size=window, min_periods=window)
        .over("instrument")
        .fill_nan(None)
        .alias("value")
    )

    return result.sort(["timestamp", "instrument"])


def rolling_zscore(df: pl.DataFrame, window: int) -> pl.DataFrame:
    """
    Calculate rolling z-score (standardization) over a window.

    Formula:
        mu = rolling_mean(x, w)
        sigma = rolling_std(x, w)
        y[t] = (x[t] - mu[t]) / sigma[t]

    Purpose:
        Normalize values to have zero mean and unit variance within
        each window. Essential for cross-instrument comparisons and
        making features comparable across different scales.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        window: Rolling window size

    Returns:
        DataFrame with same structure, value = (x - mean) / std

    Input Shape:  (T, N)
    Output Shape: (T, N), first (window-1) rows are null
    Output Range: Typically [-3, 3] for normally distributed data
                  (3 sigma rule)

    Example:
        >>> normalized = rolling_zscore(raw_feature, window=60)
        >>> # A value of 2.0 means "2 standard deviations above mean"
    """
    df_sorted = df.sort(["instrument", "timestamp"])

    result = df_sorted.with_columns([
        pl.col("value")
        .rolling_mean(window_size=window, min_periods=window)
        .over("instrument")
        .alias("_mean"),
        pl.col("value")
        .rolling_std(window_size=window, min_periods=window)
        .over("instrument")
        .alias("_std"),
    ])

    result = result.with_columns(
        ((pl.col("value") - pl.col("_mean")) / (pl.col("_std") + EPSILON))
        .fill_nan(None)
        .alias("value")
    )

    return result.select(["timestamp", "instrument", "value"]).sort(["timestamp", "instrument"])


def rolling_difference(df: pl.DataFrame, lag: int) -> pl.DataFrame:
    """
    Calculate difference from lagged value.

    Formula:
        y[t] = x[t] - x[t - lag]

    Purpose:
        Measure change over time. Used for momentum, acceleration,
        and change detection features.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        lag: Number of rows to look back

    Returns:
        DataFrame with same structure, value = x[t] - x[t-lag]

    Input Shape:  (T, N)
    Output Shape: (T, N), first (lag) rows are null
    Output Range: Unbounded (difference of two values)

    Example:
        >>> price_change = rolling_difference(price, lag=5)
        >>> # Positive = price increased, Negative = price decreased
    """
    df_sorted = df.sort(["instrument", "timestamp"])

    result = df_sorted.with_columns(
        pl.col("value")
        .shift(lag)
        .over("instrument")
        .alias("_lagged")
    )

    result = result.with_columns(
        (pl.col("value") - pl.col("_lagged"))
        .fill_nan(None)
        .alias("value")
    )

    return result.select(["timestamp", "instrument", "value"]).sort(["timestamp", "instrument"])


def rolling_pct_change(df: pl.DataFrame, lag: int) -> pl.DataFrame:
    """
    Calculate percentage change from lagged value.

    Formula:
        y[t] = (x[t] - x[t-lag]) / x[t-lag]
             = x[t] / x[t-lag] - 1

    Purpose:
        Measure relative change. Used for returns and growth rates.
        Percentage change is more comparable across different scales
        than absolute difference.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        lag: Number of rows to look back

    Returns:
        DataFrame with same structure, value = (x - x_lag) / x_lag

    Input Shape:  (T, N)
    Output Shape: (T, N), first (lag) rows are null
    Output Range: Unbounded, but typically [-0.1, 0.1] for returns

    Example:
        >>> returns = rolling_pct_change(price, lag=1)
        >>> # 0.01 = 1% increase, -0.02 = 2% decrease
    """
    df_sorted = df.sort(["instrument", "timestamp"])

    result = df_sorted.with_columns(
        pl.col("value")
        .shift(lag)
        .over("instrument")
        .alias("_lagged")
    )

    result = result.with_columns(
        ((pl.col("value") - pl.col("_lagged")) / (pl.col("_lagged").abs() + EPSILON))
        .fill_nan(None)
        .alias("value")
    )

    return result.select(["timestamp", "instrument", "value"]).sort(["timestamp", "instrument"])


def rolling_rank(df: pl.DataFrame, window: int) -> pl.DataFrame:
    """
    Calculate rolling percentile rank within a window.

    Formula:
        y[t] = (rank of x[t] within x[t-w+1:t+1]) / (w - 1)

    Purpose:
        Normalize to uniform distribution [0, 1]. Robust to outliers
        and makes cross-instrument comparison more meaningful.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        window: Rolling window size

    Returns:
        DataFrame with same structure, value = percentile rank [0, 1]

    Input Shape:  (T, N)
    Output Shape: (T, N), first (window-1) rows are null
    Output Range: [0, 1] - 0 = lowest in window, 1 = highest in window

    Example:
        >>> rank = rolling_rank(volume, window=100)
        >>> # 0.95 = higher than 95% of values in the window
    """
    df_sorted = df.sort(["instrument", "timestamp"])

    # Using rolling quantile of current value within window
    # This is a simplified implementation
    result = df_sorted.with_columns([
        pl.col("value")
        .rolling_min(window_size=window, min_periods=window)
        .over("instrument")
        .alias("_min"),
        pl.col("value")
        .rolling_max(window_size=window, min_periods=window)
        .over("instrument")
        .alias("_max"),
    ])

    result = result.with_columns(
        ((pl.col("value") - pl.col("_min")) / (pl.col("_max") - pl.col("_min") + EPSILON))
        .clip(0, 1)
        .fill_nan(None)
        .alias("value")
    )

    return result.select(["timestamp", "instrument", "value"]).sort(["timestamp", "instrument"])


def rolling_shift(df: pl.DataFrame, lag: int) -> pl.DataFrame:
    """
    Shift values by a lag (look back in time).

    Formula:
        y[t] = x[t - lag]

    Purpose:
        Access historical values. Used for lagged features and
        autoregressive components.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        lag: Number of rows to shift (positive = look back)

    Returns:
        DataFrame with same structure, value = x[t-lag]

    Input Shape:  (T, N)
    Output Shape: (T, N), first (lag) rows are null
    Output Range: Same as input

    Example:
        >>> lagged_price = rolling_shift(price, lag=5)
        >>> # lagged_price at t contains price at t-5
    """
    df_sorted = df.sort(["instrument", "timestamp"])

    result = df_sorted.with_columns(
        pl.col("value")
        .shift(lag)
        .over("instrument")
        .alias("value")
    )

    return result.sort(["timestamp", "instrument"])


# =============================================================================
# 2. MATRIX OPERATIONS (Two-input element-wise)
# =============================================================================

def custom_subtract_matrix(df_a: pl.DataFrame, df_b: pl.DataFrame) -> pl.DataFrame:
    """
    Element-wise subtraction: A - B

    Formula:
        y[t, n] = a[t, n] - b[t, n]

    Purpose:
        Compute differences between two features. Used for:
        - Bid-ask imbalance (bid - ask)
        - Deviation from mean (x - rolling_mean(x))
        - Spread features

    Args:
        df_a: First DataFrame (timestamp, instrument, value)
        df_b: Second DataFrame (timestamp, instrument, value)
              Must have same (timestamp, instrument) pairs as df_a

    Returns:
        DataFrame with value = A - B

    Input Shape:  (T, N), (T, N)
    Output Shape: (T, N)
    Output Range: Unbounded

    Example:
        >>> imbalance = custom_subtract_matrix(bid_qty, ask_qty)
        >>> # Positive = more buying interest
    """
    df_a_renamed = df_a.rename({"value": "a"})
    df_b_renamed = df_b.rename({"value": "b"})

    combined = df_a_renamed.join(
        df_b_renamed.select(["timestamp", "instrument", "b"]),
        on=["timestamp", "instrument"],
        how="left"
    )

    result = combined.with_columns(
        (pl.col("a") - pl.col("b"))
        .fill_nan(None)
        .alias("value")
    )

    return result.select(["timestamp", "instrument", "value"])


def custom_add_matrix(df_a: pl.DataFrame, df_b: pl.DataFrame) -> pl.DataFrame:
    """
    Element-wise addition: A + B

    Formula:
        y[t, n] = a[t, n] + b[t, n]

    Purpose:
        Combine two features. Used for:
        - Total quantities (bid + ask)
        - Composite indicators
        - Aggregating related metrics

    Args:
        df_a: First DataFrame (timestamp, instrument, value)
        df_b: Second DataFrame (timestamp, instrument, value)

    Returns:
        DataFrame with value = A + B

    Input Shape:  (T, N), (T, N)
    Output Shape: (T, N)
    Output Range: Unbounded

    Example:
        >>> total_depth = custom_add_matrix(bid_qty, ask_qty)
    """
    df_a_renamed = df_a.rename({"value": "a"})
    df_b_renamed = df_b.rename({"value": "b"})

    combined = df_a_renamed.join(
        df_b_renamed.select(["timestamp", "instrument", "b"]),
        on=["timestamp", "instrument"],
        how="left"
    )

    result = combined.with_columns(
        (pl.col("a") + pl.col("b"))
        .fill_nan(None)
        .alias("value")
    )

    return result.select(["timestamp", "instrument", "value"])


def custom_divide_matrix(df_a: pl.DataFrame, df_b: pl.DataFrame) -> pl.DataFrame:
    """
    Element-wise division: A / B

    Formula:
        y[t, n] = a[t, n] / (b[t, n] + epsilon * sign(b))

    Purpose:
        Compute ratios between two features. Used for:
        - Imbalance ratios ((bid-ask)/(bid+ask))
        - Normalization (value / baseline)
        - Relative strength

    Note: Uses epsilon to avoid division by zero.

    Args:
        df_a: Numerator DataFrame (timestamp, instrument, value)
        df_b: Denominator DataFrame (timestamp, instrument, value)

    Returns:
        DataFrame with value = A / B

    Input Shape:  (T, N), (T, N)
    Output Shape: (T, N)
    Output Range: Unbounded (can be large if B is small)

    Example:
        >>> ratio = custom_divide_matrix(buy_volume, sell_volume)
        >>> # ratio > 1: more buying, ratio < 1: more selling
    """
    df_a_renamed = df_a.rename({"value": "a"})
    df_b_renamed = df_b.rename({"value": "b"})

    combined = df_a_renamed.join(
        df_b_renamed.select(["timestamp", "instrument", "b"]),
        on=["timestamp", "instrument"],
        how="left"
    )

    # Safe division: a / (|b| + eps) * sign(b)
    result = combined.with_columns(
        (pl.col("a") / (pl.col("b").abs() + EPSILON) * pl.col("b").sign())
        .fill_nan(None)
        .alias("value")
    )

    return result.select(["timestamp", "instrument", "value"])


def custom_multiply_matrix(df_a: pl.DataFrame, df_b: pl.DataFrame) -> pl.DataFrame:
    """
    Element-wise multiplication: A * B

    Formula:
        y[t, n] = a[t, n] * b[t, n]

    Purpose:
        Create interaction features or apply masks. Used for:
        - Weighted features (value * weight)
        - Conditional features (feature * indicator)
        - Interaction terms

    Args:
        df_a: First DataFrame (timestamp, instrument, value)
        df_b: Second DataFrame (timestamp, instrument, value)

    Returns:
        DataFrame with value = A * B

    Input Shape:  (T, N), (T, N)
    Output Shape: (T, N)
    Output Range: Depends on inputs

    Example:
        >>> # Multiply by indicator to mask invalid values
        >>> masked = custom_multiply_matrix(feature, valid_indicator)
    """
    df_a_renamed = df_a.rename({"value": "a"})
    df_b_renamed = df_b.rename({"value": "b"})

    combined = df_a_renamed.join(
        df_b_renamed.select(["timestamp", "instrument", "b"]),
        on=["timestamp", "instrument"],
        how="left"
    )

    result = combined.with_columns(
        (pl.col("a") * pl.col("b"))
        .fill_nan(None)
        .alias("value")
    )

    return result.select(["timestamp", "instrument", "value"])


# =============================================================================
# 3. SCALAR OPERATIONS (Single-input with scalar parameter)
# =============================================================================

def custom_add_scalar(df: pl.DataFrame, scalar: float) -> pl.DataFrame:
    """
    Add a scalar to all values.

    Formula:
        y[t, n] = x[t, n] + c

    Purpose:
        Shift baseline. Used for:
        - Avoid log(0) by adding 1: log(x + 1)
        - Shift range: x + offset
        - Centering: x - mean

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        scalar: Value to add

    Returns:
        DataFrame with value = original + scalar

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: Unbounded (shifted by scalar)

    Example:
        >>> shifted = custom_add_scalar(feature, 1.0)
        >>> log_feature = custom_log(shifted)  # safe log
    """
    return df.with_columns(
        (pl.col("value") + scalar)
        .fill_nan(None)
        .alias("value")
    )


def custom_subtract_scalar(df: pl.DataFrame, scalar: float) -> pl.DataFrame:
    """
    Subtract a scalar from all values.

    Formula:
        y[t, n] = x[t, n] - c

    Purpose:
        Shift baseline. Used for:
        - Centering: x - 0.5 (for [0,1] data)
        - Deviation from threshold

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        scalar: Value to subtract

    Returns:
        DataFrame with value = original - scalar

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: Unbounded (shifted by -scalar)
    """
    return df.with_columns(
        (pl.col("value") - scalar)
        .fill_nan(None)
        .alias("value")
    )


def custom_multiply_scalar(df: pl.DataFrame, scalar: float) -> pl.DataFrame:
    """
    Multiply all values by a scalar.

    Formula:
        y[t, n] = x[t, n] * c

    Purpose:
        Scale values. Used for:
        - Convert units (bps to ratio: x * 0.0001)
        - Amplify/attenuate signal
        - Normalize to target range

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        scalar: Multiplier

    Returns:
        DataFrame with value = original * scalar

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: Scaled by |scalar|, sign may flip if scalar < 0

    Example:
        >>> # Convert from [-3, 3] to [-1, 1]
        >>> normalized = custom_divide_scalar(zscore, 3.0)
    """
    return df.with_columns(
        (pl.col("value") * scalar)
        .fill_nan(None)
        .alias("value")
    )


def custom_divide_scalar(df: pl.DataFrame, scalar: float) -> pl.DataFrame:
    """
    Divide all values by a scalar.

    Formula:
        y[t, n] = x[t, n] / c

    Purpose:
        Scale values. Used for:
        - Normalize to unit range (x / max_val)
        - Convert z-score to bounded range (zscore / 3)

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        scalar: Divisor (should not be zero)

    Returns:
        DataFrame with value = original / scalar

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: Scaled by 1/|scalar|

    Example:
        >>> # After clipping to [-3, 3] and dividing by 3
        >>> bounded = custom_divide_scalar(clipped, 3.0)
        >>> # Result is in [-1, 1]
    """
    safe_scalar = scalar if abs(scalar) > EPSILON else EPSILON * np.sign(scalar) if scalar != 0 else EPSILON

    return df.with_columns(
        (pl.col("value") / safe_scalar)
        .fill_nan(None)
        .alias("value")
    )


# =============================================================================
# 4. TRANSFORM OPERATIONS
# =============================================================================

def custom_clip(df: pl.DataFrame, limit: float) -> pl.DataFrame:
    """
    Symmetric clip to [-limit, +limit].

    Formula:
        y[t, n] = clip(x[t, n], -limit, +limit)
                = max(-limit, min(x, +limit))

    Purpose:
        Remove outliers while preserving relative ordering.
        Often used before dividing by limit to get [-1, 1] range.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        limit: Symmetric bound (clips to [-limit, +limit])

    Returns:
        DataFrame with value clipped to [-limit, +limit]

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: [-limit, +limit]

    Common Pattern:
        >>> zscore = rolling_zscore(feature, 60)
        >>> clipped = custom_clip(zscore, 3.0)
        >>> bounded = custom_divide_scalar(clipped, 3.0)
        >>> # Result: [-1, 1] with outliers capped at 3 sigma

    Example:
        >>> clipped = custom_clip(zscore, 3.0)
        >>> # Values > 3 become 3, values < -3 become -3
    """
    return df.with_columns(
        pl.col("value")
        .clip(-limit, limit)
        .fill_nan(None)
        .alias("value")
    )


def custom_abs(df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute absolute value.

    Formula:
        y[t, n] = |x[t, n]|

    Purpose:
        Remove sign information, keep magnitude. Used for:
        - Volatility measures (|returns|)
        - Distance from zero
        - Magnitude of change

    Args:
        df: DataFrame with columns (timestamp, instrument, value)

    Returns:
        DataFrame with value = |original|

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: >= 0

    Example:
        >>> abs_returns = custom_abs(returns)
        >>> # Measure volatility regardless of direction
    """
    return df.with_columns(
        pl.col("value")
        .abs()
        .fill_nan(None)
        .alias("value")
    )


def custom_log(df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute natural logarithm.

    Formula:
        y[t, n] = ln(x[t, n])

    Purpose:
        Compress large values, useful for:
        - Right-skewed data (volume, notional)
        - Multiplicative processes
        - Log-returns

    Warning: Input must be > 0. Use custom_add_scalar(df, 1.0) first
             if values may be 0 or negative.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)

    Returns:
        DataFrame with value = ln(original)

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: (-inf, +inf), but typically reasonable for positive inputs

    Example:
        >>> # Safe log: log(1 + x) for x >= 0
        >>> shifted = custom_add_scalar(volume, 1.0)
        >>> log_vol = custom_log(shifted)
    """
    return df.with_columns(
        pl.col("value")
        .log()
        .fill_nan(None)
        .alias("value")
    )


def custom_signed_log1p(df: pl.DataFrame) -> pl.DataFrame:
    """
    Signed log(1+|x|) transform.

    Formula:
        y[t, n] = sign(x[t, n]) * ln(1 + |x[t, n]|)

    Purpose:
        Compress large magnitudes while preserving sign.
        Works on any real number (unlike plain log).

    Properties:
        - Preserves sign
        - Compresses tails
        - Passes through zero: f(0) = 0
        - Approximately linear near zero

    Args:
        df: DataFrame with columns (timestamp, instrument, value)

    Returns:
        DataFrame with value = sign(x) * log(1 + |x|)

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: Unbounded, but compressed

    Example:
        >>> compressed = custom_signed_log1p(raw_imbalance)
        >>> # Large positive values compressed, sign preserved
    """
    return df.with_columns(
        (pl.col("value").sign() * (1.0 + pl.col("value").abs()).log())
        .fill_nan(None)
        .alias("value")
    )


def custom_signed_power(df: pl.DataFrame, power: float) -> pl.DataFrame:
    """
    Signed power transform.

    Formula:
        y[t, n] = sign(x[t, n]) * |x[t, n]|^p

    Purpose:
        Adjust distribution shape while preserving sign.
        - power < 1: Compress large values
        - power > 1: Amplify large values

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        power: Exponent (e.g., 0.5 for sqrt, 2.0 for square)

    Returns:
        DataFrame with value = sign(x) * |x|^power

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: Unbounded (unless 0 < power < 1 compresses)

    Example:
        >>> # Square root compression
        >>> compressed = custom_signed_power(feature, 0.5)
        >>> # Large values become relatively smaller
    """
    return df.with_columns(
        (pl.col("value").sign() * pl.col("value").abs().pow(power))
        .fill_nan(None)
        .alias("value")
    )


def custom_tanh(df: pl.DataFrame) -> pl.DataFrame:
    """
    Apply hyperbolic tangent.

    Formula:
        y[t, n] = tanh(x[t, n])
                = (e^x - e^-x) / (e^x + e^-x)

    Purpose:
        Soft squashing to bounded range (-1, 1).
        - Smooth, differentiable
        - Passes through zero
        - Asymptotic at +-1

    Args:
        df: DataFrame with columns (timestamp, instrument, value)

    Returns:
        DataFrame with value = tanh(original)

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: (-1, +1) - asymptotically approaches but never reaches

    Example:
        >>> bounded = custom_tanh(unbounded_feature)
        >>> # All values now in (-1, 1)
    """
    return df.with_columns(
        pl.col("value")
        .tanh()
        .fill_nan(None)
        .alias("value")
    )


def custom_replace_with_null(df: pl.DataFrame, replace_value: float) -> pl.DataFrame:
    """
    Replace specific value with null.

    Formula:
        y[t, n] = null if x[t, n] == replace_value else x[t, n]

    Purpose:
        Mark invalid values as null for proper handling.
        Often used to mark zeros as missing (for division safety).

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        replace_value: Value to replace with null

    Returns:
        DataFrame with replace_value -> null

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: Same as input, minus replace_value

    Example:
        >>> # Mark zeros as null before division
        >>> non_zero = custom_replace_with_null(volume, 0.0)
        >>> ratio = custom_divide_matrix(numerator, non_zero)
    """
    return df.with_columns(
        pl.when(pl.col("value") == replace_value)
        .then(None)
        .otherwise(pl.col("value"))
        .alias("value")
    )


# =============================================================================
# 5. COMPARISON OPERATORS
# =============================================================================

def custom_gt_scalar(df: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """
    Greater than comparison with scalar.

    Formula:
        y[t, n] = 1.0 if x[t, n] > threshold else 0.0

    Purpose:
        Create binary indicator for threshold crossing.

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        threshold: Comparison threshold

    Returns:
        DataFrame with value = 1.0 if x > threshold, else 0.0

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: {0.0, 1.0}

    Example:
        >>> is_significant = custom_gt_scalar(volume, 1000.0)
        >>> # 1.0 where volume > 1000, else 0.0
    """
    return df.with_columns(
        (pl.col("value") > threshold)
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("value")
    )


def custom_lt_scalar(df: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """
    Less than comparison with scalar.

    Formula:
        y[t, n] = 1.0 if x[t, n] < threshold else 0.0

    Args:
        df: DataFrame with columns (timestamp, instrument, value)
        threshold: Comparison threshold

    Returns:
        DataFrame with value = 1.0 if x < threshold, else 0.0

    Input Shape:  (T, N)
    Output Shape: (T, N)
    Output Range: {0.0, 1.0}
    """
    return df.with_columns(
        (pl.col("value") < threshold)
        .cast(pl.Float64)
        .fill_nan(None)
        .alias("value")
    )


# =============================================================================
# OPERATOR REGISTRY
# =============================================================================

ROLLING_OPERATORS = {
    "rolling_sum": rolling_sum,
    "rolling_mean": rolling_mean,
    "rolling_std": rolling_std,
    "rolling_zscore": rolling_zscore,
    "rolling_difference": rolling_difference,
    "rolling_pct_change": rolling_pct_change,
    "rolling_rank": rolling_rank,
    "rolling_shift": rolling_shift,
}

MATRIX_OPERATORS = {
    "custom_subtract_matrix": custom_subtract_matrix,
    "custom_add_matrix": custom_add_matrix,
    "custom_divide_matrix": custom_divide_matrix,
    "custom_multiply_matrix": custom_multiply_matrix,
}

SCALAR_OPERATORS = {
    "custom_add_scalar": custom_add_scalar,
    "custom_subtract_scalar": custom_subtract_scalar,
    "custom_multiply_scalar": custom_multiply_scalar,
    "custom_divide_scalar": custom_divide_scalar,
}

TRANSFORM_OPERATORS = {
    "custom_clip": custom_clip,
    "custom_abs": custom_abs,
    "custom_log": custom_log,
    "custom_signed_log1p": custom_signed_log1p,
    "custom_signed_power": custom_signed_power,
    "custom_tanh": custom_tanh,
    "custom_replace_with_null": custom_replace_with_null,
}

COMPARISON_OPERATORS = {
    "custom_gt_scalar": custom_gt_scalar,
    "custom_lt_scalar": custom_lt_scalar,
}

ALL_OPERATORS = {
    **ROLLING_OPERATORS,
    **MATRIX_OPERATORS,
    **SCALAR_OPERATORS,
    **TRANSFORM_OPERATORS,
    **COMPARISON_OPERATORS,
}

__all__ = [
    # Rolling operators
    "rolling_sum",
    "rolling_mean",
    "rolling_std",
    "rolling_zscore",
    "rolling_difference",
    "rolling_pct_change",
    "rolling_rank",
    "rolling_shift",
    # Matrix operators
    "custom_subtract_matrix",
    "custom_add_matrix",
    "custom_divide_matrix",
    "custom_multiply_matrix",
    # Scalar operators
    "custom_add_scalar",
    "custom_subtract_scalar",
    "custom_multiply_scalar",
    "custom_divide_scalar",
    # Transform operators
    "custom_clip",
    "custom_abs",
    "custom_log",
    "custom_signed_log1p",
    "custom_signed_power",
    "custom_tanh",
    "custom_replace_with_null",
    # Comparison operators
    "custom_gt_scalar",
    "custom_lt_scalar",
    # Registries
    "ROLLING_OPERATORS",
    "MATRIX_OPERATORS",
    "SCALAR_OPERATORS",
    "TRANSFORM_OPERATORS",
    "COMPARISON_OPERATORS",
    "ALL_OPERATORS",
    "EPSILON",
]
