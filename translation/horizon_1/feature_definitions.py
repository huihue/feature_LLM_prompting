"""
Feature Definitions for Horizon 1
=================================

This file defines features to be translated into signal.py by an AI agent.
See prompts/signal_generation_prompt.md for the translation rules.

Total Features: 7
Prediction Horizon: 1 second

Feature List (in rank order):
    1. orderbook_volume_skew_top1      - Top-of-book bid-ask imbalance
    2. normalized_changed_in_ob_skew   - Z-scored change in orderbook skew
    3. lob_slope_regression_3lvl_5s    - LOB slope asymmetry (levels 1-3)
    4. trades_vol_normalised_volume_1  - Normalized trade volume imbalance
    5. change_in_ob_skew_deep_5s       - Deep skew change (5s lookback)
    6. change_in_ob_skew_deep_600s     - Deep skew change (600s lookback)
    7. lagged_return_predictor_1s      - Lagged 1s return

================================================================================
"""

# =============================================================================
# SECTION 1: AVAILABLE COLUMNS (Reference)
# =============================================================================

ORDERBOOK_COLUMNS = [
    "bid_01_price", "bid_01_qty", "ask_01_price", "ask_01_qty",
    "bid_02_price", "bid_02_qty", "ask_02_price", "ask_02_qty",
    "bid_03_price", "bid_03_qty", "ask_03_price", "ask_03_qty",
    "bid_04_price", "bid_04_qty", "ask_04_price", "ask_04_qty",
    "bid_05_price", "bid_05_qty", "ask_05_price", "ask_05_qty",
]

TRADE_COLUMNS = [
    "trades_buy_volume", "trades_sell_volume",
    "trades_buy_vwap", "trades_sell_vwap", "trades_volume",
]

MARK_PRICE_COLUMNS = ["mpp"]


# =============================================================================
# SECTION 2: SHARED CALCULATIONS
# =============================================================================

@shared
def deep_skew():
    """Deep orderbook skew using levels 4-5."""
    bid_deep = custom_add_matrix(bid_04_qty, bid_05_qty)
    ask_deep = custom_add_matrix(ask_04_qty, ask_05_qty)
    diff = custom_subtract_matrix(bid_deep, ask_deep)
    total = custom_add_matrix(bid_deep, ask_deep)
    return custom_divide_matrix(diff, custom_add_scalar(total, 1e-10))


# =============================================================================
# SECTION 3: FEATURE DEFINITIONS
# =============================================================================

# -----------------------------------------------------------------------------
# FEATURE 1: orderbook_volume_skew_top1
# -----------------------------------------------------------------------------
@feature
def orderbook_volume_skew_top1():
    """
    Top-of-book bid-ask volume imbalance.

    Formula: (bid_01_qty - ask_01_qty) / (bid_01_qty + ask_01_qty)
    Output: [-1, 1] (natural bound)
    """
    numerator = custom_subtract_matrix(bid_01_qty, ask_01_qty)
    denominator = custom_add_matrix(bid_01_qty, ask_01_qty)
    return custom_divide_matrix(numerator, denominator)


# -----------------------------------------------------------------------------
# FEATURE 2: normalized_changed_in_ob_skew
# -----------------------------------------------------------------------------
@feature
def normalized_changed_in_ob_skew():
    """
    Z-scored 1s change in orderbook skew.

    Formula: zscore(diff(skew, 1) / 2, 10) / 3
    Output: [-1, 1] (z-score / 3)
    """
    skew = @orderbook_volume_skew_top1
    change = rolling_difference(skew, 1)
    scaled = custom_divide_scalar(change, 2)
    zscore = rolling_zscore(scaled, 10)
    return custom_divide_scalar(zscore, 3)


# -----------------------------------------------------------------------------
# FEATURE 3: lob_slope_regression_3lvl_5s
# -----------------------------------------------------------------------------
@feature
def lob_slope_regression_3lvl_5s():
    """
    LOB slope asymmetry (levels 1-3), 5s smoothing.

    Output: [-1, 1] (z-score normalized)
    """
    # Cumulative bid volume (levels 1-3)
    bid_cum = bid_01_qty
    for level in [2, 3]:
        bid_cum = custom_add_matrix(bid_cum, bid_{level:02d}_qty)

    # Cumulative ask volume (levels 1-3)
    ask_cum = ask_01_qty
    for level in [2, 3]:
        ask_cum = custom_add_matrix(ask_cum, ask_{level:02d}_qty)

    # Log transform
    log_bid = custom_log(custom_add_scalar(bid_cum, 1.0))
    log_ask = custom_log(custom_add_scalar(ask_cum, 1.0))

    # Asymmetry
    asymmetry = custom_subtract_matrix(log_bid, log_ask)
    smoothed = rolling_mean(asymmetry, 5)
    zscore = rolling_zscore(smoothed, 60)
    clipped = custom_clip(zscore, 3.0)
    return custom_divide_scalar(clipped, 3.0)


# -----------------------------------------------------------------------------
# FEATURE 4: trades_vol_normalised_volume_1
# -----------------------------------------------------------------------------
@feature
def trades_vol_normalised_volume_1():
    """
    Normalized trade volume imbalance weighted by total volume.

    Output: [-1, 1]
    """
    # Notional values
    notional_buy = custom_multiply_matrix(trades_buy_volume, trades_buy_vwap)
    notional_sell = custom_multiply_matrix(trades_sell_volume, trades_sell_vwap)

    # Imbalance ratio
    diff = custom_subtract_matrix(notional_buy, notional_sell)
    total = custom_add_matrix(notional_buy, notional_sell)
    total_safe = custom_add_scalar(total, 1e-20)
    imbalance = custom_divide_matrix(diff, total_safe)
    imbalance_clipped = custom_clip(imbalance, 1.0)

    # Volume weight
    log_vol = custom_signed_log1p(trades_volume)
    power_vol = custom_signed_power(log_vol, 1.5)
    vol_weight = custom_clip(power_vol, 1.0)

    return custom_multiply_matrix(imbalance_clipped, vol_weight)


# -----------------------------------------------------------------------------
# FEATURE 5: change_in_ob_skew_deep_5s
# -----------------------------------------------------------------------------
@feature
def change_in_ob_skew_deep_5s():
    """
    Change in deep skew with 5s lookback.

    Output: [-1, 1] (rank normalized)
    """
    base = @deep_skew
    change = rolling_difference(base, 5)
    ranked = rolling_rank(change, 100)
    centered = custom_subtract_scalar(ranked, 0.5)
    scaled = custom_multiply_scalar(centered, 2.0)
    return custom_clip(scaled, 1.0)


# -----------------------------------------------------------------------------
# FEATURE 6: change_in_ob_skew_deep_600s
# -----------------------------------------------------------------------------
@feature
def change_in_ob_skew_deep_600s():
    """
    Change in deep skew with 600s lookback.

    Output: [-1, 1] (rank normalized)
    """
    base = @deep_skew
    change = rolling_difference(base, 600)
    ranked = rolling_rank(change, 100)
    centered = custom_subtract_scalar(ranked, 0.5)
    scaled = custom_multiply_scalar(centered, 2.0)
    return custom_clip(scaled, 1.0)


# -----------------------------------------------------------------------------
# FEATURE 7: lagged_return_predictor_1s
# -----------------------------------------------------------------------------
@feature
def lagged_return_predictor_1s():
    """
    1-second lagged return (momentum signal).

    Output: [-1, 1] (z-score normalized)
    """
    return_1s = rolling_pct_change(mpp, 1)
    lagged = rolling_shift(return_1s, 1)  # CRITICAL: avoid lookahead
    zscore = rolling_zscore(lagged, 60)
    scaled = custom_divide_scalar(zscore, 3.0)
    return custom_clip(scaled, 1.0)


# =============================================================================
# FEATURE ORDER
# =============================================================================
FEATURE_ORDER = [
    "orderbook_volume_skew_top1",
    "normalized_changed_in_ob_skew",
    "lob_slope_regression_3lvl_5s",
    "trades_vol_normalised_volume_1",
    "change_in_ob_skew_deep_5s",
    "change_in_ob_skew_deep_600s",
    "lagged_return_predictor_1s",
]
