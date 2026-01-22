"""
Feature Definitions for Horizon 300
===================================

Total Features: 10
Prediction Horizon: 300 seconds (5 minutes)

Feature List (in rank order):
    1. orderbook_volume_skew_top1      - Top-of-book bid-ask imbalance
    2. lob_slope_regression_3lvl_5s    - LOB slope asymmetry (levels 1-3)
    3. imbalance_acceleration_30s      - Imbalance acceleration (30s)
    4. imbalance_acceleration_60s      - Imbalance acceleration (60s)
    5. normalized_changed_in_ob_skew   - Z-scored change in orderbook skew
    6. change_in_ob_skew_deep_600s     - Deep skew change (600s lookback)
    7. change_in_ob_skew_deep_5s       - Deep skew change (5s lookback)
    8. trades_vol_normalised_volume_1  - Normalized trade volume imbalance
    9. lagged_return_predictor_1s      - Lagged 1s return
   10. sell_buy_imbalance_600s         - Sell-buy volume imbalance (600s)

================================================================================
"""

# =============================================================================
# SECTION 1: AVAILABLE COLUMNS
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


@shared
def orderbook_imbalance():
    """Top-of-book imbalance ratio."""
    diff = custom_subtract_matrix(bid_01_qty, ask_01_qty)
    total = custom_add_matrix(bid_01_qty, ask_01_qty)
    return custom_divide_matrix(diff, custom_add_scalar(total, 1e-10))


# =============================================================================
# SECTION 3: FEATURE DEFINITIONS
# =============================================================================

@feature
def orderbook_volume_skew_top1():
    """Top-of-book bid-ask volume imbalance. Output: [-1, 1]"""
    numerator = custom_subtract_matrix(bid_01_qty, ask_01_qty)
    denominator = custom_add_matrix(bid_01_qty, ask_01_qty)
    return custom_divide_matrix(numerator, denominator)


@feature
def lob_slope_regression_3lvl_5s():
    """LOB slope asymmetry (levels 1-3), 5s smoothing. Output: [-1, 1]"""
    bid_cum = bid_01_qty
    for level in [2, 3]:
        bid_cum = custom_add_matrix(bid_cum, bid_{level:02d}_qty)

    ask_cum = ask_01_qty
    for level in [2, 3]:
        ask_cum = custom_add_matrix(ask_cum, ask_{level:02d}_qty)

    log_bid = custom_log(custom_add_scalar(bid_cum, 1.0))
    log_ask = custom_log(custom_add_scalar(ask_cum, 1.0))

    asymmetry = custom_subtract_matrix(log_bid, log_ask)
    smoothed = rolling_mean(asymmetry, 5)
    zscore = rolling_zscore(smoothed, 60)
    clipped = custom_clip(zscore, 3.0)
    return custom_divide_scalar(clipped, 3.0)


@feature
def imbalance_acceleration_30s():
    """Order book imbalance acceleration (second derivative) 30s. Output: [-1, 1]"""
    imbalance = @orderbook_imbalance
    velocity = rolling_difference(imbalance, 30)
    acceleration = rolling_difference(velocity, 30)
    zscore = rolling_zscore(acceleration, 60)
    clipped = custom_clip(zscore, 3.0)
    return custom_divide_scalar(clipped, 3.0)


@feature
def imbalance_acceleration_60s():
    """Order book imbalance acceleration (second derivative) 60s. Output: [-1, 1]"""
    imbalance = @orderbook_imbalance
    velocity = rolling_difference(imbalance, 60)
    acceleration = rolling_difference(velocity, 60)
    zscore = rolling_zscore(acceleration, 60)
    clipped = custom_clip(zscore, 3.0)
    return custom_divide_scalar(clipped, 3.0)


@feature
def normalized_changed_in_ob_skew():
    """Z-scored 1s change in orderbook skew. Output: [-1, 1]"""
    skew = @orderbook_volume_skew_top1
    change = rolling_difference(skew, 1)
    scaled = custom_divide_scalar(change, 2)
    zscore = rolling_zscore(scaled, 10)
    return custom_divide_scalar(zscore, 3)


@feature
def change_in_ob_skew_deep_600s():
    """Change in deep skew with 600s lookback. Output: [-1, 1]"""
    base = @deep_skew
    change = rolling_difference(base, 600)
    ranked = rolling_rank(change, 100)
    centered = custom_subtract_scalar(ranked, 0.5)
    scaled = custom_multiply_scalar(centered, 2.0)
    return custom_clip(scaled, 1.0)


@feature
def change_in_ob_skew_deep_5s():
    """Change in deep skew with 5s lookback. Output: [-1, 1]"""
    base = @deep_skew
    change = rolling_difference(base, 5)
    ranked = rolling_rank(change, 100)
    centered = custom_subtract_scalar(ranked, 0.5)
    scaled = custom_multiply_scalar(centered, 2.0)
    return custom_clip(scaled, 1.0)


@feature
def trades_vol_normalised_volume_1():
    """Normalized trade volume imbalance. Output: [-1, 1]"""
    notional_buy = custom_multiply_matrix(trades_buy_volume, trades_buy_vwap)
    notional_sell = custom_multiply_matrix(trades_sell_volume, trades_sell_vwap)

    diff = custom_subtract_matrix(notional_buy, notional_sell)
    total = custom_add_matrix(notional_buy, notional_sell)
    total_safe = custom_add_scalar(total, 1e-20)
    imbalance = custom_divide_matrix(diff, total_safe)
    imbalance_clipped = custom_clip(imbalance, 1.0)

    log_vol = custom_signed_log1p(trades_volume)
    power_vol = custom_signed_power(log_vol, 1.5)
    vol_weight = custom_clip(power_vol, 1.0)

    return custom_multiply_matrix(imbalance_clipped, vol_weight)


@feature
def lagged_return_predictor_1s():
    """1-second lagged return. Output: [-1, 1]"""
    return_1s = rolling_pct_change(mpp, 1)
    lagged = rolling_shift(return_1s, 1)
    zscore = rolling_zscore(lagged, 60)
    scaled = custom_divide_scalar(zscore, 3.0)
    return custom_clip(scaled, 1.0)


@feature
def sell_buy_imbalance_600s():
    """Sell-buy volume imbalance over 600s. Output: [-1, 1]"""
    sell_sum = rolling_sum(trades_sell_volume, 600)
    buy_sum = rolling_sum(trades_buy_volume, 600)
    diff = custom_subtract_matrix(sell_sum, buy_sum)
    total = custom_add_matrix(buy_sum, sell_sum)
    total_safe = custom_add_scalar(total, 1e-10)
    imbalance = custom_divide_matrix(diff, total_safe)
    scaled = custom_multiply_scalar(imbalance, 1.2)
    return custom_clip(scaled, 1.0)


# =============================================================================
# FEATURE ORDER
# =============================================================================
FEATURE_ORDER = [
    "orderbook_volume_skew_top1",
    "lob_slope_regression_3lvl_5s",
    "imbalance_acceleration_30s",
    "imbalance_acceleration_60s",
    "normalized_changed_in_ob_skew",
    "change_in_ob_skew_deep_600s",
    "change_in_ob_skew_deep_5s",
    "trades_vol_normalised_volume_1",
    "lagged_return_predictor_1s",
    "sell_buy_imbalance_600s",
]
