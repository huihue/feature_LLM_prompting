"""
Feature Definitions for Horizon 600
===================================

Total Features: 10
Prediction Horizon: 600 seconds (10 minutes)

Feature List (in rank order):
    1. orderbook_volume_skew_top1      - Top-of-book bid-ask imbalance
    2. imbalance_acceleration_30s      - Imbalance acceleration (30s)
    3. imbalance_acceleration_5s       - Imbalance acceleration (5s)
    4. imbalance_acceleration_60s      - Imbalance acceleration (60s)
    5. normalized_changed_in_ob_skew   - Z-scored change in orderbook skew
    6. change_in_ob_skew_deep_600s     - Deep skew change (600s lookback)
    7. change_in_ob_skew_deep_5s       - Deep skew change (5s lookback)
    8. intraday_return_momentum_1s     - Intraday return momentum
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
def imbalance_acceleration_30s():
    """Order book imbalance acceleration (second derivative) 30s. Output: [-1, 1]"""
    imbalance = @orderbook_imbalance
    velocity = rolling_difference(imbalance, 30)
    acceleration = rolling_difference(velocity, 30)
    zscore = rolling_zscore(acceleration, 60)
    clipped = custom_clip(zscore, 3.0)
    return custom_divide_scalar(clipped, 3.0)


@feature
def imbalance_acceleration_5s():
    """Order book imbalance acceleration (second derivative) 5s. Output: [-1, 1]"""
    imbalance = @orderbook_imbalance
    velocity = rolling_difference(imbalance, 5)
    acceleration = rolling_difference(velocity, 5)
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
def intraday_return_momentum_1s():
    """Intraday return momentum (non-lagged). Output: [-1, 1]"""
    return_1s = rolling_pct_change(mpp, 1)
    zscore = rolling_zscore(return_1s, 60)
    powered = custom_signed_power(zscore, 0.4)
    return custom_clip(powered, 1.0)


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
    "imbalance_acceleration_30s",
    "imbalance_acceleration_5s",
    "imbalance_acceleration_60s",
    "normalized_changed_in_ob_skew",
    "change_in_ob_skew_deep_600s",
    "change_in_ob_skew_deep_5s",
    "intraday_return_momentum_1s",
    "lagged_return_predictor_1s",
    "sell_buy_imbalance_600s",
]
