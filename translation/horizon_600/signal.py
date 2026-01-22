"""
Signal Pipeline for Horizon 600 (600-second prediction)
====================================================

This module is the OUTPUT of translating feature_definitions_horizon1.py
using the rules in signal_generation_prompt.md.

Features:
    1. orderbook_volume_skew_top1      - Top-of-book bid-ask imbalance
    2. normalized_changed_in_ob_skew   - Z-scored change in orderbook skew
    3. lob_slope_regression_3lvl_5s    - LOB slope asymmetry (levels 1-3)
    4. trades_vol_normalised_volume_1  - Normalized trade volume imbalance
    5. change_in_ob_skew_deep_5s       - Deep skew change (5s lookback)
    6. change_in_ob_skew_deep_600s     - Deep skew change (600s lookback)
    7. lagged_return_predictor_1s      - Lagged 1s return momentum

Total Features: 7
Prediction Horizon: 1 second
Output: Standardized return forecast

Translation Notes:
    - @shared -> _compute_{name}(self, data) helper method
    - @feature -> compute_{name}(self, data) method
    - @feature_name -> self.compute_{name}(data) method call
    - column_name -> self._to_feature_df(data, "column_name")
    - for loop -> expanded inline or kept as Python loop
    - {param} in parameterized features -> creates multiple methods

================================================================================
"""

import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import sys
import os

# Add parent directory to path for imports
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
    rolling_sum,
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

from common.aggregators import (
    OrderbookAggregator,
    TradeAggregator,
    MarkPriceAggregator,
    aggregate_all,
)

from common.model import OnlineSGDBatchedLinearRegressor


# =============================================================================
# 1. RAW DATA REQUIREMENTS
# =============================================================================

@dataclass
class RawDataSchema:
    """
    Schema for raw input data required by this horizon.

    Derived from the columns used in feature definitions:
    - Orderbook: levels 1-5 for various features
    - Trades: buy/sell volume and VWAP for trade imbalance
    - Mark price: for lagged return predictor
    """
    orderbook_columns: List[str] = None
    trade_columns: List[str] = None
    mark_price_columns: List[str] = None

    def __post_init__(self):
        # Orderbook: levels 1-5 (derived from feature input columns)
        self.orderbook_columns = []
        for level in range(1, 6):
            level_str = f"{level:02d}"
            self.orderbook_columns.extend([
                f"bid_{level_str}_price",
                f"ask_{level_str}_price",
                f"bid_{level_str}_qty",
                f"ask_{level_str}_qty",
            ])

        # Trade columns (from trades_vol_normalised_volume_1)
        self.trade_columns = [
            "price",
            "quantity",
            "side",
        ]

        # Mark price (from lagged_return_predictor_1s)
        self.mark_price_columns = [
            "mark_price",
        ]


RAW_DATA_SCHEMA = RawDataSchema()


# =============================================================================
# 2. AGGREGATED DATA SCHEMA
# =============================================================================

AGGREGATED_DATA_SCHEMA = {
    "orderbook": {
        "bid_01_qty": "Last bid quantity at level 1 (contracts)",
        "ask_01_qty": "Last ask quantity at level 1 (contracts)",
        "bid_01_price": "Last bid price at level 1 (USD)",
        "ask_01_price": "Last ask price at level 1 (USD)",
        "bid_02_qty": "Last bid quantity at level 2 (contracts)",
        "ask_02_qty": "Last ask quantity at level 2 (contracts)",
        "bid_03_qty": "Last bid quantity at level 3 (contracts)",
        "ask_03_qty": "Last ask quantity at level 3 (contracts)",
        "bid_04_qty": "Last bid quantity at level 4 (contracts)",
        "ask_04_qty": "Last ask quantity at level 4 (contracts)",
        "bid_05_qty": "Last bid quantity at level 5 (contracts)",
        "ask_05_qty": "Last ask quantity at level 5 (contracts)",
    },
    "trades": {
        "trades_buy_volume": "Total buy quantity in 1s window (contracts)",
        "trades_sell_volume": "Total sell quantity in 1s window (contracts)",
        "trades_buy_vwap": "Volume-weighted average buy price (USD)",
        "trades_sell_vwap": "Volume-weighted average sell price (USD)",
        "trades_volume": "Total volume (buy + sell) (contracts)",
    },
    "mark_price": {
        "mpp": "Last mark price (mid-price proxy) (USD)",
    }
}


# =============================================================================
# 3. FEATURE DEFINITIONS
# =============================================================================

@dataclass
class FeatureDefinition:
    """Metadata for a feature."""
    name: str
    description: str
    formula: str
    operators: List[str]
    input_columns: List[str]
    output_range: str = "[-1, 1]"
    interpretation: str = ""


# Feature names in order (from FEATURE_ORDER in definitions file)
FEATURE_NAMES = [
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


FEATURE_DEFINITIONS = {
    "orderbook_volume_skew_top1": FeatureDefinition(
        name="orderbook_volume_skew_top1",
        description="Top-of-book bid-ask volume imbalance",
        formula="(bid_01_qty - ask_01_qty) / (bid_01_qty + ask_01_qty)",
        operators=["custom_subtract_matrix", "custom_add_matrix", "custom_add_scalar", "custom_divide_matrix"],
        input_columns=["bid_01_qty", "ask_01_qty"],
        interpretation="Positive: buying pressure, Negative: selling pressure",
    ),
    "normalized_changed_in_ob_skew": FeatureDefinition(
        name="normalized_changed_in_ob_skew",
        description="Z-scored 1s change in orderbook skew",
        formula="zscore(diff(skew, 1) / 2, 10) / 3",
        operators=["rolling_difference", "custom_divide_scalar", "rolling_zscore", "custom_divide_scalar"],
        input_columns=["bid_01_qty", "ask_01_qty"],
        interpretation="Positive: skew increasing, Negative: skew decreasing",
    ),
    "lob_slope_regression_3lvl_5s": FeatureDefinition(
        name="lob_slope_regression_3lvl_5s",
        description="LOB slope asymmetry (levels 1-3), 5s smoothing",
        formula="clip(zscore(mean(log(bid_cum) - log(ask_cum), 5), 60), 3) / 3",
        operators=["custom_add_matrix", "custom_log", "custom_subtract_matrix", "rolling_mean", "rolling_zscore", "custom_clip", "custom_divide_scalar"],
        input_columns=["bid_01_qty", "ask_01_qty", "bid_02_qty", "ask_02_qty", "bid_03_qty", "ask_03_qty"],
        interpretation="Positive: more bid support, Negative: more ask pressure",
    ),
    "trades_vol_normalised_volume_1": FeatureDefinition(
        name="trades_vol_normalised_volume_1",
        description="Normalized trade volume imbalance weighted by total volume",
        formula="clip(imbalance, 1) * clip(signed_power(log1p(vol), 1.5), 1)",
        operators=["custom_multiply_matrix", "custom_subtract_matrix", "custom_add_matrix", "custom_divide_matrix", "custom_clip", "custom_signed_log1p", "custom_signed_power"],
        input_columns=["trades_buy_volume", "trades_sell_volume", "trades_buy_vwap", "trades_sell_vwap", "trades_volume"],
        interpretation="Positive: net buying, Negative: net selling",
    ),
    "change_in_ob_skew_deep_5s": FeatureDefinition(
        name="change_in_ob_skew_deep_5s",
        description="Change in deep orderbook skew (levels 4-5) over 5s",
        formula="clip((rank(diff(deep_skew, 5), 100) - 0.5) * 2, 1)",
        operators=["rolling_difference", "rolling_rank", "custom_subtract_scalar", "custom_multiply_scalar", "custom_clip"],
        input_columns=["bid_04_qty", "ask_04_qty", "bid_05_qty", "ask_05_qty"],
        interpretation="Positive: deep liquidity shifting to bids, Negative: to asks",
    ),
    "change_in_ob_skew_deep_600s": FeatureDefinition(
        name="change_in_ob_skew_deep_600s",
        description="Change in deep orderbook skew (levels 4-5) over 600s",
        formula="clip((rank(diff(deep_skew, 600), 100) - 0.5) * 2, 1)",
        operators=["rolling_difference", "rolling_rank", "custom_subtract_scalar", "custom_multiply_scalar", "custom_clip"],
        input_columns=["bid_04_qty", "ask_04_qty", "bid_05_qty", "ask_05_qty"],
        interpretation="Positive: institutional buying, Negative: institutional selling",
    ),
    "lagged_return_predictor_1s": FeatureDefinition(
        name="lagged_return_predictor_1s",
        description="600-second lagged return, z-scored and bounded",
        formula="clip(zscore(shift(pct_change(mpp, 1), 1), 60) / 3, 1)",
        operators=["rolling_pct_change", "rolling_shift", "rolling_zscore", "custom_divide_scalar", "custom_clip"],
        input_columns=["mpp"],
        interpretation="Positive: recent positive return, Negative: recent negative return",
    ),
}


# =============================================================================
# 4. FEATURE COMPUTATION
# =============================================================================

class FeatureComputer:
    """
    Computes all features for Horizon 600.

    Translation from feature_definitions_horizon1.py:
    - @shared functions -> _compute_{name}(self, data) helper methods
    - @feature functions -> compute_{name}(self, data) methods
    - @feature_name references -> self.compute_{name}(data) calls
    - @shared_name references -> self._compute_{name}(data) calls
    - column names -> self._to_feature_df(data, "column_name")
    """

    def __init__(self):
        self.epsilon = EPSILON

    def _to_feature_df(self, df: pl.DataFrame, col: str) -> pl.DataFrame:
        """
        Convert aggregated column to feature DataFrame format.

        All operators expect DataFrames with exactly:
            - timestamp: datetime
            - instrument: string
            - value: float64
        """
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
        # Extract columns
        bid_04 = self._to_feature_df(data, "bid_04_qty")
        bid_05 = self._to_feature_df(data, "bid_05_qty")
        ask_04 = self._to_feature_df(data, "ask_04_qty")
        ask_05 = self._to_feature_df(data, "ask_05_qty")

        # Compute deep volumes
        bid_deep = custom_add_matrix(bid_04, bid_05)
        ask_deep = custom_add_matrix(ask_04, ask_05)

        # Compute skew ratio
        diff = custom_subtract_matrix(bid_deep, ask_deep)
        total = custom_add_matrix(bid_deep, ask_deep)
        total_safe = custom_add_scalar(total, 1e-10)  # Safe division

        return custom_divide_matrix(diff, total_safe)


    def _compute_orderbook_imbalance(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Shared: Top-of-book imbalance ratio.

        Translated from:
            @shared
            def orderbook_imbalance():
                diff = custom_subtract_matrix(bid_01_qty, ask_01_qty)
                total = custom_add_matrix(bid_01_qty, ask_01_qty)
                return custom_divide_matrix(diff, custom_add_scalar(total, 1e-10))
        """
        # Step 1: Extract bid/ask quantities
        bid_qty = self._to_feature_df(data, "bid_01_qty")
        ask_qty = self._to_feature_df(data, "ask_01_qty")

        # Step 2: Compute difference and total
        diff = custom_subtract_matrix(bid_qty, ask_qty)
        total = custom_add_matrix(bid_qty, ask_qty)

        # Step 3: Divide with epsilon protection
        total_safe = custom_add_scalar(total, 1e-10)
        return custom_divide_matrix(diff, total_safe)

    # =========================================================================
    # FEATURE 1: orderbook_volume_skew_top1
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

        Translation steps:
            1. bid_01_qty -> self._to_feature_df(data, "bid_01_qty")
            2. ask_01_qty -> self._to_feature_df(data, "ask_01_qty")
            3. Add epsilon to denominator for safe division
        """
        # Step 1: Extract columns using _to_feature_df
        bid = self._to_feature_df(data, "bid_01_qty")
        ask = self._to_feature_df(data, "ask_01_qty")

        # Step 2: numerator = bid - ask
        numerator = custom_subtract_matrix(bid, ask)

        # Step 3: denominator = bid + ask
        denominator = custom_add_matrix(bid, ask)

        # Step 4: Safe division (add epsilon)
        denominator_safe = custom_add_scalar(denominator, self.epsilon)

        # Step 5: skew = numerator / denominator_safe
        return custom_divide_matrix(numerator, denominator_safe)

    # =========================================================================
    # FEATURE 2: normalized_changed_in_ob_skew
    # =========================================================================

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

        Translation steps:
            1. @orderbook_volume_skew_top1 -> self.compute_orderbook_volume_skew_top1(data)
        """
        # Step 1: Reuse feature 1 for skew
        skew = self.compute_orderbook_volume_skew_top1(data)

        # Step 2: 1s change in skew
        change = rolling_difference(skew, lag=1)

        # Step 3: Scale by 2
        scaled = custom_divide_scalar(change, 2.0)

        # Step 4: Z-score over 10s window
        zscore = rolling_zscore(scaled, window=10)

        # Step 5: Normalize to [-1, 1]
        return custom_divide_scalar(zscore, 3.0)

    # =========================================================================
    # FEATURE 3: lob_slope_regression_3lvl_5s
    # =========================================================================

    def compute_lob_slope_regression_3lvl_5s(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: LOB slope asymmetry (levels 1-3), 5s smoothing.

        Translated from:
            @feature
            def lob_slope_regression_3lvl_5s():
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

        Loop expansion: for level in [2, 3] -> explicit bid_02_qty, bid_03_qty
        """
        # Step 1: Cumulative bid volume (levels 1-3)
        bid_cum = self._to_feature_df(data, "bid_01_qty")
        # Loop expanded: level 2
        bid_02 = self._to_feature_df(data, "bid_02_qty")
        bid_cum = custom_add_matrix(bid_cum, bid_02)
        # Loop expanded: level 3
        bid_03 = self._to_feature_df(data, "bid_03_qty")
        bid_cum = custom_add_matrix(bid_cum, bid_03)

        # Step 2: Cumulative ask volume (levels 1-3)
        ask_cum = self._to_feature_df(data, "ask_01_qty")
        # Loop expanded: level 2
        ask_02 = self._to_feature_df(data, "ask_02_qty")
        ask_cum = custom_add_matrix(ask_cum, ask_02)
        # Loop expanded: level 3
        ask_03 = self._to_feature_df(data, "ask_03_qty")
        ask_cum = custom_add_matrix(ask_cum, ask_03)

        # Step 3: Log transform (add 1 to handle zeros)
        log_bid = custom_log(custom_add_scalar(bid_cum, 1.0))
        log_ask = custom_log(custom_add_scalar(ask_cum, 1.0))

        # Step 4: Asymmetry
        asymmetry = custom_subtract_matrix(log_bid, log_ask)

        # Step 5: Smooth over 5s
        smoothed = rolling_mean(asymmetry, window=5)

        # Step 6: Z-score over 60s
        zscore = rolling_zscore(smoothed, window=60)

        # Step 7: Clip to [-3, 3] and scale to [-1, 1]
        clipped = custom_clip(zscore, 3.0)
        return custom_divide_scalar(clipped, 3.0)

    # =========================================================================
    # FEATURE 4: trades_vol_normalised_volume_1
    # =========================================================================

    def compute_trades_vol_normalised_volume_1(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Normalized trade volume imbalance weighted by total volume.

        Translated from:
            @feature
            def trades_vol_normalised_volume_1():
                buy_vol = trades_buy_volume
                sell_vol = trades_sell_volume
                buy_vwap = trades_buy_vwap
                sell_vwap = trades_sell_vwap
                total_vol = trades_volume
                notional_buy = custom_multiply_matrix(buy_vol, buy_vwap)
                notional_sell = custom_multiply_matrix(sell_vol, sell_vwap)
                diff = custom_subtract_matrix(notional_buy, notional_sell)
                total = custom_add_matrix(notional_buy, notional_sell)
                total_safe = custom_add_scalar(total, 1e-20)
                imbalance = custom_divide_matrix(diff, total_safe)
                imbalance_clipped = custom_clip(imbalance, 1.0)
                log_vol = custom_signed_log1p(total_vol)
                power_vol = custom_signed_power(log_vol, 1.5)
                vol_weight = custom_clip(power_vol, 1.0)
                return custom_multiply_matrix(imbalance_clipped, vol_weight)
        """
        # Step 1: Extract trade columns
        buy_vol = self._to_feature_df(data, "trades_buy_volume")
        sell_vol = self._to_feature_df(data, "trades_sell_volume")
        buy_vwap = self._to_feature_df(data, "trades_buy_vwap")
        sell_vwap = self._to_feature_df(data, "trades_sell_vwap")
        total_vol = self._to_feature_df(data, "trades_volume")

        # Step 2: Compute notional values
        notional_buy = custom_multiply_matrix(buy_vol, buy_vwap)
        notional_sell = custom_multiply_matrix(sell_vol, sell_vwap)

        # Step 3: Compute imbalance ratio
        diff = custom_subtract_matrix(notional_buy, notional_sell)
        total = custom_add_matrix(notional_buy, notional_sell)
        total_safe = custom_add_scalar(total, 1e-20)
        imbalance = custom_divide_matrix(diff, total_safe)
        imbalance_clipped = custom_clip(imbalance, 1.0)

        # Step 4: Compute volume weight
        log_vol = custom_signed_log1p(total_vol)
        power_vol = custom_signed_power(log_vol, 1.5)
        vol_weight = custom_clip(power_vol, 1.0)

        # Step 5: Final result
        return custom_multiply_matrix(imbalance_clipped, vol_weight)

    # =========================================================================
    # FEATURE 5: change_in_ob_skew_deep_5s
    # =========================================================================

    def compute_change_in_ob_skew_deep_5s(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Change in deep skew with 5s lookback.

        Translated from parameterized feature:
            @feature(lookbacks=[5, 600])
            def change_in_ob_skew_deep_{lookback}s():
                base = @deep_skew
                change = rolling_difference(base, {lookback})
                ranked = rolling_rank(change, 100)
                centered = custom_subtract_scalar(ranked, 0.5)
                scaled = custom_multiply_scalar(centered, 2.0)
                return custom_clip(scaled, 1.0)

        With {lookback} = 5
        """
        # Step 1: Get shared deep_skew calculation
        base = self._compute_deep_skew(data)

        # Step 2: Compute change over 5s lookback
        change = rolling_difference(base, lag=5)

        # Step 3: Rank normalization
        ranked = rolling_rank(change, window=100)

        # Step 4: Center to [-0.5, 0.5]
        centered = custom_subtract_scalar(ranked, 0.5)

        # Step 5: Scale to [-1, 1]
        scaled = custom_multiply_scalar(centered, 2.0)

        # Step 6: Ensure bounds
        return custom_clip(scaled, 1.0)

    # =========================================================================
    # FEATURE 6: change_in_ob_skew_deep_600s
    # =========================================================================

    def compute_change_in_ob_skew_deep_600s(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Change in deep skew with 600s lookback.

        Same as feature 5 but with {lookback} = 600 (10 min).
        Captures institutional-scale positioning.
        """
        # Step 1: Get shared deep_skew calculation
        base = self._compute_deep_skew(data)

        # Step 2: Compute change over 600s lookback
        change = rolling_difference(base, lag=600)

        # Step 3: Rank normalization
        ranked = rolling_rank(change, window=100)

        # Step 4: Center and scale
        centered = custom_subtract_scalar(ranked, 0.5)
        scaled = custom_multiply_scalar(centered, 2.0)

        # Step 5: Ensure bounds
        return custom_clip(scaled, 1.0)

    # =========================================================================
    # FEATURE 7: lagged_return_predictor_1s
    # =========================================================================

    def compute_lagged_return_predictor_1s(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: 600-second lagged return momentum signal.

        Translated from:
            @feature
            def lagged_return_predictor_1s():
                return_1s = rolling_pct_change(mpp, 1)
                lagged_return = rolling_shift(return_1s, 1)
                zscore = rolling_zscore(lagged_return, 60)
                scaled = custom_divide_scalar(zscore, 3.0)
                return custom_clip(scaled, 1.0)

        CRITICAL: rolling_shift(lag=1) avoids lookahead bias.
        """
        # Step 1: Extract mark price
        mpp = self._to_feature_df(data, "mpp")

        # Step 2: Compute 1s return
        return_1s = rolling_pct_change(mpp, lag=1)

        # Step 3: CRITICAL - Lag by 1s to avoid lookahead
        lagged_return = rolling_shift(return_1s, lag=1)

        # Step 4: Z-score over 60s
        zscore = rolling_zscore(lagged_return, window=60)

        # Step 5: Normalize to [-1, 1]
        scaled = custom_divide_scalar(zscore, 3.0)
        return custom_clip(scaled, 1.0)



    def compute_imbalance_acceleration_5s(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Order book imbalance acceleration (second derivative) 5s.

        Translated from:
            @feature
            def imbalance_acceleration_5s():
                imbalance = @orderbook_imbalance
                velocity = rolling_difference(imbalance, 5)
                acceleration = rolling_difference(velocity, 5)
                zscore = rolling_zscore(acceleration, 60)
                clipped = custom_clip(zscore, 3.0)
                return custom_divide_scalar(clipped, 3.0)

        Measures the acceleration (rate of change of rate of change) of order book imbalance.
        """
        # Step 1: Get base imbalance
        imbalance = self._compute_orderbook_imbalance(data)

        # Step 2: First derivative (velocity)
        velocity = rolling_difference(imbalance, lag=5)

        # Step 3: Second derivative (acceleration)
        acceleration = rolling_difference(velocity, lag=5)

        # Step 4: Z-score normalization
        zscore = rolling_zscore(acceleration, window=60)

        # Step 5: Clip to [-3, 3]
        clipped = custom_clip(zscore, 3.0)

        # Step 6: Scale to [-1, 1]
        return custom_divide_scalar(clipped, 3.0)

    def compute_imbalance_acceleration_30s(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Order book imbalance acceleration (second derivative) 30s.

        Translated from:
            @feature
            def imbalance_acceleration_30s():
                imbalance = @orderbook_imbalance
                velocity = rolling_difference(imbalance, 30)
                acceleration = rolling_difference(velocity, 30)
                zscore = rolling_zscore(acceleration, 60)
                clipped = custom_clip(zscore, 3.0)
                return custom_divide_scalar(clipped, 3.0)
        """
        # Step 1: Get base imbalance
        imbalance = self._compute_orderbook_imbalance(data)

        # Step 2: First derivative (velocity)
        velocity = rolling_difference(imbalance, lag=30)

        # Step 3: Second derivative (acceleration)
        acceleration = rolling_difference(velocity, lag=30)

        # Step 4: Z-score normalization
        zscore = rolling_zscore(acceleration, window=60)

        # Step 5: Clip to [-3, 3]
        clipped = custom_clip(zscore, 3.0)

        # Step 6: Scale to [-1, 1]
        return custom_divide_scalar(clipped, 3.0)

    def compute_imbalance_acceleration_60s(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Order book imbalance acceleration (second derivative) 60s.

        Translated from:
            @feature
            def imbalance_acceleration_60s():
                imbalance = @orderbook_imbalance
                velocity = rolling_difference(imbalance, 60)
                acceleration = rolling_difference(velocity, 60)
                zscore = rolling_zscore(acceleration, 60)
                clipped = custom_clip(zscore, 3.0)
                return custom_divide_scalar(clipped, 3.0)
        """
        # Step 1: Get base imbalance
        imbalance = self._compute_orderbook_imbalance(data)

        # Step 2: First derivative (velocity)
        velocity = rolling_difference(imbalance, lag=60)

        # Step 3: Second derivative (acceleration)
        acceleration = rolling_difference(velocity, lag=60)

        # Step 4: Z-score normalization
        zscore = rolling_zscore(acceleration, window=60)

        # Step 5: Clip to [-3, 3]
        clipped = custom_clip(zscore, 3.0)

        # Step 6: Scale to [-1, 1]
        return custom_divide_scalar(clipped, 3.0)



    def compute_sell_buy_imbalance_600s(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Sell-buy volume imbalance over 600s.

        Translated from:
            @feature
            def sell_buy_imbalance_600s():
                sell_sum = rolling_sum(trades_sell_volume, 600)
                buy_sum = rolling_sum(trades_buy_volume, 600)
                diff = custom_subtract_matrix(sell_sum, buy_sum)
                total = custom_add_matrix(buy_sum, sell_sum)
                total_safe = custom_add_scalar(total, 1e-10)
                imbalance = custom_divide_matrix(diff, total_safe)
                scaled = custom_multiply_scalar(imbalance, 1.2)
                return custom_clip(scaled, 1.0)

        Measures directional pressure over 10-minute window.
        """
        # Step 1: Extract sell and buy volumes
        sell_vol = self._to_feature_df(data, "trades_sell_volume")
        buy_vol = self._to_feature_df(data, "trades_buy_volume")

        # Step 2: Rolling sums over 600s
        sell_sum = rolling_sum(sell_vol, window=600)
        buy_sum = rolling_sum(buy_vol, window=600)

        # Step 3: Compute difference and total
        diff = custom_subtract_matrix(sell_sum, buy_sum)
        total = custom_add_matrix(buy_sum, sell_sum)

        # Step 4: Divide with epsilon protection
        total_safe = custom_add_scalar(total, 1e-10)
        imbalance = custom_divide_matrix(diff, total_safe)

        # Step 5: Scale by 1.2
        scaled = custom_multiply_scalar(imbalance, 1.2)

        # Step 6: Clip to [-1, 1]
        return custom_clip(scaled, 1.0)



    def compute_intraday_return_momentum_1s(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Feature: Intraday return momentum (non-lagged).

        Translated from:
            @feature
            def intraday_return_momentum_1s():
                return_1s = rolling_pct_change(mpp, 1)
                zscore = rolling_zscore(return_1s, 60)
                powered = custom_signed_power(zscore, 0.4)
                return custom_clip(powered, 1.0)

        Unlike lagged_return_predictor, this is NOT lagged (no shift).
        Uses signed power transform to emphasize extremes.
        """
        # Step 1: Extract mark price
        mpp = self._to_feature_df(data, "mpp")

        # Step 2: Compute 1s return (NO lag)
        return_1s = rolling_pct_change(mpp, lag=1)

        # Step 3: Z-score normalization
        zscore = rolling_zscore(return_1s, window=60)

        # Step 4: Signed power transform (0.4 exponent)
        powered = custom_signed_power(zscore, 0.4)

        # Step 5: Clip to [-1, 1]
        return custom_clip(powered, 1.0)


# =============================================================================
# 5. TARGET COMPUTATION
# =============================================================================

# Target scale factor for this horizon (600 seconds)
TARGET_SCALE_FACTOR = 100

def compute_target(aggregated_data: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """
    Compute forward-looking target returns for walk-forward training.

    Target at time t = (mpp[t+horizon] - mpp[t]) / mpp[t] * scale_factor

    This ensures we're predicting FUTURE returns, not past returns.
    The shift(-horizon) operation brings future values to the present timestamp.

    Args:
        aggregated_data: DataFrame with 'mpp' column (mark price)
        horizon: Forward prediction horizon in seconds

    Returns:
        DataFrame with columns [timestamp, instrument, target]
    """
    scale_factor = TARGET_SCALE_FACTOR

    # Extract mpp as feature DataFrame format
    mpp_df = aggregated_data.select([
        pl.col("bucket_ts").alias("timestamp"),
        pl.col("instrument"),
        pl.col("mpp").alias("value"),
    ])

    # Compute backward returns: return[t] = (mpp[t] - mpp[t-horizon]) / mpp[t-horizon]
    mpp_return = rolling_pct_change(mpp_df, lag=horizon)

    # Scale returns
    scaled_return = custom_multiply_scalar(mpp_return, scale_factor)

    # Shift forward: at time t, we want the return from t to t+horizon
    # shift(-horizon) brings future values to present
    target_shifted = scaled_return.sort("timestamp").with_columns(
        pl.col("value").shift(-horizon).alias("target")
    )

    return target_shifted.select([
        pl.col("timestamp"),
        pl.col("instrument"),
        pl.col("target"),
    ]).drop_nulls()


# =============================================================================
# 6. SIGNAL PIPELINE
# =============================================================================

class SignalPipeline:
    """
    Complete signal pipeline for Horizon 600.

    Orchestrates:
        Raw Data -> Aggregation -> Feature Computation -> Feature Matrix
    """

    def __init__(self):
        self.feature_computer = FeatureComputer()
        self.horizon = 600  # seconds
        self.feature_names = FEATURE_NAMES  # Reference, not duplicate

    def aggregate_data(
        self,
        orderbook_df: pl.DataFrame,
        trades_df: pl.DataFrame,
        mark_price_df: pl.DataFrame,
        window: str = "1s"
    ) -> pl.DataFrame:
        """Step 1: Aggregate raw tick data to secondly bars."""
        return aggregate_all(
            orderbook_df=orderbook_df,
            trades_df=trades_df,
            mark_price_df=mark_price_df,
            window=window,
            num_levels=5,  # Levels 1-5 used by features
        )

    def compute_features(self, aggregated_data: pl.DataFrame) -> Dict[str, pl.DataFrame]:
        """Step 2: Compute all features from aggregated data."""
        fc = self.feature_computer
        features = {}

        for name in self.feature_names:
            method_name = f"compute_{name}"
            if hasattr(fc, method_name):
                features[name] = getattr(fc, method_name)(aggregated_data)
            else:
                raise ValueError(f"No compute method for feature: {name}")

        return features

    def build_feature_matrix(self, features: Dict[str, pl.DataFrame]) -> pl.DataFrame:
        """Step 3: Combine features into a matrix."""
        first_name = self.feature_names[0]
        result = features[first_name].rename({"value": first_name})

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
        mark_price_df: pl.DataFrame
    ) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """
        Execute the complete pipeline.

        Returns:
            Tuple of (feature_matrix, aggregated_data):
                - feature_matrix: DataFrame with [timestamp, instrument, *feature_names]
                - aggregated_data: DataFrame with aggregated raw data (for target computation)
        """
        aggregated = self.aggregate_data(orderbook_df, trades_df, mark_price_df)
        features = self.compute_features(aggregated)
        feature_matrix = self.build_feature_matrix(features)
        return feature_matrix, aggregated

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
            4. Walk-forward loop: Predict → Train
            5. Return predictions and trained model

        Args:
            orderbook_df: Raw orderbook data
            trades_df: Raw trades data
            mark_price_df: Raw mark price data
            model_params: Optional dict with model hyperparameters:
                - eta: Learning rate (default: 1e-3)
                - batch_size: Mini-batch size (default: 256)
                - use_l2: Use L2 regularization (default: False)
                - l2_lambda: L2 regularization strength (default: 0.0)

        Returns:
            Tuple of (predictions_df, trained_model, metrics):
                - predictions_df: DataFrame with [timestamp, instrument, prediction, target]
                - trained_model: Trained OnlineSGDBatchedLinearRegressor
                - metrics: Dict with training statistics
        """
        # Step 1: Run signal pipeline (raw data → features)
        feature_matrix, aggregated_data = self.run(orderbook_df, trades_df, mark_price_df)

        # Step 2: Compute targets
        targets = compute_target(aggregated_data, self.horizon)

        # Step 3: Align features and targets
        aligned = feature_matrix.join(
            targets.select(["timestamp", "instrument", "target"]),
            on=["timestamp", "instrument"],
            how="inner"
        ).sort(["timestamp", "instrument"])

        # Step 4: Initialize model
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

        # Step 5: Walk-forward training
        n_samples = len(aligned)
        features_df = aligned.select(["timestamp", "instrument"] + self.feature_names)
        targets_df = aligned.select(["timestamp", "instrument", "target"])

        # Process in chunks for efficiency
        chunk_size = model_params.get("chunk_size", 1000)
        n_chunks = (n_samples + chunk_size - 1) // chunk_size

        predictions_list = []
        total_samples_trained = 0
        total_samples_dropped = 0
        total_updates = 0

        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, n_samples)

            # Get chunk
            features_chunk = features_df.slice(start_idx, end_idx - start_idx)
            targets_chunk = targets_df.slice(start_idx, end_idx - start_idx)

            # CRITICAL: Predict BEFORE training (walk-forward)
            predictions = model.predict(features_chunk)
            predictions_list.append(predictions)

            # Train with this chunk
            train_result = model.train(features_chunk, targets_chunk)

            # Update metrics
            total_samples_trained += train_result["samples_added"]
            total_samples_dropped += train_result["dropped"]
            total_updates += train_result["updates"]

        # Step 6: Combine predictions with targets
        all_predictions = pl.concat(predictions_list)
        predictions_with_targets = all_predictions.join(
            targets_df,
            on=["timestamp", "instrument"],
            how="inner"
        )

        # Step 7: Compute final metrics
        y_true = predictions_with_targets["target"].to_numpy()
        y_pred = predictions_with_targets["prediction"].to_numpy()

        valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true_valid = y_true[valid_mask]
        y_pred_valid = y_pred[valid_mask]

        metrics = {
            "total_samples": n_samples,
            "samples_trained": total_samples_trained,
            "samples_dropped": total_samples_dropped,
            "total_updates": total_updates,
            "valid_predictions": len(y_true_valid),
            "final_mse": float(model.mse_score(y_true_valid, y_pred_valid)),
            "final_r2": float(model.r2_score(y_true_valid, y_pred_valid)),
        }

        return predictions_with_targets, model, metrics


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    "RawDataSchema",
    "RAW_DATA_SCHEMA",
    "AGGREGATED_DATA_SCHEMA",
    "FeatureDefinition",
    "FEATURE_NAMES",
    "FEATURE_DEFINITIONS",
    "FeatureComputer",
    "SignalPipeline",
    "compute_target",
    "TARGET_SCALE_FACTOR",
]
