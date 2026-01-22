"""
New Feature Methods to Add
===========================

These methods need to be added to signal.py files for horizons 30, 60, 300, 600.
"""

# =============================================================================
# SHARED HELPER (add after _compute_deep_skew)
# =============================================================================

SHARED_HELPER = '''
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
'''

# =============================================================================
# FEATURE METHODS
# =============================================================================

IMBALANCE_ACCELERATION_5S = '''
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
'''

IMBALANCE_ACCELERATION_30S = '''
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
'''

IMBALANCE_ACCELERATION_60S = '''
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
'''

SELL_BUY_IMBALANCE_600S = '''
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
'''

INTRADAY_RETURN_MOMENTUM_1S = '''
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
'''
