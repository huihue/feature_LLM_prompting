"""
Horizon 600 Module
==================

Signal pipeline for 600-second (10 minute) return prediction.

Features (ranked by importance):
    1. orderbook_volume_skew_top1
    2. imbalance_acceleration_30s
    3. imbalance_acceleration_5s
    4. imbalance_acceleration_60s
    5. normalized_changed_in_ob_skew
    6. change_in_ob_skew_deep_600s
    7. change_in_ob_skew_deep_5s
    8. intraday_return_momentum_1s
    9. lagged_return_predictor_1s
    10. sell_buy_imbalance_600s

Note: This horizon does NOT use lob_slope_regression_3lvl_5s (used in horizons 1-300).
      This horizon uniquely uses imbalance_acceleration_5s and intraday_return_momentum_1s.

Usage:
    from translation.horizon_600 import signal
    from translation.common import model
"""

from . import signal

__all__ = ["signal"]
