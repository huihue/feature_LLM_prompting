"""
Horizon 300 Module
==================

Signal pipeline for 300-second (5 minute) return prediction.

Features (ranked by importance):
    1. orderbook_volume_skew_top1
    2. lob_slope_regression_3lvl_5s
    3. imbalance_acceleration_30s
    4. imbalance_acceleration_60s
    5. normalized_changed_in_ob_skew
    6. change_in_ob_skew_deep_600s
    7. change_in_ob_skew_deep_5s
    8. trades_vol_normalised_volume_1
    9. lagged_return_predictor_1s
    10. sell_buy_imbalance_600s

Usage:
    from translation.horizon_300 import signal
    from translation.common import model
"""

from . import signal

__all__ = ["signal"]
