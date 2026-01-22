"""
Horizon 30 Module
=================

Signal pipeline for 30-second return prediction.

Features (ranked by importance):
    1. orderbook_volume_skew_top1
    2. lob_slope_regression_3lvl_5s
    3. imbalance_acceleration_60s
    4. normalized_changed_in_ob_skew
    5. change_in_ob_skew_deep_600s
    6. change_in_ob_skew_deep_5s
    7. trades_vol_normalised_volume_1
    8. lagged_return_predictor_1s
    9. sell_buy_imbalance_600s

Usage:
    from translation.horizon_30 import signal
    from translation.common import model
"""

from . import signal

__all__ = ["signal"]
