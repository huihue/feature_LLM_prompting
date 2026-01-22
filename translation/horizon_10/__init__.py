"""
Horizon 10 Module
=================

Signal pipeline for 10-second return prediction.

Features (ranked by importance):
    1. orderbook_volume_skew_top1
    2. lob_slope_regression_3lvl_5s
    3. normalized_changed_in_ob_skew
    4. change_in_ob_skew_deep_10s
    5. trades_vol_normalised_volume_1
    6. change_in_ob_skew_deep_5s
    7. change_in_ob_skew_deep_600s
    8. lagged_return_predictor_1s

Usage:
    from translation.horizon_10 import signal
    from translation.common import model
"""

from . import signal

__all__ = ["signal"]
