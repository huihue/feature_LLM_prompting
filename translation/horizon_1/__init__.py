"""
Horizon 1 Module
================

Signal pipeline for 1-second return prediction.

Features (ranked by importance):
    1. orderbook_volume_skew_top1
    2. normalized_changed_in_ob_skew
    3. lob_slope_regression_3lvl_5s
    4. trades_vol_normalised_volume_1
    5. change_in_ob_skew_deep_5s
    6. change_in_ob_skew_deep_600s
    7. lagged_return_predictor_1s

Usage:
    from translation.horizon_1 import signal
    from translation.common import model
"""

from . import signal

__all__ = ["signal"]
