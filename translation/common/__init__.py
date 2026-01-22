"""
Common Module
=============

Shared operators, aggregators, and models used across all prediction horizons.

Modules:
    - operators: Mathematical transformations (rolling stats, matrix ops, transforms)
    - aggregators: Tick-to-secondly data aggregation (orderbook, trades, mark price)
    - model: Online SGD linear regressor for walk-forward training

Usage:
    from translation.common.operators import rolling_sum, rolling_zscore, custom_clip
    from translation.common.aggregators import OrderbookAggregator, TradeAggregator
    from translation.common.model import OnlineSGDBatchedLinearRegressor
"""

from . import operators
from . import aggregators
from . import model

__all__ = ["operators", "aggregators", "model"]
