"""
Translation Module
==================

This module provides a complete translation layer for the feature computation pipeline,
organized by prediction horizon. It shows how raw market data flows through:

    Raw Tick Data -> Aggregators -> Secondly Data -> Operators -> Features -> Model -> Prediction

Structure:
    - common/: Shared operators and aggregators (working code + documentation)
    - horizon_X/: Self-contained signal pipelines for each prediction horizon

Horizons:
    - horizon_1:   1-second prediction
    - horizon_5:   5-second prediction
    - horizon_10:  10-second prediction
    - horizon_30:  30-second prediction
    - horizon_60:  60-second prediction (1 minute)
    - horizon_300: 300-second prediction (5 minutes)
    - horizon_600: 600-second prediction (10 minutes)

Usage:
    from translation.common import Operators, Aggregators
    from translation.horizon_1 import Signal, model
"""

__version__ = "1.0.0"
__author__ = "Feature Pipeline Team"
