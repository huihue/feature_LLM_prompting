"""
Test Training Pipeline with Mock Data
=====================================

This script tests the signal.py train_and_predict() method with synthetic data.

The test verifies the complete pipeline:
    Raw Data → Aggregation → Features → Predictions → Training

Usage:
------
python test_training.py --horizon 1
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime, timedelta
import polars as pl
import numpy as np
from loguru import logger


# =============================================================================
# MOCK DATA GENERATION
# =============================================================================

def generate_mock_data(
    ticker: str = "BTC",
    n_samples: int = 10000,
    num_levels: int = 5,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Generate synthetic market data for testing.

    Returns:
        Tuple of (orderbook_df, trades_df, mark_price_df)
    """
    logger.info(f"Generating mock data: {n_samples} samples, {num_levels} levels")

    # Generate timestamps (1 sample per second)
    start_time = datetime(2025, 3, 1, 0, 0, 0)
    timestamps = [start_time + timedelta(seconds=i) for i in range(n_samples)]

    # Base price that drifts
    base_price = 50000.0
    price_drift = np.cumsum(np.random.randn(n_samples) * 0.001)
    prices = base_price * (1 + price_drift)

    # Generate orderbook data
    orderbook_data = {
        "timestamp": timestamps,
        "instrument": [ticker] * n_samples,
    }

    for level in range(1, num_levels + 1):
        level_str = f"{level:02d}"
        spread_mult = 0.0001 * level  # Wider spread further from best

        # Bid side
        orderbook_data[f"bid_{level_str}_price"] = prices * (1 - spread_mult)
        orderbook_data[f"bid_{level_str}_qty"] = np.random.exponential(100, n_samples)

        # Ask side
        orderbook_data[f"ask_{level_str}_price"] = prices * (1 + spread_mult)
        orderbook_data[f"ask_{level_str}_qty"] = np.random.exponential(100, n_samples)

    orderbook_df = pl.DataFrame(orderbook_data)

    # Generate trades data (more granular than 1s)
    n_trades = n_samples * 10  # 10 trades per second on average
    trade_timestamps = sorted([
        start_time + timedelta(seconds=np.random.uniform(0, n_samples))
        for _ in range(n_trades)
    ])

    trades_data = {
        "timestamp": trade_timestamps,
        "instrument": [ticker] * n_trades,
        "price": base_price * (1 + np.random.randn(n_trades) * 0.0001),
        "quantity": np.random.exponential(10, n_trades),
        "side": np.random.choice([1, 0], n_trades),  # 1=buy, 0=sell
    }

    trades_df = pl.DataFrame(trades_data)

    # Generate mark price data (same as orderbook timestamps)
    mark_price_data = {
        "timestamp": timestamps,
        "instrument": [ticker] * n_samples,
        "mark_price": prices,
    }

    mark_price_df = pl.DataFrame(mark_price_data)

    logger.info(f"Generated orderbook: {len(orderbook_df)} rows")
    logger.info(f"Generated trades: {len(trades_df)} rows")
    logger.info(f"Generated mark_price: {len(mark_price_df)} rows")

    return orderbook_df, trades_df, mark_price_df


# =============================================================================
# TEST RUNNER
# =============================================================================

def run_training_test(
    horizon: int,
    ticker: str = "BTC",
    n_samples: int = 10000,
):
    """Run training test for a specific horizon."""

    logger.info("=" * 80)
    logger.info(f"TESTING HORIZON {horizon}")
    logger.info("=" * 80)

    # Import horizon-specific signal pipeline
    horizon_module_path = Path(__file__).parent / f"horizon_{horizon}"
    signal_file = horizon_module_path / "signal.py"

    if not signal_file.exists():
        logger.error(f"Signal file not found: {signal_file}")
        return False

    # Import using importlib to avoid conflict with built-in signal module
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"horizon_{horizon}_signal", signal_file)
    signal_module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(signal_module)
        SignalPipeline = signal_module.SignalPipeline
        FEATURE_NAMES = signal_module.FEATURE_NAMES
        logger.info(f"Loaded signal pipeline for horizon {horizon}")
        logger.info(f"Features: {FEATURE_NAMES}")
    except Exception as e:
        logger.error(f"Failed to import signal pipeline for horizon {horizon}: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Generate mock data
    orderbook_df, trades_df, mark_price_df = generate_mock_data(
        ticker=ticker,
        n_samples=n_samples,
    )

    # Initialize pipeline
    signal_pipeline = SignalPipeline()

    # Run complete pipeline: Raw Data → Predictions
    logger.info("Running complete training pipeline (raw data → predictions)...")
    try:
        predictions_df, model, metrics = signal_pipeline.train_and_predict(
            orderbook_df=orderbook_df,
            trades_df=trades_df,
            mark_price_df=mark_price_df,
            model_params={
                "eta": 0.001,
                "batch_size": 256,
                "use_l2": False,
                "chunk_size": 1000,
            }
        )
        logger.info("Training pipeline completed successfully!")
    except Exception as e:
        logger.error(f"Failed to run training pipeline: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Display results
    logger.info("=" * 80)
    logger.info("RESULTS")
    logger.info("=" * 80)
    logger.info(f"Total samples: {metrics['total_samples']}")
    logger.info(f"Samples trained: {metrics['samples_trained']}")
    logger.info(f"Samples dropped: {metrics['samples_dropped']}")
    logger.info(f"Total weight updates: {metrics['total_updates']}")
    logger.info(f"Valid predictions: {metrics['valid_predictions']}")
    logger.info(f"Final MSE: {metrics['final_mse']:.6f}")
    logger.info(f"Final R2: {metrics['final_r2']:.6f}")
    logger.info(f"Model weights (first 5): {model.weights[:5]}")
    logger.info(f"Model bias: {model.bias:.6f}")
    logger.info("=" * 80)

    return True


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Test online training pipeline")
    parser.add_argument("--horizon", type=int, default=1,
                       choices=[1, 5, 10, 30, 60, 300, 600],
                       help="Prediction horizon to test")
    parser.add_argument("--ticker", type=str, default="BTC",
                       help="Ticker symbol")
    parser.add_argument("--n-samples", type=int, default=10000,
                       help="Number of samples to generate")

    args = parser.parse_args()

    # Setup logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )

    success = run_training_test(
        horizon=args.horizon,
        ticker=args.ticker,
        n_samples=args.n_samples,
    )

    if success:
        logger.info("✓ Test passed successfully!")
        sys.exit(0)
    else:
        logger.error("✗ Test failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
