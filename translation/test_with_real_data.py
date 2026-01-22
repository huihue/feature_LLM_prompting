"""
Test Training Pipeline with Real Data
=====================================

This script tests the signal.py train_and_predict() method with actual market data.

Usage:
------
python test_with_real_data.py --horizon 1 --ticker BTC --start-date 2025-03-01 --end-date 2025-03-02
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
import polars as pl
import numpy as np
from loguru import logger


# =============================================================================
# DATA LOADING
# =============================================================================

def load_real_data(
    ticker: str,
    start_date: str,
    end_date: str,
    data_root: str = "/home/limzihui/Desktop/data"
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Load real market data from parquet files.

    Args:
        ticker: Ticker symbol (e.g., "BTC")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        data_root: Root directory for data

    Returns:
        Tuple of (orderbook_df, trades_df, mark_price_df)
    """
    logger.info(f"Loading data for {ticker} from {start_date} to {end_date}")

    # Parse dates with UTC timezone
    from datetime import timezone
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    # Load orderbook
    orderbook_path = f"{data_root}/orderbook/{ticker}.parquet"
    logger.info(f"Loading orderbook from {orderbook_path}")

    orderbook_df = pl.read_parquet(orderbook_path)

    # Rename columns to match expected format
    # Expected: timestamp, instrument
    # Actual: candle_timestamp, instrument_id
    if "candle_timestamp" in orderbook_df.columns:
        orderbook_df = orderbook_df.rename({"candle_timestamp": "timestamp"})

    if "instrument_id" in orderbook_df.columns:
        orderbook_df = orderbook_df.rename({"instrument_id": "instrument"})
    elif "instrument" not in orderbook_df.columns:
        orderbook_df = orderbook_df.with_columns(
            pl.lit(ticker).alias("instrument")
        )

    # Filter by date
    orderbook_df = orderbook_df.filter(
        (pl.col("timestamp") >= start_dt) &
        (pl.col("timestamp") < end_dt)
    )

    logger.info(f"Loaded orderbook: {len(orderbook_df)} rows")
    logger.info(f"Orderbook columns: {orderbook_df.columns}")

    # Load trades
    trades_path = f"{data_root}/trades/binance_perpetual_trades/{ticker}.parquet"
    logger.info(f"Loading trades from {trades_path}")

    trades_df = pl.read_parquet(trades_path)

    # Rename columns to match expected format
    # Check what timestamp column is called
    if "trade_timestamp" in trades_df.columns:
        trades_df = trades_df.rename({"trade_timestamp": "timestamp"})
    elif "timestamp_ms" in trades_df.columns:
        # Convert milliseconds to datetime
        trades_df = trades_df.with_columns(
            pl.from_epoch(pl.col("timestamp_ms"), time_unit="ms").alias("timestamp")
        )

    if "instrument_id" in trades_df.columns:
        trades_df = trades_df.rename({"instrument_id": "instrument"})
    elif "instrument" not in trades_df.columns:
        trades_df = trades_df.with_columns(
            pl.lit(ticker).alias("instrument")
        )

    # Filter by date
    trades_df = trades_df.filter(
        (pl.col("timestamp") >= start_dt) &
        (pl.col("timestamp") < end_dt)
    )

    # Ensure side is integer (1=buy, 0=sell)
    if "side" in trades_df.columns:
        if trades_df["side"].dtype == pl.Utf8:
            # Convert string to integer
            trades_df = trades_df.with_columns(
                pl.when(pl.col("side").str.to_lowercase() == "buy")
                .then(1)
                .otherwise(0)
                .alias("side")
            )
    elif "is_buyer_maker" in trades_df.columns:
        # Binance format: is_buyer_maker = True means sell (maker sold), False means buy (maker bought)
        trades_df = trades_df.with_columns(
            pl.when(pl.col("is_buyer_maker") == False)
            .then(1)  # buy
            .otherwise(0)  # sell
            .alias("side")
        )

    logger.info(f"Loaded trades: {len(trades_df)} rows")
    logger.info(f"Trades columns: {trades_df.columns}")

    # For mark price, use mid-price from orderbook
    mark_price_df = orderbook_df.select([
        pl.col("timestamp"),
        pl.col("instrument"),
        ((pl.col("bid_01_price") + pl.col("ask_01_price")) / 2.0).alias("mark_price"),
    ])

    logger.info(f"Created mark_price: {len(mark_price_df)} rows")

    return orderbook_df, trades_df, mark_price_df


# =============================================================================
# TEST RUNNER
# =============================================================================

def run_training_test(
    horizon: int,
    ticker: str,
    start_date: str,
    end_date: str,
    data_root: str = "/home/limzihui/Desktop/data",
):
    """Run training test for a specific horizon with real data."""

    logger.info("=" * 80)
    logger.info(f"TESTING HORIZON {horizon} WITH REAL DATA")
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

    # Load real data
    try:
        orderbook_df, trades_df, mark_price_df = load_real_data(
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            data_root=data_root,
        )
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        import traceback
        traceback.print_exc()
        return False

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

    # Show sample predictions
    logger.info("\nSample predictions (first 10):")
    sample = predictions_df.head(10).select(["timestamp", "prediction", "target"])
    logger.info(f"\n{sample}")

    logger.info("=" * 80)

    return True


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Test online training pipeline with real data")
    parser.add_argument("--horizon", type=int, default=1,
                       choices=[1, 5, 10, 30, 60, 300, 600],
                       help="Prediction horizon to test")
    parser.add_argument("--ticker", type=str, default="BTC",
                       help="Ticker symbol")
    parser.add_argument("--start-date", type=str, default="2025-03-01",
                       help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default="2025-03-02",
                       help="End date (YYYY-MM-DD)")
    parser.add_argument("--data-root", type=str, default="/home/limzihui/Desktop/data",
                       help="Root directory for data")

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
        start_date=args.start_date,
        end_date=args.end_date,
        data_root=args.data_root,
    )

    if success:
        logger.info("✓ Test passed successfully!")
        sys.exit(0)
    else:
        logger.error("✗ Test failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
