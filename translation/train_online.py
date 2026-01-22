"""
Online Training Pipeline
========================

Runs walk-forward training for a single horizon:
    Raw Data → Features → Predictions → Training → Evaluation

Walk-Forward Pattern (no lookahead):
    for each time window:
        1. Generate features at time t
        2. Predict using current model weights
        3. Compute target (future return from t to t+horizon)
        4. Train model with (features[t], target[t])

Usage:
------
python train_online.py --horizon 1 --ticker BTC --train-start 2025-03-01 --train-end 2025-07-01

Parameters:
-----------
--horizon: Prediction horizon in seconds (1, 5, 10, 30, 60, 300, 600)
--ticker: Ticker symbol (BTC, ETH, XRP, etc.)
--train-start: Training start date (YYYY-MM-DD)
--train-end: Training end date (YYYY-MM-DD)
--data-dir: Root directory for raw data
--output-dir: Directory for saving results
--eta: Learning rate (default: 1e-3)
--batch-size: Mini-batch size (default: 256)
--use-l2: Enable L2 regularization (default: False)
--l2-lambda: L2 regularization strength (default: 0.0)
--eval-window: Evaluation window in seconds (default: 3600)
--save-model: Save final model checkpoint (default: True)

Example:
--------
python train_online.py \\
    --horizon 1 \\
    --ticker BTC \\
    --train-start 2025-03-01 \\
    --train-end 2025-07-01 \\
    --eta 0.001 \\
    --batch-size 256 \\
    --data-dir /home/limzihui/Desktop/data \\
    --output-dir ./results
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple
import polars as pl
import numpy as np
from loguru import logger

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import common modules
from common.model import OnlineSGDBatchedLinearRegressor
from common.operators import rolling_pct_change, custom_multiply_scalar


# =============================================================================
# CONFIGURATION
# =============================================================================

# Target scale factors by horizon (from feature_config.json pattern)
TARGET_SCALE_FACTORS = {
    1: 2000,
    5: 1000,
    10: 700,
    30: 400,
    60: 250,
    300: 125,
    600: 100,
}

# Default data paths (from feature_config.json)
DEFAULT_DATA_PATHS = {
    "orderbook": "/home/limzihui/Desktop/data/orderbook",
    "trades_buy": "/home/limzihui/Desktop/data/trades/binance_perpetual_trades_candle_buy",
    "trades_sell": "/home/limzihui/Desktop/data/trades/binance_perpetual_trades_candle_sell",
    "trades": "/home/limzihui/Desktop/data/trades/binance_perpetual_trades",
}


# =============================================================================
# TARGET COMPUTATION
# =============================================================================

def compute_target(aggregated_data: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """
    Compute forward-looking target returns.

    Target at time t = (mpp[t+horizon] - mpp[t]) / mpp[t] * scale_factor

    Args:
        aggregated_data: DataFrame with 'mpp' column (mark price)
        horizon: Forward prediction horizon in seconds

    Returns:
        DataFrame with columns [timestamp, instrument, target]
    """
    scale_factor = TARGET_SCALE_FACTORS.get(horizon, 100)

    # Extract mpp as feature DataFrame format
    mpp_df = aggregated_data.select([
        pl.col("bucket_ts").alias("timestamp"),
        pl.col("instrument"),
        pl.col("mpp").alias("value"),
    ])

    # Compute backward returns
    mpp_return = rolling_pct_change(mpp_df, lag=horizon)

    # Scale returns
    scaled_return = custom_multiply_scalar(mpp_return, scale_factor)

    # Shift forward: at time t, we want the return from t to t+horizon
    # shift(-horizon) brings future values to present
    target_shifted = scaled_return.with_columns(
        pl.col("timestamp").alias("original_timestamp")
    ).sort("timestamp").with_columns(
        pl.col("value").shift(-horizon).alias("target")
    )

    return target_shifted.select([
        pl.col("timestamp"),
        pl.col("instrument"),
        pl.col("target"),
    ]).drop_nulls()


# =============================================================================
# DATA LOADING
# =============================================================================

def load_raw_data(
    ticker: str,
    start_date: str,
    end_date: str,
    data_paths: Dict[str, str]
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Load raw orderbook, trades, and mark price data for a ticker.

    Args:
        ticker: Ticker symbol (e.g., "BTC")
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        data_paths: Dictionary with paths to data directories

    Returns:
        Tuple of (orderbook_df, trades_df, mark_price_df)
    """
    logger.info(f"Loading data for {ticker} from {start_date} to {end_date}")

    # TODO: Implement actual data loading from parquet/csv files
    # This is a placeholder - user needs to adapt based on their data format

    # Example structure for orderbook:
    # orderbook_df = pl.read_parquet(f"{data_paths['orderbook']}/{ticker}_*.parquet")
    # Filter by date range, ensure columns: timestamp, bid_01_price, ask_01_price, bid_01_qty, ask_01_qty, ...

    # Example structure for trades:
    # trades_df = pl.read_parquet(f"{data_paths['trades']}/{ticker}_*.parquet")
    # Ensure columns: timestamp, price, quantity, side

    # Example structure for mark price:
    # mark_price_df = pl.read_parquet(f"{data_paths['mark_price']}/{ticker}_*.parquet")
    # Ensure columns: timestamp, mark_price

    raise NotImplementedError(
        "Data loading not implemented. "
        "Please implement load_raw_data() based on your data format."
    )


# =============================================================================
# ONLINE TRAINING LOOP
# =============================================================================

def run_online_training(
    signal_pipeline,
    model: OnlineSGDBatchedLinearRegressor,
    orderbook_df: pl.DataFrame,
    trades_df: pl.DataFrame,
    mark_price_df: pl.DataFrame,
    horizon: int,
    eval_window: int = 3600,
) -> Dict[str, Any]:
    """
    Run walk-forward online training.

    Process:
        1. Generate features from raw data
        2. Compute targets (forward returns)
        3. For each time step:
            a. Predict using current model
            b. Train model with actual target
        4. Log metrics periodically

    Args:
        signal_pipeline: SignalPipeline instance for feature generation
        model: OnlineSGDBatchedLinearRegressor instance
        orderbook_df: Raw orderbook data
        trades_df: Raw trades data
        mark_price_df: Raw mark price data
        horizon: Prediction horizon in seconds
        eval_window: Evaluation window in seconds

    Returns:
        Dict with training results and metrics
    """
    logger.info("Starting online training pipeline")

    # Step 1: Run signal pipeline (raw data → aggregated → features)
    logger.info("Generating features from raw data...")
    feature_matrix, _ = signal_pipeline.run(orderbook_df, trades_df, mark_price_df)
    logger.info(f"Generated {len(feature_matrix)} feature samples")

    # Step 2: Aggregate data to get mpp for target computation
    aggregated_data = signal_pipeline.aggregate_data(orderbook_df, trades_df, mark_price_df)

    # Step 3: Compute targets
    logger.info(f"Computing targets for horizon={horizon}s...")
    targets = compute_target(aggregated_data, horizon)
    logger.info(f"Computed {len(targets)} target samples")

    # Step 4: Align features and targets
    # Join on (timestamp, instrument)
    aligned = feature_matrix.join(
        targets.select(["timestamp", "instrument", "target"]),
        on=["timestamp", "instrument"],
        how="inner"
    ).sort(["timestamp", "instrument"])

    logger.info(f"Aligned data: {len(aligned)} samples")

    # Step 5: Walk-forward training
    n_samples = len(aligned)
    predictions_list = []
    metrics = {
        "total_samples": n_samples,
        "samples_trained": 0,
        "samples_dropped": 0,
        "total_updates": 0,
        "eval_metrics": [],
    }

    # Split features and targets
    feature_cols = signal_pipeline.feature_names
    features_df = aligned.select(["timestamp", "instrument"] + feature_cols)
    targets_df = aligned.select(["timestamp", "instrument", "target"])

    logger.info("Starting walk-forward training loop...")

    # Process in chunks for efficiency
    chunk_size = 1000
    n_chunks = (n_samples + chunk_size - 1) // chunk_size

    for chunk_idx in range(n_chunks):
        start_idx = chunk_idx * chunk_size
        end_idx = min(start_idx + chunk_size, n_samples)

        # Get chunk
        features_chunk = features_df.slice(start_idx, end_idx - start_idx)
        targets_chunk = targets_df.slice(start_idx, end_idx - start_idx)

        # Predict first (walk-forward: predict before training)
        predictions = model.predict(features_chunk)
        predictions_list.append(predictions)

        # Train with this chunk
        train_result = model.train(features_chunk, targets_chunk)

        # Update metrics
        metrics["samples_trained"] += train_result["samples_added"]
        metrics["samples_dropped"] += train_result["dropped"]
        metrics["total_updates"] += train_result["updates"]

        # Periodic evaluation
        if (chunk_idx + 1) % 10 == 0 or chunk_idx == n_chunks - 1:
            # Compute metrics on recent predictions
            if len(predictions_list) > 0:
                recent_preds = pl.concat(predictions_list[-10:])
                recent_targets = targets_df.filter(
                    pl.col("timestamp").is_in(recent_preds["timestamp"])
                )

                # Join predictions and targets
                eval_df = recent_preds.join(
                    recent_targets,
                    on=["timestamp", "instrument"],
                    how="inner"
                )

                if len(eval_df) > 0:
                    y_true = eval_df["target"].to_numpy()
                    y_pred = eval_df["prediction"].to_numpy()

                    # Filter valid samples
                    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
                    if valid_mask.sum() > 10:
                        y_true_valid = y_true[valid_mask]
                        y_pred_valid = y_pred[valid_mask]

                        mse = model.mse_score(y_true_valid, y_pred_valid)
                        r2 = model.r2_score(y_true_valid, y_pred_valid)

                        metrics["eval_metrics"].append({
                            "chunk": chunk_idx + 1,
                            "samples": len(y_true_valid),
                            "mse": float(mse),
                            "r2": float(r2),
                        })

                        logger.info(
                            f"Chunk {chunk_idx + 1}/{n_chunks}: "
                            f"MSE={mse:.6f}, R2={r2:.6f}, "
                            f"Updates={metrics['total_updates']}"
                        )

    logger.info("Training complete!")
    logger.info(f"Total samples: {metrics['total_samples']}")
    logger.info(f"Samples trained: {metrics['samples_trained']}")
    logger.info(f"Samples dropped: {metrics['samples_dropped']}")
    logger.info(f"Total updates: {metrics['total_updates']}")

    # Combine all predictions
    all_predictions = pl.concat(predictions_list)

    return {
        "metrics": metrics,
        "predictions": all_predictions,
        "model_state": model.get_state(),
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Online Training Pipeline for Walk-Forward Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Required arguments
    parser.add_argument("--horizon", type=int, required=True,
                       choices=[1, 5, 10, 30, 60, 300, 600],
                       help="Prediction horizon in seconds")
    parser.add_argument("--ticker", type=str, required=True,
                       help="Ticker symbol (e.g., BTC, ETH)")
    parser.add_argument("--train-start", type=str, required=True,
                       help="Training start date (YYYY-MM-DD)")
    parser.add_argument("--train-end", type=str, required=True,
                       help="Training end date (YYYY-MM-DD)")

    # Data paths
    parser.add_argument("--data-dir", type=str, default=None,
                       help="Root directory for raw data")
    parser.add_argument("--output-dir", type=str, default="./results",
                       help="Directory for saving results")

    # Model hyperparameters
    parser.add_argument("--eta", type=float, default=1e-3,
                       help="Learning rate (default: 0.001)")
    parser.add_argument("--batch-size", type=int, default=256,
                       help="Mini-batch size (default: 256)")
    parser.add_argument("--use-l2", action="store_true",
                       help="Enable L2 regularization")
    parser.add_argument("--l2-lambda", type=float, default=0.0,
                       help="L2 regularization strength (default: 0.0)")

    # Evaluation
    parser.add_argument("--eval-window", type=int, default=3600,
                       help="Evaluation window in seconds (default: 3600)")

    # Model saving
    parser.add_argument("--save-model", action="store_true", default=True,
                       help="Save final model checkpoint")
    parser.add_argument("--no-save-model", action="store_false", dest="save_model",
                       help="Do not save final model checkpoint")

    args = parser.parse_args()

    # Setup logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Log configuration
    logger.info("=" * 80)
    logger.info("ONLINE TRAINING PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Horizon: {args.horizon}s")
    logger.info(f"Ticker: {args.ticker}")
    logger.info(f"Training period: {args.train_start} to {args.train_end}")
    logger.info(f"Learning rate: {args.eta}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"L2 regularization: {args.use_l2} (lambda={args.l2_lambda})")
    logger.info(f"Output directory: {output_dir}")
    logger.info("=" * 80)

    # Import horizon-specific signal pipeline
    horizon_module_path = Path(__file__).parent / f"horizon_{args.horizon}"
    sys.path.insert(0, str(horizon_module_path))

    try:
        from signal import SignalPipeline, FEATURE_NAMES
        logger.info(f"Loaded signal pipeline for horizon {args.horizon}")
        logger.info(f"Features: {FEATURE_NAMES}")
    except ImportError as e:
        logger.error(f"Failed to import signal pipeline for horizon {args.horizon}: {e}")
        logger.error(f"Make sure {horizon_module_path}/signal.py exists")
        sys.exit(1)

    # Initialize signal pipeline
    signal_pipeline = SignalPipeline()

    # Initialize model
    model = OnlineSGDBatchedLinearRegressor(
        feature_names=FEATURE_NAMES,
        eta=args.eta,
        batch_size=args.batch_size,
        use_bias=True,
        use_l2=args.use_l2,
        l2_lambda=args.l2_lambda,
    )
    logger.info(f"Initialized model with {len(FEATURE_NAMES)} features")

    # Setup data paths
    data_paths = DEFAULT_DATA_PATHS.copy()
    if args.data_dir:
        # Override default paths if data_dir provided
        data_paths = {
            "orderbook": f"{args.data_dir}/orderbook",
            "trades_buy": f"{args.data_dir}/trades/binance_perpetual_trades_candle_buy",
            "trades_sell": f"{args.data_dir}/trades/binance_perpetual_trades_candle_sell",
            "trades": f"{args.data_dir}/trades/binance_perpetual_trades",
        }

    # Load data
    try:
        orderbook_df, trades_df, mark_price_df = load_raw_data(
            ticker=args.ticker,
            start_date=args.train_start,
            end_date=args.train_end,
            data_paths=data_paths,
        )
    except NotImplementedError:
        logger.error(
            "Data loading not implemented. "
            "Please implement the load_raw_data() function based on your data format."
        )
        sys.exit(1)

    # Run training
    results = run_online_training(
        signal_pipeline=signal_pipeline,
        model=model,
        orderbook_df=orderbook_df,
        trades_df=trades_df,
        mark_price_df=mark_price_df,
        horizon=args.horizon,
        eval_window=args.eval_window,
    )

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = output_dir / f"results_h{args.horizon}_{args.ticker}_{timestamp}.json"

    # Save metrics (not predictions - too large)
    with open(results_file, "w") as f:
        json.dump({
            "config": vars(args),
            "metrics": results["metrics"],
        }, f, indent=2)

    logger.info(f"Saved results to {results_file}")

    # Save model if requested
    if args.save_model:
        model_file = output_dir / f"model_h{args.horizon}_{args.ticker}_{timestamp}.pkl"
        model.save(str(model_file))
        logger.info(f"Saved model to {model_file}")

    # Save predictions (as parquet for efficiency)
    predictions_file = output_dir / f"predictions_h{args.horizon}_{args.ticker}_{timestamp}.parquet"
    results["predictions"].write_parquet(predictions_file)
    logger.info(f"Saved predictions to {predictions_file}")

    logger.info("=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()