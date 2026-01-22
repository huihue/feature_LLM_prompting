"""
Aggregators Module
==================

Working implementations of all aggregators with detailed documentation.
Aggregators convert raw tick-level data into secondly (or other time window) bars.

Each aggregator includes:
- Purpose and description
- Input data requirements and format
- Output fields and their meanings
- Input/output shapes
- Usage example

Data Flow:
    Raw Tick Data (variable frequency) -> Aggregator -> Secondly Bars (fixed 1s frequency)

Aggregator Types:
    1. OrderbookAggregator: L2 orderbook snapshots -> bid/ask prices and quantities
    2. TradeAggregator: Trade events -> buy/sell volumes, VWAP, counts
    3. MarkPriceAggregator: Mark price updates -> mid-price proxy (mpp)

Data Format Convention:
    Input:  DataFrame with columns (timestamp, instrument, ...field_columns...)
    Output: DataFrame with columns (timestamp, instrument, ...aggregated_columns...)

Shape Convention:
    (T, N, F) where:
        T = number of timestamps (time dimension)
        N = number of instruments (e.g., BTC, ETH, ...)
        F = number of fields per record
"""

import polars as pl
from typing import List, Dict, Optional, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass


# =============================================================================
# CONSTANTS
# =============================================================================

EPSILON = 1e-10  # Small value to avoid division by zero


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class AggregatedField:
    """
    Metadata for an aggregated output field.

    Attributes:
        name: Field name in output DataFrame
        dtype: Polars data type
        description: Human-readable description
        unit: Optional unit (e.g., "USD", "contracts", "ratio")
        range: Expected value range (e.g., "[-1, 1]", ">= 0", "unbounded")
    """
    name: str
    dtype: pl.DataType
    description: str
    unit: Optional[str] = None
    range: Optional[str] = None


# =============================================================================
# BASE AGGREGATOR
# =============================================================================

class BaseAggregator(ABC):
    """
    Abstract base class for all aggregators.

    All aggregators must implement:
        - name: Unique identifier
        - description: What this aggregator does
        - required_columns: Input columns needed
        - output_fields: List of AggregatedField objects
        - get_expressions(): Polars aggregation expressions

    The aggregate() method handles:
        - Input validation
        - Timestamp ceiling to window boundary (ceiling, not floor!)
        - Group by (instrument, bucket_ts)
        - Applying aggregation expressions

    Timestamp Ceiling Logic:
        Events are assigned to the NEXT window boundary, not the current one.
        This reflects when the data becomes AVAILABLE for use.

        Example (1s window):
            Event at 12:30:45.100 -> bucket_ts = 12:30:46.000
            Event at 12:30:45.000 -> bucket_ts = 12:30:45.000 (on boundary)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this aggregator."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description."""
        pass

    @property
    @abstractmethod
    def required_columns(self) -> List[str]:
        """List of required input columns."""
        pass

    @property
    @abstractmethod
    def output_fields(self) -> List[AggregatedField]:
        """List of output field metadata."""
        pass

    @abstractmethod
    def get_expressions(self) -> List[pl.Expr]:
        """Return Polars expressions for aggregation."""
        pass

    @staticmethod
    def _ceiling_to_window(ts_col: str = "timestamp", window: str = "1s") -> pl.Expr:
        """
        Ceiling timestamp to next window boundary.

        Examples (window="1s"):
            12:30:45.000000 -> 12:30:45.000000 (already on boundary)
            12:30:45.000001 -> 12:30:46.000000 (round up)
            12:30:45.999999 -> 12:30:46.000000 (round up)

        Args:
            ts_col: Timestamp column name
            window: Window size (e.g., "1s", "5s", "1m")

        Returns:
            Polars expression for ceiling timestamp
        """
        ts = pl.col(ts_col)
        truncated = ts.dt.truncate(window)

        # Parse window to get duration
        import re
        match = re.match(r'^(\d+)([smhd])$', window.lower())
        if not match:
            raise ValueError(f"Invalid window format: {window}")

        value = int(match.group(1))
        unit = match.group(2)

        unit_map = {
            's': {'seconds': value},
            'm': {'minutes': value},
            'h': {'hours': value},
            'd': {'days': value},
        }

        return (
            pl.when(ts == truncated)
            .then(truncated)
            .otherwise(truncated + pl.duration(**unit_map[unit]))
            .alias("bucket_ts")
        )

    def validate_input(self, df: pl.DataFrame) -> None:
        """Validate input DataFrame has required columns."""
        missing = set(self.required_columns) - set(df.columns)
        if missing:
            raise ValueError(
                f"Aggregator '{self.name}' requires columns {self.required_columns}. "
                f"Missing: {missing}"
            )

        if "instrument" not in df.columns:
            raise ValueError(f"Aggregator '{self.name}' requires 'instrument' column.")

        if "timestamp" not in df.columns and "event_ts" not in df.columns:
            raise ValueError(f"Aggregator '{self.name}' requires 'timestamp' or 'event_ts' column.")

    def aggregate(
        self,
        df: pl.DataFrame,
        window: str = "1s",
        ts_col: str = "timestamp"
    ) -> pl.DataFrame:
        """
        Aggregate tick data to specified time window.

        Args:
            df: Input DataFrame with tick-level data
            window: Aggregation window (e.g., "1s", "5s", "1m")
            ts_col: Timestamp column name

        Returns:
            DataFrame with columns: instrument, bucket_ts, [output_fields...]

        Input Shape:  (variable, N, input_cols)
        Output Shape: (T, N, output_cols) where T = number of time buckets

        Example:
            >>> raw_data = pl.DataFrame({
            ...     "timestamp": [...],
            ...     "instrument": ["BTC", "BTC", "ETH", ...],
            ...     "bid_price_0": [50000.0, 50001.0, 3000.0, ...],
            ...     ...
            ... })
            >>> agg = OrderbookAggregator()
            >>> result = agg.aggregate(raw_data, window="1s")
        """
        self.validate_input(df)

        # Use event_ts if timestamp not present
        actual_ts_col = ts_col if ts_col in df.columns else "event_ts"

        # Add bucket column (ceiling to next window boundary)
        df_with_bucket = df.with_columns(
            self._ceiling_to_window(actual_ts_col, window)
        )

        # Group by instrument and bucket, apply aggregation expressions
        result = (
            df_with_bucket
            .group_by(["instrument", "bucket_ts"])
            .agg(self.get_expressions())
            .sort(["instrument", "bucket_ts"])
        )

        return result


# =============================================================================
# ORDERBOOK AGGREGATOR
# =============================================================================

class OrderbookAggregator(BaseAggregator):
    """
    Aggregator for L2 orderbook data.

    Aggregates raw orderbook snapshots into per-second summaries.
    Uses LAST value in each bucket (most recent state).

    Input Data Format:
        - timestamp: datetime64[us] - event timestamp
        - instrument: str - ticker symbol (e.g., "BTC", "ETH")
        - bid_XX_price: float64 - bid price at level XX (01-10)
        - ask_XX_price: float64 - ask price at level XX (01-10)
        - bid_XX_qty: float64 - bid quantity at level XX (01-10)
        - ask_XX_qty: float64 - ask quantity at level XX (01-10)

    Output Fields (per level):
        - bid_XX_price: Last bid price at level XX
        - ask_XX_price: Last ask price at level XX
        - bid_XX_qty: Last bid quantity at level XX
        - ask_XX_qty: Last ask quantity at level XX

    Why LAST value?
        The orderbook is a snapshot, not a flow. The most recent state
        at the end of the window is what's relevant for prediction.

    Shape:
        Input:  (variable, N, 4 * num_levels + 2)  # variable tick count
        Output: (T, N, 4 * num_levels)              # T seconds

    Example:
        >>> agg = OrderbookAggregator(num_levels=5)
        >>> result = agg.aggregate(raw_orderbook, window="1s")
        >>> print(result.columns)
        ['instrument', 'bucket_ts', 'bid_01_price', 'ask_01_price',
         'bid_01_qty', 'ask_01_qty', 'bid_02_price', ...]
    """

    def __init__(self, num_levels: int = 5):
        """
        Initialize OrderbookAggregator.

        Args:
            num_levels: Number of orderbook levels to aggregate (1-25)
        """
        if not 1 <= num_levels <= 25:
            raise ValueError("num_levels must be between 1 and 25")
        self._num_levels = num_levels

    @property
    def name(self) -> str:
        return f"orderbook_l{self._num_levels}"

    @property
    def description(self) -> str:
        return f"L2 orderbook aggregator for top {self._num_levels} levels"

    @property
    def required_columns(self) -> List[str]:
        cols = ["instrument"]
        for i in range(1, self._num_levels + 1):
            level = f"{i:02d}"
            cols.extend([
                f"bid_{level}_price", f"ask_{level}_price",
                f"bid_{level}_qty", f"ask_{level}_qty"
            ])
        return cols

    @property
    def output_fields(self) -> List[AggregatedField]:
        fields = []
        for i in range(1, self._num_levels + 1):
            level = f"{i:02d}"
            fields.extend([
                AggregatedField(f"bid_{level}_price", pl.Float64,
                               f"Last bid price at level {i}", "USD", ">= 0"),
                AggregatedField(f"ask_{level}_price", pl.Float64,
                               f"Last ask price at level {i}", "USD", ">= 0"),
                AggregatedField(f"bid_{level}_qty", pl.Float64,
                               f"Last bid quantity at level {i}", "contracts", ">= 0"),
                AggregatedField(f"ask_{level}_qty", pl.Float64,
                               f"Last ask quantity at level {i}", "contracts", ">= 0"),
            ])
        return fields

    def get_expressions(self) -> List[pl.Expr]:
        exprs = []
        for i in range(1, self._num_levels + 1):
            level = f"{i:02d}"
            exprs.extend([
                pl.col(f"bid_{level}_price").last().alias(f"bid_{level}_price"),
                pl.col(f"ask_{level}_price").last().alias(f"ask_{level}_price"),
                pl.col(f"bid_{level}_qty").last().alias(f"bid_{level}_qty"),
                pl.col(f"ask_{level}_qty").last().alias(f"ask_{level}_qty"),
            ])
        return exprs


# =============================================================================
# TRADE AGGREGATOR
# =============================================================================

class TradeAggregator(BaseAggregator):
    """
    Aggregator for trade data split by buy/sell side.

    Aggregates raw trades into per-second summaries with separate
    statistics for buy-initiated and sell-initiated trades.

    Input Data Format:
        - timestamp: datetime64[us] - trade timestamp
        - instrument: str - ticker symbol
        - price: float64 - trade price
        - quantity: float64 - trade quantity
        - side: int (1=buy, 0=sell) - trade initiator side

    Output Fields:
        Buy-side aggregates:
            - trades_buy_volume: Total buy quantity in window
            - trades_buy_vwap: Volume-weighted average buy price
            - trades_buy_count: Number of buy trades

        Sell-side aggregates:
            - trades_sell_volume: Total sell quantity in window
            - trades_sell_vwap: Volume-weighted average sell price
            - trades_sell_count: Number of sell trades

        Combined:
            - trades_volume: Total volume (buy + sell)

    VWAP Calculation:
        VWAP = sum(price * quantity) / sum(quantity)

        This gives higher weight to larger trades, reflecting the
        true average execution price.

    Shape:
        Input:  (variable, N, 5)  # variable trade count
        Output: (T, N, 7)         # T seconds, 7 output fields

    Example:
        >>> agg = TradeAggregator()
        >>> result = agg.aggregate(raw_trades, window="1s")
        >>> print(result.columns)
        ['instrument', 'bucket_ts', 'trades_buy_volume', 'trades_buy_vwap',
         'trades_buy_count', 'trades_sell_volume', 'trades_sell_vwap',
         'trades_sell_count', 'trades_volume']
    """

    @property
    def name(self) -> str:
        return "trades"

    @property
    def description(self) -> str:
        return "Trade aggregator with buy/sell split and VWAP"

    @property
    def required_columns(self) -> List[str]:
        return ["instrument", "price", "quantity", "side"]

    @property
    def output_fields(self) -> List[AggregatedField]:
        return [
            AggregatedField("trades_buy_volume", pl.Float64,
                           "Total buy quantity", "contracts", ">= 0"),
            AggregatedField("trades_buy_vwap", pl.Float64,
                           "Volume-weighted average buy price", "USD", ">= 0"),
            AggregatedField("trades_buy_count", pl.UInt32,
                           "Number of buy trades", "count", ">= 0"),
            AggregatedField("trades_sell_volume", pl.Float64,
                           "Total sell quantity", "contracts", ">= 0"),
            AggregatedField("trades_sell_vwap", pl.Float64,
                           "Volume-weighted average sell price", "USD", ">= 0"),
            AggregatedField("trades_sell_count", pl.UInt32,
                           "Number of sell trades", "count", ">= 0"),
            AggregatedField("trades_volume", pl.Float64,
                           "Total volume (buy + sell)", "contracts", ">= 0"),
        ]

    def get_expressions(self) -> List[pl.Expr]:
        is_buy = pl.col("side") == 1
        is_sell = pl.col("side") == 0

        buy_qty = pl.col("quantity").filter(is_buy)
        sell_qty = pl.col("quantity").filter(is_sell)
        buy_pq = (pl.col("price") * pl.col("quantity")).filter(is_buy)
        sell_pq = (pl.col("price") * pl.col("quantity")).filter(is_sell)

        return [
            buy_qty.sum().fill_null(0).alias("trades_buy_volume"),
            (buy_pq.sum() / (buy_qty.sum() + EPSILON)).fill_null(0).alias("trades_buy_vwap"),
            is_buy.sum().cast(pl.UInt32).alias("trades_buy_count"),
            sell_qty.sum().fill_null(0).alias("trades_sell_volume"),
            (sell_pq.sum() / (sell_qty.sum() + EPSILON)).fill_null(0).alias("trades_sell_vwap"),
            is_sell.sum().cast(pl.UInt32).alias("trades_sell_count"),
            pl.col("quantity").sum().fill_null(0).alias("trades_volume"),
        ]


# =============================================================================
# MARK PRICE AGGREGATOR
# =============================================================================

class MarkPriceAggregator(BaseAggregator):
    """
    Aggregator for mark price data.

    Mark price is the exchange's fair price estimate, used for:
        - Liquidation calculations
        - Funding rate calculations
        - Position valuation

    We use mark price as a mid-price proxy (mpp) because:
        1. It's less noisy than raw mid-price
        2. It's manipulation-resistant
        3. It's what the exchange uses for liquidations

    Input Data Format:
        - timestamp: datetime64[us] - update timestamp
        - instrument: str - ticker symbol
        - mark_price: float64 - mark price value

    Output Fields:
        - mpp: Last mark price in window (mid-price proxy)
        - mpp_open: First mark price in window
        - mpp_high: Maximum mark price in window
        - mpp_low: Minimum mark price in window

    Why LAST value for mpp?
        Like orderbook, mark price is a state, not a flow.
        The last value is the current state.

    Shape:
        Input:  (variable, N, 3)  # variable update count
        Output: (T, N, 4)         # T seconds, 4 output fields

    Example:
        >>> agg = MarkPriceAggregator()
        >>> result = agg.aggregate(raw_mark_price, window="1s")
        >>> # Use mpp for lagged_return_predictor calculations
        >>> returns = (mpp[t] - mpp[t-1]) / mpp[t-1]
    """

    @property
    def name(self) -> str:
        return "mark_price"

    @property
    def description(self) -> str:
        return "Mark price aggregator (mid-price proxy)"

    @property
    def required_columns(self) -> List[str]:
        return ["instrument", "mark_price"]

    @property
    def output_fields(self) -> List[AggregatedField]:
        return [
            AggregatedField("mpp", pl.Float64,
                           "Last mark price (mid-price proxy)", "USD", ">= 0"),
            AggregatedField("mpp_open", pl.Float64,
                           "First mark price in window", "USD", ">= 0"),
            AggregatedField("mpp_high", pl.Float64,
                           "Maximum mark price in window", "USD", ">= 0"),
            AggregatedField("mpp_low", pl.Float64,
                           "Minimum mark price in window", "USD", ">= 0"),
        ]

    def get_expressions(self) -> List[pl.Expr]:
        mp = pl.col("mark_price")
        return [
            mp.last().alias("mpp"),
            mp.first().alias("mpp_open"),
            mp.max().alias("mpp_high"),
            mp.min().alias("mpp_low"),
        ]


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def aggregate_all(
    orderbook_df: pl.DataFrame,
    trades_df: pl.DataFrame,
    mark_price_df: pl.DataFrame,
    window: str = "1s",
    num_levels: int = 5
) -> pl.DataFrame:
    """
    Aggregate all data sources and join into a single DataFrame.

    This is a convenience function that:
        1. Aggregates orderbook data
        2. Aggregates trade data
        3. Aggregates mark price data
        4. Joins all results on (instrument, bucket_ts)

    Args:
        orderbook_df: Raw orderbook data
        trades_df: Raw trade data
        mark_price_df: Raw mark price data
        window: Aggregation window (default "1s")
        num_levels: Number of orderbook levels (default 5)

    Returns:
        Combined DataFrame with all aggregated fields

    Shape:
        Output: (T, N, orderbook_cols + trade_cols + mark_price_cols)

    Example:
        >>> combined = aggregate_all(ob_df, trades_df, mp_df, window="1s")
        >>> # Now you can compute features using the combined data
        >>> skew = (combined["bid_01_qty"] - combined["ask_01_qty"]) / \\
        ...        (combined["bid_01_qty"] + combined["ask_01_qty"])
    """
    # Initialize aggregators
    ob_agg = OrderbookAggregator(num_levels=num_levels)
    trade_agg = TradeAggregator()
    mp_agg = MarkPriceAggregator()

    # Aggregate each source
    ob_result = ob_agg.aggregate(orderbook_df, window=window)
    trade_result = trade_agg.aggregate(trades_df, window=window)
    mp_result = mp_agg.aggregate(mark_price_df, window=window)

    # Join on (instrument, bucket_ts)
    # Use coalesce=True to merge join columns and avoid duplicates
    combined = (
        ob_result
        .join(trade_result, on=["instrument", "bucket_ts"], how="outer", coalesce=True)
        .join(mp_result, on=["instrument", "bucket_ts"], how="outer", coalesce=True)
        .sort(["instrument", "bucket_ts"])
    )

    return combined


# =============================================================================
# AGGREGATOR REGISTRY
# =============================================================================

AGGREGATORS = {
    "orderbook": OrderbookAggregator,
    "trades": TradeAggregator,
    "mark_price": MarkPriceAggregator,
}

__all__ = [
    "BaseAggregator",
    "AggregatedField",
    "OrderbookAggregator",
    "TradeAggregator",
    "MarkPriceAggregator",
    "aggregate_all",
    "AGGREGATORS",
    "EPSILON",
]
