"""
Model: Online SGD Batched Linear Regressor
==========================================

Reference implementation demonstrating the BaseModel interface.

This is a mini-batch SGD linear regressor (Training Paradigm B) designed for
walk-forward training on financial time-series data.

Walk-Forward Usage:
    predictions = model.predict(features)
    result = model.train(features, targets)

Features:
    - Mini-batch updates (accumulate samples, update when batch is full)
    - Optional L2 regularization
    - Optional bias term
    - Complete state management for checkpointing

Mathematical Details:
    Prediction:
        y_hat = X @ weights + bias

    SGD Update (when batch is full):
        gradient = (1/B) * X^T @ errors
        weights = weights - eta * (gradient + l2_lambda * weights)
        bias = bias - eta * (1/B) * sum(errors)

================================================================================
"""

import numpy as np
import polars as pl
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Any


# =============================================================================
# BASE MODEL (Abstract)
# =============================================================================

class BaseModel(ABC):
    """
    Abstract base class for walk-forward prediction models.

    All models must implement:
        - train(): Process training data and update model parameters
        - predict(): Generate predictions using current parameters
        - reset(): Reset model to initial state
        - get_state(): Export model state as dict
        - set_state(): Import model state from dict
        - save(): Persist model to file
        - load(): Restore model from file

    Attributes:
        feature_names (List[str]): Ordered list of feature column names
        step_count (int): Number of parameter updates performed (0 = untrained)
    """

    def __init__(self, feature_names: List[str], **kwargs):
        """
        Initialize the model.

        Args:
            feature_names: Ordered list of feature column names this model expects.
                          Features will be extracted in this exact order.
            **kwargs: Model-specific hyperparameters
        """
        self.feature_names = feature_names
        self._step_count = 0

    @property
    def step_count(self) -> int:
        """Number of parameter updates performed. 0 means model has initial parameters."""
        return self._step_count

    @abstractmethod
    def train(self, features: pl.DataFrame, targets: pl.DataFrame) -> Dict[str, int]:
        """
        Process training data and optionally update model parameters.

        Args:
            features: DataFrame with columns [timestamp, instrument, *feature_names]
            targets: DataFrame with columns [timestamp, instrument, target]

        Returns:
            Dict with EXACTLY these keys:
                'samples_added': int - Number of valid samples processed
                'updates': int - Number of parameter updates performed
                'dropped': int - Number of invalid samples skipped (NaN/Inf)

        Raises:
            ValueError: If required columns missing or row count mismatch
        """
        pass

    @abstractmethod
    def predict(self, features: pl.DataFrame) -> pl.DataFrame:
        """
        Generate predictions using current parameters.

        Args:
            features: DataFrame with columns [timestamp, instrument, *feature_names]

        Returns:
            DataFrame with columns [timestamp, instrument, prediction]
            - timestamp: MUST be identical to input (same values, same order)
            - instrument: MUST be identical to input (same values, same order)
            - prediction: float64 predictions

        Raises:
            ValueError: If required feature columns missing
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset model to initial state (clear all learned parameters, buffers, step_count)."""
        pass

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """Export ALL state needed to perfectly restore the model."""
        pass

    @abstractmethod
    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore model state. After set_state(get_state()), model behaves identically."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Save model state to file (create parent directories if needed)."""
        pass

    @abstractmethod
    def load(self, path: str) -> "BaseModel":
        """Load model state from file. Returns self for chaining."""
        pass


# =============================================================================
# ONLINE SGD BATCHED LINEAR REGRESSOR (Reference Implementation)
# =============================================================================

class OnlineSGDBatchedLinearRegressor(BaseModel):
    """
    Online linear regressor with mini-batch SGD for walk-forward training.

    Training Paradigm: B (Mini-Batch Updates)

    This model accumulates samples in an internal buffer and performs an SGD
    update when the buffer is full (reaches batch_size). This allows efficient
    mini-batch training in an online/streaming context.

    Args:
        feature_names: List of feature column names (determines input dimension)
        eta: Learning rate (default: 1e-3)
        batch_size: Mini-batch size for SGD updates (default: 256)
        use_bias: Whether to include a bias term (default: True)
        use_l2: Whether to use L2 regularization (default: False)
        l2_lambda: L2 regularization strength (default: 0.0)

    Example:
        >>> model = OnlineSGDBatchedLinearRegressor(
        ...     feature_names=["feat_1", "feat_2", "feat_3"],
        ...     eta=0.001,
        ...     batch_size=64
        ... )
        >>> # Walk-forward training loop
        >>> for features_batch, targets_batch in data_stream:
        ...     predictions = model.predict(features_batch)
        ...     result = model.train(features_batch, targets_batch)
    """

    def __init__(
        self,
        feature_names: List[str],
        eta: float = 1e-3,
        batch_size: int = 256,
        use_bias: bool = True,
        use_l2: bool = False,
        l2_lambda: float = 0.0,
        **kwargs
    ):
        # Validate inputs
        if len(feature_names) < 1:
            raise ValueError("feature_names must have at least 1 feature")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if eta <= 0:
            raise ValueError("eta must be > 0")

        # Initialize base class
        super().__init__(feature_names, **kwargs)

        # Store hyperparameters
        self._d = len(feature_names)
        self._batch_size = batch_size
        self._eta = eta
        self._use_bias = use_bias
        self._use_l2 = use_l2
        self._l2_lambda = l2_lambda

        # Model parameters
        self._weights = np.zeros(self._d, dtype=np.float64)
        self._bias = 0.0

        # Mini-batch buffer (Paradigm B)
        self._X_buf = np.zeros((batch_size, self._d), dtype=np.float64)
        self._y_buf = np.zeros(batch_size, dtype=np.float64)
        self._buf_pos = 0

        # Gradient scratch space (not saved in state)
        self._grad = np.zeros(self._d, dtype=np.float64)

        # Diagnostics
        self._dropped_samples = 0
        self._sum_loss = 0.0
        self._sum_abs_err = 0.0

    # =========================================================================
    # Properties (read-only access to internal state)
    # =========================================================================

    @property
    def weights(self) -> np.ndarray:
        """Current model weights (read-only copy)."""
        return self._weights.copy()

    @property
    def bias(self) -> float:
        """Current bias term."""
        return self._bias

    @property
    def d(self) -> int:
        """Feature dimension."""
        return self._d

    @property
    def batch_size(self) -> int:
        """Mini-batch size."""
        return self._batch_size

    @property
    def eta(self) -> float:
        """Learning rate."""
        return self._eta

    # =========================================================================
    # Input Validation
    # =========================================================================

    def _validate_features(self, features: pl.DataFrame) -> None:
        """Validate that required feature columns exist."""
        missing = set(self.feature_names) - set(features.columns)
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

    # =========================================================================
    # Core Methods (BaseModel Interface)
    # =========================================================================

    def predict(self, features: pl.DataFrame) -> pl.DataFrame:
        """
        Generate predictions using current weights.

        Formula:
            y_hat = X @ weights + bias

        Args:
            features: DataFrame with columns [timestamp, instrument, *feature_names]

        Returns:
            DataFrame with columns [timestamp, instrument, prediction]
            - timestamp: Identical to input (preserved exactly)
            - instrument: Identical to input (preserved exactly)
            - prediction: Model predictions (float64)

        Raises:
            ValueError: If required feature columns are missing
        """
        self._validate_features(features)

        # Extract features as numpy array in correct order
        X = features.select(self.feature_names).to_numpy().astype(np.float64)

        # Compute predictions
        pred = X @ self._weights
        if self._use_bias:
            pred += self._bias

        # Return DataFrame preserving timestamp and instrument EXACTLY
        return features.select([
            pl.col("timestamp"),
            pl.col("instrument"),
        ]).with_columns(
            pl.Series("prediction", pred)
        )

    def train(self, features: pl.DataFrame, targets: pl.DataFrame) -> Dict[str, int]:
        """
        Train on a batch of samples (Paradigm B: Mini-Batch Updates).

        Samples are accumulated in an internal buffer. When the buffer is full
        (reaches batch_size), an SGD update is performed.

        Args:
            features: DataFrame with columns [timestamp, instrument, *feature_names]
            targets: DataFrame with columns [timestamp, instrument, target]

        Returns:
            Dict with:
                'samples_added': Number of valid samples added to buffer
                'updates': Number of SGD weight updates performed
                'dropped': Number of invalid samples skipped (NaN/Inf)

        Raises:
            ValueError: If required feature columns are missing
            ValueError: If features and targets have mismatched row counts
        """
        self._validate_features(features)

        # Validate row counts match
        if features.shape[0] != targets.shape[0]:
            raise ValueError(
                f"Features and targets row count mismatch: "
                f"{features.shape[0]} vs {targets.shape[0]}"
            )

        # Extract data as numpy arrays
        X = features.select(self.feature_names).to_numpy().astype(np.float64)
        y = targets.select("target").to_numpy().ravel().astype(np.float64)

        # Process samples
        n_samples = X.shape[0]
        samples_added = 0
        updates = 0
        dropped = 0

        for i in range(n_samples):
            xi = X[i]
            yi = y[i]

            # Skip invalid samples (NaN/Inf)
            if not np.isfinite(yi) or not np.all(np.isfinite(xi)):
                dropped += 1
                continue

            # Add to buffer
            self._X_buf[self._buf_pos] = xi
            self._y_buf[self._buf_pos] = yi
            self._buf_pos += 1
            samples_added += 1

            # Update when buffer is full (Paradigm B)
            if self._buf_pos >= self._batch_size:
                self._apply_minibatch_update()
                updates += 1

        self._dropped_samples += dropped

        return {
            'samples_added': samples_added,
            'updates': updates,
            'dropped': dropped,
        }

    def _apply_minibatch_update(self) -> None:
        """
        Apply mini-batch SGD update.

        Called internally when the buffer is full.

        SGD Update Rule:
            gradient = (1/B) * X^T @ errors
            weights = weights - eta * (gradient + l2_lambda * weights)
            bias = bias - eta * (1/B) * sum(errors)
        """
        B = self._buf_pos
        if B == 0:
            return

        inv_B = 1.0 / B

        # Compute predictions for batch
        y_hat = self._X_buf[:B] @ self._weights
        if self._use_bias:
            y_hat += self._bias

        # Compute errors
        errors = y_hat - self._y_buf[:B]

        # Accumulate loss for diagnostics
        se = np.sum(errors ** 2)
        ae = np.sum(np.abs(errors))
        self._sum_loss += se * inv_B
        self._sum_abs_err += ae * inv_B

        # Compute gradients
        self._grad[:] = (self._X_buf[:B].T @ errors) * inv_B

        # Apply L2 regularization if enabled
        if self._use_l2:
            self._weights -= self._eta * (self._grad + self._l2_lambda * self._weights)
        else:
            self._weights -= self._eta * self._grad

        # Update bias
        if self._use_bias:
            bias_grad = np.sum(errors) * inv_B
            self._bias -= self._eta * bias_grad

        # Reset buffer and increment step count
        self._buf_pos = 0
        self._step_count += 1

    def reset(self) -> None:
        """
        Reset model to initial state.

        Clears weights, bias, buffer, step_count, and all diagnostics.
        """
        self._weights[:] = 0.0
        self._bias = 0.0
        self._buf_pos = 0
        self._step_count = 0
        self._dropped_samples = 0
        self._sum_loss = 0.0
        self._sum_abs_err = 0.0

    # =========================================================================
    # State Management
    # =========================================================================

    def get_state(self) -> Dict[str, Any]:
        """
        Export complete model state as a dictionary.

        Returns:
            Dict containing ALL state needed to restore the model:
                - feature_names, step_count
                - weights, bias
                - hyperparameters (eta, batch_size, use_bias, use_l2, l2_lambda)
                - buffer state (position AND contents)
                - diagnostics
        """
        return {
            # Base attributes
            'feature_names': self.feature_names.copy(),
            'step_count': self._step_count,
            # Model parameters
            'weights': self._weights.copy(),
            'bias': float(self._bias),
            # Hyperparameters
            'd': self._d,
            'eta': float(self._eta),
            'batch_size': self._batch_size,
            'use_bias': self._use_bias,
            'use_l2': self._use_l2,
            'l2_lambda': float(self._l2_lambda),
            # Buffer state - save CONTENTS not just position
            'buffer_position': self._buf_pos,
            'X_buffer': self._X_buf.copy(),
            'y_buffer': self._y_buf.copy(),
            # Diagnostics
            'dropped_samples': self._dropped_samples,
            'sum_loss': float(self._sum_loss),
            'sum_abs_err': float(self._sum_abs_err),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """
        Restore model state from a dictionary.

        Args:
            state: Dict previously returned by get_state()
        """
        # Base attributes
        self.feature_names = state['feature_names'].copy()
        self._step_count = state['step_count']
        # Model parameters
        self._weights = state['weights'].copy()
        self._bias = state['bias']
        # Hyperparameters
        self._d = state['d']
        self._eta = state['eta']
        self._batch_size = state['batch_size']
        self._use_bias = state['use_bias']
        self._use_l2 = state['use_l2']
        self._l2_lambda = state['l2_lambda']
        # Buffer state - restore CONTENTS
        self._buf_pos = state['buffer_position']
        self._X_buf = state['X_buffer'].copy()
        self._y_buf = state['y_buffer'].copy()
        # Gradient scratch (reinitialize, not saved)
        self._grad = np.zeros(self._d, dtype=np.float64)
        # Diagnostics
        self._dropped_samples = state['dropped_samples']
        self._sum_loss = state['sum_loss']
        self._sum_abs_err = state['sum_abs_err']

    def save(self, path: str) -> None:
        """
        Save model state to file.

        Args:
            path: File path to save model (e.g., "models/my_model.pkl")
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.get_state(), f)

    def load(self, path: str) -> "OnlineSGDBatchedLinearRegressor":
        """
        Load model state from file.

        Args:
            path: File path to load model from

        Returns:
            self: The loaded model instance for method chaining
        """
        with open(path, 'rb') as f:
            state = pickle.load(f)
        self.set_state(state)
        return self

    # =========================================================================
    # Model-Specific Methods (Not part of BaseModel interface)
    # =========================================================================

    def set_eta(self, eta: float) -> None:
        """
        Set learning rate.

        Args:
            eta: New learning rate (must be > 0)
        """
        if eta <= 0:
            raise ValueError("eta must be > 0")
        self._eta = eta

    def set_l2(self, use_l2: bool, l2_lambda: float = 0.0) -> None:
        """
        Set L2 regularization parameters.

        Args:
            use_l2: Whether to use L2 regularization
            l2_lambda: L2 regularization strength
        """
        self._use_l2 = use_l2
        self._l2_lambda = l2_lambda

    # =========================================================================
    # Metrics (Static Methods)
    # =========================================================================

    @staticmethod
    def mse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute Mean Squared Error.

        Args:
            y_true: Actual values
            y_pred: Predicted values

        Returns:
            MSE value
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have same shape")
        if len(y_true) == 0:
            return float('nan')
        return float(np.mean((y_true - y_pred) ** 2))

    @staticmethod
    def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute R-squared (coefficient of determination).

        Args:
            y_true: Actual values
            y_pred: Predicted values

        Returns:
            R2 value (1.0 = perfect, 0.0 = baseline, negative = worse than baseline)
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have same shape")
        if len(y_true) == 0:
            return float('nan')

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

        if ss_tot < 1e-10:
            return 1.0 if ss_res < 1e-10 else 0.0

        return float(1.0 - ss_res / ss_tot)


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    "BaseModel",
    "OnlineSGDBatchedLinearRegressor",
]
