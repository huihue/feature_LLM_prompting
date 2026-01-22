# MODEL GENERATION PROMPT

You are an expert machine learning engineer. Your task is to create a `model.py` file that implements a prediction model following the **exact interface specification** below.

---

## USER INPUT

**The user will provide:**
1. **Algorithm to implement** - The specific model type (e.g., "online linear regression with SGD", "ridge regression", "exponential moving average predictor", "neural network")
2. **Hyperparameters** - Any specific hyperparameters and their default values
3. **Special requirements** - Any domain-specific constraints

**Your job:** Implement that algorithm while strictly following the interface specification below. The interface is **FIXED** - your implementation details are **FLEXIBLE**.

---

## CONTEXT: WALK-FORWARD TRAINING

This model is designed for **walk-forward training** on financial time-series data:

```
┌─────────────────────────────────────────────────────────────┐
│                    WALK-FORWARD LOOP                        │
│                                                             │
│   for each time_batch in data_stream:                       │
│       1. PREDICT first (using current parameters)           │
│       2. TRAIN on same data (update for next iteration)     │
│       3. Repeat                                             │
│                                                             │
│   This ensures NO LOOKAHEAD BIAS - predictions use only     │
│   parameters learned from PAST data.                        │
└─────────────────────────────────────────────────────────────┘
```

**Multi-Instrument Note:** Data may contain multiple instruments (e.g., BTC, ETH). Models are trained **globally** across all instruments by default - a single set of parameters serves all instruments. If per-instrument models are needed, this should be specified in the special requirements.

---

## FIXED INTERFACE SPECIFICATION

### Data Format (Polars DataFrames)

| DataFrame | Columns | Description |
|-----------|---------|-------------|
| **Features** (input) | `timestamp`, `instrument`, `feature_1`, `feature_2`, ... | Feature columns in `feature_names` order |
| **Targets** (input) | `timestamp`, `instrument`, `target` | Target values aligned with features |
| **Predictions** (output) | `timestamp`, `instrument`, `prediction` | **MUST** preserve input `timestamp` and `instrument` exactly |

### Required Base Class

```python
from abc import ABC, abstractmethod
from typing import Dict, List, Any
import polars as pl


class BaseModel(ABC):
    """Abstract base class for walk-forward prediction models."""

    def __init__(self, feature_names: List[str], **kwargs):
        """
        Initialize the model.

        Args:
            feature_names: Ordered list of feature column names.
            **kwargs: Model-specific hyperparameters.
        """
        self.feature_names = feature_names
        self._step_count = 0

    @property
    def step_count(self) -> int:
        """Number of parameter updates performed. 0 = initial/untrained state."""
        return self._step_count

    @abstractmethod
    def train(self, features: pl.DataFrame, targets: pl.DataFrame) -> Dict[str, int]:
        """
        Process training data and optionally update model parameters.

        Args:
            features: DataFrame with [timestamp, instrument, *feature_names]
            targets: DataFrame with [timestamp, instrument, target]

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
            features: DataFrame with [timestamp, instrument, *feature_names]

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
```

---

## TRAINING PARADIGMS

Your model will fit into one of these paradigms. Choose based on the algorithm:

### Paradigm A: Pure Online Learning (Update Every Sample)

```python
# No buffer needed - update parameters after each sample
def train(self, features: pl.DataFrame, targets: pl.DataFrame) -> Dict[str, int]:
    self._validate_features(features)
    if features.shape[0] != targets.shape[0]:
        raise ValueError(f"Row count mismatch: {features.shape[0]} vs {targets.shape[0]}")

    X = features.select(self.feature_names).to_numpy().astype(np.float64)
    y = targets.select("target").to_numpy().ravel().astype(np.float64)

    n_samples = X.shape[0]
    samples_added = 0
    updates = 0
    dropped = 0

    for i in range(n_samples):
        xi = X[i]
        yi = y[i]

        # Skip invalid samples (NaN/Inf in features or target)
        if not np.isfinite(yi) or not np.all(np.isfinite(xi)):
            dropped += 1
            continue

        # Update parameters immediately
        self._update_parameters(xi, yi)
        self._step_count += 1
        samples_added += 1
        updates += 1

    self._dropped_samples += dropped
    return {'samples_added': samples_added, 'updates': updates, 'dropped': dropped}
```

**Examples:** Perceptron, online gradient descent, exponential moving average

### Paradigm B: Mini-Batch Updates (Buffer Until Full)

```python
# Accumulate samples in buffer, update when batch is full
def train(self, features: pl.DataFrame, targets: pl.DataFrame) -> Dict[str, int]:
    self._validate_features(features)
    if features.shape[0] != targets.shape[0]:
        raise ValueError(f"Row count mismatch: {features.shape[0]} vs {targets.shape[0]}")

    X = features.select(self.feature_names).to_numpy().astype(np.float64)
    y = targets.select("target").to_numpy().ravel().astype(np.float64)

    n_samples = X.shape[0]
    samples_added = 0
    updates = 0
    dropped = 0

    for i in range(n_samples):
        xi = X[i]
        yi = y[i]

        # Skip invalid samples (NaN/Inf in features or target)
        if not np.isfinite(yi) or not np.all(np.isfinite(xi)):
            dropped += 1
            continue

        # Add to buffer
        self._X_buf[self._buf_pos] = xi
        self._y_buf[self._buf_pos] = yi
        self._buf_pos += 1
        samples_added += 1

        # Update when buffer is full
        if self._buf_pos >= self._batch_size:
            self._apply_batch_update()
            self._buf_pos = 0  # Reset buffer position
            self._step_count += 1
            updates += 1

    self._dropped_samples += dropped
    return {'samples_added': samples_added, 'updates': updates, 'dropped': dropped}
```

**Examples:** Mini-batch SGD, batch gradient descent

### Paradigm C: Accumulate and Retrain (Periodic Full Retrain)

```python
# Store samples, periodically retrain entire model
def train(self, features: pl.DataFrame, targets: pl.DataFrame) -> Dict[str, int]:
    self._validate_features(features)
    if features.shape[0] != targets.shape[0]:
        raise ValueError(f"Row count mismatch: {features.shape[0]} vs {targets.shape[0]}")

    X = features.select(self.feature_names).to_numpy().astype(np.float64)
    y = targets.select("target").to_numpy().ravel().astype(np.float64)

    n_samples = X.shape[0]
    samples_added = 0
    updates = 0
    dropped = 0

    for i in range(n_samples):
        xi = X[i]
        yi = y[i]

        # Skip invalid samples (NaN/Inf in features or target)
        if not np.isfinite(yi) or not np.all(np.isfinite(xi)):
            dropped += 1
            continue

        # Store sample in history (with sliding window)
        self._X_history.append(xi.copy())
        self._y_history.append(yi)
        if len(self._X_history) > self._max_history:
            self._X_history.pop(0)
            self._y_history.pop(0)

        samples_added += 1
        self._samples_since_retrain += 1

    # Retrain periodically (e.g., every N samples)
    if self._samples_since_retrain >= self._retrain_interval and len(self._X_history) > 0:
        self._retrain_on_history()
        self._samples_since_retrain = 0
        self._step_count += 1
        updates = 1

    self._dropped_samples += dropped
    return {'samples_added': samples_added, 'updates': updates, 'dropped': dropped}

def _retrain_on_history(self) -> None:
    """Retrain model on accumulated history."""
    X = np.array(self._X_history)
    y = np.array(self._y_history)
    # Your model fitting logic here, e.g.:
    # self._model = DecisionTreeRegressor(max_depth=self._max_depth)
    # self._model.fit(X, y)
```

**Examples:** Decision trees, random forests, periodic batch models

---

## IMPLEMENTATION SKELETON

Generate a `model.py` with this structure:

```python
"""
Model: [Model Name from User Input]
===================================

[Brief description of the algorithm]

Training Paradigm: [A/B/C from above]

Walk-Forward Usage:
    predictions = model.predict(features)
    result = model.train(features, targets)
"""

import numpy as np
import polars as pl
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Any


# =============================================================================
# BASE MODEL (Copy exactly as specified in the Required Base Class section)
# =============================================================================

class BaseModel(ABC):
    """Abstract base class for walk-forward prediction models."""

    def __init__(self, feature_names: List[str], **kwargs):
        """
        Initialize the model.

        Args:
            feature_names: Ordered list of feature column names.
            **kwargs: Model-specific hyperparameters.
        """
        self.feature_names = feature_names
        self._step_count = 0

    @property
    def step_count(self) -> int:
        """Number of parameter updates performed. 0 = initial/untrained state."""
        return self._step_count

    @abstractmethod
    def train(self, features: pl.DataFrame, targets: pl.DataFrame) -> Dict[str, int]:
        """Process training data and optionally update model parameters."""
        pass

    @abstractmethod
    def predict(self, features: pl.DataFrame) -> pl.DataFrame:
        """Generate predictions using current parameters."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset model to initial state."""
        pass

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """Export ALL state needed to perfectly restore the model."""
        pass

    @abstractmethod
    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore model state from dict."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Save model state to file."""
        pass

    @abstractmethod
    def load(self, path: str) -> "BaseModel":
        """Load model state from file. Returns self."""
        pass


# =============================================================================
# YOUR MODEL IMPLEMENTATION
# =============================================================================

class YourModelName(BaseModel):
    """
    [Docstring explaining:
     - Algorithm and mathematical formulation
     - Hyperparameters and their effects
     - Training paradigm used]
    """

    def __init__(
        self,
        feature_names: List[str],
        # [Your hyperparameters with type hints and defaults]
        **kwargs
    ):
        super().__init__(feature_names, **kwargs)

        # Store hyperparameters
        self._d = len(feature_names)
        # [Initialize your hyperparameters]

        # Initialize model parameters
        # [Your model-specific parameters]

        # Initialize any buffers/storage (if needed)
        # [Paradigm B/C: buffer initialization]

        # Initialize diagnostics
        self._dropped_samples = 0

    # -------------------------------------------------------------------------
    # REQUIRED: Input Validation (use in both train and predict)
    # -------------------------------------------------------------------------

    def _validate_features(self, features: pl.DataFrame) -> None:
        """Validate required feature columns exist."""
        missing = set(self.feature_names) - set(features.columns)
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

    # -------------------------------------------------------------------------
    # REQUIRED: train() - Follow your chosen paradigm
    # -------------------------------------------------------------------------

    def train(self, features: pl.DataFrame, targets: pl.DataFrame) -> Dict[str, int]:
        self._validate_features(features)

        if features.shape[0] != targets.shape[0]:
            raise ValueError(
                f"Features and targets row count mismatch: "
                f"{features.shape[0]} vs {targets.shape[0]}"
            )

        # Extract data
        X = features.select(self.feature_names).to_numpy().astype(np.float64)
        y = targets.select("target").to_numpy().ravel().astype(np.float64)

        n_samples = X.shape[0]
        samples_added = 0
        updates = 0
        dropped = 0

        # [Your training logic following chosen paradigm]
        # Remember to:
        # - Skip NaN/Inf samples (increment dropped)
        # - Increment samples_added for valid samples
        # - Increment updates when parameters are updated
        # - Increment self._step_count when parameters are updated

        self._dropped_samples += dropped

        return {
            'samples_added': samples_added,
            'updates': updates,
            'dropped': dropped,
        }

    # -------------------------------------------------------------------------
    # REQUIRED: predict() - Generate predictions
    # -------------------------------------------------------------------------

    def predict(self, features: pl.DataFrame) -> pl.DataFrame:
        self._validate_features(features)

        X = features.select(self.feature_names).to_numpy().astype(np.float64)

        # Compute predictions using your model
        # For Paradigm A/B: Use model parameters (e.g., X @ self._weights + self._bias)
        # For Paradigm C: Handle untrained state explicitly:
        #   if self._model is None:
        #       predictions = np.zeros(X.shape[0])  # Default before any training
        #   else:
        #       predictions = self._model.predict(X)
        predictions = np.zeros(X.shape[0])  # TODO: Replace with your prediction logic

        # Return DataFrame preserving timestamp and instrument EXACTLY
        return features.select([
            pl.col("timestamp"),
            pl.col("instrument"),
        ]).with_columns(
            pl.Series("prediction", predictions)
        )

    # -------------------------------------------------------------------------
    # REQUIRED: reset() - Clear all state
    # -------------------------------------------------------------------------

    def reset(self) -> None:
        # [Reset all model parameters to initial values]
        # [Clear any buffers]
        self._step_count = 0
        self._dropped_samples = 0

    # -------------------------------------------------------------------------
    # REQUIRED: State Management
    # -------------------------------------------------------------------------

    def get_state(self) -> Dict[str, Any]:
        """
        Export ALL state. Include:
        - feature_names, step_count
        - All model parameters
        - All hyperparameters
        - Buffer/history contents (not just position!)
        - Diagnostics
        """
        return {
            'feature_names': self.feature_names.copy(),
            'step_count': self._step_count,
            # [All your model parameters - use .copy() for arrays]
            # [All hyperparameters]
            # [Buffer CONTENTS if using buffering]
            'dropped_samples': self._dropped_samples,
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore ALL state from dict."""
        self.feature_names = state['feature_names'].copy()
        self._step_count = state['step_count']
        # [Restore all model parameters - use .copy() for arrays]
        # [Restore all hyperparameters]
        # [Restore buffer CONTENTS if using buffering]
        self._dropped_samples = state['dropped_samples']

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.get_state(), f)

    def load(self, path: str) -> "YourModelName":
        with open(path, 'rb') as f:
            self.set_state(pickle.load(f))
        return self

    # -------------------------------------------------------------------------
    # OPTIONAL: Model-specific helper methods
    # -------------------------------------------------------------------------
    # [Add any helper methods your algorithm needs]


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = ["BaseModel", "YourModelName"]
```

---

## CRITICAL REQUIREMENTS

### 1. Return Types Are FIXED

```python
# train() MUST return exactly this structure:
{'samples_added': int, 'updates': int, 'dropped': int}

# predict() MUST return DataFrame with exactly these columns:
['timestamp', 'instrument', 'prediction']
```

### 2. Preserve Input Order in predict()

```python
# CORRECT - preserves exact input order
return features.select([
    pl.col("timestamp"),
    pl.col("instrument"),
]).with_columns(
    pl.Series("prediction", predictions)
)

# WRONG - do NOT sort, filter, or reorder
return result.sort("timestamp")  # NO!
```

### 3. Handle Invalid Samples

```python
# Always check for NaN/Inf in both features and target
if not np.isfinite(yi) or not np.all(np.isfinite(xi)):
    dropped += 1
    continue
```

### 4. State Must Be Complete

```python
# get_state() must save EVERYTHING needed to restore model exactly
# For buffers, save CONTENTS not just position:
'X_buffer': self._X_buf.copy(),  # Actual data
'y_buffer': self._y_buf.copy(),  # Actual data
'buffer_position': self._buf_pos,

# set_state() must restore EVERYTHING:
self._X_buf = state['X_buffer'].copy()
self._y_buf = state['y_buffer'].copy()
self._buf_pos = state['buffer_position']
```

### 5. Increment step_count Correctly

```python
# Increment ONLY when parameters are actually updated
self._step_count += 1  # After parameter update, not before
```

---

## EXTERNAL LIBRARY CONSIDERATIONS

When using external libraries (sklearn, PyTorch, TensorFlow, XGBoost, etc.), follow these patterns:

**⚠️ Serialization Warning:** All objects stored in `get_state()` must be pickle-serializable. Avoid storing:
- Lambda functions or closures
- File handles or open connections
- Thread/process objects
- Custom objects without `__getstate__`/`__setstate__`

### Serialization Strategy

**Option A: Re-fit on Load (Recommended for Simple Models)**

Store the training data or sufficient statistics instead of the model object:

```python
def get_state(self) -> Dict[str, Any]:
    return {
        'feature_names': self.feature_names.copy(),
        'step_count': self._step_count,
        # Store data needed to reconstruct the model
        'X_history': self._X_history.copy(),
        'y_history': self._y_history.copy(),
        'hyperparameters': {
            'max_depth': self._max_depth,
            'n_estimators': self._n_estimators,
        },
    }

def set_state(self, state: Dict[str, Any]) -> None:
    self.feature_names = state['feature_names'].copy()
    self._step_count = state['step_count']
    self._X_history = state['X_history'].copy()
    self._y_history = state['y_history'].copy()
    self._max_depth = state['hyperparameters']['max_depth']
    self._n_estimators = state['hyperparameters']['n_estimators']

    # Re-fit the model from stored data
    if len(self._X_history) > 0:
        self._model = DecisionTreeRegressor(max_depth=self._max_depth)
        self._model.fit(self._X_history, self._y_history)
```

**Option B: Library-Specific Serialization (For Complex Models)**

Use the library's native serialization within pickle:

```python
# sklearn models: pickle works directly
def get_state(self) -> Dict[str, Any]:
    return {
        'feature_names': self.feature_names.copy(),
        'step_count': self._step_count,
        'model': self._model,  # sklearn models are pickle-able
    }

# PyTorch models: save state_dict
def get_state(self) -> Dict[str, Any]:
    return {
        'feature_names': self.feature_names.copy(),
        'step_count': self._step_count,
        'model_state_dict': self._model.state_dict(),
        'optimizer_state_dict': self._optimizer.state_dict(),
        'model_config': {
            'hidden_size': self._hidden_size,
            'num_layers': self._num_layers,
        },
    }

def set_state(self, state: Dict[str, Any]) -> None:
    self.feature_names = state['feature_names'].copy()
    self._step_count = state['step_count']
    config = state['model_config']
    # Recreate model architecture
    self._model = MyNetwork(
        input_size=len(self.feature_names),
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
    )
    self._model.load_state_dict(state['model_state_dict'])
    self._optimizer = torch.optim.Adam(self._model.parameters())
    self._optimizer.load_state_dict(state['optimizer_state_dict'])
```

### Memory Management for Paradigm C

When accumulating history, implement bounds to prevent unbounded growth:

```python
def __init__(self, feature_names: List[str], max_history: int = 10000, **kwargs):
    super().__init__(feature_names, **kwargs)
    self._max_history = max_history
    self._X_history = []
    self._y_history = []

def _history_add(self, xi: np.ndarray, yi: float) -> None:
    """Add sample to history with sliding window."""
    self._X_history.append(xi.copy())
    self._y_history.append(yi)

    # Sliding window: remove oldest samples when limit exceeded
    if len(self._X_history) > self._max_history:
        self._X_history.pop(0)
        self._y_history.pop(0)

# Alternative: Use numpy arrays with circular buffer
def __init__(self, feature_names: List[str], max_history: int = 10000, **kwargs):
    super().__init__(feature_names, **kwargs)
    self._max_history = max_history
    self._d = len(feature_names)
    self._X_history = np.zeros((max_history, self._d))
    self._y_history = np.zeros(max_history)
    self._history_pos = 0
    self._history_count = 0

def _history_add(self, xi: np.ndarray, yi: float) -> None:
    """Circular buffer for history."""
    self._X_history[self._history_pos] = xi
    self._y_history[self._history_pos] = yi
    self._history_pos = (self._history_pos + 1) % self._max_history
    self._history_count = min(self._history_count + 1, self._max_history)
```

---

## VALIDATION CHECKLIST

Before finalizing, verify:

**Interface Compliance:**
- [ ] Inherits from `BaseModel`
- [ ] `__init__` calls `super().__init__(feature_names, **kwargs)`
- [ ] All 7 abstract methods implemented

**train() Method:**
- [ ] Returns `Dict[str, int]` with exactly: `samples_added`, `updates`, `dropped`
- [ ] Validates feature columns exist
- [ ] Validates row count match
- [ ] Handles NaN/Inf (counts as `dropped`)
- [ ] Increments `_step_count` only when parameters updated

**predict() Method:**
- [ ] Returns DataFrame with exactly: `timestamp`, `instrument`, `prediction`
- [ ] `timestamp` identical to input (not sorted/filtered)
- [ ] `instrument` identical to input (not sorted/filtered)
- [ ] Works when `step_count == 0` (uses initial parameters)

**State Management:**
- [ ] `get_state()` captures ALL state (parameters, hyperparams, buffers, diagnostics)
- [ ] `set_state()` restores ALL state
- [ ] Buffer CONTENTS saved (not just position)
- [ ] After `set_state(get_state())`, model behaves identically
- [ ] `reset()` clears everything including `_step_count`

**File I/O:**
- [ ] `save()` creates parent directories
- [ ] `load()` returns `self`

**External Libraries (if using sklearn, PyTorch, etc.):**
- [ ] Model can be serialized (pickle-able or using state_dict)
- [ ] All hyperparameters saved for model reconstruction
- [ ] Optimizer state saved (if applicable, e.g., PyTorch)

**Memory Management (if using Paradigm C):**
- [ ] History has bounded size (max_history parameter)
- [ ] Oldest samples removed when limit exceeded
- [ ] History contents included in get_state()/set_state()

---

## QUICK REFERENCE

| Method | Signature | Returns |
|--------|-----------|---------|
| `__init__` | `(feature_names: List[str], **kwargs)` | None |
| `train` | `(features: DataFrame, targets: DataFrame)` | `Dict[str, int]` |
| `predict` | `(features: DataFrame)` | `DataFrame` |
| `reset` | `()` | `None` |
| `get_state` | `()` | `Dict[str, Any]` |
| `set_state` | `(state: Dict)` | `None` |
| `save` | `(path: str)` | `None` |
| `load` | `(path: str)` | `self` |

| Property | Type | Description |
|----------|------|-------------|
| `feature_names` | `List[str]` | Ordered feature column names |
| `step_count` | `int` | Number of parameter updates (0 = untrained) |
