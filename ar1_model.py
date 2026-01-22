#!/usr/bin/env python3
"""
AR(1) Autoregressive Model Implementation

This script provides a complete implementation of the AR(1) model including:
- Parameter estimation (OLS and Yule-Walker methods)
- Statistical properties calculation
- Half-life of mean reversion
- Forecasting
- Visualization

Usage:
    python ar1_model.py <input_file>  # Run on data from file
    python ar1_model.py --demo        # Run with synthetic data demo

Author: Generated for educational purposes
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass
import argparse
import sys


@dataclass
class AR1Results:
    """Container for AR(1) model estimation results."""

    # Estimated parameters
    phi0: float          # Intercept (constant term)
    phi1: float          # Autoregressive coefficient
    sigma_sq: float      # Error variance

    # Derived properties
    mean: float          # Long-run mean
    variance: float      # Unconditional variance
    half_life: float     # Mean reversion half-life

    # Model diagnostics
    n_obs: int           # Number of observations
    residuals: np.ndarray  # Model residuals
    r_squared: float     # R-squared (goodness of fit)
    is_stationary: bool  # Stationarity flag

    def summary(self) -> str:
        """Generate a summary string of the results."""
        lines = [
            "=" * 60,
            "AR(1) Model Estimation Results",
            "=" * 60,
            "",
            "Model: Y_t = φ₀ + φ₁·Y_{t-1} + ε_t",
            "",
            "Estimated Parameters:",
            f"  φ₀ (intercept)     : {self.phi0:12.6f}",
            f"  φ₁ (AR coefficient): {self.phi1:12.6f}",
            f"  σ² (error variance): {self.sigma_sq:12.6f}",
            "",
            "Derived Properties:",
            f"  Long-run mean (μ)  : {self.mean:12.6f}",
            f"  Unconditional var  : {self.variance:12.6f}",
            f"  Half-life          : {self.half_life:12.6f} periods",
            "",
            "Model Diagnostics:",
            f"  Observations       : {self.n_obs}",
            f"  R-squared          : {self.r_squared:12.6f}",
            f"  Stationary         : {'Yes' if self.is_stationary else 'No'}",
            "",
            "Stationarity Condition: |φ₁| < 1",
            f"  |φ₁| = {abs(self.phi1):.6f} {'< 1 ✓' if self.is_stationary else '>= 1 ✗'}",
            "=" * 60,
        ]
        return "\n".join(lines)


class AR1Model:
    """
    AR(1) Autoregressive Model Implementation.

    The AR(1) model is defined as:
        Y_t = φ₀ + φ₁·Y_{t-1} + ε_t

    where:
        - Y_t is the value at time t
        - φ₀ is the intercept (constant)
        - φ₁ is the autoregressive coefficient
        - ε_t is white noise ~ N(0, σ²)

    For stationarity, |φ₁| < 1 is required.
    """

    def __init__(self):
        self.results: Optional[AR1Results] = None
        self.data: Optional[np.ndarray] = None

    def fit(self, data: np.ndarray, method: str = 'ols') -> AR1Results:
        """
        Fit the AR(1) model to the provided data.

        Parameters
        ----------
        data : np.ndarray
            1-D array of time series observations
        method : str
            Estimation method: 'ols' (default) or 'yule_walker'

        Returns
        -------
        AR1Results
            Dataclass containing estimation results
        """
        data = np.asarray(data).flatten()

        if len(data) < 3:
            raise ValueError("Need at least 3 observations to fit AR(1) model")

        self.data = data

        if method == 'ols':
            phi0, phi1, sigma_sq, residuals = self._fit_ols(data)
        elif method == 'yule_walker':
            phi0, phi1, sigma_sq, residuals = self._fit_yule_walker(data)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'ols' or 'yule_walker'")

        # Check stationarity
        is_stationary = abs(phi1) < 1

        # Calculate derived properties
        if is_stationary and phi1 != 1:
            mean = phi0 / (1 - phi1)
            variance = sigma_sq / (1 - phi1**2)
        else:
            mean = np.nan
            variance = np.nan

        # Calculate half-life
        half_life = self._calculate_half_life(phi1)

        # Calculate R-squared
        y = data[1:]
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        self.results = AR1Results(
            phi0=phi0,
            phi1=phi1,
            sigma_sq=sigma_sq,
            mean=mean,
            variance=variance,
            half_life=half_life,
            n_obs=len(data),
            residuals=residuals,
            r_squared=r_squared,
            is_stationary=is_stationary
        )

        return self.results

    def _fit_ols(self, data: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
        """
        Fit AR(1) using Ordinary Least Squares.

        Regresses Y_t on Y_{t-1} to estimate parameters.
        """
        # Create lagged arrays
        y = data[1:]      # Y_t (dependent variable)
        y_lag = data[:-1]  # Y_{t-1} (independent variable)

        n = len(y)

        # Add intercept column: design matrix X = [1, Y_{t-1}]
        X = np.column_stack([np.ones(n), y_lag])

        # OLS: β = (X'X)^{-1} X'y
        XtX = X.T @ X
        Xty = X.T @ y
        beta = np.linalg.solve(XtX, Xty)

        phi0 = beta[0]  # Intercept
        phi1 = beta[1]  # AR coefficient

        # Calculate residuals and error variance
        y_hat = X @ beta
        residuals = y - y_hat
        sigma_sq = np.sum(residuals**2) / (n - 2)  # Degrees of freedom adjustment

        return phi0, phi1, sigma_sq, residuals

    def _fit_yule_walker(self, data: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
        """
        Fit AR(1) using Yule-Walker equations.

        Uses the relationship: ρ₁ = φ₁
        where ρ₁ is the lag-1 autocorrelation.
        """
        n = len(data)
        mean = np.mean(data)

        # Calculate lag-1 autocorrelation
        centered = data - mean

        # Autocovariance at lag 0 and lag 1
        gamma_0 = np.sum(centered**2) / n
        gamma_1 = np.sum(centered[1:] * centered[:-1]) / n

        # Yule-Walker: φ₁ = ρ₁ = γ₁/γ₀
        phi1 = gamma_1 / gamma_0 if gamma_0 != 0 else 0

        # φ₀ = μ(1 - φ₁)
        phi0 = mean * (1 - phi1)

        # Calculate residuals
        y = data[1:]
        y_lag = data[:-1]
        y_hat = phi0 + phi1 * y_lag
        residuals = y - y_hat

        # Error variance
        sigma_sq = np.var(residuals, ddof=1)

        return phi0, phi1, sigma_sq, residuals

    @staticmethod
    def _calculate_half_life(phi1: float) -> float:
        """
        Calculate the half-life of mean reversion.

        Half-life = ln(0.5) / ln(|φ₁|)

        This is the number of periods for a deviation from the mean
        to decay to half its initial value.

        Parameters
        ----------
        phi1 : float
            Autoregressive coefficient

        Returns
        -------
        float
            Half-life in periods. Returns np.inf if |φ₁| >= 1 (non-stationary)
            or np.nan if φ₁ = 0.
        """
        abs_phi1 = abs(phi1)

        if abs_phi1 >= 1:
            # Non-stationary: infinite half-life (doesn't mean-revert)
            return np.inf
        elif abs_phi1 == 0:
            # Pure noise: half-life is undefined
            return np.nan
        else:
            # Standard formula: h = ln(0.5) / ln(|φ₁|)
            return np.log(0.5) / np.log(abs_phi1)

    def forecast(self, steps: int = 1) -> np.ndarray:
        """
        Generate h-step ahead forecasts.

        For AR(1): Ŷ_{t+h} = μ + φ₁^h·(Y_t - μ)

        Parameters
        ----------
        steps : int
            Number of steps ahead to forecast

        Returns
        -------
        np.ndarray
            Array of forecasted values
        """
        if self.results is None or self.data is None:
            raise RuntimeError("Model must be fit before forecasting")

        forecasts = np.zeros(steps)
        last_obs = self.data[-1]
        mu = self.results.mean
        phi1 = self.results.phi1

        for h in range(1, steps + 1):
            if self.results.is_stationary:
                # Mean-reverting forecast
                forecasts[h-1] = mu + (phi1 ** h) * (last_obs - mu)
            else:
                # Non-stationary: iterative forecast
                if h == 1:
                    forecasts[0] = self.results.phi0 + phi1 * last_obs
                else:
                    forecasts[h-1] = self.results.phi0 + phi1 * forecasts[h-2]

        return forecasts

    def get_autocorrelation(self, max_lag: int = 10) -> np.ndarray:
        """
        Calculate theoretical ACF for fitted AR(1) model.

        For AR(1): ρ_k = φ₁^k

        Parameters
        ----------
        max_lag : int
            Maximum lag to compute

        Returns
        -------
        np.ndarray
            Autocorrelation values for lags 0 to max_lag
        """
        if self.results is None:
            raise RuntimeError("Model must be fit first")

        phi1 = self.results.phi1
        return np.array([phi1 ** k for k in range(max_lag + 1)])

    def simulate(self, n: int, seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate data from the fitted AR(1) model.

        Parameters
        ----------
        n : int
            Number of observations to simulate
        seed : int, optional
            Random seed for reproducibility

        Returns
        -------
        np.ndarray
            Simulated time series
        """
        if self.results is None:
            raise RuntimeError("Model must be fit first")

        if seed is not None:
            np.random.seed(seed)

        phi0 = self.results.phi0
        phi1 = self.results.phi1
        sigma = np.sqrt(self.results.sigma_sq)

        # Initialize with the mean
        y = np.zeros(n)
        if self.results.is_stationary:
            y[0] = self.results.mean
        else:
            y[0] = 0

        # Generate series
        for t in range(1, n):
            epsilon = np.random.normal(0, sigma)
            y[t] = phi0 + phi1 * y[t-1] + epsilon

        return y


def calculate_half_life_from_regression(data: np.ndarray) -> Dict[str, float]:
    """
    Calculate half-life using the differenced regression method.

    This is an alternative approach that regresses ΔY_t on Y_{t-1}:
        ΔY_t = λ·Y_{t-1} + ε_t

    Half-life = -ln(2) / λ

    This method is commonly used in mean-reversion trading strategies.

    Parameters
    ----------
    data : np.ndarray
        Time series data

    Returns
    -------
    dict
        Dictionary with 'lambda', 'half_life', and 'is_mean_reverting'
    """
    data = np.asarray(data).flatten()

    # ΔY_t = Y_t - Y_{t-1}
    delta_y = np.diff(data)
    y_lag = data[:-1]

    # Simple OLS: ΔY = λ·Y_{t-1}
    # β = Σ(xy) / Σ(x²)
    lambda_coef = np.sum(delta_y * y_lag) / np.sum(y_lag ** 2)

    # Mean reversion requires λ < 0
    is_mean_reverting = lambda_coef < 0

    if is_mean_reverting:
        half_life = -np.log(2) / lambda_coef
    else:
        half_life = np.inf

    return {
        'lambda': lambda_coef,
        'half_life': half_life,
        'is_mean_reverting': is_mean_reverting
    }


def generate_ar1_data(n: int, phi0: float, phi1: float, sigma: float,
                      seed: Optional[int] = None) -> np.ndarray:
    """
    Generate synthetic AR(1) data.

    Parameters
    ----------
    n : int
        Number of observations
    phi0 : float
        Intercept
    phi1 : float
        AR coefficient
    sigma : float
        Standard deviation of errors
    seed : int, optional
        Random seed

    Returns
    -------
    np.ndarray
        Generated time series
    """
    if seed is not None:
        np.random.seed(seed)

    y = np.zeros(n)

    # Initialize at unconditional mean if stationary
    if abs(phi1) < 1:
        y[0] = phi0 / (1 - phi1)

    for t in range(1, n):
        epsilon = np.random.normal(0, sigma)
        y[t] = phi0 + phi1 * y[t-1] + epsilon

    return y


def load_data(filepath: str) -> np.ndarray:
    """
    Load time series data from a file.

    Supports CSV, TXT (one value per line), and NPY formats.

    Parameters
    ----------
    filepath : str
        Path to the data file

    Returns
    -------
    np.ndarray
        Loaded data as 1-D array
    """
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
        # Use the first numeric column
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                return df[col].dropna().values
        raise ValueError("No numeric column found in CSV")
    elif filepath.endswith('.npy'):
        return np.load(filepath).flatten()
    else:
        # Assume text file with one value per line
        return np.loadtxt(filepath)


def demo():
    """Run a demonstration with synthetic data."""
    print("=" * 60)
    print("AR(1) Model Demonstration")
    print("=" * 60)
    print()

    # Generate synthetic data
    true_phi0 = 2.0
    true_phi1 = 0.85
    true_sigma = 1.0
    n = 500

    print(f"Generating {n} observations from AR(1) with:")
    print(f"  True φ₀ = {true_phi0}")
    print(f"  True φ₁ = {true_phi1}")
    print(f"  True σ  = {true_sigma}")
    print(f"  True mean = {true_phi0 / (1 - true_phi1):.4f}")
    print(f"  True half-life = {np.log(0.5) / np.log(true_phi1):.4f} periods")
    print()

    data = generate_ar1_data(n, true_phi0, true_phi1, true_sigma, seed=42)

    # Fit model using OLS
    print("Fitting AR(1) model using OLS...")
    model = AR1Model()
    results = model.fit(data, method='ols')
    print(results.summary())
    print()

    # Also show Yule-Walker results
    print("Fitting AR(1) model using Yule-Walker...")
    model_yw = AR1Model()
    results_yw = model_yw.fit(data, method='yule_walker')
    print(f"  Yule-Walker φ₁: {results_yw.phi1:.6f}")
    print(f"  Yule-Walker half-life: {results_yw.half_life:.6f} periods")
    print()

    # Show alternative half-life calculation
    print("Alternative half-life calculation (differenced regression):")
    hl_result = calculate_half_life_from_regression(data)
    print(f"  λ coefficient: {hl_result['lambda']:.6f}")
    print(f"  Half-life: {hl_result['half_life']:.6f} periods")
    print(f"  Mean-reverting: {'Yes' if hl_result['is_mean_reverting'] else 'No'}")
    print()

    # Forecasting
    print("Forecasting next 5 periods:")
    forecasts = model.forecast(steps=5)
    for h, f in enumerate(forecasts, 1):
        print(f"  t+{h}: {f:.4f}")
    print()

    # Theoretical ACF
    print("Theoretical ACF (ρ_k = φ₁^k):")
    acf = model.get_autocorrelation(max_lag=5)
    for k, rho in enumerate(acf):
        print(f"  ρ_{k}: {rho:.6f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='AR(1) Autoregressive Model with Half-Life Calculation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ar1_model.py --demo              Run demonstration with synthetic data
  python ar1_model.py data.csv            Fit model to data in CSV file
  python ar1_model.py data.txt --method yule_walker
        """
    )

    parser.add_argument('input_file', nargs='?', help='Input data file (CSV, TXT, or NPY)')
    parser.add_argument('--demo', action='store_true', help='Run demonstration')
    parser.add_argument('--method', choices=['ols', 'yule_walker'], default='ols',
                        help='Estimation method (default: ols)')
    parser.add_argument('--forecast', type=int, default=0, metavar='N',
                        help='Number of periods to forecast')

    args = parser.parse_args()

    if args.demo:
        demo()
        return

    if not args.input_file:
        parser.print_help()
        print("\nError: Please provide an input file or use --demo")
        sys.exit(1)

    try:
        # Load and process data
        print(f"Loading data from: {args.input_file}")
        data = load_data(args.input_file)
        print(f"Loaded {len(data)} observations")
        print()

        # Fit model
        model = AR1Model()
        results = model.fit(data, method=args.method)
        print(results.summary())

        # Alternative half-life
        print()
        print("Alternative half-life (differenced regression):")
        hl_result = calculate_half_life_from_regression(data)
        print(f"  λ coefficient: {hl_result['lambda']:.6f}")
        print(f"  Half-life: {hl_result['half_life']:.6f} periods")

        # Forecasting if requested
        if args.forecast > 0:
            print()
            print(f"Forecasting next {args.forecast} periods:")
            forecasts = model.forecast(steps=args.forecast)
            for h, f in enumerate(forecasts, 1):
                print(f"  t+{h}: {f:.4f}")

    except FileNotFoundError:
        print(f"Error: File not found: {args.input_file}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
