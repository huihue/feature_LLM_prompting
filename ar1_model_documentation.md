# AR(1) Autoregressive Model: Complete Documentation

## Table of Contents
1. [Introduction](#introduction)
2. [Mathematical Definition](#mathematical-definition)
3. [Stationarity Conditions](#stationarity-conditions)
4. [Statistical Properties](#statistical-properties)
5. [Autocorrelation Function (ACF)](#autocorrelation-function-acf)
6. [Parameter Estimation](#parameter-estimation)
7. [Half-Life of Mean Reversion](#half-life-of-mean-reversion)
8. [Forecasting](#forecasting)
9. [Connection to Ornstein-Uhlenbeck Process](#connection-to-ornstein-uhlenbeck-process)

---

## Introduction

An **Autoregressive (AR) model** is a representation of a type of random process used to describe time-varying phenomena in nature, economics, finance, and other fields. The model specifies that the output variable depends linearly on its own previous values and a stochastic (random) term.

The **AR(1) model** is the simplest form of an autoregressive model where the current value depends only on the immediately preceding value plus noise.

---

## Mathematical Definition

### Basic Form

The AR(1) model is defined as:

```
Y_t = φ₀ + φ₁Y_{t-1} + ε_t
```

Where:
- `Y_t` = value of the time series at time t
- `φ₀` (phi-zero) = constant/intercept term
- `φ₁` (phi-one) = autoregressive coefficient (slope)
- `Y_{t-1}` = value at the previous time step
- `ε_t` = white noise error term ~ N(0, σ²)

### Alternative Notation

The model is sometimes written as:

```
X_t = c + φX_{t-1} + ε_t
```

or in centered form (deviation from mean):

```
(Y_t - μ) = φ₁(Y_{t-1} - μ) + ε_t
```

Where `μ` is the long-run mean of the process.

### White Noise Assumptions

The error term `ε_t` must satisfy:
- E[ε_t] = 0 (zero mean)
- Var(ε_t) = σ² (constant variance)
- Cov(ε_t, ε_s) = 0 for t ≠ s (no autocorrelation)
- ε_t is independent of Y_{t-1}, Y_{t-2}, ...

---

## Stationarity Conditions

For an AR(1) process to be **weakly stationary** (covariance-stationary), the following condition must hold:

```
|φ₁| < 1
```

This means:
- **-1 < φ₁ < 1**

### What Stationarity Means

A weakly stationary process has:
1. **Constant mean**: E[Y_t] = μ for all t
2. **Constant variance**: Var(Y_t) = γ₀ for all t
3. **Covariance depends only on lag**: Cov(Y_t, Y_{t-k}) = γ_k (depends only on k, not t)

### Special Cases (Non-Stationary)

| φ₁ Value | Behavior |
|----------|----------|
| φ₁ = 0 | Pure white noise (no memory) |
| φ₁ = 1, φ₀ = 0 | Random walk (unit root) |
| φ₁ = 1, φ₀ ≠ 0 | Random walk with drift |
| \|φ₁\| > 1 | Explosive process (diverges) |
| φ₁ < 0 | Oscillating around mean |

---

## Statistical Properties

### Mean (Expected Value)

For a stationary AR(1) process:

```
E[Y_t] = μ = φ₀ / (1 - φ₁)
```

**Derivation:**
Taking expectations of both sides: E[Y_t] = φ₀ + φ₁E[Y_{t-1}]
By stationarity: μ = φ₀ + φ₁μ
Solving: μ(1 - φ₁) = φ₀ → μ = φ₀/(1 - φ₁)

### Variance

The variance of a stationary AR(1) process:

```
Var(Y_t) = γ₀ = σ² / (1 - φ₁²)
```

Where σ² is the variance of the error term.

**Note:** This requires |φ₁| < 1 to ensure finite variance.

### Autocovariance Function

The autocovariance at lag k:

```
γ_k = Cov(Y_t, Y_{t-k}) = φ₁^k · γ₀ = φ₁^k · σ² / (1 - φ₁²)
```

**Recursive relationship:**
- γ₀ = φ₁γ₁ + σ²
- γ_k = φ₁γ_{k-1} for k > 0

---

## Autocorrelation Function (ACF)

### Formula

The autocorrelation at lag k:

```
ρ_k = γ_k / γ₀ = φ₁^k
```

This is one of the most important properties of AR(1):
- ρ₀ = 1 (correlation with itself)
- ρ₁ = φ₁
- ρ₂ = φ₁²
- ρ_k = φ₁^k

### ACF Behavior

| φ₁ Value | ACF Pattern |
|----------|-------------|
| 0 < φ₁ < 1 | Exponential decay toward zero |
| -1 < φ₁ < 0 | Alternating (oscillating) decay |
| φ₁ close to 1 | Slow decay (high persistence) |
| φ₁ close to 0 | Fast decay (low persistence) |

### Partial Autocorrelation Function (PACF)

For AR(1), the PACF has a distinctive pattern:
- PACF at lag 1 = φ₁
- PACF at lag k = 0 for k > 1 (cuts off after lag 1)

This **cutoff property** is used to identify AR(1) processes in practice.

---

## Parameter Estimation

### Method 1: Ordinary Least Squares (OLS)

The most common method. Regress Y_t on Y_{t-1}:

```
Y_t = β₀ + β₁Y_{t-1} + error
```

**Estimates:**
- φ̂₁ = Σ(Y_t - Ȳ)(Y_{t-1} - Ȳ) / Σ(Y_{t-1} - Ȳ)²
- φ̂₀ = Ȳ(1 - φ̂₁)

**Note:** OLS estimates are biased in finite samples but consistent (bias disappears as sample size → ∞).

### Method 2: Yule-Walker Equations

Uses the relationship between autocorrelations and parameters:

```
ρ₁ = φ₁
```

Therefore: φ̂₁ = r₁ (sample autocorrelation at lag 1)

And: φ̂₀ = Ȳ(1 - φ̂₁)

### Method 3: Maximum Likelihood Estimation (MLE)

Assumes normally distributed errors and maximizes the likelihood function. More efficient but computationally intensive.

### Estimating Error Variance

```
σ̂² = (1/n) Σ(Y_t - φ̂₀ - φ̂₁Y_{t-1})²
```

---

## Half-Life of Mean Reversion

### Concept

**Half-life** measures how quickly a mean-reverting process returns to its equilibrium. It is defined as the number of periods required for the deviation from the mean to decay to half its initial value.

### Formula for AR(1)

```
Half-Life = ln(0.5) / ln(|φ₁|) = -ln(2) / ln(|φ₁|)
```

Where:
- ln(0.5) ≈ -0.693
- ln(2) ≈ 0.693

### Derivation

Starting from deviation x_t from the mean:
1. After h periods: x_{t+h} = φ₁^h · x_t
2. Half-life condition: x_{t+h} = 0.5 · x_t
3. Therefore: φ₁^h = 0.5
4. Taking logs: h · ln(φ₁) = ln(0.5)
5. Solving: **h = ln(0.5) / ln(φ₁)**

### Examples

| φ₁ | Half-Life (periods) |
|----|---------------------|
| 0.9 | 6.58 |
| 0.8 | 3.11 |
| 0.7 | 1.94 |
| 0.5 | 1.00 |
| 0.3 | 0.58 |

### Alternative Formula (Regression-Based)

For practical calculation using the differenced form:

```
ΔY_t = λY_{t-1} + ε_t
```

Where ΔY_t = Y_t - Y_{t-1}

The half-life is:

```
Half-Life = -ln(2) / λ
```

Where λ is the regression coefficient (should be negative for mean reversion).

**Relationship:** λ = φ₁ - 1

---

## Forecasting

### One-Step-Ahead Forecast

```
Ŷ_{t+1|t} = φ̂₀ + φ̂₁Y_t
```

### h-Step-Ahead Forecast

```
Ŷ_{t+h|t} = μ + φ₁^h(Y_t - μ)
```

Where μ = φ₀/(1 - φ₁)

As h → ∞, the forecast converges to the mean μ.

### Forecast Error Variance

```
Var(e_{t+h}) = σ² · (1 - φ₁^{2h}) / (1 - φ₁²)
```

---

## Connection to Ornstein-Uhlenbeck Process

### Continuous-Time Analog

The **Ornstein-Uhlenbeck (OU) process** is the continuous-time analog of the discrete AR(1) process:

```
dy(t) = θ(μ - y(t))dt + σdW(t)
```

Where:
- θ = speed of mean reversion
- μ = long-run mean
- σ = volatility
- dW(t) = Wiener process (Brownian motion)

### Half-Life in Continuous Time

```
Half-Life = ln(2) / θ
```

### Relationship Between Parameters

| AR(1) Parameter | OU Parameter |
|-----------------|--------------|
| φ₁ | e^{-θΔt} |
| φ₀ | μ(1 - e^{-θΔt}) |
| σ²_ε | σ²(1 - e^{-2θΔt})/(2θ) |

---

## Summary of Key Formulas

| Property | Formula |
|----------|---------|
| Model | Y_t = φ₀ + φ₁Y_{t-1} + ε_t |
| Stationarity | \|φ₁\| < 1 |
| Mean | μ = φ₀ / (1 - φ₁) |
| Variance | γ₀ = σ² / (1 - φ₁²) |
| Autocorrelation | ρ_k = φ₁^k |
| Half-Life | h = ln(0.5) / ln(\|φ₁\|) |

---

## References

- [Autoregressive model - Wikipedia](https://en.wikipedia.org/wiki/Autoregressive_model)
- [Forecasting: Principles and Practice - AR Models](https://otexts.com/fpp2/AR.html)
- [Half-Life of the AR(1) Process - Math Topics](https://mathtopics.wordpress.com/2013/01/10/half-life-of-the-ar1-process/)
- [Autoregressive Model Properties](https://usmanr149.github.io/urmlblog/time%20series/2021/04/30/2021-4-30-AR-model.html)
- [Gregory Gundersen - Autoregressive Model](https://gregorygundersen.com/blog/2022/01/06/autoregressive-model/)
- [Half Life of Mean Reversion - Ornstein-Uhlenbeck Formula](https://flare9xblog.wordpress.com/2017/09/27/half-life-of-mean-reversion-ornstein-uhlenbeck-formula-for-mean-reverting-process/)
- [statsmodels AutoReg Documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.ar_model.AutoReg.html)
