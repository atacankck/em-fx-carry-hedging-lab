"""Pure-Python GARCH(1,1) Quasi-MLE and RiskMetrics EWMA volatility & crash-tail engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import kurtosis, skew

TRADING_DAYS = 252


@dataclass
class GARCHResult:
    omega: float
    alpha: float
    beta: float
    persistence: float
    half_life_days: float
    unconditional_vol_ann_pct: float
    latest_vol_ann_pct: float
    log_likelihood: float
    conditional_vol_ann: pd.Series


def compute_ewma_vol(log_returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA annualized volatility (%) series."""
    r = log_returns.dropna()
    vals = r.values
    var = np.empty(len(vals), dtype=float)
    var[0] = float(np.var(vals[: min(30, len(vals))], ddof=1)) if len(vals) > 2 else 1e-4
    for t in range(1, len(vals)):
        var[t] = lam * var[t - 1] + (1.0 - lam) * (vals[t - 1] ** 2)
    return pd.Series(np.sqrt(np.maximum(var, 1e-12)) * np.sqrt(TRADING_DAYS) * 100.0, index=r.index, name="ewma_vol_pct")


def fit_garch_1_1(log_returns: pd.Series) -> GARCHResult:
    """
    Estimate stationary GARCH(1,1) via Gaussian Quasi-Maximum Likelihood (QMLE):
        sigma_t^2 = omega + alpha * e_{t-1}^2 + beta * sigma_{t-1}^2
    with omega > 0, alpha >= 0, beta >= 0, alpha + beta < 0.999.
    Works on percentage returns internally for numerical conditioning.
    """
    r = log_returns.dropna()
    e = (r.values - float(np.mean(r.values))) * 100.0  # demeaned pct returns
    n = len(e)
    if n < 30:
        raise ValueError("Need at least 30 observations to estimate GARCH(1,1).")

    sample_var = max(float(np.var(e, ddof=1)), 1e-6)
    e2 = e * e

    def filter_variance(omega: float, alpha: float, beta: float) -> np.ndarray:
        h = np.empty(n, dtype=float)
        h[0] = sample_var
        for t in range(1, n):
            h[t] = omega + alpha * e2[t - 1] + beta * h[t - 1]
        return np.maximum(h, 1e-8)

    def neg_loglik(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-8 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.998:
            return 1e12
        h = filter_variance(omega, alpha, beta)
        ll = -0.5 * np.sum(np.log(2.0 * np.pi) + np.log(h) + e2 / h)
        return float(-ll)

    best_res = None
    inits = [
        np.array([0.05 * sample_var, 0.08, 0.87]),
        np.array([0.02 * sample_var, 0.14, 0.83]),
        np.array([0.10 * sample_var, 0.05, 0.85]),
    ]
    bounds = [(1e-7, sample_var * 5.0), (1e-5, 0.50), (0.30, 0.995)]
    for x0 in inits:
        res = minimize(neg_loglik, x0, method="L-BFGS-B", bounds=bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    omega, alpha, beta = [float(x) for x in best_res.x]
    # Enforce strict covariance stationarity
    if alpha + beta >= 0.997:
        scale = 0.995 / (alpha + beta)
        alpha *= scale
        beta *= scale

    h = filter_variance(omega, alpha, beta)
    # Convert pct daily variance back to annualized % vol
    vol_ann_pct = pd.Series(np.sqrt(h) * np.sqrt(TRADING_DAYS), index=r.index, name="garch_vol_pct")
    pers = alpha + beta
    half_life = math.log(0.5) / math.log(pers) if 0.0 < pers < 1.0 else float("inf")
    uncond_var = omega / max(1.0 - pers, 1e-5)
    uncond_vol_ann = math.sqrt(uncond_var) * math.sqrt(TRADING_DAYS)

    return GARCHResult(
        omega=omega,
        alpha=alpha,
        beta=beta,
        persistence=pers,
        half_life_days=half_life,
        unconditional_vol_ann_pct=uncond_vol_ann,
        latest_vol_ann_pct=float(vol_ann_pct.iloc[-1]),
        log_likelihood=float(-best_res.fun),
        conditional_vol_ann=vol_ann_pct,
    )


def crash_tail_summary(log_returns: pd.Series) -> Dict[str, float]:
    """Summarize asymmetry, fat tails, and large TRY depreciation shock frequencies."""
    r = log_returns.dropna().values * 100.0  # pct daily log moves (+ means TRY depreciated)
    return {
        "observations": int(len(r)),
        "ann_realized_vol_pct": round(float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS)), 2),
        "skewness": round(float(skew(r, bias=False)), 3),
        "excess_kurtosis": round(float(kurtosis(r, fisher=True, bias=False)), 2),
        "worst_1d_depreciation_pct": round(float(np.max(r)), 2),
        "best_1d_appreciation_pct": round(float(np.min(r)), 2),
        "days_gt_2pct_depreciation": int(np.sum(r > 2.0)),
        "days_gt_3pct_depreciation": int(np.sum(r > 3.0)),
        "days_gt_5pct_depreciation": int(np.sum(r > 5.0)),
        "p99_daily_shock_pct": round(float(np.quantile(r, 0.99)), 2),
    }
