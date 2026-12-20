"""Unit tests verifying Garman-Kohlhagen parity/Greeks, Zero-Cost Collar, GARCH(1,1) MLE, and UIP."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from engine.carry_uip import compute_carry_index, run_fama_uip_regression
from engine.fx_options import cip_forward_rate, garman_kohlhagen, solve_zero_cost_collar
from engine.volatility import fit_garch_1_1


def test_garman_kohlhagen_put_call_parity():
    S, K, T, rd, rf, vol = 51.30, 55.00, 0.5, 0.36, 0.0414, 0.18
    c = garman_kohlhagen(S, K, T, rd, rf, vol, "call")
    p = garman_kohlhagen(S, K, T, rd, rf, vol, "put")
    lhs = c.price - p.price
    rhs = S * math.exp(-rf * T) - K * math.exp(-rd * T)
    assert math.isclose(lhs, rhs, rel_tol=1e-9, abs_tol=1e-9)


def test_garman_kohlhagen_greeks_match_finite_differences():
    S, K, T, rd, rf, vol = 51.30, 54.50, 0.5, 0.36, 0.0414, 0.22
    for opt_type in ("call", "put"):
        base = garman_kohlhagen(S, K, T, rd, rf, vol, opt_type)

        # Delta & Gamma
        ds = 1e-4
        up = garman_kohlhagen(S + ds, K, T, rd, rf, vol, opt_type).price
        dn = garman_kohlhagen(S - ds, K, T, rd, rf, vol, opt_type).price
        fd_delta = (up - dn) / (2 * ds)
        fd_gamma = (up - 2 * base.price + dn) / (ds**2)
        assert math.isclose(base.delta_spot, fd_delta, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(base.gamma, fd_gamma, rel_tol=1e-4, abs_tol=1e-6)

        # Vega (per +1% vol)
        dv = 1e-4
        fd_vega = (
            garman_kohlhagen(S, K, T, rd, rf, vol + dv, opt_type).price
            - garman_kohlhagen(S, K, T, rd, rf, vol - dv, opt_type).price
        ) / (2 * dv) * 0.01
        assert math.isclose(base.vega_1pct, fd_vega, rel_tol=1e-5, abs_tol=1e-6)

        # Theta (per calendar day)
        dt = 1e-5
        fd_theta = (
            garman_kohlhagen(S, K, T - dt, rd, rf, vol, opt_type).price
            - garman_kohlhagen(S, K, T + dt, rd, rf, vol, opt_type).price
        ) / (2 * dt) / 365.0
        assert math.isclose(base.theta_daily, fd_theta, rel_tol=1e-4, abs_tol=1e-6)

        # Domestic & Foreign Rho (per +1% rate)
        dr = 1e-4
        fd_rd = (
            garman_kohlhagen(S, K, T, rd + dr, rf, vol, opt_type).price
            - garman_kohlhagen(S, K, T, rd - dr, rf, vol, opt_type).price
        ) / (2 * dr) * 0.01
        fd_rf = (
            garman_kohlhagen(S, K, T, rd, rf + dr, vol, opt_type).price
            - garman_kohlhagen(S, K, T, rd, rf - dr, vol, opt_type).price
        ) / (2 * dr) * 0.01
        assert math.isclose(base.rho_domestic_1pct, fd_rd, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(base.rho_foreign_1pct, fd_rf, rel_tol=1e-5, abs_tol=1e-6)


def test_zero_cost_collar_exact_zero_net_premium():
    S, T, rd, rf, vol = 51.30, 0.25, 0.36, 0.0414, 0.18
    fwd = cip_forward_rate(S, rd, rf, T)

    imp = solve_zero_cost_collar(S, T, rd, rf, vol, fwd * 1.05, role="importer")
    assert abs(imp["net_premium"]) < 1e-6
    assert imp["floor_strike"] < fwd < imp["cap_strike"]

    exp = solve_zero_cost_collar(S, T, rd, rf, vol, fwd * 0.95, role="exporter")
    assert abs(exp["net_premium"]) < 1e-6
    assert exp["floor_strike"] < fwd < exp["cap_strike"]


def test_garch_1_1_recovers_stationarity_and_volatility_clustering():
    rng = np.random.default_rng(123)
    n = 1500
    omega_t, alpha_t, beta_t = 0.04, 0.10, 0.85
    h = np.empty(n)
    e = np.empty(n)
    h[0] = omega_t / (1 - alpha_t - beta_t)
    for t in range(n):
        if t > 0:
            h[t] = omega_t + alpha_t * e[t - 1] ** 2 + beta_t * h[t - 1]
        e[t] = rng.normal(0.0, math.sqrt(h[t]))
    ser = pd.Series(e / 100.0, index=pd.bdate_range("2020-01-01", periods=n))
    fit = fit_garch_1_1(ser)
    assert 0.0 < fit.alpha < 0.30
    assert 0.50 < fit.beta < 0.99
    assert fit.persistence < 0.998
    assert fit.half_life_days > 0


def test_fama_uip_and_carry_index_math():
    dates = pd.date_range("2020-01-31", periods=60, freq="ME")
    rd = pd.Series(0.30, index=dates)
    rf = pd.Series(0.05, index=dates)
    # Construct spot depreciating at exact UIP rate (0.25/12 per month) + tiny noise
    rng = np.random.default_rng(9)
    dep = (0.25 / 12.0) + rng.normal(0.0, 0.002, size=len(dates))
    spot = pd.Series(10.0 * np.exp(np.cumsum(dep)), index=dates)

    # Constant spread breaks slope identification; vary spread cleanly
    rd_var = pd.Series(np.linspace(0.10, 0.45, len(dates)), index=dates)
    dep_var = ((rd_var.values - rf.values) / 12.0) + rng.normal(0.0, 0.002, size=len(dates))
    spot_var = pd.Series(10.0 * np.exp(np.cumsum(np.r_[0.0, dep_var[:-1]])), index=dates)
    uip = run_fama_uip_regression(spot_var, rd_var, rf, hac_lags=2)
    assert abs(uip["beta"] - 1.0) < 0.15
    assert not uip["uip_rejected_5pct"]

    carry_df = compute_carry_index(spot, rd, rf)
    assert len(carry_df) == len(dates) - 1
    assert carry_df["carry_index"].iloc[-1] > 50.0
