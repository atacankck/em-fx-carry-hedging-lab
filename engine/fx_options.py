"""Exact Garman-Kohlhagen (1983) FX option pricing, analytical Greeks, CIP forwards, and Zero-Cost Collars."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

from scipy.optimize import brentq
from scipy.stats import norm


@dataclass(frozen=True)
class FXOptionResult:
    option_type: str
    spot: float
    strike: float
    tenor_years: float
    r_domestic: float
    r_foreign: float
    vol: float
    forward_cip: float
    forward_points: float
    price: float
    price_pct_spot: float
    delta_spot: float
    gamma: float
    vega_1pct: float
    theta_daily: float
    rho_domestic_1pct: float
    rho_foreign_1pct: float


def cip_forward_rate(spot: float, r_domestic: float, r_foreign: float, tenor_years: float) -> float:
    """Covered Interest Parity (CIP) continuously compounded outright forward rate F = S * exp((r_d - r_f)*T)."""
    return float(spot * math.exp((r_domestic - r_foreign) * tenor_years))


def garman_kohlhagen(
    spot: float,
    strike: float,
    tenor_years: float,
    r_domestic: float,
    r_foreign: float,
    vol: float,
    option_type: str = "call",
) -> FXOptionResult:
    """
    Exact Garman-Kohlhagen (1983) European FX option price and analytical Greeks.

    Conventions (domestic per 1 unit of foreign, e.g. TRY per 1 USD):
      - r_domestic: domestic continuous risk-free rate (e.g., TRY)
      - r_foreign:  foreign continuous risk-free rate (e.g., USD or EUR)
      - vega_1pct:  domestic price change per +1 percentage-point (+0.01) move in vol
      - theta_daily: domestic price change per 1 calendar day (-dV/dT / 365)
      - rho_*_1pct: domestic price change per +1 percentage-point (+0.01) move in rate
    """
    opt = option_type.lower().strip()
    if opt not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    if spot <= 0 or strike <= 0 or tenor_years <= 0 or vol <= 0:
        raise ValueError("spot, strike, tenor_years, and vol must all be positive")

    sqrt_t = math.sqrt(tenor_years)
    df_d = math.exp(-r_domestic * tenor_years)
    df_f = math.exp(-r_foreign * tenor_years)
    fwd = cip_forward_rate(spot, r_domestic, r_foreign, tenor_years)

    d1 = (math.log(spot / strike) + (r_domestic - r_foreign + 0.5 * vol * vol) * tenor_years) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    n_d1 = float(norm.pdf(d1))

    if opt == "call":
        nd1 = float(norm.cdf(d1))
        nd2 = float(norm.cdf(d2))
        price = spot * df_f * nd1 - strike * df_d * nd2
        delta = df_f * nd1
        theta_ann = (
            -(spot * df_f * n_d1 * vol) / (2.0 * sqrt_t)
            + r_foreign * spot * df_f * nd1
            - r_domestic * strike * df_d * nd2
        )
        rho_d = strike * tenor_years * df_d * nd2
        rho_f = -spot * tenor_years * df_f * nd1
    else:
        n_minus_d1 = float(norm.cdf(-d1))
        n_minus_d2 = float(norm.cdf(-d2))
        price = strike * df_d * n_minus_d2 - spot * df_f * n_minus_d1
        delta = -df_f * n_minus_d1
        theta_ann = (
            -(spot * df_f * n_d1 * vol) / (2.0 * sqrt_t)
            - r_foreign * spot * df_f * n_minus_d1
            + r_domestic * strike * df_d * n_minus_d2
        )
        rho_d = -strike * tenor_years * df_d * n_minus_d2
        rho_f = spot * tenor_years * df_f * n_minus_d1

    gamma = (df_f * n_d1) / (spot * vol * sqrt_t)
    vega_raw = spot * df_f * n_d1 * sqrt_t

    return FXOptionResult(
        option_type=opt,
        spot=spot,
        strike=strike,
        tenor_years=tenor_years,
        r_domestic=r_domestic,
        r_foreign=r_foreign,
        vol=vol,
        forward_cip=fwd,
        forward_points=fwd - spot,
        price=price,
        price_pct_spot=(price / spot) * 100.0,
        delta_spot=delta,
        gamma=gamma,
        vega_1pct=vega_raw * 0.01,
        theta_daily=theta_ann / 365.0,
        rho_domestic_1pct=rho_d * 0.01,
        rho_foreign_1pct=rho_f * 0.01,
    )


def solve_zero_cost_collar(
    spot: float,
    tenor_years: float,
    r_domestic: float,
    r_foreign: float,
    vol: float,
    protective_strike: float,
    role: str = "importer",
) -> Dict[str, float]:
    """
    Solve the exact Zero-Cost Collar offsetting strike using Brent's method.

    - Importer (short FX / paying foreign currency): buys OTM Call at protective_strike (cap),
      sells Put at K_floor < F such that Put(K_floor) == Call(protective_strike).
    - Exporter (long FX / receiving foreign currency): buys OTM Put at protective_strike (floor),
      sells Call at K_cap > F such that Call(K_cap) == Put(protective_strike).
    """
    fwd = cip_forward_rate(spot, r_domestic, r_foreign, tenor_years)
    role_clean = role.lower().strip()

    if role_clean == "importer":
        buy_leg = garman_kohlhagen(spot, protective_strike, tenor_years, r_domestic, r_foreign, vol, "call")
        target = buy_leg.price

        def f_put(k: float) -> float:
            return garman_kohlhagen(spot, k, tenor_years, r_domestic, r_foreign, vol, "put").price - target

        lo, hi = spot * 0.10, fwd * 2.5
        if f_put(lo) > 0:
            lo = spot * 0.01
        offset_k = float(brentq(f_put, lo, hi, xtol=1e-8))
        sell_leg = garman_kohlhagen(spot, offset_k, tenor_years, r_domestic, r_foreign, vol, "put")
        return {
            "role": "importer",
            "forward_cip": fwd,
            "cap_strike": protective_strike,
            "floor_strike": offset_k,
            "buy_premium": buy_leg.price,
            "sell_premium": sell_leg.price,
            "net_premium": buy_leg.price - sell_leg.price,
        }
    elif role_clean == "exporter":
        buy_leg = garman_kohlhagen(spot, protective_strike, tenor_years, r_domestic, r_foreign, vol, "put")
        target = buy_leg.price

        def f_call(k: float) -> float:
            return garman_kohlhagen(spot, k, tenor_years, r_domestic, r_foreign, vol, "call").price - target

        lo, hi = spot * 0.10, fwd * 4.0
        while f_call(hi) > 0 and hi < fwd * 20.0:
            hi *= 1.5
        offset_k = float(brentq(f_call, lo, hi, xtol=1e-8))
        sell_leg = garman_kohlhagen(spot, offset_k, tenor_years, r_domestic, r_foreign, vol, "call")
        return {
            "role": "exporter",
            "forward_cip": fwd,
            "floor_strike": protective_strike,
            "cap_strike": offset_k,
            "buy_premium": buy_leg.price,
            "sell_premium": sell_leg.price,
            "net_premium": buy_leg.price - sell_leg.price,
        }
    else:
        raise ValueError("role must be 'importer' or 'exporter'")


def corporate_hedge_payoffs(
    spot: float,
    tenor_years: float,
    r_domestic: float,
    r_foreign: float,
    vol: float,
    role: str = "importer",
    otm_buffer_pct: float = 5.0,
) -> Dict[str, object]:
    """Generate effective conversion-rate curves across terminal spot grid for 4 hedging strategies."""
    fwd = cip_forward_rate(spot, r_domestic, r_foreign, tenor_years)
    df_carry = math.exp(r_domestic * tenor_years)  # future-value option premium to maturity
    if role == "importer":
        k_prot = fwd * (1.0 + otm_buffer_pct / 100.0)
        opt = garman_kohlhagen(spot, k_prot, tenor_years, r_domestic, r_foreign, vol, "call")
    else:
        k_prot = fwd * (1.0 - otm_buffer_pct / 100.0)
        opt = garman_kohlhagen(spot, k_prot, tenor_years, r_domestic, r_foreign, vol, "put")

    collar = solve_zero_cost_collar(spot, tenor_years, r_domestic, r_foreign, vol, k_prot, role=role)
    fv_prem = opt.price * df_carry

    grid: List[float] = [spot * (0.75 + 0.025 * i) for i in range(29)]  # 0.75x to 1.45x spot
    unhedged, forward_curve, option_curve, collar_curve = [], [], [], []
    for st in grid:
        unhedged.append(round(st, 4))
        forward_curve.append(round(fwd, 4))
        if role == "importer":
            # Effective TRY cost per 1 FX unit (lower is better)
            opt_eff = min(st, k_prot) + fv_prem
            col_eff = max(collar["floor_strike"], min(st, collar["cap_strike"]))
        else:
            # Effective TRY proceeds per 1 FX unit (higher is better)
            opt_eff = max(st, k_prot) - fv_prem
            col_eff = min(collar["cap_strike"], max(st, collar["floor_strike"]))
        option_curve.append(round(opt_eff, 4))
        collar_curve.append(round(col_eff, 4))

    return {
        "role": role,
        "forward_cip": round(fwd, 4),
        "protective_strike": round(k_prot, 4),
        "option_premium_spot": round(opt.price, 4),
        "collar_floor": round(collar["floor_strike"], 4),
        "collar_cap": round(collar["cap_strike"], 4),
        "terminal_spot_grid": [round(x, 4) for x in grid],
        "unhedged": unhedged,
        "forward": forward_curve,
        "protective_option": option_curve,
        "zero_cost_collar": collar_curve,
    }
