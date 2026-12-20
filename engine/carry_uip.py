"""EM FX carry-trade simulator, Fama (1984) UIP regression with Newey-West HAC, and PPP/REER analytics."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm

TRADING_DAYS = 252


def compute_carry_index(
    fx_spot: pd.Series,
    r_domestic_ann: pd.Series,
    r_funding_ann: pd.Series,
) -> pd.DataFrame:
    """
    Compute daily funded carry-trade total-return index (long domestic currency, funded in foreign currency).

    fx_spot is domestic per 1 unit of foreign (e.g., TRY per 1 USD).
    A rising fx_spot means domestic currency depreciation (hurts carry).
    Strictly lagged rates (t-1) accrue over calendar days between t-1 and t.
    """
    df = pd.DataFrame({"spot": fx_spot}).dropna()
    rd = r_domestic_ann.reindex(df.index, method="ffill").shift(1).bfill()
    rf = r_funding_ann.reindex(df.index, method="ffill").shift(1).bfill()
    dt_days = df.index.to_series().diff().dt.days.fillna(1).clip(lower=1, upper=35)

    spot_ret_domestic = df["spot"].shift(1) / df["spot"] - 1.0  # + when TRY appreciates
    interest_spread_daily = (rd - rf) * (dt_days / 365.0)
    # Exact gross return of borrowing 1 foreign unit at rf, converting to TRY, earning rd, converting back
    carry_ret = (1.0 + rd * (dt_days / 365.0)) * (df["spot"].shift(1) / df["spot"]) - (1.0 + rf * (dt_days / 365.0))

    out = pd.DataFrame(
        {
            "spot": df["spot"],
            "r_domestic_pct": rd * 100.0,
            "r_funding_pct": rf * 100.0,
            "rate_spread_pp": (rd - rf) * 100.0,
            "spot_return": spot_ret_domestic,
            "interest_accrual": interest_spread_daily,
            "carry_return": carry_ret,
        },
        index=df.index,
    ).dropna()

    out["carry_index"] = (1.0 + out["carry_return"]).cumprod() * 100.0
    out["interest_only_index"] = (1.0 + out["interest_accrual"]).cumprod() * 100.0
    out["spot_only_index"] = (out["spot"].iloc[0] / out["spot"]) * 100.0
    return out


def run_fama_uip_regression(
    monthly_spot: pd.Series,
    monthly_r_dom: pd.Series,
    monthly_r_for: pd.Series,
    hac_lags: int = 4,
) -> Dict[str, object]:
    """
    Estimate the classic Fama (1984) Uncovered Interest Parity (UIP) regression:
        Delta s_{t+1} = alpha + beta * (i_t^dom - i_t^for) / 12 + eps_{t+1}
    where Delta s_{t+1} = ln(S_{t+1} / S_t) is 1-month domestic currency depreciation.

    Under exact UIP: alpha = 0 and beta = 1.0.
    Uses Newey-West HAC covariance to correct for heteroskedasticity and serial correlation.
    """
    df = pd.DataFrame(
        {
            "spot": monthly_spot,
            "rd": monthly_r_dom,
            "rf": monthly_r_for,
        }
    ).dropna()

    df["dep_next_m"] = np.log(df["spot"].shift(-1) / df["spot"])
    df["spread_m"] = (df["rd"] - df["rf"]) / 12.0
    reg_df = df[["dep_next_m", "spread_m"]].dropna()

    X = sm.add_constant(reg_df["spread_m"])
    y = reg_df["dep_next_m"]
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    alpha = float(model.params["const"])
    beta = float(model.params["spread_m"])
    se_alpha = float(model.bse["const"])
    se_beta = float(model.bse["spread_m"])
    t_beta_zero = float(model.tvalues["spread_m"])
    p_beta_zero = float(model.pvalues["spread_m"])

    # Wald test of UIP null H0: beta = 1
    wald_uip = model.t_test("spread_m = 1")
    t_beta_one = float(np.squeeze(wald_uip.tvalue))
    p_beta_one = float(np.squeeze(wald_uip.pvalue))

    points: List[Dict[str, float | str]] = [
        {
            "month": idx.strftime("%Y-%m"),
            "spread_ann_pct": round(float(row["spread_m"] * 1200.0), 2),
            "dep_next_m_pct": round(float(row["dep_next_m"] * 100.0), 2),
        }
        for idx, row in reg_df.iterrows()
    ]

    return {
        "n_months": int(len(reg_df)),
        "start_month": reg_df.index[0].strftime("%Y-%m"),
        "end_month": reg_df.index[-1].strftime("%Y-%m"),
        "hac_lags": hac_lags,
        "alpha_monthly_pct": round(alpha * 100.0, 3),
        "alpha_se_pct": round(se_alpha * 100.0, 3),
        "beta": round(beta, 3),
        "beta_se": round(se_beta, 3),
        "t_stat_beta_eq_0": round(t_beta_zero, 2),
        "p_val_beta_eq_0": round(p_beta_zero, 4),
        "t_stat_beta_eq_1_uip": round(t_beta_one, 2),
        "p_val_beta_eq_1_uip": round(p_beta_one, 4),
        "r_squared": round(float(model.rsquared), 4),
        "uip_rejected_5pct": bool(p_beta_one < 0.05),
        "scatter_points": points,
    }


def summarize_carry_regimes(carry_df: pd.DataFrame) -> List[Dict[str, object]]:
    """Decompose TRY carry performance across major Turkish monetary policy episodes."""
    episodes = [
        ("2016–2018 Pre-Shock Tightening", "2016-01-04", "2018-06-29"),
        ("2018–2020 Lira Crunch & Recovery", "2018-07-02", "2020-10-30"),
        ("2021–2023 Negative Real-Rate Era", "2021-09-01", "2023-05-26"),
        ("2023–2026 Orthodox Disinflation Pivot", "2023-06-01", "2026-12-31"),
    ]
    rows: List[Dict[str, object]] = []
    for label, start, end in episodes:
        sub = carry_df.loc[start:end]
        if len(sub) < 20:
            continue
        tot_carry = float((1.0 + sub["carry_return"]).prod() - 1.0)
        tot_spot = float(sub["spot"].iloc[0] / sub["spot"].iloc[-1] - 1.0)
        avg_spread = float(sub["rate_spread_pp"].mean())
        ann_vol = float(sub["carry_return"].std(ddof=1) * np.sqrt(TRADING_DAYS))
        sharpe = float((sub["carry_return"].mean() / sub["carry_return"].std(ddof=1)) * np.sqrt(TRADING_DAYS)) if ann_vol > 0 else 0.0
        rows.append(
            {
                "regime": label,
                "start": sub.index[0].strftime("%Y-%m-%d"),
                "end": sub.index[-1].strftime("%Y-%m-%d"),
                "days": int(len(sub)),
                "avg_rate_spread_pp": round(avg_spread, 2),
                "spot_return_pct": round(tot_spot * 100.0, 2),
                "total_carry_return_pct": round(tot_carry * 100.0, 2),
                "ann_vol_pct": round(ann_vol * 100.0, 2),
                "sharpe": round(sharpe, 2),
            }
        )
    return rows
