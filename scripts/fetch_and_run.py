"""Fetch live CBRT, NY Fed, ECB, World Bank, and FX market data; run UIP, Carry, GARCH(1,1), and Hedging analytics."""

from __future__ import annotations

import csv
import io
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.carry_uip import (
    compute_carry_index,
    run_fama_uip_regression,
    summarize_carry_regimes,
)
from engine.fx_options import corporate_hedge_payoffs, garman_kohlhagen
from engine.volatility import compute_ewma_vol, crash_tail_summary, fit_garch_1_1

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
TCMB_REPO_URL = (
    "https://www.tcmb.gov.tr/wps/wcm/connect/EN/TCMB+EN/Main+Menu/"
    "Core+Functions/Monetary+Policy/Central+Bank+Interest+Rates/1+Week+Repo"
)
TCMB_CPI_URL = (
    "https://www.tcmb.gov.tr/wps/wcm/connect/EN/TCMB+EN/Main+Menu/"
    "Statistics/Inflation+Data/Consumer+Prices"
)
NYFED_EFFR_URL = (
    "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
    "?startDate=2016-01-01&endDate=2026-12-31"
)
ECB_DFR_URL = (
    "https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV"
    "?startPeriod=2015-01-01&format=csvdata"
)
WB_US_CPI_URL = "https://api.worldbank.org/v2/country/USA/indicator/FP.CPI.TOTL.ZG?format=json&per_page=40"


def fetch_yahoo_fx(symbol: str, range_str: str = "10y") -> pd.Series:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}?range={range_str}&interval=1d"
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts = res["timestamp"]
    closes = res["indicators"]["quote"][0]["close"]
    dates = pd.to_datetime(ts, unit="s", utc=True).tz_convert(None).normalize()
    s = pd.Series(closes, index=dates, dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s > 0]
    # Clean single-day isolated bad Yahoo FX prints that immediately revert
    vals = s.values.copy()
    for i in range(1, len(vals) - 1):
        if vals[i - 1] > 0 and vals[i + 1] > 0:
            r1 = abs(vals[i] / vals[i - 1] - 1.0)
            r2 = abs(vals[i + 1] / vals[i] - 1.0)
            r_span = abs(vals[i + 1] / vals[i - 1] - 1.0)
            if r1 > 0.35 and r2 > 0.35 and r_span < 0.12:
                vals[i] = 0.5 * (vals[i - 1] + vals[i + 1])
    return pd.Series(vals, index=s.index, name=symbol)


def _parse_float(txt: str) -> float | None:
    cleaned = txt.strip().replace(",", ".")
    if not cleaned or cleaned == "-":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def fetch_cbrt_repo() -> pd.Series:
    r = requests.get(TCMB_REPO_URL, headers=HEADERS, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    rows: List[Tuple[pd.Timestamp, float]] = []
    for tr in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        if len(cells) >= 3 and re.match(r"^\d{2}\.\d{2}\.\d{2,4}$", cells[0]):
            d, m, y = map(int, cells[0].split("."))
            if y < 100:
                y += 2000
            val = _parse_float(cells[2]) or _parse_float(cells[1])
            if val is not None:
                rows.append((pd.Timestamp(year=y, month=m, day=d), val / 100.0))
    s = pd.Series([v for _, v in rows], index=[d for d, _ in rows]).sort_index()
    return s[~s.index.duplicated(keep="last")]


def fetch_cbrt_cpi_monthly() -> pd.DataFrame:
    r = requests.get(TCMB_CPI_URL, headers=HEADERS, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    rows = []
    for tr in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        if len(cells) >= 3 and re.match(r"^\d{2}-\d{4}$", cells[0]):
            m, y = map(int, cells[0].split("-"))
            dt = pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0)
            yoy = _parse_float(cells[1])
            mom = _parse_float(cells[2])
            if yoy is not None and mom is not None:
                rows.append((dt, yoy, mom))
    df = pd.DataFrame(rows, columns=["date", "cpi_yoy", "cpi_mom"]).drop_duplicates("date").set_index("date").sort_index()
    return df


def fetch_nyfed_effr() -> pd.Series:
    r = requests.get(NYFED_EFFR_URL, headers=HEADERS, timeout=20)
    r.raise_for_status()
    items = r.json().get("refRates", [])
    rows = [(pd.Timestamp(x["effectiveDate"]), float(x["percentRate"]) / 100.0) for x in items if x.get("percentRate") is not None]
    s = pd.Series([v for _, v in rows], index=[d for d, _ in rows]).sort_index()
    return s[~s.index.duplicated(keep="last")]


def fetch_ecb_dfr() -> pd.Series:
    r = requests.get(ECB_DFR_URL, headers=HEADERS, timeout=20)
    r.raise_for_status()
    reader = csv.DictReader(io.StringIO(r.text))
    rows = []
    for row in reader:
        tp = row.get("TIME_PERIOD")
        val = row.get("OBS_VALUE")
        if tp and val:
            try:
                rows.append((pd.Timestamp(tp), float(val) / 100.0))
            except ValueError:
                pass
    s = pd.Series([v for _, v in rows], index=[d for d, _ in rows]).sort_index()
    return s[~s.index.duplicated(keep="last")]


def fetch_us_annual_cpi() -> Dict[int, float]:
    r = requests.get(WB_US_CPI_URL, headers=HEADERS, timeout=20)
    r.raise_for_status()
    data = r.json()[1]
    return {int(item["date"]): float(item["value"]) for item in data if item.get("value") is not None}


def build_ppp_real_fx(monthly_spot: pd.Series, tr_cpi_df: pd.DataFrame, us_annual_cpi: Dict[int, float]) -> List[Dict[str, object]]:
    """
    Construct a bilateral PPP Real Exchange Rate index (Base = 100 at sample start):
        RER_t = 100 * (P_TR_t / P_US_t) / (S_t / S_0)
    Values > 100 imply real TRY appreciation (higher Turkish price level in USD terms vs. base).
    """
    df = pd.DataFrame({"spot": monthly_spot}).join(tr_cpi_df["cpi_mom"], how="inner").dropna()
    if len(df) < 12:
        return []
    tr_idx = (1.0 + df["cpi_mom"] / 100.0).cumprod()
    tr_idx = tr_idx / tr_idx.iloc[0]

    # Monthly US inflation proxy from annual World Bank US CPI (fallback 2.5% for current partial year)
    us_mom = pd.Series(
        [(1.0 + us_annual_cpi.get(dt.year, us_annual_cpi.get(dt.year - 1, 2.5)) / 100.0) ** (1.0 / 12.0) - 1.0 for dt in df.index],
        index=df.index,
    )
    us_idx = (1.0 + us_mom).cumprod()
    us_idx = us_idx / us_idx.iloc[0]

    ppp_implied_spot = df["spot"].iloc[0] * (tr_idx / us_idx)
    real_fx_index = 100.0 * (tr_idx / us_idx) / (df["spot"] / df["spot"].iloc[0])

    return [
        {
            "month": dt.strftime("%Y-%m"),
            "actual_usdtry": round(float(df.loc[dt, "spot"]), 4),
            "ppp_implied_usdtry": round(float(ppp_implied_spot.loc[dt]), 4),
            "real_fx_index": round(float(real_fx_index.loc[dt]), 2),
        }
        for dt in df.index
    ]


def main() -> None:
    print("1/4 Fetching live central bank funding rates (CBRT, NY Fed EFFR, ECB DFR) + CPI...")
    cbrt = fetch_cbrt_repo()
    cpi_tr = fetch_cbrt_cpi_monthly()
    effr = fetch_nyfed_effr()
    ecb_dfr = fetch_ecb_dfr()
    us_cpi = fetch_us_annual_cpi()

    print("2/4 Fetching 10-year daily EM & G10 FX pairs from Yahoo Finance...")
    usdtry = fetch_yahoo_fx("USDTRY=X")
    eurtry = fetch_yahoo_fx("EURTRY=X")
    usdbrl = fetch_yahoo_fx("USDBRL=X")
    usdzar = fetch_yahoo_fx("USDZAR=X")
    usdmxn = fetch_yahoo_fx("USDMXN=X")

    print("3/4 Running Carry Trade, Fama UIP HAC Regression, PPP Real FX, and GARCH(1,1) MLE...")
    carry_usd = compute_carry_index(usdtry, cbrt, effr)
    carry_eur = compute_carry_index(eurtry, cbrt, ecb_dfr)

    # Monthly UIP Fama regressions (USD/TRY and EUR/TRY)
    m_usdtry = usdtry.resample("ME").last()
    m_eurtry = eurtry.resample("ME").last()
    m_cbrt = cbrt.resample("ME").last().ffill()
    m_effr = effr.resample("ME").last().ffill()
    m_ecb = ecb_dfr.resample("ME").last().ffill()

    uip_usd = run_fama_uip_regression(m_usdtry, m_cbrt, m_effr, hac_lags=4)
    uip_eur = run_fama_uip_regression(m_eurtry, m_cbrt, m_ecb, hac_lags=4)

    # Bilateral PPP Real Exchange Rate index
    ppp_series = build_ppp_real_fx(m_usdtry, cpi_tr, us_cpi)

    # GARCH(1,1) & EWMA volatility on USD/TRY and EUR/TRY daily log returns
    lr_usdtry = np.log(usdtry / usdtry.shift(1)).dropna()
    lr_eurtry = np.log(eurtry / eurtry.shift(1)).dropna()
    garch_usd = fit_garch_1_1(lr_usdtry)
    ewma_usd = compute_ewma_vol(lr_usdtry, lam=0.94)
    garch_eur = fit_garch_1_1(lr_eurtry)
    tails_usd = crash_tail_summary(lr_usdtry)
    tails_eur = crash_tail_summary(lr_eurtry)

    # EM Peer Currency depreciation & realized volatility comparison (same 10y horizon)
    em_peers = []
    for label, ser in [
        ("USD/TRY (Türkiye)", usdtry),
        ("EUR/TRY (Türkiye)", eurtry),
        ("USD/BRL (Brazil)", usdbrl),
        ("USD/ZAR (South Africa)", usdzar),
        ("USD/MXN (Mexico)", usdmxn),
    ]:
        lr = np.log(ser / ser.shift(1)).dropna()
        tot_dep = (ser.iloc[-1] / ser.iloc[0] - 1.0) * 100.0
        ann_vol = float(lr.std(ddof=1) * np.sqrt(252) * 100.0)
        em_peers.append(
            {
                "pair": label,
                "start_rate": round(float(ser.iloc[0]), 4),
                "latest_rate": round(float(ser.iloc[-1]), 4),
                "cumulative_move_pct": round(float(tot_dep), 1),
                "ann_vol_pct": round(ann_vol, 2),
                "worst_1d_shock_pct": round(float(lr.max() * 100.0), 2),
            }
        )

    # Pre-compute live Garman-Kohlhagen snapshot (3M & 6M Importer/Exporter)
    s_usd = float(usdtry.iloc[-1])
    s_eur = float(eurtry.iloc[-1])
    r_try = float(cbrt.iloc[-1])
    r_usd = float(effr.iloc[-1])
    r_eur = float(ecb_dfr.iloc[-1])
    vol_usd = max(garch_usd.latest_vol_ann_pct / 100.0, 0.08)
    vol_eur = max(garch_eur.latest_vol_ann_pct / 100.0, 0.08)

    gk_sample = garman_kohlhagen(
        spot=s_usd,
        strike=round(s_usd * np.exp((r_try - r_usd) * 0.25), 2),
        tenor_years=0.25,
        r_domestic=r_try,
        r_foreign=r_usd,
        vol=vol_usd,
        option_type="call",
    )
    hedge_sample = corporate_hedge_payoffs(s_usd, 0.25, r_try, r_usd, vol_usd, role="importer", otm_buffer_pct=5.0)

    # Weekly downsampled timeseries for clean browser rendering
    wk_idx = carry_usd.resample("W-FRI").last().index
    dates_wk = sorted(
        set(carry_usd.index[carry_usd.index.get_indexer(wk_idx, method="pad").clip(min=0)]).union(
            {carry_usd.index[0], carry_usd.index[-1]}
        )
    )
    eur_aligned = carry_eur.reindex(dates_wk, method="pad")
    g_aligned = garch_usd.conditional_vol_ann.reindex(dates_wk, method="pad")
    e_aligned = ewma_usd.reindex(dates_wk, method="pad")

    # Export CSVs
    exports_dir = ROOT / "data" / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    carry_usd.round(5).to_csv(exports_dir / "usdtry_carry_daily.csv")
    carry_eur.round(5).to_csv(exports_dir / "eurtry_carry_daily.csv")
    pd.DataFrame({"garch_vol_pct": garch_usd.conditional_vol_ann, "ewma_vol_pct": ewma_usd}).round(3).to_csv(
        exports_dir / "usdtry_volatility_daily.csv"
    )

    payload = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "live_market_inputs": {
            "as_of_date": usdtry.index[-1].strftime("%Y-%m-%d"),
            "usdtry_spot": round(s_usd, 4),
            "eurtry_spot": round(s_eur, 4),
            "cbrt_repo_pct": round(r_try * 100.0, 2),
            "nyfed_effr_pct": round(r_usd * 100.0, 2),
            "ecb_dfr_pct": round(r_eur * 100.0, 2),
            "usd_try_spread_pp": round((r_try - r_usd) * 100.0, 2),
            "eur_try_spread_pp": round((r_try - r_eur) * 100.0, 2),
            "usdtry_garch_vol_pct": round(garch_usd.latest_vol_ann_pct, 2),
            "eurtry_garch_vol_pct": round(garch_eur.latest_vol_ann_pct, 2),
            "usdtry_3m_cip_fwd": round(gk_sample.forward_cip, 4),
        },
        "garch_usdtry": {
            "omega": round(garch_usd.omega, 5),
            "alpha": round(garch_usd.alpha, 4),
            "beta": round(garch_usd.beta, 4),
            "persistence": round(garch_usd.persistence, 4),
            "half_life_days": round(garch_usd.half_life_days, 1),
            "unconditional_vol_pct": round(garch_usd.unconditional_vol_ann_pct, 2),
            "latest_vol_pct": round(garch_usd.latest_vol_ann_pct, 2),
            "tails": tails_usd,
        },
        "garch_eurtry": {
            "omega": round(garch_eur.omega, 5),
            "alpha": round(garch_eur.alpha, 4),
            "beta": round(garch_eur.beta, 4),
            "persistence": round(garch_eur.persistence, 4),
            "half_life_days": round(garch_eur.half_life_days, 1),
            "unconditional_vol_pct": round(garch_eur.unconditional_vol_ann_pct, 2),
            "latest_vol_pct": round(garch_eur.latest_vol_ann_pct, 2),
            "tails": tails_eur,
        },
        "uip_usdtry": uip_usd,
        "uip_eurtry": uip_eur,
        "carry_regimes_usd": summarize_carry_regimes(carry_usd),
        "carry_regimes_eur": summarize_carry_regimes(carry_eur),
        "em_peers": em_peers,
        "ppp_real_fx": ppp_series,
        "hedge_sample_3m_importer": hedge_sample,
        "timeseries_weekly": {
            "dates": [d.strftime("%Y-%m-%d") for d in dates_wk],
            "usd_carry_index": [round(float(carry_usd.loc[d, "carry_index"]), 2) for d in dates_wk],
            "eur_carry_index": [round(float(eur_aligned.loc[d, "carry_index"]), 2) for d in dates_wk],
            "usd_spot_only": [round(float(carry_usd.loc[d, "spot_only_index"]), 2) for d in dates_wk],
            "usd_rate_spread_pp": [round(float(carry_usd.loc[d, "rate_spread_pp"]), 2) for d in dates_wk],
            "garch_vol_pct": [round(float(g_aligned.loc[d]), 2) for d in dates_wk],
            "ewma_vol_pct": [round(float(e_aligned.loc[d]), 2) for d in dates_wk],
        },
    }

    out_path = ROOT / "docs" / "data" / "fx_lab_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"4/4 Saved {out_path} ({out_path.stat().st_size:,} bytes) + CSV exports!")
    print("\n=== KEY LIVE FX LAB METRICS ===")
    print(f"  USD/TRY: {s_usd:.4f} | EUR/TRY: {s_eur:.4f} | CBRT: {r_try*100:.2f}% | EFFR: {r_usd*100:.2f}% | ECB DFR: {r_eur*100:.2f}%")
    print(f"  GARCH(1,1) USD/TRY: alpha={garch_usd.alpha:.4f}, beta={garch_usd.beta:.4f}, pers={garch_usd.persistence:.4f}, half-life={garch_usd.half_life_days:.1f}d, latest vol={garch_usd.latest_vol_ann_pct:.2f}%")
    print(f"  Fama UIP (USD/TRY, n={uip_usd['n_months']}m): beta={uip_usd['beta']:.3f} (HAC SE={uip_usd['beta_se']:.3f}), p(beta=1)={uip_usd['p_val_beta_eq_1_uip']:.4f}")
    for r_row in payload["carry_regimes_usd"]:
        print(f"  Regime {r_row['regime']:38s}: Carry {r_row['total_carry_return_pct']:+6.2f}% | Spot {r_row['spot_return_pct']:+6.2f}% | Sharpe {r_row['sharpe']:+.2f}")


if __name__ == "__main__":
    main()
