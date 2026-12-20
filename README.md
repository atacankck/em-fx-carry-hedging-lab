# Emerging-Market FX Carry, UIP/PPP, GARCH(1,1) & Garman–Kohlhagen Hedging Lab

**Live Interactive Workbench:** [https://atacankck.github.io/em-fx-carry-hedging-lab/](https://atacankck.github.io/em-fx-carry-hedging-lab/)

An empirical FX, monetary-regime, and currency derivatives research lab combining official central bank funding rates (**CBRT 1-Week Repo**, **Federal Reserve Bank of New York EFFR**, **ECB Deposit Facility Rate**), 10 years of daily EM & G10 exchange rates, pure-Python **MLE GARCH(1,1)** tail-volatility modeling, **Fama (1984) UIP** Newey–West HAC regressions, **PPP Real Exchange Rate** dynamics, and an exact **Garman–Kohlhagen (1983)** corporate hedging simulator.

## Key Live Empirical Findings (As of December 19, 2026)

| Metric | Live Result | Institutional Interpretation |
| :--- | :---: | :--- |
| **Live Funding Spreads** | **USD +31.86 pp** · **EUR +33.50 pp** | CBRT `36.00%` vs. NY Fed EFFR `4.14%` & ECB DFR `2.50%` |
| **2021–2023 Negative Real-Rate Carry** | **−50.03%** (`Sharpe −1.29`) | Carry collapses when unorthodox cuts fuel FX depreciation |
| **2023–2026 Orthodox Pivot Carry** | **+43.23%** (`Sharpe +1.37`) | High real carry overwhelms −59.33% nominal spot decline |
| **Fama (1984) UIP Slope (USD/TRY, n = 118m)** | **$\hat{\beta} = -0.508$** (`HAC SE 0.312`) | Rejects UIP ($H_0: \beta = 1$) at $p < 0.0001$ ($t = -4.83$) |
| **Fama (1984) UIP Slope (EUR/TRY, n = 118m)** | **$\hat{\beta} = -0.621$** (`HAC SE 0.310`) | Rejects UIP ($H_0: \beta = 1$) at $p < 0.0001$ ($t = -5.23$) |
| **MLE GARCH(1,1) (USD/TRY)** | $\alpha = 0.1034, \beta = 0.8894$ | Persistence `0.9928` · Half-life **96.3 trading days** |
| **USD/TRY Crash-Tail Risk (2,602 days)** | **29 days > 3%** · **11 days > 5%** | Excess kurtosis `111.26` · Worst 1-day jump `+20.54%` |
| **Bilateral PPP Real TRY Index** | Trough **50.15** (Jun 2023) → **77.90** (Nov 2026) | Quantifies post-2023 real appreciation strategy |

## Quantitative Modules

- **`engine/carry_uip.py`:** Exact daily funded carry-trade total-return accumulator (strictly lagged funding rates), regime decomposition across four Turkish monetary episodes, and Fama (1984) UIP OLS regression with Newey–West HAC standard errors + Wald test of $H_0: \beta = 1$.
- **`engine/volatility.py`:** Pure-Python Gaussian Quasi-MLE GARCH(1,1) estimator via `scipy.optimize` (`L-BFGS-B`), RiskMetrics EWMA ($\lambda = 0.94$), volatility shock half-life, and crash-tail skewness/kurtosis diagnostics.
- **`engine/fx_options.py`:** Closed-form **Garman–Kohlhagen (1983)** European FX Call/Put pricer, all 6 analytical Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho_d, \rho_f$), Covered Interest Parity (CIP) outright forward & swap points, and Brent root-finding solver for **Zero-Cost Collars** across both Importer and Exporter exposures.
- **`tests/test_fx_lab.py`:** 5/5 `pytest` suite verifying put-call parity to `1e-9`, finite-difference verification of all 6 Greeks for both Calls and Puts, exact zero net premium for Importer & Exporter collars, GARCH(1,1) parameter recovery on simulated clusters, and UIP unbiasedness.

## Quick Start

```bash
pip install -r requirements.txt
python scripts/fetch_and_run.py
pytest -v
python -m http.server 8000 --directory docs
```

## Author

**İsmail Atacan Küçük** — B.S. Economics, Bilkent University (Incoming Exchange Student, University of Mannheim).
Licensed under the [MIT License](LICENSE).
