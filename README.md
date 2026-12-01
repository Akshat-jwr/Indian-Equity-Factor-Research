# Indian Equity Factor Research (`factor_lab`)

Point-in-time (PIT) cross-sectional factor research pipeline for **Indian large- and mid-cap cash equities (NIFTY 500 primary universe & NIFTY 100 large-cap sub-universe)**, built from raw NSE Bhavcopies (`cm` + `UDiFF`), corporate-action circulars (`Bc`), and `nse-historical-membership` (`2020-01` to `2026-10`) plus a 15-year cross-dataset check (`Nifty500_Pit_data`, `2011–2025`).

## Key Empirical Findings

* **Momentum (`mom_12_1`) Is the Sole FDR-Significant Dev Factor**: Cleared Benjamini–Hochberg FDR at `q < 0.05` on NIFTY 500 Dev (`RankIC +0.0576`, NW `t = 3.60`, `q = 0.0016`), stayed positive in the locked 26-month OOS holdout (`RankIC +0.0294` while NIFTY 500 PR returned `-3.19%`), and persisted across 2011–2025 (`RankIC +0.0531`, `t = 4.31`, `q = 5.70e-05`).
* **Dev-Frozen Hysteresis (`Q5_buf30`) Cut Turnover & Beat Both Benchmarks OOS**: Retaining held stocks down to rank top-30% cut monthly one-way turnover by ~7.5 pp and outperformed **both** `NIFTY 500 PR` (`+1.66%/yr`) and dividend-matched `EW-Universe Net (20 bps)` (`+0.58%/yr`) in locked OOS (`-1.53%` net CAGR).
* **Large-Cap Concentration Risk (`NIFTY 100` vs. `NIFTY 500`)**: While momentum stayed positive across the ~100-stock NIFTY 500 Q5 basket (OOS `RankIC +0.0294`, `Q5_buf30` `+0.58%/yr` vs `EW-Universe Net`), the concentrated 20-stock NIFTY 100 Q5 basket suffered a sharp momentum reversal in 2024–2026 (OOS `RankIC -0.0532`, `-15.17%` CAGR, `-13.18%/yr` vs `EW-Universe Net`), showing that standalone price momentum carries severe crowding risk in narrow large-cap universes.
* **Equal-Weight Size Beta Exposed Liquidity Mirage**: Equal-weighting NIFTY 500 outpaced cap-weighted `NIFTY 500 PR` by `+11.29%/yr` in Dev; `amihud_60d` and `turnover_surprise` appeared to beat `NIFTY 500 PR` yet delivered near-zero alpha over `EW-Universe` (`+0.73%` and `-0.68%` vs Gross).
* **Microstructure Decay & Cost Destruction (`rev_1m`) + Honest Active DSR/PBO**: `rev_1m` showed genuine `1d` predictability (`RankIC +0.0577`, `t = 3.40`), decayed past `5–10d`, and was wiped out at monthly rebalance by `80.9%/month` turnover. Evaluating multiple-testing on **active returns (`Q5 Net - EW-Universe Net 20 bps`)** rather than bull-market beta reduces 8-block CSCV **PBO from `0.471` (raw) to `0.186` (active)** and shows full-sample active `IR = 0.659` (`PSR = 0.941`) / `Q5_buf30` `IR = 0.789` (`PSR = 0.968`), while honest active `DSR_primary` across `10` primary configs (`0.070` / `0.123`) highlights finite 68-month power limits.

### Headline In-Sample (`2021-01..2024-06`, 42m) vs. Locked OOS (`2024-07..2026-08`, 26m) Summary

| Universe   | Strategy                  |   IS RankIC |   OOS RankIC |   IS Net CAGR (%) |   OOS Net CAGR (%) |   IS Active vs EW Net (%) |   OOS Active vs EW Net (%) |
|:-----------|:--------------------------|------------:|-------------:|------------------:|-------------------:|--------------------------:|---------------------------:|
| NIFTY 500  | mom_12_1 Q5 (20bps)       |      0.0576 |       0.0294 |             44.82 |              -2.4  |                     10.74 |                      -0.29 |
| NIFTY 500  | mom_12_1 Q5_buf30 (20bps) |      0.0576 |       0.0294 |             45.08 |              -1.53 |                     11    |                       0.58 |
| NIFTY 500  | EW-Universe (Net 20bps)   |             |              |             34.08 |              -2.11 |                      0    |                       0    |
| NIFTY 500  | EW-Universe (Gross)       |             |              |             34.42 |              -1.92 |                      0.34 |                       0.19 |
| NIFTY 500  | Price Return Index        |             |              |             23.13 |              -3.19 |                           |                            |
| NIFTY 100  | mom_12_1 Q5 (20bps)       |      0.0564 |      -0.0532 |             36.52 |             -15.17 |                      9.28 |                     -13.18 |
| NIFTY 100  | EW-Universe (Net 20bps)   |             |              |             27.25 |              -1.99 |                      0    |                       0    |
| NIFTY 100  | EW-Universe (Gross)       |             |              |             27.53 |              -1.83 |                      0.29 |                       0.16 |
| NIFTY 100  | Price Return Index        |             |              |             19.81 |              -4.44 |                           |                            |

> **Full Research Report**: Read [`outputs/RESEARCH_REPORT.md`](outputs/RESEARCH_REPORT.md) for complete statistical methodology, Sharpe/DSR/PBO audits, cost sweeps, causal market-regime splits, corporate-action/dividend decomposition, and 2011–2025 cross-dataset checks.

### Selected Empirical Figures

![Dev Multi-Horizon Signal Decay](outputs/figures/04_factor_decay_curves.png)
![Q5 Long-Only Net Equity Curves vs Benchmarks](outputs/figures/06_equity_curves_net_vs_bench.png)
![Transaction Cost Sensitivity Decay](outputs/figures/07_cost_sensitivity_decay.png)

---

## Core Design & Research Guardrails

1. **Zero Look-Ahead Law**: All factor windows, cross-sectional winsorization thresholds (`[1%, 99%]` / `5 * MAD`), percentile ranks, z-scores, and Q5 selection masks depend strictly on data at `<= t_m`. Monthly rebalances execute at `t_m + 1` open (`next_open`, with `next_close` robustness).
2. **Corporate-Action & Identity Integrity**: Persistent `entity_id` links face-value split ISIN reissues (`315` transitions) and NSE symbol changes (`HDFC -> HDFCBANK`, `MINDTREE -> LTIM`, `ZOMATO -> ETERNAL`). `adj_close` / `adj_open` causally include splits, bonuses, and cash dividends (`Bc`), strictly separated from unadjusted INR `turnover_inr`.
3. **Forced Delisting Policy**: Merged/suspended holdings exit at last observed `adj_close` with sensitivity sweeps (`delisting_haircut in {0.0, -0.15, -0.30}`) logged in [`delisting_events.csv`](outputs/tables/delisting_events.csv).
4. **Indian Cash-Equity Cost Model & Framing**: `20 bps/side` (`cost_per_side_bps / 10_000 * sum_i |w_target - w_drifted|`; 100% replacement = 40 bps round-trip), swept across `{0, 10, 20, 35, 50}` bps/side. **Q5 Long-Only** is primary vs **EW-Universe Gross/Net** and **Price Return Index**; `Q5 - Q1` is strictly labeled non-tradable under SLBM constraints.
5. **Trial Ledger (`95` total logged trials)**: Idempotent `outputs/trial_registry.jsonl` tags `10` `primary_strategy` Dev trials separately from `45` `robustness_sweep` evaluations.
6. **Zero Raw Data Commits**: `references/`, `data/raw/`, `data/processed/`, and `*.parquet` remain gitignored.

## Five Core Factors

| Factor Key | Formula at Month-End Close `t_m` | Window / Min Obs | Orientation |
| --- | --- | --- | --- |
| `mom_12_1` | `P_adj[t-21] / P_adj[t-252] - 1` | 252d skip 21d (min 220) | Higher = stronger trend |
| `rev_1m` | `-(P_adj[t] / P_adj[t-21] - 1)` | 21d (min 18) | Negated 1m return |
| `low_vol_60d` | `-sqrt(252) * std(r[t-59:t])` | 60d (min 50) | Negated realized volatility |
| `amihud_60d` | `log(mean(|r_s| / turnover_inr_s) + 1e-15)` | 60d (min 45) | Higher = less liquid |
| `turnover_surprise` | `log(mean(turnover[t-20:t]) / mean(turnover[t-251:t-21]))` | 21d / prior 231d (min 18 / 180) | Higher = volume surge |

## Repository Layout & End-to-End Reproduction

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Full end-to-end reproduction (Scripts 01-06 + pytest + ruff)
make reproduce
```

- `config/`: [`experiment.yaml`](config/experiment.yaml) and [`factors.yaml`](config/factors.yaml)
- `src/factor_lab/`: `data/`, `factors/`, `evaluation/`, `backtest/`, `synthetic/`, `reporting/`
- `scripts/`: `01_build_and_audit_data.py` through `06_generate_report.py`
- `tests/`: `test_data_integrity.py`, `test_no_lookahead.py`, `test_factors_math.py`, `test_stats_inference.py`, `test_backtest_accounting.py`, `test_synthetic_recovery.py`, `test_reporting_outputs.py`
- `outputs/`: Audit logs ([`data_audit_report.md`](outputs/audit/data_audit_report.md)), result CSVs (`outputs/tables/`), 8 PNG plots (`outputs/figures/`), and full study [`outputs/RESEARCH_REPORT.md`](outputs/RESEARCH_REPORT.md).
# Indian-Equity-Factor-Research
