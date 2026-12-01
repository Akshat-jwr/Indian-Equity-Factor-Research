# Implementation Plan — Indian Equity Factor Research

## 2. Locked Research Specification & Mathematical Contracts

### 2.1 Point-in-Time (PIT) Universe & Entity Identity Rules

* **Persistent Entity ID (`entity_id`)**: Indian NSE tickers rename and merge frequently (e.g., `HDFC` into `HDFCBANK`, `MINDTREE` to `LTIM`, `CADILAHC` to `ZYDUSLIFE`, `TATAGLOBAL` to `TATACONSUM`, `ZOMATO` to `ETERNAL`). The ingestion layer must map symbols via **ISIN** (or a verified symbol-change mapping table built from NSE circulars in `nse-historical-membership`) so renames do not create fake delistings or truncated lookback windows.
* **PIT Eligibility at Rebalance Date `t`**: A stock `i` is eligible on rebalance date `t` if and only if:
  1. `i` is an active member of the target index on date `t` according to the PIT membership table.
  2. `i` traded on date `t` (`volume > 0` and valid `close > 0`).
  3. `i` satisfies the minimum non-missing history required for the specific factor being computed.
* **Price Adjustment Separation**:
  * Use corporate-action-adjusted prices (`adj_close`, and `adj_open = open * (adj_close / close)`) for **returns, momentum, reversal, and realized volatility**.
  * Use unadjusted traded value in INR (`turnover_inr = TOTTRDVAL` if present in NSE data, else `unadj_close * unadj_volume`) for **Amihud illiquidity** and **liquidity checks**. Never multiply adjusted close by unadjusted volume.
* **Delisting & Missing-Exit Policy**:
  * If a held stock is removed from the index at rebalance date `t` and still trades on `t+1`, sell it normally at the `t+1` execution price.
  * If a held stock ceases trading (suspension, merger without cash price, or delisting) before the next rebalance, never silently drop the position or forward-fill indefinitely. Exit at the last observed traded price and run a sensitivity stress test applying a configurable delisting haircut `delisting_haircut in {0.0, -0.15, -0.30}` to every forced-exit event, logging all such events in `outputs/tables/delisting_events.csv`.

### 2.2 The Five Core Factors

All five factors are oriented so that **higher factor value = higher hypothesized future return** (tested two-sided in statistical inference; sign convention exists only to standardize Q5 as the expected top quintile).

| Factor Key | Formula at Rebalance Close `t` | Window / Min Obs | Expected Sign & Orientation |
| --- | --- | --- | --- |
| `mom_12_1` | `P_adj[t-21] / P_adj[t-252] - 1` | 252 trading days (skip last 21); min 220 valid days | Positive (higher past 12–1m return = higher score) |
| `rev_1m` | `-(P_adj[t] / P_adj[t-21] - 1)` | 21 trading days; min 18 valid days | Negated return (past 1m losers get highest score) |
| `low_vol_60d` | `-sqrt(252) * std(r[t-59:t])` | 60 trading days of simple daily returns; min 50 valid days | Negated realized vol (lowest vol gets highest score) |
| `amihud_60d` | `log(mean_{s=t-59..t}(|r_s| / turnover_inr_s) + 1e-15)` | 60 trading days; min 45 days with `turnover_inr > 0`; `eps = 1e-15` | Positive (more illiquid gets higher score; log-transformed for skew) |
| `turnover_surprise` | `log(mean(turnover_inr[t-20:t]) / mean(turnover_inr[t-251:t-21]))` | 21d numerator vs. prior 231d denominator; min 18 / 180 valid days | Positive ratio = abnormal recent trading surge (evaluate two-sided) |

* **Cross-Sectional Standardization (Computed Strictly Within Each Date `t` Over Eligible Stocks Only)**:
  1. Winsorize raw factor values cross-sectionally at the `[1%, 99%]` percentiles (or `MAD` clipping at `5 * MAD` as a documented robustness option).
  2. Compute cross-sectional percentile rank `u_{i,t} in (0, 1]` (used for quintile assignment and RankIC) and cross-sectional z-score `z_{i,t} = (x_{i,t} - mean_t) / std_t` (used for Pearson IC and optional composite diagnostics).
  3. No cross-date normalization and no forward-filling stale factor values across missing months.

### 2.3 Execution Timing & Indian Cash-Equity Cost Model

* **Rebalance Calendar**: Monthly, on the **last NSE trading day `t_m` of each calendar month**.
* **Execution Convention (Zero Look-Ahead)**:
  * Compute all factor scores using data up to and including close of `t_m`.
  * Execute rebalance trades at the **open of the next NSE trading day `t_m + 1`** (primary convention).
  * Holding-period return for stock `i` in month `m+1`: `R_{i, m+1} = P_adj_open[i, t_{m+1}+1] / P_adj_open[i, t_m+1] - 1`.
  * Secondary robustness mode executing at `t_m + 1` close (`exec_price: next_close`).
* **Transaction Cost Model (Indian Delivery Equities)**:
  * Baseline one-way cost: **20 bps**.
  * Portfolio net return at month `m+1`: `R_net[p, m+1] = R_gross[p, m+1] - c_1way * Turnover_m`, where `Turnover_m = sum_i |w_target[i, m] - w_drifted[i, m-]|`, multiplied by `cost_per_side_bps / 10_000` (so full 100% replacement incurs `2 * cost_per_side_bps = 40 bps` round-trip).
  * Mandatory cost sensitivity sweep: `{0, 10, 20, 35, 50}` bps per side.
* **Long-Short Framing**:
  * Primary investable portfolio: Equal-weighted **Q5 (top quintile)** long-only portfolio compared against (a) the Nifty 500 / Nifty 100 benchmark and (b) the Equal-Weighted Eligible Universe (`EW-Universe`).
  * Research diagnostic only: **Q5–Q1 Long-Short spread**, explicitly labeled non-tradable in Indian cash equities.

### 2.4 Chronological Split & Anti-Snooping Protocol

* Locked at the end of Milestone 0 based on the audited clean-data start date:
  * Primary (`nse-historical-membership`, `2020-01` onward):
    * Warmup (factor lookback only, no scoring): first 12 months (`2020-01` to `2020-12`)
    * Development / In-Sample (IS): `2021-01` to `2024-06` (42 monthly rebalances)
    * Locked Out-of-Sample Holdout (OOS): `2024-07` to latest clean month
  * Long-horizon cross-check (`Nifty500_Pit_data`, `2011`–`2025`):
    * Train: `2011`–`2018`, Validation: `2019`–`2021`, Locked Holdout OOS: `2022`–end
* Every experimental run appends an immutable entry to `outputs/trial_registry.jsonl`.

## 3. Canonical Processed Data Schema (`data/processed/pit_panel.parquet`)

| Column | Dtype | Contract / Invariant |
| --- | --- | --- |
| `date` | `datetime64[ns]` | NSE trading date (monotonic, no weekends/holidays) |
| `entity_id` | `string` | Persistent ID (ISIN preferred; never raw volatile ticker alone) |
| `symbol` | `string` | Active NSE ticker symbol on `date` |
| `open`, `high`, `low`, `close` | `float64` | Raw unadjusted prices (`high >= close >= low`, `> 0`) |
| `adj_close` | `float64` | Corporate-action adjusted close (`> 0`) |
| `adj_open` | `float64` | `open * (adj_close / close)` |
| `volume` | `float64` | Unadjusted traded share volume (`>= 0`) |
| `turnover_inr` | `float64` | Unadjusted traded value in INR (`TOTTRDVAL` or `close * volume`) |
| `in_nifty100` | `bool` | PIT membership flag on `date` |
| `in_nifty200` | `bool` | PIT membership flag on `date` |
| `in_nifty500` | `bool` | PIT membership flag on `date` |
| `is_tradable` | `bool` | `volume > 0` and finite `open`, `close`, `adj_close` |

## 4. Milestones & Gate Conditions

* **Milestone 0**: Repo scaffold, source inspection, ingestion, entity resolution, data audit (`outputs/audit/data_audit_report.md`, `outputs/audit/constituent_counts.png`, `pytest tests/test_data_integrity.py`).
* **Milestone 1**: PIT panel builder & anti-leakage harness (`pytest tests/test_no_lookahead.py`).
* **Milestone 2**: Five-factor calculation & preprocessing engine (`pytest tests/test_factors_math.py tests/test_no_lookahead.py`).
* **Milestone 3**: Synthetic planted-signal & null-discovery verification (`pytest tests/test_synthetic_recovery.py`, `outputs/tables/synthetic_validation_summary.csv`).
* **Milestone 4**: Factor-level statistical research engine on Dev (`ic_summary_dev.csv`, `factor_decay_dev.csv`, `quintile_summary_dev.csv`, `pytest tests/test_stats_inference.py`).
* **Milestone 5**: Cost-aware portfolio backtester & benchmark comparison (`pytest tests/test_backtest_accounting.py`, Dev cost-sensitivity table).
* **Milestone 6**: Statistical validation (Newey-West, BH FDR, DSR, PBO), regimes, single locked OOS holdout (`04_run_oos_holdout.py`), and long-horizon `Nifty500_Pit_data` cross-check (`05_run_cross_dataset_check.py`).
* **Milestone 7**: Publication-grade figures (`01`–`08`) and programmatic `outputs/RESEARCH_REPORT.md` + `make reproduce` / end-to-end reproducibility.
