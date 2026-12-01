# Empirical Equity Factor Research on Indian Large- and Mid-Cap Cash Equities (NIFTY 500 Primary & NIFTY 100 Sub-Universe)

*Generated programmatically from audited pipeline CSV outputs (`outputs/tables/` and `outputs/audit/`) and trial ledger (`outputs/trial_registry.jsonl`). Zero manual table edits.*

---

## 1. Executive Summary

This study evaluates five canonical price- and liquidity-based equity factors—**12–1 Month Momentum (`mom_12_1`)**, **1-Month Short-Term Reversal (`rev_1m`)**, **60-Day Low Volatility (`low_vol_60d`)**, **60-Day Amihud Illiquidity (`amihud_60d`)**, and **Turnover Surprise (`turnover_surprise`)**—on **Indian large- and mid-cap cash equities** using point-in-time (PIT) constituent histories of **NIFTY 500** (primary universe) alongside the **NIFTY 100** pure large-cap sub-universe from **2020-01-01** to **2026-10-13** (**1,679** NSE trading days).

Every portfolio simulation enforces strict causal timing (**close `t_m` signal -> next trading day open `t_m + 1` execution**), separates dividend- and split-adjusted total-return prices (`adj_close`, `adj_open`) from unadjusted INR traded value (`turnover_inr`), models **20 bps per side** Indian delivery equity transaction costs, benchmarks long-only **Q5** strategies against **both** the cap-weighted **Price Return Index** and an **Equal-Weighted Eligible Universe (`EW-Universe Gross` and `EW-Universe Net 20 bps`)**, and evaluates a single locked Out-of-Sample (OOS) holdout ending at signal date `2026-08-31` (final month holding period `2026-09-01` -> `2026-10-01`, the latest full month before the `2026-10-13` data cutoff).

### Key Empirical Findings

1. **In-Sample Development Winner (`mom_12_1`, 42 months, 2021-01 to 2024-06)**:
   - Only **`mom_12_1`** passes Benjamini–Hochberg FDR control at `q < 0.05` on NIFTY 500 Dev: Mean RankIC **`+0.0576`** (Annualized ICIR **`1.574`**, Newey–West `t = 3.599`, `p = 0.0003`, BH `q = 0.0016`), with `1.000` quintile monotonicity.
   - At **20 bps/side** costs on NIFTY 500, `mom_12_1` Q5 Net delivered **`44.82%`** CAGR (Sharpe `rf=6%`: **`1.689`**), outperforming **NIFTY 500 PR (`23.13%`)** by **`+21.69%/yr`**, **EW-Universe Gross (`34.42%`)** by **`+10.40%/yr`**, and apples-to-apples **EW-Universe Net 20 bps (`34.08%`)** by **`+10.74%/yr`** (`IR = 0.974`).
   - **Equal-Weight Beta Trap**: Because equal-weighting NIFTY 500 beat cap-weighted NIFTY 500 PR by `+11.29%/yr` in Dev, `amihud_60d` (`35.15%`) and `turnover_surprise` (`33.75%`) superficially beat NIFTY 500 PR by >10%/yr yet earn negligible net alpha (`+0.73%` and `-0.68%`) over `EW-Universe Gross`.

2. **Locked Out-of-Sample Holdout & NIFTY 100 Large-Cap Contrast (26 months, 2024-07 to 2026-08)**:
   - During India's post-2024 consolidation/correction (`NIFTY 500 PR = -3.19%` CAGR; `EW-Universe Net = -2.11%`), cross-sectional `mom_12_1` rank predictability in NIFTY 500 stayed positive (**RankIC `+0.0294`**, `t = 1.370`, non-tradable Q5–Q1 `+5.34%/yr`). Standard Q5 (`-2.40%` net) beat NIFTY 500 PR (`+0.79%/yr`) while trailing EW-Universe Net slightly (`-0.29%/yr`), whereas the Dev-frozen **30% hysteresis buffer (`Q5_buf30`)** beat **all benchmarks OOS** (`-1.53%` net, `+0.58%/yr` vs EW Net, `+1.66%/yr` vs Index PR).
   - **NIFTY 100 Pure Large-Caps vs NIFTY 500**: In Dev, `mom_12_1` also added alpha inside NIFTY 100 (`36.52%` net vs `27.25%` EW Net, `+9.28%/yr`), though BH FDR (`q = 0.1786`) lacked significance at `N=100`. In OOS, mega-cap rotation hit NIFTY 100 momentum sharply (`-15.17%` net vs `-4.44%` Index PR), underscoring that broader NIFTY 500 dispersion drives most Indian momentum stability.

3. **Active-Return Multiple-Testing Audit (`Trap Fixed: Alpha vs Beta`)**:
   - Evaluating Deflated Sharpe Ratio on raw long-only Q5 Sharpe flatters every factor via 2021–2024 bull-market beta (`raw DSR_total = 0.9203` for `mom_12_1`, `0.7144` even for failed `rev_1m`). Evaluating strictly on **active returns (`Q5 Net - EW-Universe Net 20 bps`)**: **8-block CSCV PBO falls from `0.5429` / `0.4714` (raw) down to `0.2286` / `0.1857` (active)**, confirming low active overfitting across bull and correction blocks. Full-sample active `IR = 0.659` (`PSR = 0.9412`) and buffered `IR = 0.789` (`PSR = 0.9684`) show genuine active skill in single-test terms, yet fall short of Bailey–López de Prado's strict multi-trial DSR hurdle (`E[max IR] = 1.282` across `10` primary configs -> `DSR_primary = 0.0698` / `0.1231`) given only 68 months. Longer statistical power is confirmed in our 15-year (`2011–2025`, 178m) check (`RankIC = +0.0531`, `t = 4.311`, BH `q = 5.70e-05`).

4. **Short-Horizon Reversal (`rev_1m`) Microstructure vs Monthly Cost Erosion**:
   - `rev_1m` carries real `1d` (`RankIC = +0.0577`, `t = 3.40`) and `5d` (`+0.0557`, `t = 3.15`) alpha, decays at `21d`, reverses at `126d` (`-0.0411`), and cannot survive `80.9%/month` delivery turnover.

#### Side-by-Side Headline Comparison: NIFTY 500 vs. NIFTY 100 (IS Dev vs. Locked OOS)

| universe   | strategy                  |   is_rank_ic |   oos_rank_ic |   is_net_cagr_pct |   oos_net_cagr_pct |   is_net_sharpe_rf |   oos_net_sharpe_rf |   is_active_vs_ew_net_pct |   oos_active_vs_ew_net_pct |   is_active_vs_index_pct |   oos_active_vs_index_pct |   is_max_dd_pct |   oos_max_dd_pct |
|:-----------|:--------------------------|-------------:|--------------:|------------------:|-------------------:|-------------------:|--------------------:|--------------------------:|---------------------------:|-------------------------:|--------------------------:|----------------:|-----------------:|
| NIFTY 500  | mom_12_1 Q5 (20bps)       |       0.0576 |        0.0294 |             44.82 |              -2.4  |              1.689 |              -0.311 |                     10.74 |                      -0.29 |                    21.69 |                      0.79 |          -18.53 |           -26.61 |
| NIFTY 500  | mom_12_1 Q5_buf30 (20bps) |       0.0576 |        0.0294 |             45.08 |              -1.53 |              1.766 |              -0.266 |                     11    |                       0.58 |                    21.95 |                      1.66 |          -17.02 |           -26.77 |
| NIFTY 500  | EW-Universe (Net 20bps)   |              |               |             34.08 |              -2.11 |              1.533 |              -0.356 |                      0    |                       0    |                    10.95 |                      1.08 |          -14.75 |           -23.11 |
| NIFTY 500  | EW-Universe (Gross)       |              |               |             34.42 |              -1.92 |              1.546 |              -0.345 |                      0.34 |                       0.19 |                    11.29 |                      1.27 |          -14.66 |           -23.04 |
| NIFTY 500  | Price Return Index        |              |               |             23.13 |              -3.19 |              1.193 |              -0.58  |                           |                            |                     0    |                      0    |          -12.15 |           -17.79 |
| NIFTY 100  | mom_12_1 Q5 (20bps)       |       0.0564 |       -0.0532 |             36.52 |             -15.17 |              1.37  |              -1.164 |                      9.28 |                     -13.18 |                    16.71 |                    -10.73 |          -22.63 |           -29.95 |
| NIFTY 100  | EW-Universe (Net 20bps)   |              |               |             27.25 |              -1.99 |              1.357 |              -0.45  |                      0    |                       0    |                     7.44 |                      2.45 |          -11.34 |           -20.75 |
| NIFTY 100  | EW-Universe (Gross)       |              |               |             27.53 |              -1.83 |              1.371 |              -0.439 |                      0.29 |                       0.16 |                     7.73 |                      2.61 |          -11.24 |           -20.69 |
| NIFTY 100  | Price Return Index        |              |               |             19.81 |              -4.44 |              0.989 |              -0.728 |                           |                            |                     0    |                      0    |          -11.86 |           -16.1  |

---

## 2. Point-in-Time Data Architecture & Automated Audit

### 2.1 Primary Dataset (`nse-historical-membership` + NSE Bhavcopies)

* **Raw Source**: Official NSE daily cash-market Bhavcopies (`cm` format through `2024-07-05`, `UDiFF` format from `2024-07-08`), NSE `PR` corporate-action (`Bc`) files, NSE `ind_close_all` index files, `EQUITY_L.csv`, and `symbolchange.csv`.
* **Total-Return Dividend & Split Scope**: Unlike raw exchange price indices, `ingest_nse_pit.py` adjusts constituent `adj_close` and `adj_open` **causally** for face-value splits, bonus issues, **AND `9,821` NSE `Bc` cash-dividend events** (`DIV`, `SPLDIV`, `INTDIV`, `SPDV`). Non-ratio corporate actions (demergers/rights) are flagged via `special_flag` without synthetic extrapolation.
* **Coverage Window**: **2020-01-01** to **2026-10-13** (**1,679** trading days), series `EQ`, `BE`, `BZ`. The final monthly rebalance is signal date **`2026-08-31`** (executing `2026-09-01`, exiting `2026-10-01`) because the subsequent `2026-09-30` cohort's 1-month holding window (`2026-11-02` exit) extends beyond our `2026-10-13` archive end.
* **Cross-Sectional Integrity**: Median daily PIT NIFTY 500 member count is **499** (`100.00%` OHLCV match rate, `0` `>5%` deviation days); median NIFTY 100 member count is **99** (`100.00%` match rate).
* **Supplemental Split Overrides & Verified Extreme Moves**:
  - `360ONE` (`2023-03-02`, `4.0x`: FV split Rs 2 -> Re 1 + 1:1 bonus) and `SHRIRAMFIN` (`2025-01-10`, `5.0x`: FV split Rs 10 -> Rs 2) were omitted from NSE `PR` `Bc` CSVs and added explicitly to `SUPPLEMENTAL_CORPORATE_ACTIONS`.
  - **`POLICYBZR` (`2026-09-24`, Rs 1,886.30 -> Rs 1,207.20, `-36.00%`, `27.35M` vol)** inside final OOS month 26 was verified via NSE Bhavcopy & market disclosures as a genuine IRDAI commission-cap selloff (zero split/bonus action).
  - Causally linked **315** ISIN split-chain transitions and NSE symbol renames (`HDFC -> HDFCBANK`, `MINDTREE -> LTIM`, `ZOMATO -> ETERNAL`, `TATAGLOBAL -> TATACONSUM`).
* **Cross-Dataset Constituent Agreement**: Annual Jaccard agreement between `nse-historical-membership` and `Nifty500_Pit_data` spans **`0.935–0.996`** over `2020–2026` (full audit: [`data_audit_report.md`](audit/data_audit_report.md)).

![PIT Universe Coverage and Cross-Dataset Agreement](figures/01_pit_universe_coverage.png)

#### Annual Cross-Dataset Jaccard Similarity (`nse-historical-membership` vs `Nifty500_Pit_data`)

|   year | eval_date   |   nse_pit_count |   nifty500_pit_count |   intersection |   union |   jaccard_similarity |
|-------:|:------------|----------------:|---------------------:|---------------:|--------:|---------------------:|
|   2014 | 2014-06-30  |             507 |                  500 |            415 |     592 |                0.701 |
|   2015 | 2015-06-30  |             497 |                  494 |            406 |     585 |                0.694 |
|   2016 | 2016-06-30  |             496 |                  493 |            404 |     585 |                0.691 |
|   2017 | 2017-06-30  |             497 |                  489 |            457 |     529 |                0.864 |
|   2018 | 2018-06-30  |             498 |                  500 |            478 |     520 |                0.919 |
|   2019 | 2019-06-30  |             499 |                  494 |            481 |     512 |                0.94  |
|   2020 | 2020-06-30  |             498 |                  499 |            491 |     506 |                0.97  |
|   2021 | 2021-06-30  |             498 |                  489 |            477 |     510 |                0.935 |
|   2022 | 2022-06-30  |             500 |                  501 |            484 |     517 |                0.936 |
|   2023 | 2023-06-30  |             501 |                  502 |            489 |     514 |                0.951 |
|   2024 | 2024-06-30  |             500 |                  494 |            492 |     502 |                0.98  |
|   2025 | 2025-06-30  |             499 |                  499 |            498 |     500 |                0.996 |
|   2026 | 2026-09-30  |             499 |                  526 |            499 |     526 |                0.949 |

---

## 3. Experimental Protocol, Benchmark Mechanics & Synthetic Verification

### 3.1 Rebalance & Cost Specification (Frozen Prior to OOS)

| Contract Element | Locked Specification |
| --- | --- |
| **Chronological Splits** | Warmup: `2020-01` to `2020-12` (12m, lookback only) · Dev (IS): `2021-01` to `2024-06` (**42m**) · Locked OOS Holdout: `2024-07` to `2026-08` (**26m**, last exit `2026-10-01`) |
| **Execution Timing** | Signal computed at month-end close `t_m` -> Trade executed at `t_m + 1` open (`exec_price: next_open`); secondary robustness tested at `next_close` |
| **Indian Delivery Cost Model** | Baseline **20 bps per side** (`cost_per_side_bps / 10_000 * sum_i |w_target - w_drifted|`; 100% replacement = 40 bps round-trip); swept across `{0, 10, 20, 35, 50}` bps/side |
| **Primary vs Diagnostic Portfolios** | Primary investable: Equal-weighted **Q5** long-only (plus Dev-frozen hysteresis `Q5_buf30`: enter top 20%, hold top 30%). `Q5 - Q1` long-short reported strictly as non-tradable diagnostic |
| **Benchmarks & Dividend Basis** | Constituent portfolios (`Q5`, `EW-Universe`) reflect **total return** (`Bc` cash dividends reinvested); NSE `ind_close_all` benchmarks (`NIFTY 500 PR`, `NIFTY 100 PR`) are **Price Return** (mean NSE index div yield **`1.21%/yr`** NIFTY 500, **`1.29%/yr`** NIFTY 100). **`EW-Universe (Gross / Net 20 bps)`** provides an exact dividend-matched equal-weight benchmark isolating factor selection alpha from equal-weight size beta |

### 3.2 Synthetic Planted-Signal & Null Calibration Checks (`Milestone 3`)

Before inspecting real Dev market returns, the pipeline was verified against a planted synthetic equity panel:
* **Mode A (1 Planted Momentum Signal + 4 Pure Noise Factors)**: Recovered `mom_12_1` (RankIC **`+0.0461`**, NW `t = 7.51`, BH `q = 2.85e-13`, `Q5-Q1 = +14.38%/yr`, monotonicity `1.00`) while rejecting all 4 noise factors (`BH q >= 0.070`).
* **Mode B (200 Pure-Null Monte Carlo Seeds × 5 Factors = 1,000 Tests)**: Pooled empirical false-positive rate at nominal `alpha = 0.05` is **`0.066`**.

![Synthetic Planted-Signal and Pure-Null Calibration](figures/08_synthetic_validation.png)

| factor   |   mean_rank_ic |   nw_t_stat |   nw_p_value |   bh_q_value | sig_q05   |   Q1_ann_ret_pct |   Q5_ann_ret_pct |   Q5_Q1_ann_spread_pct |
|:---------|---------------:|------------:|-------------:|-------------:|:----------|-----------------:|-----------------:|-----------------------:|
| mom_12_1 |         0.0461 |       7.515 |    5.703e-14 |    2.851e-13 | True      |            -4.93 |             9.45 |                  14.38 |
| noise_1  |        -0.0121 |      -2.198 |    0.028     |    0.0699    | False     |             4.36 |             0.92 |                  -3.44 |
| noise_2  |         0.0061 |       0.815 |    0.4148    |    0.5186    | False     |            -0.07 |             4.81 |                   4.88 |
| noise_3  |         0.0067 |       0.892 |    0.3726    |    0.5186    | False     |             1.75 |             4.27 |                   2.51 |
| noise_4  |         0.0031 |       0.509 |    0.6108    |    0.6108    | False     |             2.88 |             2.9  |                   0.02 |

---

## 4. In-Sample Development Research (`2021-01` to `2024-06`, 42 Months)

### 4.1 Cross-Sectional Diagnostics & Pairwise Factor Independence

All five factors maintain **`97.58%–100.00%`** coverage across eligible PIT NIFTY 500 stocks. Pairwise cross-sectional Spearman correlations across all 10 pairs stay bounded (`|rho| <= 0.38`), led by `rev_1m` vs `turnover_surprise` (`-0.38`) and `mom_12_1` vs `low_vol_60d` (`-0.29`).

| factor            |   mean_coverage_pct |   mean_wins |   std_wins |   skew_wins |   kurt_excess_wins |   rank_autocorr_1m |   n_dates |
|:------------------|--------------------:|------------:|-----------:|------------:|-------------------:|-------------------:|----------:|
| mom_12_1          |               97.58 |       0.408 |      0.666 |       2.198 |              7.649 |             0.9029 |        42 |
| rev_1m            |              100    |      -0.026 |      0.107 |      -0.869 |              2.218 |             0.0203 |        42 |
| low_vol_60d       |               99.98 |      -0.354 |      0.123 |      -0.892 |              0.769 |             0.867  |        42 |
| amihud_60d        |               99.99 |     -23.877 |      1.491 |      -0.302 |             -0.632 |             0.9895 |        42 |
| turnover_surprise |               98.36 |      -0.011 |      0.661 |       0.256 |              0.362 |             0.465  |        42 |

![Dev Factor Correlation Heatmap](figures/02_factor_correlation_heatmap.png)

### 4.2 Factor IC Screening, Winsorization Sensitivity & Multi-Horizon Decay

#### Dev Monthly IC & Multiple-Testing Summary (NIFTY 500)

| factor            |   mean_rank_ic |   mean_pearson_ic |   icir_annual |   hit_rate_pct |   nw_t_stat |   nw_p_value |   bh_q_value |   holm_p_value | sig_q05   |
|:------------------|---------------:|------------------:|--------------:|---------------:|------------:|-------------:|-------------:|---------------:|:----------|
| mom_12_1          |         0.0576 |            0.0623 |         1.574 |           64.3 |       3.599 |       0.0003 |       0.0016 |         0.0016 | True      |
| rev_1m            |         0.0154 |           -0.0083 |         0.473 |           45.2 |       1.1   |       0.2713 |       0.4483 |         1      | False     |
| low_vol_60d       |         0.0133 |           -0.0171 |         0.322 |           54.8 |       0.683 |       0.4944 |       0.4944 |         1      | False     |
| amihud_60d        |        -0.0163 |            0.0128 |        -0.454 |           52.4 |      -0.97  |       0.3322 |       0.4483 |         1      | False     |
| turnover_surprise |         0.0114 |            0.0188 |         0.426 |           54.8 |       0.918 |       0.3586 |       0.4483 |         1      | False     |

#### Winsorization Robustness (`[1%, 99%]` Quantiles vs `5 * MAD`)

| factor            | winsor_method   |   mean_rank_ic |   nw_t_stat |   nw_p_value |   n_months |
|:------------------|:----------------|---------------:|------------:|-------------:|-----------:|
| mom_12_1          | quantile_1_99   |         0.0576 |       3.599 |       0.0003 |         42 |
| rev_1m            | quantile_1_99   |         0.0154 |       1.1   |       0.2713 |         42 |
| low_vol_60d       | quantile_1_99   |         0.0133 |       0.683 |       0.4944 |         42 |
| amihud_60d        | quantile_1_99   |        -0.0163 |      -0.97  |       0.3322 |         42 |
| turnover_surprise | quantile_1_99   |         0.0114 |       0.918 |       0.3586 |         42 |
| mom_12_1          | mad_5x          |         0.0576 |       3.599 |       0.0003 |         42 |
| rev_1m            | mad_5x          |         0.0154 |       1.099 |       0.2716 |         42 |
| low_vol_60d       | mad_5x          |         0.0133 |       0.684 |       0.4942 |         42 |
| amihud_60d        | mad_5x          |        -0.0163 |      -0.968 |       0.3329 |         42 |
| turnover_surprise | mad_5x          |         0.0114 |       0.918 |       0.3585 |         42 |

![Dev Factor Multi-Horizon Signal Decay](figures/04_factor_decay_curves.png)

#### Multi-Horizon RankIC Decay Summary (`h in {1, 5, 10, 21, 63, 126}` Trading Days, Strictly Capped Inside Dev)

| factor            |   horizon_days |   mean_rank_ic |   nw_se |   nw_t_stat |   nw_p_value |   n_dates |
|:------------------|---------------:|---------------:|--------:|------------:|-------------:|----------:|
| mom_12_1          |              1 |         0.0169 |   0.014 |       1.174 |    0.2405    |        42 |
| mom_12_1          |              5 |         0.0199 |   0.017 |       1.156 |    0.2479    |        42 |
| mom_12_1          |             10 |         0.0381 |   0.019 |       1.971 |    0.0487    |        42 |
| mom_12_1          |             21 |         0.0639 |   0.016 |       3.993 |    6.533e-05 |        42 |
| mom_12_1          |             63 |         0.1067 |   0.027 |       3.982 |    6.835e-05 |        39 |
| mom_12_1          |            126 |         0.1149 |   0.039 |       2.92  |    0.0035    |        36 |
| rev_1m            |              1 |         0.0577 |   0.017 |       3.402 |    0.0007    |        42 |
| rev_1m            |              5 |         0.0557 |   0.018 |       3.155 |    0.0016    |        42 |
| rev_1m            |             10 |         0.0195 |   0.018 |       1.08  |    0.2802    |        42 |
| rev_1m            |             21 |         0.0162 |   0.013 |       1.288 |    0.1976    |        42 |
| rev_1m            |             63 |        -0.0079 |   0.013 |      -0.597 |    0.5505    |        39 |
| rev_1m            |            126 |        -0.0411 |   0.015 |      -2.714 |    0.0066    |        36 |
| low_vol_60d       |              1 |        -0.0351 |   0.021 |      -1.639 |    0.1013    |        42 |
| low_vol_60d       |              5 |        -0.0273 |   0.023 |      -1.163 |    0.2447    |        42 |
| low_vol_60d       |             10 |         0.0014 |   0.024 |       0.058 |    0.9541    |        42 |
| low_vol_60d       |             21 |         0.0051 |   0.02  |       0.252 |    0.8014    |        42 |
| low_vol_60d       |             63 |         0.0007 |   0.035 |       0.02  |    0.9839    |        39 |
| low_vol_60d       |            126 |        -0.008  |   0.049 |      -0.163 |    0.8708    |        36 |
| amihud_60d        |              1 |        -0.0337 |   0.013 |      -2.539 |    0.0111    |        42 |
| amihud_60d        |              5 |        -0.0139 |   0.015 |      -0.899 |    0.3688    |        42 |
| amihud_60d        |             10 |        -0.0301 |   0.019 |      -1.584 |    0.1132    |        42 |
| amihud_60d        |             21 |        -0.0191 |   0.016 |      -1.21  |    0.2263    |        42 |
| amihud_60d        |             63 |         0.002  |   0.024 |       0.083 |    0.9337    |        39 |
| amihud_60d        |            126 |         0.0098 |   0.027 |       0.367 |    0.7134    |        36 |
| turnover_surprise |              1 |        -0.0124 |   0.015 |      -0.829 |    0.407     |        42 |
| turnover_surprise |              5 |        -0.0112 |   0.016 |      -0.722 |    0.4701    |        42 |
| turnover_surprise |             10 |         0.0042 |   0.014 |       0.31  |    0.7568    |        42 |
| turnover_surprise |             21 |         0.0127 |   0.013 |       1.013 |    0.3109    |        42 |
| turnover_surprise |             63 |         0.0259 |   0.011 |       2.344 |    0.0191    |        39 |
| turnover_surprise |            126 |         0.034  |   0.012 |       2.868 |    0.0041    |        36 |

### 4.3 Quintile Portfolio Sorts & Cost-Aware Backtesting (Dev)

#### Dev Quintile Sorts (Gross Returns, Non-Tradable `Q5 - Q1` Spread)

| factor            |   Q1_ann_ret_pct |   Q2_ann_ret_pct |   Q3_ann_ret_pct |   Q4_ann_ret_pct |   Q5_ann_ret_pct |   Q5_Q1_ann_spread_pct |   Q5_Q1_nw_t |   monotonicity_spearman |   bh_q_value | is_tradable_long_short   |
|:------------------|-----------------:|-----------------:|-----------------:|-----------------:|-----------------:|-----------------------:|-------------:|------------------------:|-------------:|:-------------------------|
| mom_12_1          |            19.96 |            26.26 |            38.22 |            42.99 |            46.53 |                  26.57 |        2.842 |                     1   |       0.0225 | False                    |
| rev_1m            |            37.22 |            34.95 |            31.39 |            34.53 |            33.33 |                  -3.89 |       -0.539 |                    -0.7 |       0.5898 | False                    |
| low_vol_60d       |            38.01 |            36.25 |            40.61 |            31.23 |            25.4  |                 -12.6  |       -1.652 |                    -0.7 |       0.2462 | False                    |
| amihud_60d        |            31.16 |            32.52 |            34.15 |            37.16 |            36.21 |                   5.05 |        0.717 |                     0.9 |       0.5898 | False                    |
| turnover_surprise |            28.96 |            34.95 |            33.41 |            36.66 |            37.47 |                   8.51 |        1.366 |                     0.9 |       0.2863 | False                    |

#### Dev Portfolio Backtest Summary (NIFTY 500, Baseline 20 bps/side vs `EW-Universe Gross / Net` & `Index PR`)

| strategy                     | is_tradable   |   gross_cagr_pct |   net_cagr_pct |   ann_vol_pct |   net_sharpe_rf |   max_drawdown_pct |   avg_one_way_turnover_pct |   active_cagr_vs_index_pct |   active_cagr_vs_ew_pct |   active_cagr_vs_ew_net_pct |   breakeven_vs_ew_bps |
|:-----------------------------|:--------------|-----------------:|---------------:|--------------:|----------------:|-------------------:|---------------------------:|---------------------------:|------------------------:|----------------------------:|----------------------:|
| mom_12_1                     | True          |            46.53 |          44.82 |         19.95 |           1.689 |             -18.53 |                      25.33 |                      21.69 |                   10.4  |                       10.74 |                 156.2 |
| mom_12_1 (Q5-Q1 LS)          | False         |            21.37 |          18.35 |         14.82 |           1.216 |             -13.88 |                      53.31 |                            |                         |                             |                       |
| rev_1m                       | True          |            33.33 |          28.35 |         18.81 |           1.121 |             -17.43 |                      80.9  |                       5.21 |                   -6.08 |                       -5.73 |                  -2.3 |
| rev_1m (Q5-Q1 LS)            | False         |            -3.06 |         -10.15 |         10.8  |          -0.935 |             -32.25 |                     157.21 |                            |                         |                             |                       |
| low_vol_60d                  | True          |            25.4  |          23.78 |         12.32 |           1.332 |             -12.34 |                      27.57 |                       0.65 |                  -10.64 |                      -10.3  |                -115.8 |
| low_vol_60d (Q5-Q1 LS)       | False         |           -11.89 |         -14.34 |         15.01 |          -0.949 |             -41.01 |                      57.92 |                            |                         |                             |                       |
| amihud_60d                   | True          |            36.21 |          35.15 |         16.9  |           1.54  |             -12.55 |                      16.73 |                      12.02 |                    0.73 |                        1.07 |                  35.6 |
| amihud_60d (Q5-Q1 LS)        | False         |             3.6  |           2.32 |         10.65 |           0.267 |             -19.91 |                      26.05 |                            |                         |                             |                       |
| turnover_surprise            | True          |            37.47 |          33.75 |         17.79 |           1.411 |             -14.37 |                      58.73 |                      10.62 |                   -0.68 |                       -0.33 |                  17.9 |
| turnover_surprise (Q5-Q1 LS) | False         |             6.17 |           0.53 |          9.76 |           0.102 |             -15.66 |                     114.05 |                            |                         |                             |                       |
| EW-Universe (Gross)          | True          |            34.42 |          34.42 |         16.43 |           1.546 |             -14.66 |                       5.52 |                      11.29 |                    0    |                        0.34 |                       |
| EW-Universe (Net 20bps)      | True          |            34.42 |          34.08 |         16.4  |           1.533 |             -14.75 |                       5.52 |                      10.95 |                   -0.34 |                        0    |                       |
| Nifty 500 PR                 | True          |            23.13 |          23.13 |         13.43 |           1.193 |             -12.15 |                       0    |                       0    |                         |                             |                       |

#### Large-Cap Sub-Universe Check (NIFTY 100 Dev)

Restricted to India's top 100 large-cap stocks, `mom_12_1` retained near-identical cross-sectional RankIC (**`+0.0564`**, NW `t = 2.100`, `p = 0.0357`, BH `q = 0.1786` due to smaller `N=100` cross-sectional breadth) and delivered **`36.52%`** net CAGR (**`+9.28%/yr`** above NIFTY 100 EW-Universe Net).

| strategy                |   gross_cagr_pct |   net_cagr_pct |   net_sharpe_rf |   max_drawdown_pct |   avg_one_way_turnover_pct |   active_cagr_vs_index_pct |   active_cagr_vs_ew_net_pct |   breakeven_vs_ew_bps |
|:------------------------|-----------------:|---------------:|----------------:|-------------------:|---------------------------:|---------------------------:|----------------------------:|----------------------:|
| mom_12_1                |            38.08 |          36.52 |           1.37  |             -22.63 |                      24.25 |                      16.71 |                        9.28 |                 156.7 |
| rev_1m                  |            30.96 |          26.02 |           1.029 |             -21.68 |                      81.6  |                       6.21 |                       -1.22 |                  17.3 |
| low_vol_60d             |            23.58 |          21.76 |           1.168 |             -13.44 |                      31.42 |                       1.95 |                       -5.49 |                 -45.5 |
| amihud_60d              |            30.03 |          29.11 |           1.304 |             -18.22 |                      15.29 |                       9.3  |                        1.86 |                  61.7 |
| turnover_surprise       |            24.51 |          21.16 |           0.811 |             -23.21 |                      57.61 |                       1.35 |                       -6.09 |                 -12.5 |
| EW-Universe (Gross)     |            27.53 |          27.53 |           1.371 |             -11.24 |                       4.87 |                       7.73 |                        0.29 |                       |
| EW-Universe (Net 20bps) |            27.53 |          27.25 |           1.357 |             -11.34 |                       4.87 |                       7.44 |                        0    |                       |
| Nifty 100 PR            |            19.81 |          19.81 |           0.989 |             -11.86 |                       0    |                       0    |                             |                       |

### 4.4 Dev Cost Sweep, Execution Timing, Delisting Sensitivity & Frozen Hysteresis Ablation

#### Dev Cost Sensitivity (`{0, 10, 20, 35, 50}` bps/side)

| strategy          |   cost_per_side_bps |   net_cagr_pct |   net_sharpe_rf |   active_cagr_vs_index_pct |   active_cagr_vs_ew_pct |   active_cagr_vs_ew_net_pct |   avg_one_way_turnover_pct |   breakeven_vs_ew_bps |
|:------------------|--------------------:|---------------:|----------------:|---------------------------:|------------------------:|----------------------------:|---------------------------:|----------------------:|
| mom_12_1          |                   0 |          46.53 |           1.748 |                      23.4  |                   12.11 |                       12.45 |                      25.33 |                 156.2 |
| mom_12_1          |                  10 |          45.67 |           1.719 |                      22.54 |                   11.25 |                       11.59 |                      25.33 |                 156.2 |
| mom_12_1          |                  20 |          44.82 |           1.689 |                      21.69 |                   10.4  |                       10.74 |                      25.33 |                 156.2 |
| mom_12_1          |                  35 |          43.54 |           1.644 |                      20.41 |                    9.12 |                        9.46 |                      25.33 |                 156.2 |
| mom_12_1          |                  50 |          42.28 |           1.599 |                      19.15 |                    7.86 |                        8.2  |                      25.33 |                 156.2 |
| rev_1m            |                   0 |          33.33 |           1.329 |                      10.19 |                   -1.1  |                       -0.75 |                      80.9  |                  -2.3 |
| rev_1m            |                  10 |          30.81 |           1.225 |                       7.68 |                   -3.61 |                       -3.27 |                      80.9  |                  -2.3 |
| rev_1m            |                  20 |          28.35 |           1.121 |                       5.21 |                   -6.08 |                       -5.73 |                      80.9  |                  -2.3 |
| rev_1m            |                  35 |          24.72 |           0.965 |                       1.59 |                   -9.7  |                       -9.36 |                      80.9  |                  -2.3 |
| rev_1m            |                  50 |          21.19 |           0.809 |                      -1.94 |                  -13.23 |                      -12.89 |                      80.9  |                  -2.3 |
| low_vol_60d       |                   0 |          25.4  |           1.44  |                       2.27 |                   -9.02 |                       -8.68 |                      27.57 |                -115.8 |
| low_vol_60d       |                  10 |          24.59 |           1.386 |                       1.46 |                   -9.83 |                       -9.49 |                      27.57 |                -115.8 |
| low_vol_60d       |                  20 |          23.78 |           1.332 |                       0.65 |                  -10.64 |                      -10.3  |                      27.57 |                -115.8 |
| low_vol_60d       |                  35 |          22.58 |           1.252 |                      -0.55 |                  -11.84 |                      -11.5  |                      27.57 |                -115.8 |
| low_vol_60d       |                  50 |          21.39 |           1.171 |                      -1.74 |                  -13.03 |                      -12.69 |                      27.57 |                -115.8 |
| amihud_60d        |                   0 |          36.21 |           1.585 |                      13.08 |                    1.78 |                        2.13 |                      16.73 |                  35.6 |
| amihud_60d        |                  10 |          35.68 |           1.563 |                      12.55 |                    1.25 |                        1.6  |                      16.73 |                  35.6 |
| amihud_60d        |                  20 |          35.15 |           1.54  |                      12.02 |                    0.73 |                        1.07 |                      16.73 |                  35.6 |
| amihud_60d        |                  35 |          34.36 |           1.507 |                      11.23 |                   -0.06 |                        0.28 |                      16.73 |                  35.6 |
| amihud_60d        |                  50 |          33.58 |           1.473 |                      10.45 |                   -0.85 |                       -0.5  |                      16.73 |                  35.6 |
| turnover_surprise |                   0 |          37.47 |           1.568 |                      14.34 |                    3.05 |                        3.39 |                      58.73 |                  17.9 |
| turnover_surprise |                  10 |          35.6  |           1.49  |                      12.47 |                    1.18 |                        1.52 |                      58.73 |                  17.9 |
| turnover_surprise |                  20 |          33.75 |           1.411 |                      10.62 |                   -0.68 |                       -0.33 |                      58.73 |                  17.9 |
| turnover_surprise |                  35 |          31.01 |           1.293 |                       7.88 |                   -3.41 |                       -3.07 |                      58.73 |                  17.9 |
| turnover_surprise |                  50 |          28.33 |           1.175 |                       5.2  |                   -6.09 |                       -5.75 |                      58.73 |                  17.9 |

#### Execution Timing Robustness (`next_open` vs `next_close` at `t_m + 1`)

| strategy          | exec_price   |   mean_rank_ic |   net_cagr_pct |   net_sharpe_rf |   max_drawdown_pct |   active_cagr_vs_ew_net_pct |
|:------------------|:-------------|---------------:|---------------:|----------------:|-------------------:|----------------------------:|
| mom_12_1          | next_open    |         0.0576 |          44.82 |           1.689 |             -18.53 |                       10.74 |
| rev_1m            | next_open    |         0.0154 |          28.35 |           1.121 |             -17.43 |                       -5.73 |
| low_vol_60d       | next_open    |         0.0133 |          23.78 |           1.332 |             -12.34 |                      -10.3  |
| amihud_60d        | next_open    |        -0.0163 |          35.15 |           1.54  |             -12.55 |                        1.07 |
| turnover_surprise | next_open    |         0.0114 |          33.75 |           1.411 |             -14.37 |                       -0.33 |
| mom_12_1          | next_close   |         0.0561 |          43.26 |           1.675 |             -19.62 |                       10.28 |
| rev_1m            | next_close   |         0.0119 |          26.29 |           1.068 |             -17.14 |                       -6.69 |
| low_vol_60d       | next_close   |         0.0137 |          23.5  |           1.334 |             -12.12 |                       -9.48 |
| amihud_60d        | next_close   |        -0.0143 |          35.04 |           1.558 |             -11.82 |                        2.06 |
| turnover_surprise | next_close   |         0.0132 |          32.86 |           1.405 |             -14.04 |                       -0.12 |

#### Forced-Exit Delisting Haircut Sensitivity (`{0%, -15%, -30%}` across Dev)

| strategy          |   delisting_haircut |   net_cagr_pct |   net_sharpe_rf |   active_cagr_vs_ew_net_pct |
|:------------------|--------------------:|---------------:|----------------:|----------------------------:|
| mom_12_1          |                0    |          44.82 |           1.689 |                       10.74 |
| rev_1m            |                0    |          28.35 |           1.121 |                       -5.73 |
| low_vol_60d       |                0    |          23.78 |           1.332 |                      -10.3  |
| amihud_60d        |                0    |          35.15 |           1.54  |                        1.07 |
| turnover_surprise |                0    |          33.75 |           1.411 |                       -0.33 |
| mom_12_1          |               -0.15 |          44.62 |           1.678 |                       10.59 |
| rev_1m            |               -0.15 |          28.35 |           1.121 |                       -5.69 |
| low_vol_60d       |               -0.15 |          23.73 |           1.33  |                      -10.3  |
| amihud_60d        |               -0.15 |          35.04 |           1.535 |                        1    |
| turnover_surprise |               -0.15 |          33.64 |           1.407 |                       -0.4  |
| mom_12_1          |               -0.3  |          44.43 |           1.668 |                       10.44 |
| rev_1m            |               -0.3  |          28.35 |           1.121 |                       -5.65 |
| low_vol_60d       |               -0.3  |          23.69 |           1.328 |                      -10.31 |
| amihud_60d        |               -0.3  |          34.93 |           1.529 |                        0.94 |
| turnover_surprise |               -0.3  |          33.52 |           1.402 |                       -0.47 |

#### Dev-Only Hysteresis Buffer Ablation (`Q5` vs `Q5_buf30` Enter Top 20% / Hold Top 30%)

Adding the `30%` rank retention buffer cut `mom_12_1` monthly one-way turnover from `25.33%` to `17.76%`, lifted Net Sharpe from `1.689` to `1.766`, and lowered MaxDD from `-18.53%` to `-17.02%`. Both standard `Q5` (primary specification) and `Q5_buf30` (frozen Dev ablation) were locked in `config/experiment.yaml` prior to OOS evaluation.

| strategy          | portfolio_type   |   net_cagr_pct |   net_sharpe_rf |   max_drawdown_pct |   avg_one_way_turnover_pct |   active_cagr_vs_ew_net_pct |   breakeven_vs_ew_bps |
|:------------------|:-----------------|---------------:|----------------:|-------------------:|---------------------------:|----------------------------:|----------------------:|
| mom_12_1          | Q5_long_only     |          44.82 |           1.689 |             -18.53 |                      25.33 |                       10.74 |                 156.2 |
| rev_1m            | Q5_long_only     |          28.35 |           1.121 |             -17.43 |                      80.9  |                       -5.73 |                  -2.3 |
| low_vol_60d       | Q5_long_only     |          23.78 |           1.332 |             -12.34 |                      27.57 |                      -10.3  |                -115.8 |
| amihud_60d        | Q5_long_only     |          35.15 |           1.54  |             -12.55 |                      16.73 |                        1.07 |                  35.6 |
| turnover_surprise | Q5_long_only     |          33.75 |           1.411 |             -14.37 |                      58.73 |                       -0.33 |                  17.9 |
| mom_12_1          | Q5_buf30         |          45.08 |           1.766 |             -17.02 |                      17.76 |                       11    |                 214.8 |
| rev_1m            | Q5_buf30         |          29.51 |           1.179 |             -16.6  |                      71.49 |                       -4.57 |                  -0   |
| low_vol_60d       | Q5_buf30         |          25.72 |           1.46  |             -11.6  |                      19.64 |                       -8.36 |                -137   |
| amihud_60d        | Q5_buf30         |          37.29 |           1.638 |             -12.21 |                      11.42 |                        3.2  |                 101.5 |
| turnover_surprise | Q5_buf30         |          36.83 |           1.53  |             -12.23 |                      46.79 |                        2.75 |                  38.3 |

---

## 5. Locked Out-of-Sample Holdout & Full-Sample Performance (`2024-07` to `2026-08`)

`scripts/04_run_oos_holdout.py` evaluated the frozen pipeline once on the locked **26-month OOS holdout (`2024-07-31` to `2026-08-31`)** using causal continuous portfolio drift from Dev into OOS.

### 5.1 Side-by-Side In-Sample (Dev) vs. Locked OOS Comparison

| factor            | variant         |   is_mean_rank_ic |   oos_mean_rank_ic |   is_nw_t |   oos_nw_t |   is_q5_net_cagr_pct |   oos_q5_net_cagr_pct |   is_q5_net_sharpe |   oos_q5_net_sharpe |   is_active_vs_ew_net_pct |   oos_active_vs_ew_net_pct |
|:------------------|:----------------|------------------:|-------------------:|----------:|-----------:|---------------------:|----------------------:|-------------------:|--------------------:|--------------------------:|---------------------------:|
| mom_12_1          | Q5_standard     |            0.0576 |             0.0294 |     3.599 |      1.37  |                44.82 |                 -2.4  |              1.689 |              -0.311 |                     10.74 |                      -0.29 |
| rev_1m            | Q5_standard     |            0.0154 |             0.0092 |     1.1   |      0.401 |                28.35 |                 -5.7  |              1.121 |              -0.497 |                     -5.73 |                      -3.59 |
| low_vol_60d       | Q5_standard     |            0.0133 |             0.0415 |     0.683 |      1.174 |                23.78 |                 -2.96 |              1.332 |              -0.593 |                    -10.3  |                      -0.85 |
| amihud_60d        | Q5_standard     |           -0.0163 |            -0.0323 |    -0.97  |     -1.067 |                35.15 |                 -3.99 |              1.54  |              -0.399 |                      1.07 |                      -1.88 |
| turnover_surprise | Q5_standard     |            0.0114 |             0.0019 |     0.918 |      0.093 |                33.75 |                 -7.96 |              1.411 |              -0.676 |                     -0.33 |                      -5.85 |
| mom_12_1          | Q5_buf30_frozen |            0.0576 |             0.0294 |     3.599 |      1.37  |                45.08 |                 -1.53 |              1.766 |              -0.266 |                     11    |                       0.58 |
| rev_1m            | Q5_buf30_frozen |            0.0154 |             0.0092 |     1.1   |      0.401 |                29.51 |                 -4.1  |              1.179 |              -0.405 |                     -4.57 |                      -1.99 |
| low_vol_60d       | Q5_buf30_frozen |            0.0133 |             0.0415 |     0.683 |      1.174 |                25.72 |                 -1.98 |              1.46  |              -0.516 |                     -8.36 |                       0.13 |
| amihud_60d        | Q5_buf30_frozen |           -0.0163 |            -0.0323 |    -0.97  |     -1.067 |                37.29 |                 -2.99 |              1.638 |              -0.353 |                      3.2  |                      -0.88 |
| turnover_surprise | Q5_buf30_frozen |            0.0114 |             0.0019 |     0.918 |      0.093 |                36.83 |                 -6.35 |              1.53  |              -0.593 |                      2.75 |                      -4.24 |

![Monthly RankIC and Cumulative IC (Dev vs OOS)](figures/03_ic_timeseries_and_cumic.png)

![Quintile Monotonicity Dev vs OOS](figures/05_quintile_monotonicity.png)

### 5.2 OOS IC, Portfolio Backtests & NIFTY 100 OOS Check

#### Locked OOS IC Summary (NIFTY 500, 26 Months)

| factor            |   mean_rank_ic |   icir_annual |   hit_rate_pct |   nw_t_stat |   nw_p_value |   bh_q_value | sig_q05   |
|:------------------|---------------:|--------------:|---------------:|------------:|-------------:|-------------:|:----------|
| mom_12_1          |         0.0294 |         0.752 |           65.4 |       1.37  |       0.1707 |       0.477  | False     |
| rev_1m            |         0.0092 |         0.269 |           46.2 |       0.401 |       0.6881 |       0.8601 | False     |
| low_vol_60d       |         0.0415 |         0.821 |           65.4 |       1.174 |       0.2406 |       0.477  | False     |
| amihud_60d        |        -0.0323 |        -0.813 |           34.6 |      -1.067 |       0.2862 |       0.477  | False     |
| turnover_surprise |         0.0019 |         0.061 |           61.5 |       0.093 |       0.9261 |       0.9261 | False     |

#### Locked OOS Quintile Sorts (NIFTY 500, Gross)

| factor            |   Q1_ann_ret_pct |   Q2_ann_ret_pct |   Q3_ann_ret_pct |   Q4_ann_ret_pct |   Q5_ann_ret_pct |   Q5_Q1_ann_spread_pct |   Q5_Q1_nw_t |   monotonicity_spearman |
|:------------------|-----------------:|-----------------:|-----------------:|-----------------:|-----------------:|-----------------------:|-------------:|------------------------:|
| mom_12_1          |            -6.54 |            -1.39 |            -2.49 |             1.78 |            -1.2  |                   5.34 |        0.863 |                     0.8 |
| rev_1m            |            -3.95 |            -2.33 |            -3.55 |             1.92 |            -1.97 |                   1.98 |        0.376 |                     0.8 |
| low_vol_60d       |            -4.74 |            -0.76 |            -3.93 |             0.9  |            -1.72 |                   3.02 |        0.121 |                     0.5 |
| amihud_60d        |            -2.33 |             0.76 |            -2.11 |            -3.1  |            -3.25 |                  -0.93 |       -0.018 |                    -0.7 |
| turnover_surprise |            -5.42 |             0.48 |             0.9  |            -0.97 |            -5.12 |                   0.3  |       -0.011 |                     0.1 |

#### Locked OOS Portfolio Summary vs. Benchmarks (NIFTY 500, 20 bps/side)

| strategy                     | is_tradable   |   gross_cagr_pct |   net_cagr_pct |   ann_vol_pct |   net_sharpe_rf |   max_drawdown_pct |   avg_one_way_turnover_pct |   active_cagr_vs_index_pct |   active_cagr_vs_ew_pct |   active_cagr_vs_ew_net_pct |
|:-----------------------------|:--------------|-----------------:|---------------:|--------------:|----------------:|-------------------:|---------------------------:|---------------------------:|------------------------:|----------------------------:|
| mom_12_1                     | True          |            -1.2  |          -2.4  |         20.24 |          -0.311 |             -26.61 |                      25.37 |                       0.79 |                   -0.48 |                       -0.29 |
| mom_12_1 (Q5-Q1 LS)          | False         |             4.5  |           1.92 |         12.62 |           0.213 |              -8.66 |                      52.23 |                            |                         |                             |
| rev_1m                       | True          |            -1.97 |          -5.7  |         19.82 |          -0.497 |             -24.65 |                      80.39 |                      -2.51 |                   -3.78 |                       -3.59 |
| rev_1m (Q5-Q1 LS)            | False         |             1.74 |          -5.68 |          9.77 |          -0.551 |             -14.48 |                     157.25 |                            |                         |                             |
| low_vol_60d                  | True          |            -1.72 |          -2.96 |         13.44 |          -0.593 |             -19.45 |                      26.52 |                       0.23 |                   -1.04 |                       -0.85 |
| low_vol_60d (Q5-Q1 LS)       | False         |             0.04 |          -2.65 |         15.7  |          -0.094 |             -19.18 |                      56.77 |                            |                         |                             |
| amihud_60d                   | True          |            -3.25 |          -3.99 |         20.05 |          -0.399 |             -24.69 |                      15.9  |                      -0.79 |                   -2.07 |                       -1.88 |
| amihud_60d (Q5-Q1 LS)        | False         |            -0.86 |          -2.04 |         12.09 |          -0.113 |             -20.63 |                      24.94 |                            |                         |                             |
| turnover_surprise            | True          |            -5.12 |          -7.96 |         18.41 |          -0.676 |             -25.39 |                      62.9  |                      -4.77 |                   -6.04 |                       -5.85 |
| turnover_surprise (Q5-Q1 LS) | False         |            -0.55 |          -5.95 |          9.89 |          -0.571 |             -18.43 |                     116.15 |                            |                         |                             |
| EW-Universe (Gross)          | True          |            -1.92 |          -1.92 |         18.03 |          -0.345 |             -23.04 |                       4.08 |                       1.27 |                    0    |                        0.19 |
| EW-Universe (Net 20bps)      | True          |            -1.92 |          -2.11 |         18.02 |          -0.356 |             -23.11 |                       4.08 |                       1.08 |                   -0.19 |                        0    |
| Nifty 500 PR                 | True          |            -3.19 |          -3.19 |         14.03 |          -0.58  |             -17.79 |                       0    |                       0    |                         |                             |

#### Locked OOS Portfolio Summary (NIFTY 100 Large-Cap Sub-Universe)

Notably, mega-cap `mom_12_1` suffered sharp momentum reversals inside NIFTY 100 during late-2024/2025 Indian large-cap rotation (**`-15.17%`** net CAGR vs **`-4.44%`** NIFTY 100 PR), while `amihud_60d` (**`-0.01%`**) and `low_vol_60d` (**`-1.35%`**) protected capital best within large caps.

| strategy                |   net_cagr_pct |   net_sharpe_rf |   max_drawdown_pct |   active_cagr_vs_index_pct |   active_cagr_vs_ew_net_pct |
|:------------------------|---------------:|----------------:|-------------------:|---------------------------:|----------------------------:|
| mom_12_1                |         -15.17 |          -1.164 |             -29.95 |                     -10.73 |                      -13.18 |
| rev_1m                  |          -0.93 |          -0.324 |             -24.18 |                       3.51 |                        1.06 |
| low_vol_60d             |          -1.35 |          -0.464 |             -15.77 |                       3.08 |                        0.64 |
| amihud_60d              |          -0.01 |          -0.243 |             -22.4  |                       4.43 |                        1.98 |
| turnover_surprise       |          -8.44 |          -1.008 |             -21.65 |                      -4    |                       -6.45 |
| EW-Universe (Gross)     |          -1.83 |          -0.439 |             -20.69 |                       2.61 |                        0.16 |
| EW-Universe (Net 20bps) |          -1.99 |          -0.45  |             -20.75 |                       2.45 |                        0    |
| Nifty 100 PR            |          -4.44 |          -0.728 |             -16.1  |                       0    |                             |

### 5.3 Combined Full-Sample Results (`2021-01` to `2026-08`, 68 Months)

![Full-Sample Q5 Net Equity Curves and Drawdowns](figures/06_equity_curves_net_vs_bench.png)

![Transaction Cost Sensitivity Decay (Full 68 Months)](figures/07_cost_sensitivity_decay.png)

| strategy                     | is_tradable   |   gross_cagr_pct |   net_cagr_pct |   ann_vol_pct |   net_sharpe_rf |   max_drawdown_pct |   avg_one_way_turnover_pct |   active_cagr_vs_index_pct |   active_cagr_vs_ew_pct |   active_cagr_vs_ew_net_pct |   breakeven_vs_ew_bps |
|:-----------------------------|:--------------|-----------------:|---------------:|--------------:|----------------:|-------------------:|---------------------------:|---------------------------:|------------------------:|----------------------------:|----------------------:|
| mom_12_1                     | True          |            26.03 |          24.54 |         20.69 |           0.889 |             -27.54 |                      25.34 |                      12.22 |                    5.38 |                        5.65 |                 103.7 |
| mom_12_1 (Q5-Q1 LS)          | False         |            14.62 |          11.78 |         14.09 |           0.863 |             -13.88 |                      52.9  |                            |                         |                             |                       |
| rev_1m                       | True          |            18.53 |          14.08 |         19.55 |           0.473 |             -24.87 |                      80.71 |                       1.76 |                   -5.09 |                       -4.81 |                  -0.9 |
| rev_1m (Q5-Q1 LS)            | False         |            -1.25 |          -8.47 |         10.36 |          -0.8   |             -38.15 |                     157.23 |                            |                         |                             |                       |
| low_vol_60d                  | True          |            14.25 |          12.78 |         13.12 |           0.541 |             -19.45 |                      27.17 |                       0.47 |                   -6.38 |                       -6.1  |                 -75.3 |
| low_vol_60d (Q5-Q1 LS)       | False         |            -7.5  |         -10.05 |         15.27 |          -0.613 |             -41.43 |                      57.48 |                            |                         |                             |                       |
| amihud_60d                   | True          |            19.51 |          18.59 |         18.65 |           0.698 |             -24.69 |                      16.41 |                       6.28 |                   -0.57 |                       -0.3  |                  12.8 |
| amihud_60d (Q5-Q1 LS)        | False         |             1.87 |           0.63 |         11.15 |           0.111 |             -27.82 |                      25.63 |                            |                         |                             |                       |
| turnover_surprise            | True          |            19.3  |          15.94 |         18.66 |           0.576 |             -25.39 |                      60.32 |                       3.62 |                   -3.22 |                       -2.95 |                   2.3 |
| turnover_surprise (Q5-Q1 LS) | False         |             3.55 |          -2    |          9.78 |          -0.158 |             -19.51 |                     114.85 |                            |                         |                             |                       |
| EW-Universe (Gross)          | True          |            19.16 |          19.16 |         17.51 |           0.76  |             -23.04 |                       4.97 |                       6.85 |                    0    |                        0.28 |                       |
| EW-Universe (Net 20bps)      | True          |            19.16 |          18.88 |         17.49 |           0.748 |             -23.11 |                       4.97 |                       6.57 |                   -0.28 |                        0    |                       |
| Nifty 500 PR                 | True          |            12.31 |          12.31 |         13.98 |           0.485 |             -17.79 |                       0    |                       0    |                         |                             |                       |

#### Full-Sample Cost Sensitivity Sweep (`{0, 10, 20, 35, 50}` bps/side)

| strategy          |   cost_per_side_bps |   net_cagr_pct |   net_sharpe_rf |   active_cagr_vs_index_pct |   active_cagr_vs_ew_net_pct |
|:------------------|--------------------:|---------------:|----------------:|---------------------------:|----------------------------:|
| mom_12_1          |                   0 |          26.03 |           0.947 |                      13.72 |                        7.15 |
| mom_12_1          |                  10 |          25.28 |           0.918 |                      12.97 |                        6.4  |
| mom_12_1          |                  20 |          24.54 |           0.889 |                      12.22 |                        5.65 |
| mom_12_1          |                  35 |          23.43 |           0.846 |                      11.11 |                        4.54 |
| mom_12_1          |                  50 |          22.32 |           0.802 |                      10.01 |                        3.44 |
| rev_1m            |                   0 |          18.53 |           0.672 |                       6.22 |                       -0.35 |
| rev_1m            |                  10 |          16.28 |           0.573 |                       3.97 |                       -2.6  |
| rev_1m            |                  20 |          14.08 |           0.473 |                       1.76 |                       -4.81 |
| rev_1m            |                  35 |          10.83 |           0.325 |                      -1.48 |                       -8.05 |
| rev_1m            |                  50 |           7.67 |           0.176 |                      -4.64 |                      -11.21 |
| low_vol_60d       |                   0 |          14.25 |           0.64  |                       1.94 |                       -4.64 |
| low_vol_60d       |                  10 |          13.51 |           0.59  |                       1.2  |                       -5.37 |
| low_vol_60d       |                  20 |          12.78 |           0.541 |                       0.47 |                       -6.1  |
| low_vol_60d       |                  35 |          11.69 |           0.466 |                      -0.62 |                       -7.19 |
| low_vol_60d       |                  50 |          10.61 |           0.391 |                      -1.7  |                       -8.27 |
| amihud_60d        |                   0 |          19.51 |           0.74  |                       7.2  |                        0.62 |
| amihud_60d        |                  10 |          19.05 |           0.719 |                       6.74 |                        0.16 |
| amihud_60d        |                  20 |          18.59 |           0.698 |                       6.28 |                       -0.3  |
| amihud_60d        |                  35 |          17.9  |           0.667 |                       5.59 |                       -0.98 |
| amihud_60d        |                  50 |          17.22 |           0.636 |                       4.91 |                       -1.67 |
| turnover_surprise |                   0 |          19.3  |           0.731 |                       6.99 |                        0.42 |
| turnover_surprise |                  10 |          17.61 |           0.654 |                       5.3  |                       -1.28 |
| turnover_surprise |                  20 |          15.94 |           0.576 |                       3.62 |                       -2.95 |
| turnover_surprise |                  35 |          13.47 |           0.459 |                       1.16 |                       -5.42 |
| turnover_surprise |                  50 |          11.05 |           0.343 |                      -1.26 |                       -7.83 |

### 5.4 Causal Market Regime Analysis & Forced Delisting Events

Regime labels use strictly causal trailing Nifty 500 statistics at signal date `t_m`. During OOS Nifty 500 experienced **6 causal Bear months** and **12 High-Vol months**: `low_vol_60d` RankIC reached `+0.0693` (`t=2.05`) in OOS `Bull` months, whereas `mom_12_1` delivered its cleanest full-sample RankIC (`+0.0579`, `t=3.00`) in `Low-Vol` regimes vs `+0.0253` (`t=1.06`) in `High-Vol` chop.

| sample       | factor            | regime_axis   | regime   |   n_months |   mean_rank_ic |   rank_ic_nw_t |   q5_net_ann_ret_pct |   q5_net_sharpe |
|:-------------|:------------------|:--------------|:---------|-----------:|---------------:|---------------:|---------------------:|----------------:|
| full_dev_oos | mom_12_1          | trend_regime  | Bull     |         59 |         0.0497 |          2.781 |                18.1  |           0.913 |
| full_dev_oos | mom_12_1          | trend_regime  | Bear     |          9 |         0.0281 |          0.898 |                76.39 |           3.128 |
| full_dev_oos | mom_12_1          | vol_regime    | Low-Vol  |         45 |         0.0579 |          3.002 |                22.57 |           1.185 |
| full_dev_oos | mom_12_1          | vol_regime    | High-Vol |         23 |         0.0253 |          1.06  |                28.47 |           1.152 |
| full_dev_oos | rev_1m            | trend_regime  | Bull     |         59 |         0.004  |          0.312 |                 5.96 |           0.408 |
| full_dev_oos | rev_1m            | trend_regime  | Bear     |          9 |         0.0724 |          2.724 |                85    |           2.887 |
| full_dev_oos | rev_1m            | vol_regime    | Low-Vol  |         45 |        -0.0017 |         -0.11  |                 8.99 |           0.608 |
| full_dev_oos | rev_1m            | vol_regime    | High-Vol |         23 |         0.042  |          2.356 |                24.71 |           1.014 |
| full_dev_oos | low_vol_60d       | trend_regime  | Bull     |         59 |         0.0363 |          1.989 |                 8.14 |           0.67  |
| full_dev_oos | low_vol_60d       | trend_regime  | Bear     |          9 |        -0.0561 |         -1.126 |                48.57 |           3.44  |
| full_dev_oos | low_vol_60d       | vol_regime    | Low-Vol  |         45 |         0.0162 |          0.79  |                 7.66 |           0.704 |
| full_dev_oos | low_vol_60d       | vol_regime    | High-Vol |         23 |         0.0394 |          1.256 |                23.51 |           1.42  |
| full_dev_oos | amihud_60d        | trend_regime  | Bull     |         59 |        -0.0168 |         -1.064 |                13    |           0.756 |
| full_dev_oos | amihud_60d        | trend_regime  | Bear     |          9 |        -0.059  |         -1.203 |                62.72 |           2.805 |
| full_dev_oos | amihud_60d        | vol_regime    | Low-Vol  |         45 |        -0.0342 |         -1.615 |                13.29 |           0.876 |
| full_dev_oos | amihud_60d        | vol_regime    | High-Vol |         23 |         0.0007 |          0.03  |                29.68 |           1.228 |
| full_dev_oos | turnover_surprise | trend_regime  | Bull     |         59 |         0.0122 |          0.985 |                 9.95 |           0.603 |
| full_dev_oos | turnover_surprise | trend_regime  | Bear     |          9 |        -0.0213 |         -0.725 |                64.07 |           3.138 |
| full_dev_oos | turnover_surprise | vol_regime    | Low-Vol  |         45 |         0.0233 |          1.718 |                17.37 |           0.99  |
| full_dev_oos | turnover_surprise | vol_regime    | High-Vol |         23 |        -0.0227 |         -1.091 |                13.17 |           0.704 |

Across all observed trading months (`2020-01` to `2026-08`), exactly **11** forced-exit delisting/merger events occurred (including `HDFC` merger in Jul 2023). Conclusions remain robust under up to `-30%` forced-exit haircuts.

| signal_date   | last_observed_date   | entity_id    |   raw_exit_return_pct | split   |
|:--------------|:---------------------|:-------------|----------------------:|:--------|
| 2022-03-31    | 2022-04-06           | INE663A01017 |                 -0.4  | dev     |
| 2023-01-31    | 2023-02-16           | INE312H01016 |                  1.42 | dev     |
| 2023-06-30    | 2023-07-12           | INE001A01036 |                 -4.24 | dev     |
| 2023-09-29    | 2023-10-25           | INE884B01025 |                 -5.85 | dev     |
| 2024-09-30    | 2024-10-09           | INE043D01016 |                 -4.96 | oos     |
| 2024-09-30    | 2024-10-15           | INE886H01027 |                  1.39 | oos     |
| 2025-02-28    | 2025-03-21           | INE763G01038 |                 10.92 | oos     |
| 2025-08-29    | 2025-09-22           | INE140A01024 |                 -0.11 | oos     |
| 2025-11-28    | 2025-12-29           | INE036A01016 |                 -6.51 | oos     |
| 2026-04-30    | 2026-05-11           | INE246F01010 |                 -6.45 | oos     |
| 2026-06-30    | 2026-07-16           | INE572A01028 |                  4.96 | oos     |

---

## 6. Multiple Testing, Active-Return DSR & CSCV PBO Audit

`outputs/trial_registry.jsonl` logs **`95`** distinct pipeline trials (`10` **`primary_strategy`** Dev configurations on NIFTY 500 at 20 bps/side [`5` standard `Q5` + `5` frozen `Q5_buf30`] and `45` **`robustness_sweep`** evaluations covering cost sweeps, NIFTY 100, timing, and delisting stress tests -> **`55` total Dev trials**).

To avoid testing equity market beta in place of factor alpha, we evaluate **Deflated Sharpe Ratio (DSR)** and **8-block Combinatorially Symmetric Cross-Validation (PBO)** primarily on **active returns (`Q5 Net - EW-Universe Net 20 bps` and `Q5 Net - EW-Universe Gross`)** and on the **`Q5 - Q1` spread**, reporting raw long-only Q5 Sharpe strictly as a secondary comparison.

#### Active-Return & Diagnostic Multiple-Testing Audit (`mom_12_1` Highlight & Full Matrix)

| sample       | return_basis       | strategy          |   n_months |   ir_or_sr_annual |   psr_vs_zero |   n_trials_primary |   expected_max_sr_primary |   dsr_primary |   n_trials_total |   dsr_total |   pbo_5factor_cscv8 |   pbo_10config_cscv8 |
|:-------------|:-------------------|:------------------|-----------:|------------------:|--------------:|-------------------:|--------------------------:|--------------:|-----------------:|------------:|--------------------:|---------------------:|
| dev          | active_vs_ew_gross | mom_12_1_Q5       |         42 |             0.941 |        0.9594 |                 10 |                     1.277 |        0.2663 |               55 |      0.05   |              0.2143 |               0.1857 |
| dev          | active_vs_ew_gross | rev_1m_Q5         |         42 |            -0.742 |        0.0931 |                 10 |                     1.277 |        0.0002 |               55 |      0      |              0.2143 |               0.1857 |
| dev          | active_vs_ew_gross | low_vol_60d_Q5    |         42 |            -1.249 |        0.0083 |                 10 |                     1.277 |        0      |               55 |      0      |              0.2143 |               0.1857 |
| dev          | active_vs_ew_gross | amihud_60d_Q5     |         42 |             0.118 |        0.5868 |                 10 |                     1.277 |        0.0158 |               55 |      0.0008 |              0.2143 |               0.1857 |
| dev          | active_vs_ew_gross | mom_12_1_Q5_buf30 |         42 |             1.058 |        0.9742 |                 10 |                     1.277 |        0.3435 |               55 |      0.0784 |              0.2143 |               0.1857 |
| oos          | active_vs_ew_gross | mom_12_1_Q5       |         26 |            -0.009 |        0.495  |                 10 |                     1.277 |        0.0317 |               55 |      0.004  |              0.2143 |               0.1857 |
| oos          | active_vs_ew_gross | rev_1m_Q5         |         26 |            -0.719 |        0.1542 |                 10 |                     1.277 |        0.0023 |               55 |      0.0002 |              0.2143 |               0.1857 |
| oos          | active_vs_ew_gross | low_vol_60d_Q5    |         26 |            -0.222 |        0.3737 |                 10 |                     1.277 |        0.0147 |               55 |      0.0014 |              0.2143 |               0.1857 |
| oos          | active_vs_ew_gross | amihud_60d_Q5     |         26 |            -0.282 |        0.3457 |                 10 |                     1.277 |        0.014  |               55 |      0.0015 |              0.2143 |               0.1857 |
| oos          | active_vs_ew_gross | mom_12_1_Q5_buf30 |         26 |             0.138 |        0.578  |                 10 |                     1.277 |        0.0518 |               55 |      0.0079 |              0.2143 |               0.1857 |
| full_dev_oos | active_vs_ew_gross | mom_12_1_Q5       |         68 |             0.628 |        0.9319 |                 10 |                     1.277 |        0.062  |               55 |      0.0022 |              0.2143 |               0.1857 |
| full_dev_oos | active_vs_ew_gross | rev_1m_Q5         |         68 |            -0.737 |        0.0457 |                 10 |                     1.277 |        0      |               55 |      0      |              0.2143 |               0.1857 |
| full_dev_oos | active_vs_ew_gross | low_vol_60d_Q5    |         68 |            -0.832 |        0.0227 |                 10 |                     1.277 |        0      |               55 |      0      |              0.2143 |               0.1857 |
| full_dev_oos | active_vs_ew_gross | amihud_60d_Q5     |         68 |            -0.051 |        0.4526 |                 10 |                     1.277 |        0.0009 |               55 |      0      |              0.2143 |               0.1857 |
| full_dev_oos | active_vs_ew_gross | mom_12_1_Q5_buf30 |         68 |             0.754 |        0.9618 |                 10 |                     1.277 |        0.1092 |               55 |      0.0058 |              0.2143 |               0.1857 |
| dev          | active_vs_ew_net   | mom_12_1_Q5       |         42 |             0.974 |        0.9648 |                 10 |                     1.282 |        0.2837 |               55 |      0.0557 |              0.2286 |               0.1857 |
| dev          | active_vs_ew_net   | rev_1m_Q5         |         42 |            -0.7   |        0.1065 |                 10 |                     1.282 |        0.0002 |               55 |      0      |              0.2286 |               0.1857 |
| dev          | active_vs_ew_net   | low_vol_60d_Q5    |         42 |            -1.219 |        0.01   |                 10 |                     1.282 |        0      |               55 |      0      |              0.2286 |               0.1857 |
| dev          | active_vs_ew_net   | amihud_60d_Q5     |         42 |             0.168 |        0.6223 |                 10 |                     1.282 |        0.0192 |               55 |      0.001  |              0.2286 |               0.1857 |
| dev          | active_vs_ew_net   | mom_12_1_Q5_buf30 |         42 |             1.097 |        0.9786 |                 10 |                     1.282 |        0.3663 |               55 |      0.0876 |              0.2286 |               0.1857 |
| oos          | active_vs_ew_net   | mom_12_1_Q5       |         26 |             0.021 |        0.5118 |                 10 |                     1.282 |        0.0345 |               55 |      0.0045 |              0.2286 |               0.1857 |
| oos          | active_vs_ew_net   | rev_1m_Q5         |         26 |            -0.679 |        0.1677 |                 10 |                     1.282 |        0.0027 |               55 |      0.0002 |              0.2286 |               0.1857 |
| oos          | active_vs_ew_net   | low_vol_60d_Q5    |         26 |            -0.197 |        0.3874 |                 10 |                     1.282 |        0.0159 |               55 |      0.0016 |              0.2286 |               0.1857 |
| oos          | active_vs_ew_net   | amihud_60d_Q5     |         26 |            -0.25  |        0.3617 |                 10 |                     1.282 |        0.0152 |               55 |      0.0016 |              0.2286 |               0.1857 |
| oos          | active_vs_ew_net   | mom_12_1_Q5_buf30 |         26 |             0.171 |        0.596  |                 10 |                     1.282 |        0.0567 |               55 |      0.009  |              0.2286 |               0.1857 |
| full_dev_oos | active_vs_ew_net   | mom_12_1_Q5       |         68 |             0.659 |        0.9412 |                 10 |                     1.282 |        0.0698 |               55 |      0.0027 |              0.2286 |               0.1857 |
| full_dev_oos | active_vs_ew_net   | rev_1m_Q5         |         68 |            -0.695 |        0.0556 |                 10 |                     1.282 |        0      |               55 |      0      |              0.2286 |               0.1857 |
| full_dev_oos | active_vs_ew_net   | low_vol_60d_Q5    |         68 |            -0.803 |        0.027  |                 10 |                     1.282 |        0      |               55 |      0      |              0.2286 |               0.1857 |
| full_dev_oos | active_vs_ew_net   | amihud_60d_Q5     |         68 |            -0.008 |        0.4922 |                 10 |                     1.282 |        0.0012 |               55 |      0      |              0.2286 |               0.1857 |
| full_dev_oos | active_vs_ew_net   | mom_12_1_Q5_buf30 |         68 |             0.789 |        0.9684 |                 10 |                     1.282 |        0.1231 |               55 |      0.0071 |              0.2286 |               0.1857 |

#### Contrast: Non-Tradable `Q5 - Q1` Spread DSR vs. Raw Long-Only Beta-Inflated DSR (Full 68m & Dev 42m)

| sample       | return_basis     | strategy          |   n_months |   ir_or_sr_annual |   psr_vs_zero |   n_trials_primary |   expected_max_sr_primary |   dsr_primary |   n_trials_total |   dsr_total |   pbo_5factor_cscv8 |   pbo_10config_cscv8 |
|:-------------|:-----------------|:------------------|-----------:|------------------:|--------------:|-------------------:|--------------------------:|--------------:|-----------------:|------------:|--------------------:|---------------------:|
| dev          | q5_minus_q1_diag | mom_12_1_Q5       |         42 |             1.216 |        0.9859 |                  5 |                     1.086 |        0.5927 |                5 |      0.5927 |              0.1286 |               0.1286 |
| dev          | q5_minus_q1_diag | rev_1m_Q5         |         42 |            -0.935 |        0.053  |                  5 |                     1.086 |        0.0002 |                5 |      0.0002 |              0.1286 |               0.1286 |
| dev          | q5_minus_q1_diag | low_vol_60d_Q5    |         42 |            -0.949 |        0.0357 |                  5 |                     1.086 |        0.0001 |                5 |      0.0001 |              0.1286 |               0.1286 |
| dev          | q5_minus_q1_diag | amihud_60d_Q5     |         42 |             0.267 |        0.689  |                  5 |                     1.086 |        0.0655 |                5 |      0.0655 |              0.1286 |               0.1286 |
| full_dev_oos | q5_minus_q1_diag | mom_12_1_Q5       |         68 |             0.863 |        0.977  |                  5 |                     1.086 |        0.3028 |                5 |      0.3028 |              0.1286 |               0.1286 |
| full_dev_oos | q5_minus_q1_diag | rev_1m_Q5         |         68 |            -0.8   |        0.0392 |                  5 |                     1.086 |        0      |                5 |      0      |              0.1286 |               0.1286 |
| full_dev_oos | q5_minus_q1_diag | low_vol_60d_Q5    |         68 |            -0.613 |        0.0682 |                  5 |                     1.086 |        0      |                5 |      0      |              0.1286 |               0.1286 |
| full_dev_oos | q5_minus_q1_diag | amihud_60d_Q5     |         68 |             0.111 |        0.6038 |                  5 |                     1.086 |        0.0104 |                5 |      0.0104 |              0.1286 |               0.1286 |
| dev          | raw_long_only    | mom_12_1_Q5       |         42 |             1.981 |        0.999  |                 10 |                     0.332 |        0.9949 |               55 |      0.9879 |              0.5429 |               0.4714 |
| dev          | raw_long_only    | rev_1m_Q5         |         42 |             1.431 |        0.9929 |                 10 |                     0.332 |        0.9703 |               55 |      0.9382 |              0.5429 |               0.4714 |
| dev          | raw_long_only    | low_vol_60d_Q5    |         42 |             1.806 |        0.9982 |                 10 |                     0.332 |        0.9912 |               55 |      0.9798 |              0.5429 |               0.4714 |
| dev          | raw_long_only    | amihud_60d_Q5     |         42 |             1.886 |        0.999  |                 10 |                     0.332 |        0.9945 |               55 |      0.9865 |              0.5429 |               0.4714 |
| dev          | raw_long_only    | mom_12_1_Q5_buf30 |         42 |             2.072 |        0.9993 |                 10 |                     0.332 |        0.9965 |               55 |      0.9914 |              0.5429 |               0.4714 |
| full_dev_oos | raw_long_only    | mom_12_1_Q5       |         68 |             1.172 |        0.9951 |                 10 |                     0.332 |        0.9679 |               55 |      0.9203 |              0.5429 |               0.4714 |
| full_dev_oos | raw_long_only    | rev_1m_Q5         |         68 |             0.772 |        0.9664 |                 10 |                     0.332 |        0.8516 |               55 |      0.7144 |              0.5429 |               0.4714 |
| full_dev_oos | raw_long_only    | low_vol_60d_Q5    |         68 |             0.986 |        0.9864 |                 10 |                     0.332 |        0.9284 |               55 |      0.8446 |              0.5429 |               0.4714 |
| full_dev_oos | raw_long_only    | amihud_60d_Q5     |         68 |             1.012 |        0.9898 |                 10 |                     0.332 |        0.9402 |               55 |      0.8634 |              0.5429 |               0.4714 |
| full_dev_oos | raw_long_only    | mom_12_1_Q5_buf30 |         68 |             1.219 |        0.9964 |                 10 |                     0.332 |        0.9745 |               55 |      0.9344 |              0.5429 |               0.4714 |

### Statistical Interpretation (Alpha Power vs Market Beta)

1. **Why Raw DSR (`0.920` / `0.934`) Overstates Long-Only Significance**: During the 2021–2024 Indian rally, `EW-Universe Net` compounded at `18.88%/yr` full-sample, lifting even failed noise factors like `rev_1m` (`raw DSR_total = 0.714`) solely via equity market beta.
2. **Active Information Ratio (`vs EW-Universe Net 20 bps`)**: Removing equal-weight market beta isolates true selection skill: `mom_12_1` `Q5` achieves Full-sample annualized `IR = 0.659` (`PSR = 0.9412`, Dev `0.974`) and frozen `Q5_buf30` achieves `IR = 0.789` (`PSR = 0.9684`, Dev `1.097`). Under a conservative 10-trial primary `E[max IR]` hurdle of **`1.282`** over `T=68` months (`T=26` OOS lacks standalone IR power -> `DSR_primary = 0.035`), full-sample active `DSR_primary` (`0.0698` std / `0.1231` buf30) and `Q5-Q1` `DSR` (`0.5927` Dev / `0.3028` Full) transparently show why 5.7 years of monthly active returns is too short to clear portfolio-level DSR > 0.95 despite strong RankIC (`t = 3.60` Dev; `t = 4.31` 2011–2025).
3. **Why Active PBO (`0.2286` / `0.1857`) Drops Sharply Below Raw PBO (`0.5429`)**: On raw long-only returns across `68` months split into 8 ~8.5-month CSCV blocks, shared market beta across all 5 portfolios causes bull vs late-2024/2025 correction blocks to shuffle raw Sharpe rankings near `0.50`. Removing market beta via active returns (`Q5 Net - EW-Universe`) cuts 10-config CSCV PBO down to **`0.1857`** (and **`0.1286`** on `Q5 - Q1`), demonstrating robust dominance of momentum over null alternatives.

---

## 7. Long-Horizon Cross-Dataset Check (`Nifty500_Pit_data`, `2011–2025`)

To test whether `mom_12_1`'s advantage persists across 15 years of Indian equity cycles (`Train 2011–2018`, `Val 2019–2021`, `OOS 2022–2025`), we constructed an independent panel joining `ShubhN05/Nifty500_Pit_data` Wayback intervals with Yahoo Finance `.NS` adjusted prices (`178` months). `mom_12_1` earned Mean RankIC **`+0.0531`** (`t = 4.311`, BH `q = 5.70e-05`), staying positive across `2011–2018` (`+0.0635`), `2019–2021` (`+0.0554`), and `2022–2025` (`+0.0295`). Across this 15-year span, `low_vol_60d` (`+0.0495`, `t = 4.237`, `q = 5.70e-05`) and `turnover_surprise` (`+0.0235`, `t = 2.879`, `q = 0.0067`) also achieve FDR significance in RankIC, though `mom_12_1` remains the sole major active CAGR outperformer vs `EW-Universe` (`+7.44%/yr`).

#### `mom_12_1` Across Multi-Year Market Cycles (`2011–2025`)

| split           |   n_months |   median_eligible_stocks |   mean_rank_ic |   nw_t_stat |   bh_q_value |   q5_net_cagr_pct |   q5_net_sharpe_rf |   q5_active_vs_ew_pct |   q5_buf30_net_cagr_pct |   ew_gross_cagr_pct |   index_pr_cagr_pct |
|:----------------|-----------:|-------------------------:|---------------:|------------:|-------------:|------------------:|-------------------:|----------------------:|------------------------:|--------------------:|--------------------:|
| train_2011_2018 |         96 |                      414 |         0.0635 |       3.761 |      0.0008  |             22.4  |              0.852 |                  8.85 |                   21.55 |               13.55 |                9.27 |
| val_2019_2021   |         36 |                      475 |         0.0554 |       1.696 |      0.2924  |             36.45 |              1.246 |                 10.69 |                   34.86 |               25.76 |               17.6  |
| oos_2022_2025   |         46 |                      495 |         0.0295 |       1.758 |      0.1509  |             19.32 |              0.65  |                  2.17 |                   19.07 |               17.15 |               15.79 |
| full_2011_2025  |        178 |                      460 |         0.0531 |       4.311 |      5.7e-05 |             24.3  |              0.885 |                  7.44 |                   23.47 |               16.86 |               12.43 |

#### All Five Factors Over Full `2011–2025` Cross-Check Window

| factor            |   mean_rank_ic |   nw_t_stat |   bh_q_value | sig_q05   |   q5_net_cagr_pct |   q5_net_sharpe_rf |   q5_active_vs_ew_pct |   q5_buf30_net_cagr_pct |   q5_q1_gross_spread_pct |
|:------------------|---------------:|------------:|-------------:|:----------|------------------:|-------------------:|----------------------:|------------------------:|-------------------------:|
| mom_12_1          |         0.0531 |       4.311 |      5.7e-05 | True      |             24.3  |              0.885 |                  7.44 |                   23.47 |                    17.97 |
| rev_1m            |         0.0114 |       1.251 |      0.2638  | False     |             11.8  |              0.336 |                 -5.06 |                   12.39 |                     0.63 |
| low_vol_60d       |         0.0495 |       4.237 |      5.7e-05 | True      |             15.86 |              0.67  |                 -1    |                   16.86 |                     5.54 |
| amihud_60d        |        -0.0037 |      -0.393 |      0.6941  | False     |             19.33 |              0.621 |                  2.47 |                   19.89 |                     7.61 |
| turnover_surprise |         0.0235 |       2.879 |      0.0067  | True      |             18.08 |              0.618 |                  1.23 |                   19.45 |                     8.7  |

#### Overlapping Window Consistency & Matched-Entity Decomposition (`2021-01` to `2025-12`)

Both panels adjust for cash dividends (`ingest_nse_pit.py` applies `9,821` NSE `Bc` cash-dividend adjustments, matching Yahoo Finance `Adj Close` on overlapping blue chips). Restricting our NSE Bhavcopy universe strictly to entities available on Yahoo Finance (`nse_pit_yf_matched_cagr_pct`) isolates missing-entity/survivorship effects from residual corporate-action/demerger/snapshot-boundary adjustments:

| series                   |   n_overlap_months |   monthly_return_corr |   nse_pit_cagr_pct |   nifty500_yf_cagr_pct |   cagr_diff_pct |   nse_pit_yf_matched_cagr_pct |   missing_yf_survivorship_pct |   ca_demerger_boundary_diff_pct |
|:-------------------------|-------------------:|----------------------:|-------------------:|-----------------------:|----------------:|------------------------------:|------------------------------:|--------------------------------:|
| mom_12_1_q5_net          |                 58 |                 0.993 |              28.04 |                  29.37 |            1.33 |                         26.81 |                         -1.23 |                            2.56 |
| rev_1m_q5_net            |                 58 |                 0.998 |              16.87 |                  17.74 |            0.86 |                         17.26 |                          0.39 |                            0.48 |
| low_vol_60d_q5_net       |                 58 |                 0.998 |              16.93 |                  17.94 |            1.01 |                         17.34 |                          0.42 |                            0.59 |
| amihud_60d_q5_net        |                 58 |                 0.993 |              22.25 |                  24.76 |            2.51 |                         23.1  |                          0.85 |                            1.66 |
| turnover_surprise_q5_net |                 58 |                 0.997 |              18.97 |                  21.13 |            2.15 |                         17.84 |                         -1.13 |                            3.28 |
| ew_universe_gross        |                 58 |                 0.998 |              22.81 |                  23.81 |            1    |                         22.5  |                         -0.31 |                            1.31 |

Monthly return correlations over the `58`-month overlap span **`0.9926–0.9983`**. Crucially, dropping Yahoo-missing 2021–2025 entities only shifts `ew_universe_gross` by **`-0.31%/yr`** (many recent missing entities were mergers/renames rather than bankruptcies), whereas **`+1.31%/yr`** (`+0.86%` to `+2.51%` total gap) reflects **Yahoo demerger/rights back-adjustments (`ITC`, `RELIANCE-JIOFIN`, etc.) and quarterly Wayback snapshot boundaries**; true delisted-stock survivorship bias mainly affects the pre-2018 window (`414` YF-matched vs `499` PIT constituents).

---

## 8. Practical Deployment Takeaways & Research Limitations

1. **Equal-Weight Beta vs. Pure Alpha in NIFTY 500**: Any Indian long-only equity factor study benchmarked solely against cap-weighted **NIFTY 50 / NIFTY 500** conflates factor skill with naive equal-weighting and mid-cap exposure. Evaluated strictly against **EW-Universe Net (20 bps)**, **`mom_12_1`** is the only core factor generating durable post-cost outperformance across both Dev (`+10.74%/yr`) and 2011–2025 (`+7.44%/yr` vs Gross), though active alpha flattened (`-0.29%/yr` std, `+0.58%/yr` buffered) during the choppy `26`-month OOS correction—and turned negative inside pure large-cap NIFTY 100 (`-13.18%/yr`).
2. **Turnover Management Matters for Cash-Equity Momentum**: Freezing a simple rank hysteresis rule (`Q5_buf30`: enter top 20%, retain while top 30%) lowered Dev one-way turnover (`25.33% -> 17.76%`), improved Dev Net Sharpe (`1.689 -> 1.766`), and beat all NIFTY 500 benchmarks OOS (`-1.53%` vs `-2.11%` EW Net and `-3.19%` Index PR).
3. **Why Monthly Reversal Fails in Cash Delivery**: 1-month reversal carries real 1–5 day statistical edge (`t = 3.40` / `3.15`), but cannot survive 21-day decay or `80.9%/month` delivery round-trip costs.
4. **Scope Boundaries**:
   - No fundamental ratios (P/E, P/B, ROE) are included in v1 by design.
   - Index benchmarks (`NIFTY 500 PR`, `NIFTY 100 PR`) exclude dividend reinvestment (`~1.21%/yr` / `1.29%/yr`), whereas `EW-Universe Gross/Net` provides a dividend-matched equal-weight baseline.
   - All outputs regenerate identically via `make reproduce`.
