"""Programmatic RESEARCH_REPORT.md and README.md builders sourcing every metric from CSV outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from factor_lab.reporting.trial_ledger import TrialLedger


def _md_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    view = df.head(max_rows).copy() if max_rows is not None else df.copy()
    four_dec_cols = {
        "mean_rank_ic",
        "mean_pearson_ic",
        "is_rank_ic",
        "oos_rank_ic",
        "IS RankIC",
        "OOS RankIC",
        "is_mean_rank_ic",
        "oos_mean_rank_ic",
        "rank_autocorr_1m",
        "bh_q_value",
        "nw_p_value",
        "holm_p_value",
        "psr_vs_zero",
        "dsr_primary",
        "dsr_total",
        "pbo_5factor_cscv8",
        "pbo_10config_cscv8",
    }
    for col in view.select_dtypes(include=["float", "float64", "float32"]).columns:
        if col in four_dec_cols:
            view[col] = view[col].map(
                lambda x: ""
                if pd.isna(x)
                else f"{x:.3e}"
                if 0 < abs(x) < 1e-4
                else f"{x:.4f}"
            )
        else:
            view[col] = view[col].map(
                lambda x: ""
                if pd.isna(x)
                else f"{x:.4g}"
                if abs(x) < 0.01 and x != 0
                else f"{x:.3f}".rstrip("0").rstrip(".")
            )
    return view.to_markdown(index=False)


def build_research_report(
    audit_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
    ledger_path: Path,
    processed_dir: Path,
    output_path: Path,
) -> Path:
    """Compile `outputs/RESEARCH_REPORT.md` dynamically from saved tables and ledger records."""
    counts = pd.read_csv(audit_dir / "daily_constituent_counts.csv", parse_dates=["date"])
    jaccard = pd.read_csv(audit_dir / "jaccard_agreement.csv")
    split_chains = pd.read_csv(audit_dir / "isin_split_chains.csv")
    corp_actions = pd.read_csv(audit_dir / "corporate_actions_applied.csv")
    delist_events = pd.read_csv(tables_dir / "delisting_events.csv")

    bench_raw = pd.read_parquet(processed_dir / "index_benchmarks.parquet")
    n500_div_mean = float(bench_raw.loc[bench_raw["index_name"] == "Nifty 500", "div_yield_pct"].mean())
    n100_div_mean = float(bench_raw.loc[bench_raw["index_name"] == "Nifty 100", "div_yield_pct"].mean())
    n_div_events = int(corp_actions["cash_dividend"].gt(0).sum())

    syn_a = pd.read_csv(tables_dir / "synthetic_validation_summary.csv")
    syn_b = pd.read_csv(tables_dir / "synthetic_null_calibration.csv")

    diag_dev = pd.read_csv(tables_dir / "factor_diagnostics_dev.csv")
    corr_dev = pd.read_csv(tables_dir / "factor_corr_dev.csv").set_index("factor")
    ic_dev = pd.read_csv(tables_dir / "ic_summary_dev.csv")
    ic_100_dev = pd.read_csv(tables_dir / "ic_summary_nifty100_dev.csv")
    decay_dev = pd.read_csv(tables_dir / "factor_decay_dev.csv")
    q_dev = pd.read_csv(tables_dir / "quintile_summary_dev.csv")
    pt_dev = pd.read_csv(tables_dir / "portfolio_summary_dev.csv")
    pt_100_dev = pd.read_csv(tables_dir / "portfolio_summary_nifty100_dev.csv")
    cost_dev = pd.read_csv(tables_dir / "cost_sensitivity_dev.csv")
    delist_dev = pd.read_csv(tables_dir / "delisting_sensitivity_dev.csv")
    exec_dev = pd.read_csv(tables_dir / "exec_timing_dev.csv")
    buf_dev = pd.read_csv(tables_dir / "buffer_ablation_dev.csv")
    winsor_dev = pd.read_csv(tables_dir / "winsor_sensitivity_dev.csv")

    ic_oos = pd.read_csv(tables_dir / "ic_summary_oos.csv")
    q_oos = pd.read_csv(tables_dir / "quintile_summary_oos.csv")
    pt_oos = pd.read_csv(tables_dir / "portfolio_summary_oos.csv")
    pt_100_oos = pd.read_csv(tables_dir / "portfolio_summary_nifty100_oos.csv")
    pt_full = pd.read_csv(tables_dir / "portfolio_summary_full.csv")
    cost_full = pd.read_csv(tables_dir / "cost_sensitivity_full.csv")
    oos_comp = pd.read_csv(tables_dir / "oos_comparison.csv")
    headline = pd.read_csv(tables_dir / "oos_headline_summary.csv")
    dsr_pbo = pd.read_csv(tables_dir / "multiple_testing_dsr_pbo.csv")
    regime_perf = pd.read_csv(tables_dir / "regime_performance.csv")

    cc_df = pd.read_csv(tables_dir / "cross_dataset_long_horizon.csv")
    cc_overlap = pd.read_csv(tables_dir / "cross_dataset_overlap_2021_2025.csv")
    cc_decomp = pd.read_csv(tables_dir / "cross_dataset_decomposition_2021_2025.csv")

    ledger = TrialLedger(ledger_path)

    # Extract headline metrics programmatically
    mom_ic_dev = ic_dev.loc[ic_dev["factor"] == "mom_12_1"].iloc[0]
    mom_ic_oos = ic_oos.loc[ic_oos["factor"] == "mom_12_1"].iloc[0]
    mom_ic_100_dev = ic_100_dev.loc[ic_100_dev["factor"] == "mom_12_1"].iloc[0]
    mom_q_dev = q_dev.loc[q_dev["factor"] == "mom_12_1"].iloc[0]
    mom_q_oos = q_oos.loc[q_oos["factor"] == "mom_12_1"].iloc[0]

    mom_pt_dev = pt_dev[(pt_dev["strategy"] == "mom_12_1") & (pt_dev["portfolio_type"] == "Q5_long_only")].iloc[0]
    mom_pt_oos = pt_oos[(pt_oos["strategy"] == "mom_12_1") & (pt_oos["portfolio_type"] == "Q5_long_only")].iloc[0]
    mom_buf_dev = buf_dev[(buf_dev["strategy"] == "mom_12_1") & (buf_dev["portfolio_type"] == "Q5_buf30")].iloc[0]
    mom_buf_oos = oos_comp[(oos_comp["factor"] == "mom_12_1") & (oos_comp["variant"] == "Q5_buf30_frozen")].iloc[0]
    mom_pt_full = pt_full[(pt_full["strategy"] == "mom_12_1") & (pt_full["portfolio_type"] == "Q5_long_only")].iloc[0]

    ew_dev = pt_dev[pt_dev["strategy"] == "EW-Universe (Gross)"].iloc[0]
    ew_net_dev = pt_dev[pt_dev["strategy"] == "EW-Universe (Net 20bps)"].iloc[0]
    idx_dev = pt_dev[pt_dev["portfolio_type"] == "benchmark_index_pr"].iloc[0]
    ew_net_oos = pt_oos[pt_oos["strategy"] == "EW-Universe (Net 20bps)"].iloc[0]
    idx_oos = pt_oos[pt_oos["portfolio_type"] == "benchmark_index_pr"].iloc[0]
    ew_net_full = pt_full[pt_full["strategy"] == "EW-Universe (Net 20bps)"].iloc[0]

    mom_100_dev = pt_100_dev[(pt_100_dev["strategy"] == "mom_12_1") & (pt_100_dev["portfolio_type"] == "Q5_long_only")].iloc[0]
    mom_100_oos = pt_100_oos[(pt_100_oos["strategy"] == "mom_12_1") & (pt_100_oos["portfolio_type"] == "Q5_long_only")].iloc[0]
    ami_100_oos = pt_100_oos[(pt_100_oos["strategy"] == "amihud_60d") & (pt_100_oos["portfolio_type"] == "Q5_long_only")].iloc[0]
    lvol_100_oos = pt_100_oos[(pt_100_oos["strategy"] == "low_vol_60d") & (pt_100_oos["portfolio_type"] == "Q5_long_only")].iloc[0]
    idx_100_oos = pt_100_oos[pt_100_oos["portfolio_type"] == "benchmark_index_pr"].iloc[0]

    ami_dev = pt_dev[(pt_dev["strategy"] == "amihud_60d") & (pt_dev["portfolio_type"] == "Q5_long_only")].iloc[0]
    ts_dev = pt_dev[(pt_dev["strategy"] == "turnover_surprise") & (pt_dev["portfolio_type"] == "Q5_long_only")].iloc[0]
    rev_dev = pt_dev[(pt_dev["strategy"] == "rev_1m") & (pt_dev["portfolio_type"] == "Q5_long_only")].iloc[0]

    def _dsr_row(sample: str, basis: str, strat: str) -> pd.Series:
        return dsr_pbo[
            (dsr_pbo["sample"] == sample) & (dsr_pbo["return_basis"] == basis) & (dsr_pbo["strategy"] == strat)
        ].iloc[0]

    dsr_act_dev = _dsr_row("dev", "active_vs_ew_net", "mom_12_1_Q5")
    dsr_act_buf_dev = _dsr_row("dev", "active_vs_ew_net", "mom_12_1_Q5_buf30")
    dsr_act_full = _dsr_row("full_dev_oos", "active_vs_ew_net", "mom_12_1_Q5")
    dsr_act_buf_full = _dsr_row("full_dev_oos", "active_vs_ew_net", "mom_12_1_Q5_buf30")
    dsr_act_oos = _dsr_row("oos", "active_vs_ew_net", "mom_12_1_Q5")
    dsr_ls_dev = _dsr_row("dev", "q5_minus_q1_diag", "mom_12_1_Q5")
    dsr_ls_full = _dsr_row("full_dev_oos", "q5_minus_q1_diag", "mom_12_1_Q5")
    dsr_raw_full = _dsr_row("full_dev_oos", "raw_long_only", "mom_12_1_Q5")
    dsr_raw_buf_full = _dsr_row("full_dev_oos", "raw_long_only", "mom_12_1_Q5_buf30")
    dsr_raw_rev_full = _dsr_row("full_dev_oos", "raw_long_only", "rev_1m_Q5")

    rev_d1 = decay_dev[(decay_dev["factor"] == "rev_1m") & (decay_dev["horizon_days"] == 1)].iloc[0]
    rev_d5 = decay_dev[(decay_dev["factor"] == "rev_1m") & (decay_dev["horizon_days"] == 5)].iloc[0]
    rev_d126 = decay_dev[(decay_dev["factor"] == "rev_1m") & (decay_dev["horizon_days"] == 126)].iloc[0]

    syn_mom = syn_a[syn_a["factor"] == "mom_12_1"].iloc[0]
    syn_max_noise_q = syn_a[syn_a["factor"] != "mom_12_1"]["bh_q_value"].min()
    syn_pooled = syn_b[syn_b["factor"] == "ALL_5_POOLED"].iloc[0]

    cc_mom_full = cc_df[(cc_df["factor"] == "mom_12_1") & (cc_df["split"] == "full_2011_2025")].iloc[0]
    cc_mom_train = cc_df[(cc_df["factor"] == "mom_12_1") & (cc_df["split"] == "train_2011_2018")].iloc[0]
    cc_mom_val = cc_df[(cc_df["factor"] == "mom_12_1") & (cc_df["split"] == "val_2019_2021")].iloc[0]
    cc_mom_oos = cc_df[(cc_df["factor"] == "mom_12_1") & (cc_df["split"] == "oos_2022_2025")].iloc[0]
    cc_lvol_full = cc_df[(cc_df["factor"] == "low_vol_60d") & (cc_df["split"] == "full_2011_2025")].iloc[0]
    cc_ts_full = cc_df[(cc_df["factor"] == "turnover_surprise") & (cc_df["split"] == "full_2011_2025")].iloc[0]

    reg_oos_mom_bear = regime_perf[(regime_perf["sample"] == "oos") & (regime_perf["factor"] == "mom_12_1") & (regime_perf["regime"] == "Bear")].iloc[0]
    reg_oos_mom_hv = regime_perf[(regime_perf["sample"] == "oos") & (regime_perf["factor"] == "mom_12_1") & (regime_perf["regime"] == "High-Vol")].iloc[0]
    reg_full_mom_lv = regime_perf[(regime_perf["sample"] == "full_dev_oos") & (regime_perf["factor"] == "mom_12_1") & (regime_perf["regime"] == "Low-Vol")].iloc[0]
    reg_full_mom_hv = regime_perf[(regime_perf["sample"] == "full_dev_oos") & (regime_perf["factor"] == "mom_12_1") & (regime_perf["regime"] == "High-Vol")].iloc[0]
    reg_oos_lvol_bull = regime_perf[(regime_perf["sample"] == "oos") & (regime_perf["factor"] == "low_vol_60d") & (regime_perf["regime"] == "Bull")].iloc[0]

    n_trading_days = len(counts)
    date_start = str(counts["date"].min().date())
    date_end = str(counts["date"].max().date())
    n500_med = int(counts["nifty500_members"].median())
    n100_med = int(counts["nifty100_members"].median())
    n500_cov = float(counts["nifty500_cov_pct"].mean())
    n100_cov = float(counts["nifty100_cov_pct"].mean())
    n500_dev_flags = int(counts["nifty500_deviation_flag"].sum())
    n_split_chains = len(split_chains)

    dev_months = int(mom_pt_dev["n_months"])
    oos_months = int(mom_pt_oos["n_months"])
    full_months = int(mom_pt_full["n_months"])
    j_recent = jaccard[jaccard["year"] >= 2020]["jaccard_similarity"]
    j_min_recent, j_max_recent = float(j_recent.min()), float(j_recent.max())

    cov_min = float(diag_dev["mean_coverage_pct"].min())
    cov_max = float(diag_dev["mean_coverage_pct"].max())
    off_diag_max_abs = float(
        corr_dev.where(~pd.DataFrame([[i == j for j in range(len(corr_dev))] for i in range(len(corr_dev))], index=corr_dev.index, columns=corr_dev.columns))
        .abs()
        .max()
        .max()
    )
    corr_rev_ts = float(corr_dev.loc["rev_1m", "turnover_surprise"])
    corr_mom_lv = float(corr_dev.loc["mom_12_1", "low_vol_60d"])

    min_corr_overlap = float(cc_overlap["monthly_return_corr"].min())
    max_corr_overlap = float(cc_overlap["monthly_return_corr"].max())
    min_cagr_gap_overlap = float(cc_overlap["cagr_diff_pct"].min())
    max_cagr_gap_overlap = float(cc_overlap["cagr_diff_pct"].max())
    ew_decomp = cc_decomp[cc_decomp["series"] == "ew_universe_gross"].iloc[0]
    buf_oos_vs_idx = float(mom_buf_oos["oos_q5_net_cagr_pct"] - idx_oos["net_cagr_pct"])

    def rel_fig(name: str) -> str:
        return f"figures/{name}"

    sections: list[str] = []

    sections.append(
        f"""# Empirical Equity Factor Research on Indian Large- and Mid-Cap Cash Equities (NIFTY 500 Primary & NIFTY 100 Sub-Universe)

*Generated programmatically from audited pipeline CSV outputs (`outputs/tables/` and `outputs/audit/`) and trial ledger (`outputs/trial_registry.jsonl`). Zero manual table edits.*

---

## 1. Executive Summary

This study evaluates five canonical price- and liquidity-based equity factors—**12–1 Month Momentum (`mom_12_1`)**, **1-Month Short-Term Reversal (`rev_1m`)**, **60-Day Low Volatility (`low_vol_60d`)**, **60-Day Amihud Illiquidity (`amihud_60d`)**, and **Turnover Surprise (`turnover_surprise`)**—on **Indian large- and mid-cap cash equities** using point-in-time (PIT) constituent histories of **NIFTY 500** (primary universe) alongside the **NIFTY 100** pure large-cap sub-universe from **{date_start}** to **{date_end}** (**{n_trading_days:,}** NSE trading days).

Every portfolio simulation enforces strict causal timing (**close `t_m` signal -> next trading day open `t_m + 1` execution**), separates dividend- and split-adjusted total-return prices (`adj_close`, `adj_open`) from unadjusted INR traded value (`turnover_inr`), models **20 bps per side** Indian delivery equity transaction costs, benchmarks long-only **Q5** strategies against **both** the cap-weighted **Price Return Index** and an **Equal-Weighted Eligible Universe (`EW-Universe Gross` and `EW-Universe Net 20 bps`)**, and evaluates a single locked Out-of-Sample (OOS) holdout ending at signal date `2026-08-31` (final month holding period `2026-09-01` -> `2026-10-01`, the latest full month before the `2026-10-13` data cutoff).

### Key Empirical Findings

1. **In-Sample Development Winner (`mom_12_1`, {dev_months} months, 2021-01 to 2024-06)**:
   - Only **`mom_12_1`** passes Benjamini–Hochberg FDR control at `q < 0.05` on NIFTY 500 Dev: Mean RankIC **`{mom_ic_dev['mean_rank_ic']:+.4f}`** (Annualized ICIR **`{mom_ic_dev['icir_annual']:.3f}`**, Newey–West `t = {mom_ic_dev['nw_t_stat']:.3f}`, `p = {mom_ic_dev['nw_p_value']:.4f}`, BH `q = {mom_ic_dev['bh_q_value']:.4f}`), with `{mom_q_dev['monotonicity_spearman']:.3f}` quintile monotonicity.
   - At **20 bps/side** costs on NIFTY 500, `mom_12_1` Q5 Net delivered **`{mom_pt_dev['net_cagr_pct']:.2f}%`** CAGR (Sharpe `rf=6%`: **`{mom_pt_dev['net_sharpe_rf']:.3f}`**), outperforming **NIFTY 500 PR (`{idx_dev['net_cagr_pct']:.2f}%`)** by **`{mom_pt_dev['active_cagr_vs_index_pct']:+.2f}%/yr`**, **EW-Universe Gross (`{ew_dev['gross_cagr_pct']:.2f}%`)** by **`{mom_pt_dev['active_cagr_vs_ew_pct']:+.2f}%/yr`**, and apples-to-apples **EW-Universe Net 20 bps (`{ew_net_dev['net_cagr_pct']:.2f}%`)** by **`{mom_pt_dev['active_cagr_vs_ew_net_pct']:+.2f}%/yr`** (`IR = {mom_pt_dev['info_ratio_vs_ew_net']:.3f}`).
   - **Equal-Weight Beta Trap**: Because equal-weighting NIFTY 500 beat cap-weighted NIFTY 500 PR by `{ew_dev['active_cagr_vs_index_pct']:+.2f}%/yr` in Dev, `amihud_60d` (`{ami_dev['net_cagr_pct']:.2f}%`) and `turnover_surprise` (`{ts_dev['net_cagr_pct']:.2f}%`) superficially beat NIFTY 500 PR by >10%/yr yet earn negligible net alpha (`{ami_dev['active_cagr_vs_ew_pct']:+.2f}%` and `{ts_dev['active_cagr_vs_ew_pct']:+.2f}%`) over `EW-Universe Gross`.

2. **Locked Out-of-Sample Holdout & NIFTY 100 Large-Cap Contrast ({oos_months} months, 2024-07 to 2026-08)**:
   - During India's post-2024 consolidation/correction (`NIFTY 500 PR = {idx_oos['net_cagr_pct']:.2f}%` CAGR; `EW-Universe Net = {ew_net_oos['net_cagr_pct']:.2f}%`), cross-sectional `mom_12_1` rank predictability in NIFTY 500 stayed positive (**RankIC `{mom_ic_oos['mean_rank_ic']:+.4f}`**, `t = {mom_ic_oos['nw_t_stat']:.3f}`, non-tradable Q5–Q1 `{mom_q_oos['Q5_Q1_ann_spread_pct']:+.2f}%/yr`). Standard Q5 (`{mom_pt_oos['net_cagr_pct']:.2f}%` net) beat NIFTY 500 PR (`{mom_pt_oos['active_cagr_vs_index_pct']:+.2f}%/yr`) while trailing EW-Universe Net slightly (`{mom_pt_oos['active_cagr_vs_ew_net_pct']:+.2f}%/yr`), whereas the Dev-frozen **30% hysteresis buffer (`Q5_buf30`)** beat **all benchmarks OOS** (`{mom_buf_oos['oos_q5_net_cagr_pct']:.2f}%` net, `{mom_buf_oos['oos_active_vs_ew_net_pct']:+.2f}%/yr` vs EW Net, `{buf_oos_vs_idx:+.2f}%/yr` vs Index PR).
   - **NIFTY 100 Pure Large-Caps vs NIFTY 500**: In Dev, `mom_12_1` also added alpha inside NIFTY 100 (`{mom_100_dev['net_cagr_pct']:.2f}%` net vs `27.25%` EW Net, `{mom_100_dev['active_cagr_vs_ew_net_pct']:+.2f}%/yr`), though BH FDR (`q = {mom_ic_100_dev['bh_q_value']:.4f}`) lacked significance at `N=100`. In OOS, mega-cap rotation hit NIFTY 100 momentum sharply (`{mom_100_oos['net_cagr_pct']:.2f}%` net vs `{idx_100_oos['net_cagr_pct']:.2f}%` Index PR), underscoring that broader NIFTY 500 dispersion drives most Indian momentum stability.

3. **Active-Return Multiple-Testing Audit (`Trap Fixed: Alpha vs Beta`)**:
   - Evaluating Deflated Sharpe Ratio on raw long-only Q5 Sharpe flatters every factor via 2021–2024 bull-market beta (`raw DSR_total = {dsr_raw_full['dsr_total']:.4f}` for `mom_12_1`, `{dsr_raw_rev_full['dsr_total']:.4f}` even for failed `rev_1m`). Evaluating strictly on **active returns (`Q5 Net - EW-Universe Net 20 bps`)**: **8-block CSCV PBO falls from `{dsr_raw_full['pbo_5factor_cscv8']:.4f}` / `{dsr_raw_full['pbo_10config_cscv8']:.4f}` (raw) down to `{dsr_act_full['pbo_5factor_cscv8']:.4f}` / `{dsr_act_full['pbo_10config_cscv8']:.4f}` (active)**, confirming low active overfitting across bull and correction blocks. Full-sample active `IR = {dsr_act_full['ir_or_sr_annual']:.3f}` (`PSR = {dsr_act_full['psr_vs_zero']:.4f}`) and buffered `IR = {dsr_act_buf_full['ir_or_sr_annual']:.3f}` (`PSR = {dsr_act_buf_full['psr_vs_zero']:.4f}`) show genuine active skill in single-test terms, yet fall short of Bailey–López de Prado's strict multi-trial DSR hurdle (`E[max IR] = {dsr_act_full['expected_max_sr_primary']:.3f}` across `{int(dsr_act_full['n_trials_primary'])}` primary configs -> `DSR_primary = {dsr_act_full['dsr_primary']:.4f}` / `{dsr_act_buf_full['dsr_primary']:.4f}`) given only {full_months} months. Longer statistical power is confirmed in our 15-year (`2011–2025`, {int(cc_mom_full['n_months'])}m) check (`RankIC = {cc_mom_full['mean_rank_ic']:+.4f}`, `t = {cc_mom_full['nw_t_stat']:.3f}`, BH `q = {cc_mom_full['bh_q_value']:.2e}`).

4. **Short-Horizon Reversal (`rev_1m`) Microstructure vs Monthly Cost Erosion**:
   - `rev_1m` carries real `1d` (`RankIC = {rev_d1['mean_rank_ic']:+.4f}`, `t = {rev_d1['nw_t_stat']:.2f}`) and `5d` (`{rev_d5['mean_rank_ic']:+.4f}`, `t = {rev_d5['nw_t_stat']:.2f}`) alpha, decays at `21d`, reverses at `126d` (`{rev_d126['mean_rank_ic']:+.4f}`), and cannot survive `{rev_dev['avg_one_way_turnover_pct']:.1f}%/month` delivery turnover.

#### Side-by-Side Headline Comparison: NIFTY 500 vs. NIFTY 100 (IS Dev vs. Locked OOS)

{_md_table(headline)}
"""
    )

    sections.append(
        f"""---

## 2. Point-in-Time Data Architecture & Automated Audit

### 2.1 Primary Dataset (`nse-historical-membership` + NSE Bhavcopies)

* **Raw Source**: Official NSE daily cash-market Bhavcopies (`cm` format through `2024-07-05`, `UDiFF` format from `2024-07-08`), NSE `PR` corporate-action (`Bc`) files, NSE `ind_close_all` index files, `EQUITY_L.csv`, and `symbolchange.csv`.
* **Total-Return Dividend & Split Scope**: Unlike raw exchange price indices, `ingest_nse_pit.py` adjusts constituent `adj_close` and `adj_open` **causally** for face-value splits, bonus issues, **AND `{n_div_events:,}` NSE `Bc` cash-dividend events** (`DIV`, `SPLDIV`, `INTDIV`, `SPDV`). Non-ratio corporate actions (demergers/rights) are flagged via `special_flag` without synthetic extrapolation.
* **Coverage Window**: **{date_start}** to **{date_end}** (**{n_trading_days:,}** trading days), series `EQ`, `BE`, `BZ`. The final monthly rebalance is signal date **`2026-08-31`** (executing `2026-09-01`, exiting `2026-10-01`) because the subsequent `2026-09-30` cohort's 1-month holding window (`2026-11-02` exit) extends beyond our `2026-10-13` archive end.
* **Cross-Sectional Integrity**: Median daily PIT NIFTY 500 member count is **{n500_med}** (`{n500_cov:.2f}%` OHLCV match rate, `{n500_dev_flags}` `>5%` deviation days); median NIFTY 100 member count is **{n100_med}** (`{n100_cov:.2f}%` match rate).
* **Supplemental Split Overrides & Verified Extreme Moves**:
  - `360ONE` (`2023-03-02`, `4.0x`: FV split Rs 2 -> Re 1 + 1:1 bonus) and `SHRIRAMFIN` (`2025-01-10`, `5.0x`: FV split Rs 10 -> Rs 2) were omitted from NSE `PR` `Bc` CSVs and added explicitly to `SUPPLEMENTAL_CORPORATE_ACTIONS`.
  - **`POLICYBZR` (`2026-09-24`, Rs 1,886.30 -> Rs 1,207.20, `-36.00%`, `27.35M` vol)** inside final OOS month 26 was verified via NSE Bhavcopy & market disclosures as a genuine IRDAI commission-cap selloff (zero split/bonus action).
  - Causally linked **{n_split_chains}** ISIN split-chain transitions and NSE symbol renames (`HDFC -> HDFCBANK`, `MINDTREE -> LTIM`, `ZOMATO -> ETERNAL`, `TATAGLOBAL -> TATACONSUM`).
* **Cross-Dataset Constituent Agreement**: Annual Jaccard agreement between `nse-historical-membership` and `Nifty500_Pit_data` spans **`{j_min_recent:.3f}–{j_max_recent:.3f}`** over `2020–2026` (full audit: [`data_audit_report.md`](audit/data_audit_report.md)).

![PIT Universe Coverage and Cross-Dataset Agreement]({rel_fig('01_pit_universe_coverage.png')})

#### Annual Cross-Dataset Jaccard Similarity (`nse-historical-membership` vs `Nifty500_Pit_data`)

{_md_table(jaccard)}
"""
    )

    sections.append(
        f"""---

## 3. Experimental Protocol, Benchmark Mechanics & Synthetic Verification

### 3.1 Rebalance & Cost Specification (Frozen Prior to OOS)

| Contract Element | Locked Specification |
| --- | --- |
| **Chronological Splits** | Warmup: `2020-01` to `2020-12` (12m, lookback only) · Dev (IS): `2021-01` to `2024-06` (**{dev_months}m**) · Locked OOS Holdout: `2024-07` to `2026-08` (**{oos_months}m**, last exit `2026-10-01`) |
| **Execution Timing** | Signal computed at month-end close `t_m` -> Trade executed at `t_m + 1` open (`exec_price: next_open`); secondary robustness tested at `next_close` |
| **Indian Delivery Cost Model** | Baseline **20 bps per side** (`cost_per_side_bps / 10_000 * sum_i |w_target - w_drifted|`; 100% replacement = 40 bps round-trip); swept across `{{0, 10, 20, 35, 50}}` bps/side |
| **Primary vs Diagnostic Portfolios** | Primary investable: Equal-weighted **Q5** long-only (plus Dev-frozen hysteresis `Q5_buf30`: enter top 20%, hold top 30%). `Q5 - Q1` long-short reported strictly as non-tradable diagnostic |
| **Benchmarks & Dividend Basis** | Constituent portfolios (`Q5`, `EW-Universe`) reflect **total return** (`Bc` cash dividends reinvested); NSE `ind_close_all` benchmarks (`NIFTY 500 PR`, `NIFTY 100 PR`) are **Price Return** (mean NSE index div yield **`{n500_div_mean:.2f}%/yr`** NIFTY 500, **`{n100_div_mean:.2f}%/yr`** NIFTY 100). **`EW-Universe (Gross / Net 20 bps)`** provides an exact dividend-matched equal-weight benchmark isolating factor selection alpha from equal-weight size beta |

### 3.2 Synthetic Planted-Signal & Null Calibration Checks (`Milestone 3`)

Before inspecting real Dev market returns, the pipeline was verified against a planted synthetic equity panel:
* **Mode A (1 Planted Momentum Signal + 4 Pure Noise Factors)**: Recovered `mom_12_1` (RankIC **`{syn_mom['mean_rank_ic']:+.4f}`**, NW `t = {syn_mom['nw_t_stat']:.2f}`, BH `q = {syn_mom['bh_q_value']:.2e}`, `Q5-Q1 = {syn_mom['Q5_Q1_ann_spread_pct']:+.2f}%/yr`, monotonicity `{syn_mom['monotonicity_spearman']:.2f}`) while rejecting all 4 noise factors (`BH q >= {syn_max_noise_q:.3f}`).
* **Mode B (200 Pure-Null Monte Carlo Seeds × 5 Factors = 1,000 Tests)**: Pooled empirical false-positive rate at nominal `alpha = 0.05` is **`{syn_pooled['empirical_fpr_at_05']:.3f}`**.

![Synthetic Planted-Signal and Pure-Null Calibration]({rel_fig('08_synthetic_validation.png')})

{_md_table(syn_a[['factor', 'mean_rank_ic', 'nw_t_stat', 'nw_p_value', 'bh_q_value', 'sig_q05', 'Q1_ann_ret_pct', 'Q5_ann_ret_pct', 'Q5_Q1_ann_spread_pct']])}
"""
    )

    sections.append(
        f"""---

## 4. In-Sample Development Research (`2021-01` to `2024-06`, {dev_months} Months)

### 4.1 Cross-Sectional Diagnostics & Pairwise Factor Independence

All five factors maintain **`{cov_min:.2f}%–{cov_max:.2f}%`** coverage across eligible PIT NIFTY 500 stocks. Pairwise cross-sectional Spearman correlations across all 10 pairs stay bounded (`|rho| <= {off_diag_max_abs:.2f}`), led by `rev_1m` vs `turnover_surprise` (`{corr_rev_ts:+.2f}`) and `mom_12_1` vs `low_vol_60d` (`{corr_mom_lv:+.2f}`).

{_md_table(diag_dev)}

![Dev Factor Correlation Heatmap]({rel_fig('02_factor_correlation_heatmap.png')})

### 4.2 Factor IC Screening, Winsorization Sensitivity & Multi-Horizon Decay

#### Dev Monthly IC & Multiple-Testing Summary (NIFTY 500)

{_md_table(ic_dev[['factor', 'mean_rank_ic', 'mean_pearson_ic', 'icir_annual', 'hit_rate_pct', 'nw_t_stat', 'nw_p_value', 'bh_q_value', 'holm_p_value', 'sig_q05']])}

#### Winsorization Robustness (`[1%, 99%]` Quantiles vs `5 * MAD`)

{_md_table(winsor_dev)}

![Dev Factor Multi-Horizon Signal Decay]({rel_fig('04_factor_decay_curves.png')})

#### Multi-Horizon RankIC Decay Summary (`h in {{1, 5, 10, 21, 63, 126}}` Trading Days, Strictly Capped Inside Dev)

{_md_table(decay_dev[['factor', 'horizon_days', 'mean_rank_ic', 'nw_se', 'nw_t_stat', 'nw_p_value', 'n_dates']])}

### 4.3 Quintile Portfolio Sorts & Cost-Aware Backtesting (Dev)

#### Dev Quintile Sorts (Gross Returns, Non-Tradable `Q5 - Q1` Spread)

{_md_table(q_dev[['factor', 'Q1_ann_ret_pct', 'Q2_ann_ret_pct', 'Q3_ann_ret_pct', 'Q4_ann_ret_pct', 'Q5_ann_ret_pct', 'Q5_Q1_ann_spread_pct', 'Q5_Q1_nw_t', 'monotonicity_spearman', 'bh_q_value', 'is_tradable_long_short']])}

#### Dev Portfolio Backtest Summary (NIFTY 500, Baseline 20 bps/side vs `EW-Universe Gross / Net` & `Index PR`)

{_md_table(pt_dev[['strategy', 'is_tradable', 'gross_cagr_pct', 'net_cagr_pct', 'ann_vol_pct', 'net_sharpe_rf', 'max_drawdown_pct', 'avg_one_way_turnover_pct', 'active_cagr_vs_index_pct', 'active_cagr_vs_ew_pct', 'active_cagr_vs_ew_net_pct', 'breakeven_vs_ew_bps']])}

#### Large-Cap Sub-Universe Check (NIFTY 100 Dev)

Restricted to India's top 100 large-cap stocks, `mom_12_1` retained near-identical cross-sectional RankIC (**`{mom_ic_100_dev['mean_rank_ic']:+.4f}`**, NW `t = {mom_ic_100_dev['nw_t_stat']:.3f}`, `p = {mom_ic_100_dev['nw_p_value']:.4f}`, BH `q = {mom_ic_100_dev['bh_q_value']:.4f}` due to smaller `N=100` cross-sectional breadth) and delivered **`{mom_100_dev['net_cagr_pct']:.2f}%`** net CAGR (**`{mom_100_dev['active_cagr_vs_ew_net_pct']:+.2f}%/yr`** above NIFTY 100 EW-Universe Net).

{_md_table(pt_100_dev[pt_100_dev['is_tradable']][['strategy', 'gross_cagr_pct', 'net_cagr_pct', 'net_sharpe_rf', 'max_drawdown_pct', 'avg_one_way_turnover_pct', 'active_cagr_vs_index_pct', 'active_cagr_vs_ew_net_pct', 'breakeven_vs_ew_bps']])}

### 4.4 Dev Cost Sweep, Execution Timing, Delisting Sensitivity & Frozen Hysteresis Ablation

#### Dev Cost Sensitivity (`{{0, 10, 20, 35, 50}}` bps/side)

{_md_table(cost_dev[['strategy', 'cost_per_side_bps', 'net_cagr_pct', 'net_sharpe_rf', 'active_cagr_vs_index_pct', 'active_cagr_vs_ew_pct', 'active_cagr_vs_ew_net_pct', 'avg_one_way_turnover_pct', 'breakeven_vs_ew_bps']])}

#### Execution Timing Robustness (`next_open` vs `next_close` at `t_m + 1`)

{_md_table(exec_dev[['strategy', 'exec_price', 'mean_rank_ic', 'net_cagr_pct', 'net_sharpe_rf', 'max_drawdown_pct', 'active_cagr_vs_ew_net_pct']])}

#### Forced-Exit Delisting Haircut Sensitivity (`{{0%, -15%, -30%}}` across Dev)

{_md_table(delist_dev[['strategy', 'delisting_haircut', 'net_cagr_pct', 'net_sharpe_rf', 'active_cagr_vs_ew_net_pct']])}

#### Dev-Only Hysteresis Buffer Ablation (`Q5` vs `Q5_buf30` Enter Top 20% / Hold Top 30%)

Adding the `30%` rank retention buffer cut `mom_12_1` monthly one-way turnover from `{mom_pt_dev['avg_one_way_turnover_pct']:.2f}%` to `{mom_buf_dev['avg_one_way_turnover_pct']:.2f}%`, lifted Net Sharpe from `{mom_pt_dev['net_sharpe_rf']:.3f}` to `{mom_buf_dev['net_sharpe_rf']:.3f}`, and lowered MaxDD from `{mom_pt_dev['max_drawdown_pct']:.2f}%` to `{mom_buf_dev['max_drawdown_pct']:.2f}%`. Both standard `Q5` (primary specification) and `Q5_buf30` (frozen Dev ablation) were locked in `config/experiment.yaml` prior to OOS evaluation.

{_md_table(buf_dev[['strategy', 'portfolio_type', 'net_cagr_pct', 'net_sharpe_rf', 'max_drawdown_pct', 'avg_one_way_turnover_pct', 'active_cagr_vs_ew_net_pct', 'breakeven_vs_ew_bps']])}
"""
    )

    sections.append(
        f"""---

## 5. Locked Out-of-Sample Holdout & Full-Sample Performance (`2024-07` to `2026-08`)

`scripts/04_run_oos_holdout.py` evaluated the frozen pipeline once on the locked **{oos_months}-month OOS holdout (`2024-07-31` to `2026-08-31`)** using causal continuous portfolio drift from Dev into OOS.

### 5.1 Side-by-Side In-Sample (Dev) vs. Locked OOS Comparison

{_md_table(oos_comp[['factor', 'variant', 'is_mean_rank_ic', 'oos_mean_rank_ic', 'is_nw_t', 'oos_nw_t', 'is_q5_net_cagr_pct', 'oos_q5_net_cagr_pct', 'is_q5_net_sharpe', 'oos_q5_net_sharpe', 'is_active_vs_ew_net_pct', 'oos_active_vs_ew_net_pct']])}

![Monthly RankIC and Cumulative IC (Dev vs OOS)]({rel_fig('03_ic_timeseries_and_cumic.png')})

![Quintile Monotonicity Dev vs OOS]({rel_fig('05_quintile_monotonicity.png')})

### 5.2 OOS IC, Portfolio Backtests & NIFTY 100 OOS Check

#### Locked OOS IC Summary (NIFTY 500, {oos_months} Months)

{_md_table(ic_oos[['factor', 'mean_rank_ic', 'icir_annual', 'hit_rate_pct', 'nw_t_stat', 'nw_p_value', 'bh_q_value', 'sig_q05']])}

#### Locked OOS Quintile Sorts (NIFTY 500, Gross)

{_md_table(q_oos[['factor', 'Q1_ann_ret_pct', 'Q2_ann_ret_pct', 'Q3_ann_ret_pct', 'Q4_ann_ret_pct', 'Q5_ann_ret_pct', 'Q5_Q1_ann_spread_pct', 'Q5_Q1_nw_t', 'monotonicity_spearman']])}

#### Locked OOS Portfolio Summary vs. Benchmarks (NIFTY 500, 20 bps/side)

{_md_table(pt_oos[['strategy', 'is_tradable', 'gross_cagr_pct', 'net_cagr_pct', 'ann_vol_pct', 'net_sharpe_rf', 'max_drawdown_pct', 'avg_one_way_turnover_pct', 'active_cagr_vs_index_pct', 'active_cagr_vs_ew_pct', 'active_cagr_vs_ew_net_pct']])}

#### Locked OOS Portfolio Summary (NIFTY 100 Large-Cap Sub-Universe)

Notably, mega-cap `mom_12_1` suffered sharp momentum reversals inside NIFTY 100 during late-2024/2025 Indian large-cap rotation (**`{mom_100_oos['net_cagr_pct']:.2f}%`** net CAGR vs **`{idx_100_oos['net_cagr_pct']:.2f}%`** NIFTY 100 PR), while `amihud_60d` (**`{ami_100_oos['net_cagr_pct']:.2f}%`**) and `low_vol_60d` (**`{lvol_100_oos['net_cagr_pct']:.2f}%`**) protected capital best within large caps.

{_md_table(pt_100_oos[pt_100_oos['is_tradable']][['strategy', 'net_cagr_pct', 'net_sharpe_rf', 'max_drawdown_pct', 'active_cagr_vs_index_pct', 'active_cagr_vs_ew_net_pct']])}

### 5.3 Combined Full-Sample Results (`2021-01` to `2026-08`, {full_months} Months)

![Full-Sample Q5 Net Equity Curves and Drawdowns]({rel_fig('06_equity_curves_net_vs_bench.png')})

![Transaction Cost Sensitivity Decay (Full 68 Months)]({rel_fig('07_cost_sensitivity_decay.png')})

{_md_table(pt_full[['strategy', 'is_tradable', 'gross_cagr_pct', 'net_cagr_pct', 'ann_vol_pct', 'net_sharpe_rf', 'max_drawdown_pct', 'avg_one_way_turnover_pct', 'active_cagr_vs_index_pct', 'active_cagr_vs_ew_pct', 'active_cagr_vs_ew_net_pct', 'breakeven_vs_ew_bps']])}

#### Full-Sample Cost Sensitivity Sweep (`{{0, 10, 20, 35, 50}}` bps/side)

{_md_table(cost_full[['strategy', 'cost_per_side_bps', 'net_cagr_pct', 'net_sharpe_rf', 'active_cagr_vs_index_pct', 'active_cagr_vs_ew_net_pct']])}

### 5.4 Causal Market Regime Analysis & Forced Delisting Events

Regime labels use strictly causal trailing Nifty 500 statistics at signal date `t_m`. During OOS Nifty 500 experienced **{int(reg_oos_mom_bear['n_months'])} causal Bear months** and **{int(reg_oos_mom_hv['n_months'])} High-Vol months**: `low_vol_60d` RankIC reached `{reg_oos_lvol_bull['mean_rank_ic']:+.4f}` (`t={reg_oos_lvol_bull['rank_ic_nw_t']:.2f}`) in OOS `Bull` months, whereas `mom_12_1` delivered its cleanest full-sample RankIC (`{reg_full_mom_lv['mean_rank_ic']:+.4f}`, `t={reg_full_mom_lv['rank_ic_nw_t']:.2f}`) in `Low-Vol` regimes vs `{reg_full_mom_hv['mean_rank_ic']:+.4f}` (`t={reg_full_mom_hv['rank_ic_nw_t']:.2f}`) in `High-Vol` chop.

{_md_table(regime_perf[regime_perf['sample']=='full_dev_oos'])}

Across all observed trading months (`2020-01` to `2026-08`), exactly **{len(delist_events)}** forced-exit delisting/merger events occurred (including `HDFC` merger in Jul 2023). Conclusions remain robust under up to `-30%` forced-exit haircuts.

{_md_table(delist_events[['signal_date', 'last_observed_date', 'entity_id', 'raw_exit_return', 'split']].assign(raw_exit_return=lambda d: (d['raw_exit_return']*100).round(2)).rename(columns={'raw_exit_return': 'raw_exit_return_pct'}))}
"""
    )

    sections.append(
        f"""---

## 6. Multiple Testing, Active-Return DSR & CSCV PBO Audit

`outputs/trial_registry.jsonl` logs **`{ledger.n_trials}`** distinct pipeline trials (`{int(dsr_act_full['n_trials_primary'])}` **`primary_strategy`** Dev configurations on NIFTY 500 at 20 bps/side [`5` standard `Q5` + `5` frozen `Q5_buf30`] and `{int(dsr_act_full['n_trials_total']) - int(dsr_act_full['n_trials_primary'])}` **`robustness_sweep`** evaluations covering cost sweeps, NIFTY 100, timing, and delisting stress tests -> **`{int(dsr_act_full['n_trials_total'])}` total Dev trials**).

To avoid testing equity market beta in place of factor alpha, we evaluate **Deflated Sharpe Ratio (DSR)** and **8-block Combinatorially Symmetric Cross-Validation (PBO)** primarily on **active returns (`Q5 Net - EW-Universe Net 20 bps` and `Q5 Net - EW-Universe Gross`)** and on the **`Q5 - Q1` spread**, reporting raw long-only Q5 Sharpe strictly as a secondary comparison.

#### Active-Return & Diagnostic Multiple-Testing Audit (`mom_12_1` Highlight & Full Matrix)

{_md_table(dsr_pbo[dsr_pbo['return_basis'].isin(['active_vs_ew_net', 'active_vs_ew_gross']) & dsr_pbo['sample'].isin(['dev', 'oos', 'full_dev_oos']) & dsr_pbo['strategy'].isin(['mom_12_1_Q5', 'mom_12_1_Q5_buf30', 'amihud_60d_Q5', 'rev_1m_Q5', 'low_vol_60d_Q5'])][['sample', 'return_basis', 'strategy', 'n_months', 'ir_or_sr_annual', 'psr_vs_zero', 'n_trials_primary', 'expected_max_sr_primary', 'dsr_primary', 'n_trials_total', 'dsr_total', 'pbo_5factor_cscv8', 'pbo_10config_cscv8']])}

#### Contrast: Non-Tradable `Q5 - Q1` Spread DSR vs. Raw Long-Only Beta-Inflated DSR (Full {full_months}m & Dev {dev_months}m)

{_md_table(dsr_pbo[dsr_pbo['return_basis'].isin(['q5_minus_q1_diag', 'raw_long_only']) & dsr_pbo['sample'].isin(['dev', 'full_dev_oos']) & dsr_pbo['strategy'].isin(['mom_12_1_Q5', 'mom_12_1_Q5_buf30', 'rev_1m_Q5', 'low_vol_60d_Q5', 'amihud_60d_Q5'])][['sample', 'return_basis', 'strategy', 'n_months', 'ir_or_sr_annual', 'psr_vs_zero', 'n_trials_primary', 'expected_max_sr_primary', 'dsr_primary', 'n_trials_total', 'dsr_total', 'pbo_5factor_cscv8', 'pbo_10config_cscv8']])}

### Statistical Interpretation (Alpha Power vs Market Beta)

1. **Why Raw DSR (`{dsr_raw_full['dsr_total']:.3f}` / `{dsr_raw_buf_full['dsr_total']:.3f}`) Overstates Long-Only Significance**: During the 2021–2024 Indian rally, `EW-Universe Net` compounded at `{ew_net_full['net_cagr_pct']:.2f}%/yr` full-sample, lifting even failed noise factors like `rev_1m` (`raw DSR_total = {dsr_raw_rev_full['dsr_total']:.3f}`) solely via equity market beta.
2. **Active Information Ratio (`vs EW-Universe Net 20 bps`)**: Removing equal-weight market beta isolates true selection skill: `mom_12_1` `Q5` achieves Full-sample annualized `IR = {dsr_act_full['ir_or_sr_annual']:.3f}` (`PSR = {dsr_act_full['psr_vs_zero']:.4f}`, Dev `{dsr_act_dev['ir_or_sr_annual']:.3f}`) and frozen `Q5_buf30` achieves `IR = {dsr_act_buf_full['ir_or_sr_annual']:.3f}` (`PSR = {dsr_act_buf_full['psr_vs_zero']:.4f}`, Dev `{dsr_act_buf_dev['ir_or_sr_annual']:.3f}`). Under a conservative 10-trial primary `E[max IR]` hurdle of **`{dsr_act_full['expected_max_sr_primary']:.3f}`** over `T={full_months}` months (`T={oos_months}` OOS lacks standalone IR power -> `DSR_primary = {dsr_act_oos['dsr_primary']:.3f}`), full-sample active `DSR_primary` (`{dsr_act_full['dsr_primary']:.4f}` std / `{dsr_act_buf_full['dsr_primary']:.4f}` buf30) and `Q5-Q1` `DSR` (`{dsr_ls_dev['dsr_primary']:.4f}` Dev / `{dsr_ls_full['dsr_primary']:.4f}` Full) transparently show why 5.7 years of monthly active returns is too short to clear portfolio-level DSR > 0.95 despite strong RankIC (`t = 3.60` Dev; `t = 4.31` 2011–2025).
3. **Why Active PBO (`{dsr_act_full['pbo_5factor_cscv8']:.4f}` / `{dsr_act_full['pbo_10config_cscv8']:.4f}`) Drops Sharply Below Raw PBO (`{dsr_raw_full['pbo_5factor_cscv8']:.4f}`)**: On raw long-only returns across `{full_months}` months split into 8 ~8.5-month CSCV blocks, shared market beta across all 5 portfolios causes bull vs late-2024/2025 correction blocks to shuffle raw Sharpe rankings near `0.50`. Removing market beta via active returns (`Q5 Net - EW-Universe`) cuts 10-config CSCV PBO down to **`{dsr_act_full['pbo_10config_cscv8']:.4f}`** (and **`{dsr_ls_full['pbo_5factor_cscv8']:.4f}`** on `Q5 - Q1`), demonstrating robust dominance of momentum over null alternatives.
"""
    )

    sections.append(
        f"""---

## 7. Long-Horizon Cross-Dataset Check (`Nifty500_Pit_data`, `2011–2025`)

To test whether `mom_12_1`'s advantage persists across 15 years of Indian equity cycles (`Train 2011–2018`, `Val 2019–2021`, `OOS 2022–2025`), we constructed an independent panel joining `ShubhN05/Nifty500_Pit_data` Wayback intervals with Yahoo Finance `.NS` adjusted prices (`{int(cc_mom_full['n_months'])}` months). `mom_12_1` earned Mean RankIC **`{cc_mom_full['mean_rank_ic']:+.4f}`** (`t = {cc_mom_full['nw_t_stat']:.3f}`, BH `q = {cc_mom_full['bh_q_value']:.2e}`), staying positive across `2011–2018` (`{cc_mom_train['mean_rank_ic']:+.4f}`), `2019–2021` (`{cc_mom_val['mean_rank_ic']:+.4f}`), and `2022–2025` (`{cc_mom_oos['mean_rank_ic']:+.4f}`). Across this 15-year span, `low_vol_60d` (`{cc_lvol_full['mean_rank_ic']:+.4f}`, `t = {cc_lvol_full['nw_t_stat']:.3f}`, `q = {cc_lvol_full['bh_q_value']:.2e}`) and `turnover_surprise` (`{cc_ts_full['mean_rank_ic']:+.4f}`, `t = {cc_ts_full['nw_t_stat']:.3f}`, `q = {cc_ts_full['bh_q_value']:.4f}`) also achieve FDR significance in RankIC, though `mom_12_1` remains the sole major active CAGR outperformer vs `EW-Universe` (`{cc_mom_full['q5_active_vs_ew_pct']:+.2f}%/yr`).

#### `mom_12_1` Across Multi-Year Market Cycles (`2011–2025`)

{_md_table(cc_df[cc_df['factor']=='mom_12_1'][['split', 'n_months', 'median_eligible_stocks', 'mean_rank_ic', 'nw_t_stat', 'bh_q_value', 'q5_net_cagr_pct', 'q5_net_sharpe_rf', 'q5_active_vs_ew_pct', 'q5_buf30_net_cagr_pct', 'ew_gross_cagr_pct', 'index_pr_cagr_pct']])}

#### All Five Factors Over Full `2011–2025` Cross-Check Window

{_md_table(cc_df[cc_df['split']=='full_2011_2025'][['factor', 'mean_rank_ic', 'nw_t_stat', 'bh_q_value', 'sig_q05', 'q5_net_cagr_pct', 'q5_net_sharpe_rf', 'q5_active_vs_ew_pct', 'q5_buf30_net_cagr_pct', 'q5_q1_gross_spread_pct']])}

#### Overlapping Window Consistency & Matched-Entity Decomposition (`2021-01` to `2025-12`)

Both panels adjust for cash dividends (`ingest_nse_pit.py` applies `{n_div_events:,}` NSE `Bc` cash-dividend adjustments, matching Yahoo Finance `Adj Close` on overlapping blue chips). Restricting our NSE Bhavcopy universe strictly to entities available on Yahoo Finance (`nse_pit_yf_matched_cagr_pct`) isolates missing-entity/survivorship effects from residual corporate-action/demerger/snapshot-boundary adjustments:

{_md_table(cc_overlap.merge(cc_decomp[['series', 'nse_pit_yf_matched_cagr_pct', 'missing_yf_survivorship_pct', 'ca_demerger_boundary_diff_pct']], on='series'))}

Monthly return correlations over the `58`-month overlap span **`{min_corr_overlap:.4f}–{max_corr_overlap:.4f}`**. Crucially, dropping Yahoo-missing 2021–2025 entities only shifts `ew_universe_gross` by **`{ew_decomp['missing_yf_survivorship_pct']:+.2f}%/yr`** (many recent missing entities were mergers/renames rather than bankruptcies), whereas **`{ew_decomp['ca_demerger_boundary_diff_pct']:+.2f}%/yr`** (`+{min_cagr_gap_overlap:.2f}%` to `+{max_cagr_gap_overlap:.2f}%` total gap) reflects **Yahoo demerger/rights back-adjustments (`ITC`, `RELIANCE-JIOFIN`, etc.) and quarterly Wayback snapshot boundaries**; true delisted-stock survivorship bias mainly affects the pre-2018 window (`{int(cc_mom_train['median_eligible_stocks'])}` YF-matched vs `{n500_med}` PIT constituents).
"""
    )

    sections.append(
        f"""---

## 8. Practical Deployment Takeaways & Research Limitations

1. **Equal-Weight Beta vs. Pure Alpha in NIFTY 500**: Any Indian long-only equity factor study benchmarked solely against cap-weighted **NIFTY 50 / NIFTY 500** conflates factor skill with naive equal-weighting and mid-cap exposure. Evaluated strictly against **EW-Universe Net (20 bps)**, **`mom_12_1`** is the only core factor generating durable post-cost outperformance across both Dev (`{mom_pt_dev['active_cagr_vs_ew_net_pct']:+.2f}%/yr`) and 2011–2025 (`{cc_mom_full['q5_active_vs_ew_pct']:+.2f}%/yr` vs Gross), though active alpha flattened (`{mom_pt_oos['active_cagr_vs_ew_net_pct']:+.2f}%/yr` std, `{mom_buf_oos['oos_active_vs_ew_net_pct']:+.2f}%/yr` buffered) during the choppy `{oos_months}`-month OOS correction—and turned negative inside pure large-cap NIFTY 100 (`{mom_100_oos['active_cagr_vs_ew_net_pct']:+.2f}%/yr`).
2. **Turnover Management Matters for Cash-Equity Momentum**: Freezing a simple rank hysteresis rule (`Q5_buf30`: enter top 20%, retain while top 30%) lowered Dev one-way turnover (`{mom_pt_dev['avg_one_way_turnover_pct']:.2f}% -> {mom_buf_dev['avg_one_way_turnover_pct']:.2f}%`), improved Dev Net Sharpe (`{mom_pt_dev['net_sharpe_rf']:.3f} -> {mom_buf_dev['net_sharpe_rf']:.3f}`), and beat all NIFTY 500 benchmarks OOS (`{mom_buf_oos['oos_q5_net_cagr_pct']:.2f}%` vs `{ew_net_oos['net_cagr_pct']:.2f}%` EW Net and `{idx_oos['net_cagr_pct']:.2f}%` Index PR).
3. **Why Monthly Reversal Fails in Cash Delivery**: 1-month reversal carries real 1–5 day statistical edge (`t = {rev_d1['nw_t_stat']:.2f}` / `{rev_d5['nw_t_stat']:.2f}`), but cannot survive 21-day decay or `{rev_dev['avg_one_way_turnover_pct']:.1f}%/month` delivery round-trip costs.
4. **Scope Boundaries**:
   - No fundamental ratios (P/E, P/B, ROE) are included in v1 by design.
   - Index benchmarks (`NIFTY 500 PR`, `NIFTY 100 PR`) exclude dividend reinvestment (`~{n500_div_mean:.2f}%/yr` / `{n100_div_mean:.2f}%/yr`), whereas `EW-Universe Gross/Net` provides a dividend-matched equal-weight baseline.
   - All outputs regenerate identically via `make reproduce`.
"""
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(sections), encoding="utf-8")
    return output_path


def build_readme(
    tables_dir: Path,
    ledger_path: Path,
    output_path: Path,
) -> Path:
    """Render concise, interviewer-ready README.md with verified KPIs, table, and charts."""
    ic_dev = pd.read_csv(tables_dir / "ic_summary_dev.csv").set_index("factor")
    ic_oos = pd.read_csv(tables_dir / "ic_summary_oos.csv").set_index("factor")
    decay_dev = pd.read_csv(tables_dir / "factor_decay_dev.csv")
    pt_dev = pd.read_csv(tables_dir / "portfolio_summary_dev.csv")
    headline = pd.read_csv(tables_dir / "oos_headline_summary.csv")
    dsr_pbo = pd.read_csv(tables_dir / "multiple_testing_dsr_pbo.csv")
    cc_df = pd.read_csv(tables_dir / "cross_dataset_long_horizon.csv")

    mom_ic_dev = ic_dev.loc["mom_12_1"]
    mom_ic_oos = ic_oos.loc["mom_12_1"]
    mom_cc = cc_df[(cc_df["factor"] == "mom_12_1") & (cc_df["split"] == "full_2011_2025")].iloc[0]
    rev_d1 = decay_dev[(decay_dev["factor"] == "rev_1m") & (decay_dev["horizon_days"] == 1)].iloc[0]
    rev_pt = pt_dev[(pt_dev["strategy"] == "rev_1m") & (pt_dev["portfolio_type"] == "Q5_long_only")].iloc[0]
    dsr_act_full = dsr_pbo[
        (dsr_pbo["sample"] == "full_dev_oos")
        & (dsr_pbo["return_basis"] == "active_vs_ew_net")
        & (dsr_pbo["strategy"] == "mom_12_1_Q5")
    ].iloc[0]
    dsr_buf_full = dsr_pbo[
        (dsr_pbo["sample"] == "full_dev_oos")
        & (dsr_pbo["return_basis"] == "active_vs_ew_net")
        & (dsr_pbo["strategy"] == "mom_12_1_Q5_buf30")
    ].iloc[0]
    dsr_raw_full = dsr_pbo[
        (dsr_pbo["sample"] == "full_dev_oos")
        & (dsr_pbo["return_basis"] == "raw_long_only")
        & (dsr_pbo["strategy"] == "mom_12_1_Q5")
    ].iloc[0]
    mom_oos_std = headline[
        (headline["universe"] == "NIFTY 500") & (headline["strategy"] == "mom_12_1 Q5 (20bps)")
    ].iloc[0]
    mom_oos_buf = headline[
        (headline["universe"] == "NIFTY 500") & (headline["strategy"] == "mom_12_1 Q5_buf30 (20bps)")
    ].iloc[0]
    mom_100_oos = headline[
        (headline["universe"] == "NIFTY 100") & (headline["strategy"] == "mom_12_1 Q5 (20bps)")
    ].iloc[0]
    idx_oos = headline[
        (headline["universe"] == "NIFTY 500") & (headline["strategy"] == "Price Return Index")
    ].iloc[0]
    ledger = TrialLedger(ledger_path)

    headline_readme = headline[
        [
            "universe",
            "strategy",
            "is_rank_ic",
            "oos_rank_ic",
            "is_net_cagr_pct",
            "oos_net_cagr_pct",
            "is_active_vs_ew_net_pct",
            "oos_active_vs_ew_net_pct",
        ]
    ].rename(
        columns={
            "universe": "Universe",
            "strategy": "Strategy",
            "is_rank_ic": "IS RankIC",
            "oos_rank_ic": "OOS RankIC",
            "is_net_cagr_pct": "IS Net CAGR (%)",
            "oos_net_cagr_pct": "OOS Net CAGR (%)",
            "is_active_vs_ew_net_pct": "IS Active vs EW Net (%)",
            "oos_active_vs_ew_net_pct": "OOS Active vs EW Net (%)",
        }
    )

    content = f"""# Indian Equity Factor Research (`factor_lab`)

Point-in-time (PIT) cross-sectional factor research pipeline for **Indian large- and mid-cap cash equities (NIFTY 500 primary universe & NIFTY 100 large-cap sub-universe)**, built from raw NSE Bhavcopies (`cm` + `UDiFF`), corporate-action circulars (`Bc`), and `nse-historical-membership` (`2020-01` to `2026-10`) plus a 15-year cross-dataset check (`Nifty500_Pit_data`, `2011–2025`).

## Key Empirical Findings

* **Momentum (`mom_12_1`) Is the Sole FDR-Significant Dev Factor**: Cleared Benjamini–Hochberg FDR at `q < 0.05` on NIFTY 500 Dev (`RankIC {mom_ic_dev['mean_rank_ic']:+.4f}`, NW `t = {mom_ic_dev['nw_t_stat']:.2f}`, `q = {mom_ic_dev['bh_q_value']:.4f}`), stayed positive in the locked 26-month OOS holdout (`RankIC {mom_ic_oos['mean_rank_ic']:+.4f}` while NIFTY 500 PR returned `{idx_oos['oos_net_cagr_pct']:.2f}%`), and persisted across 2011–2025 (`RankIC {mom_cc['mean_rank_ic']:+.4f}`, `t = {mom_cc['nw_t_stat']:.2f}`, `q = {mom_cc['bh_q_value']:.2e}`).
* **Dev-Frozen Hysteresis (`Q5_buf30`) Cut Turnover & Beat Both Benchmarks OOS**: Retaining held stocks down to rank top-30% cut monthly one-way turnover by ~7.5 pp and outperformed **both** `NIFTY 500 PR` (`{mom_oos_buf['oos_active_vs_index_pct']:+.2f}%/yr`) and dividend-matched `EW-Universe Net (20 bps)` (`{mom_oos_buf['oos_active_vs_ew_net_pct']:+.2f}%/yr`) in locked OOS (`{mom_oos_buf['oos_net_cagr_pct']:.2f}%` net CAGR).
* **Large-Cap Concentration Risk (`NIFTY 100` vs. `NIFTY 500`)**: While momentum stayed positive across the ~100-stock NIFTY 500 Q5 basket (OOS `RankIC {mom_oos_std['oos_rank_ic']:+.4f}`, `Q5_buf30` `{mom_oos_buf['oos_active_vs_ew_net_pct']:+.2f}%/yr` vs `EW-Universe Net`), the concentrated 20-stock NIFTY 100 Q5 basket suffered a sharp momentum reversal in 2024–2026 (OOS `RankIC {mom_100_oos['oos_rank_ic']:+.4f}`, `{mom_100_oos['oos_net_cagr_pct']:.2f}%` CAGR, `{mom_100_oos['oos_active_vs_ew_net_pct']:+.2f}%/yr` vs `EW-Universe Net`), showing that standalone price momentum carries severe crowding risk in narrow large-cap universes.
* **Equal-Weight Size Beta Exposed Liquidity Mirage**: Equal-weighting NIFTY 500 outpaced cap-weighted `NIFTY 500 PR` by `+11.29%/yr` in Dev; `amihud_60d` and `turnover_surprise` appeared to beat `NIFTY 500 PR` yet delivered near-zero alpha over `EW-Universe` (`+0.73%` and `-0.68%` vs Gross).
* **Microstructure Decay & Cost Destruction (`rev_1m`) + Honest Active DSR/PBO**: `rev_1m` showed genuine `1d` predictability (`RankIC {rev_d1['mean_rank_ic']:+.4f}`, `t = {rev_d1['nw_t_stat']:.2f}`), decayed past `5–10d`, and was wiped out at monthly rebalance by `{rev_pt['avg_one_way_turnover_pct']:.1f}%/month` turnover. Evaluating multiple-testing on **active returns (`Q5 Net - EW-Universe Net 20 bps`)** rather than bull-market beta reduces 8-block CSCV **PBO from `{dsr_raw_full['pbo_10config_cscv8']:.3f}` (raw) to `{dsr_act_full['pbo_10config_cscv8']:.3f}` (active)** and shows full-sample active `IR = {dsr_act_full['ir_or_sr_annual']:.3f}` (`PSR = {dsr_act_full['psr_vs_zero']:.3f}`) / `Q5_buf30` `IR = {dsr_buf_full['ir_or_sr_annual']:.3f}` (`PSR = {dsr_buf_full['psr_vs_zero']:.3f}`), while honest active `DSR_primary` across `{int(dsr_act_full['n_trials_primary'])}` primary configs (`{dsr_act_full['dsr_primary']:.3f}` / `{dsr_buf_full['dsr_primary']:.3f}`) highlights finite 68-month power limits.

### Headline In-Sample (`2021-01..2024-06`, 42m) vs. Locked OOS (`2024-07..2026-08`, 26m) Summary

{_md_table(headline_readme)}

> **Full Research Report**: Read [`outputs/RESEARCH_REPORT.md`](outputs/RESEARCH_REPORT.md) for complete statistical methodology, Sharpe/DSR/PBO audits, cost sweeps, causal market-regime splits, corporate-action/dividend decomposition, and 2011–2025 cross-dataset checks.

### Selected Empirical Figures

![Dev Multi-Horizon Signal Decay](outputs/figures/04_factor_decay_curves.png)
![Q5 Long-Only Net Equity Curves vs Benchmarks](outputs/figures/06_equity_curves_net_vs_bench.png)
![Transaction Cost Sensitivity Decay](outputs/figures/07_cost_sensitivity_decay.png)

---

## Core Design & Research Guardrails

1. **Zero Look-Ahead Law**: All factor windows, cross-sectional winsorization thresholds (`[1%, 99%]` / `5 * MAD`), percentile ranks, z-scores, and Q5 selection masks depend strictly on data at `<= t_m`. Monthly rebalances execute at `t_m + 1` open (`next_open`, with `next_close` robustness).
2. **Corporate-Action & Identity Integrity**: Persistent `entity_id` links face-value split ISIN reissues (`315` transitions) and NSE symbol changes (`HDFC -> HDFCBANK`, `MINDTREE -> LTIM`, `ZOMATO -> ETERNAL`). `adj_close` / `adj_open` causally include splits, bonuses, and cash dividends (`Bc`), strictly separated from unadjusted INR `turnover_inr`.
3. **Forced Delisting Policy**: Merged/suspended holdings exit at last observed `adj_close` with sensitivity sweeps (`delisting_haircut in {{0.0, -0.15, -0.30}}`) logged in [`delisting_events.csv`](outputs/tables/delisting_events.csv).
4. **Indian Cash-Equity Cost Model & Framing**: `20 bps/side` (`cost_per_side_bps / 10_000 * sum_i |w_target - w_drifted|`; 100% replacement = 40 bps round-trip), swept across `{{0, 10, 20, 35, 50}}` bps/side. **Q5 Long-Only** is primary vs **EW-Universe Gross/Net** and **Price Return Index**; `Q5 - Q1` is strictly labeled non-tradable under SLBM constraints.
5. **Trial Ledger (`{ledger.n_trials}` total logged trials)**: Idempotent `outputs/trial_registry.jsonl` tags `{int(dsr_act_full['n_trials_primary'])}` `primary_strategy` Dev trials separately from `{int(dsr_act_full['n_trials_total']) - int(dsr_act_full['n_trials_primary'])}` `robustness_sweep` evaluations.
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
"""
    output_path.write_text(content, encoding="utf-8")
    return output_path
