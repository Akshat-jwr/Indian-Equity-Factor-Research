"""Milestone 6: Cross-dataset long-horizon check on ShubhN05/Nifty500_Pit_data (2011-2025)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from factor_lab.config import REPO_ROOT, load_experiment_config, load_factors_config
from factor_lab.data.entity_resolver import extract_observed_symbol_renames, load_symbol_renames
from factor_lab.data.ingest_nifty500 import (
    build_long_horizon_nifty500_panel,
    build_nifty500_pit_intervals,
)
from factor_lab.data.panel_builder import (
    build_daily_grids,
    build_rebalance_calendar,
    compute_benchmark_monthly_returns,
    compute_monthly_forward_returns,
)
from factor_lab.evaluation.pipeline import (
    delist_map_from_events,
    run_backtest_suite,
    run_factor_battery,
)
from factor_lab.factors import CORE_FACTOR_NAMES, get_factor
from factor_lab.reporting.trial_ledger import TrialLedger


def _load_or_fetch_index_benchmark(cache_dir, start_date: str, end_date: str) -> pd.DataFrame:
    cache_path = cache_dir / "nifty500_index_yf.parquet"
    if cache_path.exists() and cache_path.stat().st_size > 500:
        return pd.read_parquet(cache_path)

    for ticker, idx_name in [("^CRSLDX", "Nifty 500"), ("^NSEI", "Nifty 50")]:
        try:
            hist = yf.Ticker(ticker).history(start=start_date, end=end_date, auto_adjust=False)
            if hist is not None and not hist.empty and len(hist) > 200:
                hist = hist.reset_index()
                date_col = "Date" if "Date" in hist.columns else hist.columns[0]
                out = pd.DataFrame(
                    {
                        "date": pd.to_datetime(hist[date_col]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]"),
                        "index_name": idx_name,
                        "open": pd.to_numeric(hist["Open"], errors="coerce"),
                        "close": pd.to_numeric(hist["Close"], errors="coerce"),
                    }
                )
                out = out[out["close"].gt(0)].dropna(subset=["date", "close"]).reset_index(drop=True)
                out["open"] = out["open"].where(out["open"].gt(0), out["close"])
                out.to_parquet(cache_path, index=False)
                return out
        except Exception:
            continue
    return pd.DataFrame(columns=["date", "index_name", "open", "close"])


def _assign_cross_check_splits(cal: pd.DataFrame, cc_splits: dict[str, str]) -> pd.DataFrame:
    cal = cal.copy()
    t_s, t_e = pd.Timestamp(cc_splits["train_start"]), pd.Timestamp(cc_splits["train_end"])
    v_s, v_e = pd.Timestamp(cc_splits["val_start"]), pd.Timestamp(cc_splits["val_end"])
    o_s, o_e = pd.Timestamp(cc_splits["oos_start"]), pd.Timestamp(cc_splits["oos_end"])
    labels = []
    for dt in cal["signal_date"]:
        ts = pd.Timestamp(dt)
        if t_s <= ts <= t_e:
            labels.append("train_2011_2018")
        elif v_s <= ts <= v_e:
            labels.append("val_2019_2021")
        elif o_s <= ts <= o_e:
            labels.append("oos_2022_2025")
        else:
            labels.append("warmup")
    cal["split"] = labels
    return cal


def main() -> None:
    cfg = load_experiment_config()
    fcfg = load_factors_config()
    raw_dir = REPO_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    references_dir = REPO_ROOT / cfg["paths"]["references_dir"]
    tables_dir = REPO_ROOT / cfg["paths"]["outputs_dir"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    ledger = TrialLedger(REPO_ROOT / cfg["paths"]["trial_registry"])

    frozen = cfg["frozen_decisions"]
    winsor_q = tuple(frozen["winsorize_quantiles"])
    min_assets = int(fcfg["preprocessing"]["min_eligible_cross_section"])
    baseline_bps = float(frozen["cost_per_side_bps"])
    rf_ann = float(cfg["metrics"]["risk_free_rate_annual"])
    buffer_pct = float(frozen["buffer_hold_pct"])
    cc_dir = raw_dir / "nifty500_pit"

    membership_csv = (
        references_dir / "nse-historical-membership" / "index_history" / "data" / "index_membership_history.csv"
    )
    current_500_csv = (
        references_dir / "nse-historical-membership" / "index_history" / "data" / "current_snapshot" / "nifty_500.csv"
    )
    manual_renames = (
        references_dir
        / "nse-historical-membership"
        / "index_history"
        / "data"
        / "manual_overrides"
        / "symbol_renames.json"
    )

    pit_panel = pd.read_parquet(processed_dir / "pit_panel.parquet", columns=["entity_id", "symbol", "date"])
    observed_renames = extract_observed_symbol_renames(pit_panel)
    canonical_map, _ = load_symbol_renames(
        raw_dir / "nse" / "symbolchange.csv",
        manual_renames,
        observed_renames=observed_renames,
    )

    print("[Cross-Check] Loading Nifty500_Pit_data intervals & downloading/loading 2010-2025 OHLCV...")
    intervals = build_nifty500_pit_intervals(
        cache_dir=cc_dir,
        nse_membership_csv=membership_csv,
        current_snapshot_csv=current_500_csv,
    )
    lh_panel = build_long_horizon_nifty500_panel(
        cache_dir=cc_dir,
        intervals_df=intervals,
        canonical_map=canonical_map,
        start_date="2010-01-01",
        end_date="2025-12-31",
        max_workers=8,
    )
    lh_panel["date"] = pd.to_datetime(lh_panel["date"]).dt.normalize().astype("datetime64[ns]")
    print(
        f"  Long-horizon panel: {len(lh_panel):,} rows, {lh_panel['entity_id'].nunique()} entities, "
        f"{lh_panel['date'].min().date()} to {lh_panel['date'].max().date()}"
    )

    grids = build_daily_grids(lh_panel)
    cal = build_rebalance_calendar(grids.dates)
    cal = _assign_cross_check_splits(cal, cfg["cross_check_splits"])

    bench_yf = _load_or_fetch_index_benchmark(cc_dir, "2010-01-01", "2025-12-31")
    bench_name = str(bench_yf["index_name"].iloc[0]) if not bench_yf.empty else "Nifty 500"

    sig_dates_all = pd.DatetimeIndex(cal["signal_date"])
    raw_factors_all = {
        name: get_factor(name).compute_wide(grids).reindex(sig_dates_all)
        for name in CORE_FACTOR_NAMES
    }

    # Evaluate across Train (2011-2018), Val (2019-2021), OOS (2022-2025), and Full 2011-2025
    cal_eval = cal[cal["split"] != "warmup"].copy().reset_index(drop=True)
    eval_dates = pd.DatetimeIndex(cal_eval["signal_date"])
    elig_eval = grids.universe_mask("nifty500").reindex(eval_dates).fillna(False)
    fwd_eval, delist_eval = compute_monthly_forward_returns(
        grids, cal_eval, exec_price="next_open", delisting_haircut=0.0
    )
    bench_eval = (
        compute_benchmark_monthly_returns(bench_yf, cal_eval, index_name=bench_name, exec_price="next_open")
        if not bench_yf.empty
        else pd.Series(np.nan, index=eval_dates)
    )
    dmap_eval = delist_map_from_events(delist_eval)
    raw_eval = {k: v.reindex(eval_dates).where(elig_eval) for k, v in raw_factors_all.items()}

    bt_full = run_backtest_suite(
        raw_eval,
        elig_eval,
        fwd_eval,
        bench_eval,
        dmap_eval,
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe="nifty500_yf_cross_check",
        benchmark_label=f"{bench_name} PR (YF)",
        exec_price="next_open",
        delisting_haircut=0.0,
        eval_slice=None,
        ledger=ledger,
        stage="cross_check",
        dataset_tag="nifty500_pit_2011_2025",
        include_long_short=True,
    )
    bt_full_buf = run_backtest_suite(
        raw_eval,
        elig_eval,
        fwd_eval,
        bench_eval,
        dmap_eval,
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        buffer_hold_pct=buffer_pct,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe="nifty500_yf_cross_check",
        benchmark_label=f"{bench_name} PR (YF)",
        exec_price="next_open",
        delisting_haircut=0.0,
        eval_slice=None,
        ledger=None,
        include_long_short=False,
    )

    summary_rows = []
    split_specs = [
        ("train_2011_2018", cal_eval[cal_eval["split"] == "train_2011_2018"]),
        ("val_2019_2021", cal_eval[cal_eval["split"] == "val_2019_2021"]),
        ("oos_2022_2025", cal_eval[cal_eval["split"] == "oos_2022_2025"]),
        ("full_2011_2025", cal_eval),
    ]
    for sp_name, sp_cal in split_specs:
        sp_dates = pd.DatetimeIndex(sp_cal["signal_date"])
        sp_elig = elig_eval.reindex(sp_dates)
        sp_raw = {k: v.reindex(sp_dates) for k, v in raw_eval.items()}
        sp_fwd = fwd_eval.reindex(sp_dates)

        _, _, ic_df, _, _, q_df, _ = run_factor_battery(
            sp_raw, sp_elig, sp_fwd, min_assets=min_assets, winsor_quantiles=winsor_q
        )
        ic_idx = ic_df.set_index("factor")
        q_idx = q_df.set_index("factor")

        bt_sp = run_backtest_suite(
            raw_eval,
            elig_eval,
            fwd_eval,
            bench_eval,
            dmap_eval,
            costs_bps_list=[baseline_bps],
            baseline_bps=baseline_bps,
            min_assets=min_assets,
            winsor_quantiles=winsor_q,
            risk_free_rate_annual=rf_ann,
            universe="nifty500_yf_cross_check",
            benchmark_label=f"{bench_name} PR (YF)",
            exec_price="next_open",
            delisting_haircut=0.0,
            eval_slice=sp_dates,
            ledger=None,
            include_long_short=True,
        )
        pt_sp = bt_sp["portfolio_summary"]
        ew_row = pt_sp[pt_sp["strategy"] == "EW-Universe (Gross)"].iloc[0]
        idx_row = pt_sp[pt_sp["portfolio_type"] == "benchmark_index_pr"].iloc[0]

        bt_sp_buf = run_backtest_suite(
            raw_eval,
            elig_eval,
            fwd_eval,
            bench_eval,
            dmap_eval,
            costs_bps_list=[baseline_bps],
            baseline_bps=baseline_bps,
            min_assets=min_assets,
            buffer_hold_pct=buffer_pct,
            winsor_quantiles=winsor_q,
            risk_free_rate_annual=rf_ann,
            universe="nifty500_yf_cross_check",
            benchmark_label=f"{bench_name} PR (YF)",
            exec_price="next_open",
            delisting_haircut=0.0,
            eval_slice=sp_dates,
            ledger=None,
            include_long_short=False,
        )
        pt_sp_buf = bt_sp_buf["portfolio_summary"]

        median_n = float(sp_elig.sum(axis=1).median())
        for factor in CORE_FACTOR_NAMES:
            q5_r = pt_sp[(pt_sp["strategy"] == factor) & (pt_sp["portfolio_type"] == "Q5_long_only")].iloc[0]
            q5_b = pt_sp_buf[(pt_sp_buf["strategy"] == factor) & (pt_sp_buf["portfolio_type"] == "Q5_buf30")].iloc[0]
            summary_rows.append(
                {
                    "split": sp_name,
                    "n_months": int(len(sp_dates)),
                    "median_eligible_stocks": int(round(median_n)),
                    "factor": factor,
                    "mean_rank_ic": ic_idx.loc[factor, "mean_rank_ic"],
                    "nw_t_stat": ic_idx.loc[factor, "nw_t_stat"],
                    "bh_q_value": ic_idx.loc[factor, "bh_q_value"],
                    "sig_q05": bool(ic_idx.loc[factor, "sig_q05"]),
                    "q5_net_cagr_pct": q5_r["net_cagr_pct"],
                    "q5_net_sharpe_rf": q5_r["net_sharpe_rf"],
                    "q5_max_dd_pct": q5_r["max_drawdown_pct"],
                    "q5_active_vs_ew_pct": q5_r["active_cagr_vs_ew_pct"],
                    "q5_buf30_net_cagr_pct": q5_b["net_cagr_pct"],
                    "q5_buf30_net_sharpe_rf": q5_b["net_sharpe_rf"],
                    "q5_q1_gross_spread_pct": q_idx.loc[factor, "Q5_Q1_ann_spread_pct"],
                    "ew_gross_cagr_pct": ew_row["gross_cagr_pct"],
                    "index_pr_cagr_pct": idx_row["net_cagr_pct"],
                    "survivorship_caveat": "yfinance_lacks_delisted_legacy_tickers_pre2018",
                }
            )

    cc_df = pd.DataFrame(summary_rows)
    cc_df.to_csv(tables_dir / "cross_dataset_long_horizon.csv", index=False)

    # Save full long-horizon monthly portfolio returns for appendix / diagnostics
    lh_ret_df = pd.DataFrame(index=eval_dates)
    lh_ret_df.index.name = "signal_date"
    lh_ret_df["split"] = cal_eval.set_index("signal_date")["split"]
    for factor in CORE_FACTOR_NAMES:
        lh_ret_df[f"{factor}_q5_net"] = bt_full["q5_monthly"][factor]["net_return"]
    lh_ret_df["mom_12_1_q5_buf30_net"] = bt_full_buf["q5_monthly"]["mom_12_1"]["net_return"]
    lh_ret_df["ew_universe_gross"] = bt_full["ew_gross_monthly"]["net_return"]
    lh_ret_df["index_pr_benchmark"] = bt_full["benchmark_monthly"]
    lh_ret_df.to_csv(tables_dir / "cross_dataset_returns_full.csv", index_label="signal_date")

    # Compare overlapping window 2021-01 to 2025-12 between NSE-PIT and Nifty500_Pit_data (YF)
    nse_rets = pd.read_csv(tables_dir / "portfolio_returns_full.csv", parse_dates=["signal_date"]).set_index("signal_date")
    overlap_dates = nse_rets.index.intersection(lh_ret_df.index)
    overlap_rows = []
    for col in ["mom_12_1_q5_net", "rev_1m_q5_net", "low_vol_60d_q5_net", "amihud_60d_q5_net", "turnover_surprise_q5_net", "ew_universe_gross"]:
        s1 = nse_rets.loc[overlap_dates, col].dropna()
        s2 = lh_ret_df.loc[overlap_dates, col].dropna()
        common = s1.index.intersection(s2.index)
        corr = float(s1.loc[common].corr(s2.loc[common]))
        c1 = ((1.0 + s1.loc[common]).prod() ** (12.0 / len(common)) - 1.0) * 100.0
        c2 = ((1.0 + s2.loc[common]).prod() ** (12.0 / len(common)) - 1.0) * 100.0
        overlap_rows.append(
            {
                "series": col,
                "n_overlap_months": int(len(common)),
                "monthly_return_corr": round(corr, 4),
                "nse_pit_cagr_pct": round(c1, 2),
                "nifty500_yf_cagr_pct": round(c2, 2),
                "cagr_diff_pct": round(c2 - c1, 2),
            }
        )
    overlap_df = pd.DataFrame(overlap_rows)
    overlap_df.to_csv(tables_dir / "cross_dataset_overlap_2021_2025.csv", index=False)

    # Matched-entity decomposition (2021-2025): isolate missing-YF entities vs CA/membership diffs
    from factor_lab.evaluation.pipeline import compute_split_forward_data, load_research_context

    ctx_nse = load_research_context(processed_dir)
    cal_nse_ov = ctx_nse.cal[
        ctx_nse.cal["split"].isin(["dev", "oos"])
        & (ctx_nse.cal["signal_date"] <= overlap_dates.max())
    ].copy().reset_index(drop=True)
    ov_idx = pd.DatetimeIndex(overlap_dates)
    d_nse_ov = compute_split_forward_data(
        ctx_nse, cal_nse_ov, universe="nifty500", benchmark_index="Nifty 500", exec_price="next_open", delisting_haircut=0.0
    )
    yf_entities = set(lh_panel["entity_id"].astype(str).unique())
    matched_cols = d_nse_ov["eligible_mask"].columns.isin(yf_entities)
    matched_mask = d_nse_ov["eligible_mask"].copy()
    matched_mask.loc[:, ~matched_cols] = False

    bt_nse_full_ov = run_backtest_suite(
        d_nse_ov["raw_factors"],
        d_nse_ov["eligible_mask"],
        d_nse_ov["forward_returns"],
        d_nse_ov["benchmark_returns"],
        d_nse_ov["delist_map"],
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe="nifty500_overlap",
        benchmark_label="Nifty 500 PR",
        eval_slice=ov_idx,
        ledger=None,
        include_long_short=False,
    )
    bt_nse_matched_ov = run_backtest_suite(
        {k: v.where(matched_mask) for k, v in d_nse_ov["raw_factors"].items()},
        matched_mask,
        d_nse_ov["forward_returns"],
        d_nse_ov["benchmark_returns"],
        d_nse_ov["delist_map"],
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe="nifty500_overlap_yf_matched",
        benchmark_label="Nifty 500 PR",
        eval_slice=ov_idx,
        ledger=None,
        include_long_short=False,
    )

    decomp_rows = []
    for key, col in [
        ("mom_12_1", "mom_12_1_q5_net"),
        ("rev_1m", "rev_1m_q5_net"),
        ("low_vol_60d", "low_vol_60d_q5_net"),
        ("amihud_60d", "amihud_60d_q5_net"),
        ("turnover_surprise", "turnover_surprise_q5_net"),
        ("ew_universe_gross", "ew_universe_gross"),
    ]:
        if key == "ew_universe_gross":
            s_full = bt_nse_full_ov["ew_gross_monthly"]["net_return"].loc[ov_idx]
            s_match = bt_nse_matched_ov["ew_gross_monthly"]["net_return"].loc[ov_idx]
        else:
            s_full = bt_nse_full_ov["q5_monthly"][key]["net_return"].loc[ov_idx]
            s_match = bt_nse_matched_ov["q5_monthly"][key]["net_return"].loc[ov_idx]
        s_yf = lh_ret_df.loc[ov_idx, col]
        c_full = ((1.0 + s_full).prod() ** (12.0 / len(ov_idx)) - 1.0) * 100.0
        c_match = ((1.0 + s_match).prod() ** (12.0 / len(ov_idx)) - 1.0) * 100.0
        c_yf = ((1.0 + s_yf).prod() ** (12.0 / len(ov_idx)) - 1.0) * 100.0
        decomp_rows.append(
            {
                "series": col,
                "n_months": int(len(ov_idx)),
                "nse_pit_full_cagr_pct": round(c_full, 2),
                "nse_pit_yf_matched_cagr_pct": round(c_match, 2),
                "nifty500_yf_cagr_pct": round(c_yf, 2),
                "missing_yf_survivorship_pct": round(c_match - c_full, 2),
                "ca_demerger_boundary_diff_pct": round(c_yf - c_match, 2),
                "total_gap_pct": round(c_yf - c_full, 2),
            }
        )
    decomp_df = pd.DataFrame(decomp_rows)
    decomp_df.to_csv(tables_dir / "cross_dataset_decomposition_2021_2025.csv", index=False)

    print("\n=== Cross-Dataset Long-Horizon Summary (Nifty500_Pit_data 2011-2025) ===")
    print(
        cc_df[cc_df["factor"] == "mom_12_1"][
            [
                "split",
                "n_months",
                "median_eligible_stocks",
                "mean_rank_ic",
                "nw_t_stat",
                "bh_q_value",
                "q5_net_cagr_pct",
                "q5_net_sharpe_rf",
                "ew_gross_cagr_pct",
                "index_pr_cagr_pct",
            ]
        ].to_string(index=False)
    )
    print("\n=== Cross-Dataset All Factors (Full 2011-2025) ===")
    print(
        cc_df[cc_df["split"] == "full_2011_2025"][
            [
                "factor",
                "mean_rank_ic",
                "nw_t_stat",
                "bh_q_value",
                "sig_q05",
                "q5_net_cagr_pct",
                "q5_net_sharpe_rf",
                "q5_active_vs_ew_pct",
                "q5_q1_gross_spread_pct",
            ]
        ].to_string(index=False)
    )
    print("\n=== NSE PIT vs Nifty500_Pit_data (YF) Overlap Audit (2021-2025) ===")
    print(overlap_df.to_string(index=False))
    print("\n=== 2021-2025 Matched-Entity Attribution (Missing YF Entities vs CA/Boundary) ===")
    print(decomp_df.to_string(index=False))


if __name__ == "__main__":
    main()
