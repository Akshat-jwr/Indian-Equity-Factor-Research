"""Milestone 6: Single locked Out-of-Sample holdout, DSR/BH/PBO validation, and regime analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from factor_lab.backtest.portfolio import build_q5_target_weights, run_long_only_backtest
from factor_lab.config import REPO_ROOT, load_experiment_config, load_factors_config
from factor_lab.evaluation.inference import (
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
)
from factor_lab.evaluation.pipeline import (
    compute_split_forward_data,
    load_research_context,
    run_backtest_suite,
    run_factor_battery,
)
from factor_lab.evaluation.regimes import build_causal_regime_labels, summarize_by_regime
from factor_lab.factors import CORE_FACTOR_NAMES
from factor_lab.factors.preprocess import preprocess_cross_section
from factor_lab.reporting.trial_ledger import TrialLedger


def main() -> None:
    cfg = load_experiment_config()
    fcfg = load_factors_config()
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    tables_dir = REPO_ROOT / cfg["paths"]["outputs_dir"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    ledger = TrialLedger(REPO_ROOT / cfg["paths"]["trial_registry"])

    frozen = cfg["frozen_decisions"]
    winsor_q = tuple(frozen["winsorize_quantiles"])
    min_assets = int(fcfg["preprocessing"]["min_eligible_cross_section"])
    baseline_bps = float(frozen["cost_per_side_bps"])
    sweep_bps = [float(x) for x in cfg["costs"]["sweep_bps_per_side"]]
    haircuts = [float(x) for x in cfg["delisting"]["haircut_sensitivity"]]
    rf_ann = float(cfg["metrics"]["risk_free_rate_annual"])
    buffer_pct = float(frozen["buffer_hold_pct"])
    pbo_blocks = int(cfg["inference"]["pbo_n_blocks"])
    primary_uni = str(cfg["primary_universe"])
    sub_uni = str(cfg["sub_universes"][0])
    bench_primary = str(cfg["benchmark_index"])
    bench_sub = str(cfg["sub_benchmark_index"])

    print("[Milestone 6] Loading frozen research context for single OOS evaluation...")
    ctx = load_research_context(processed_dir)
    cal_dev_oos = ctx.cal[ctx.cal["split"].isin(["dev", "oos"])].copy().reset_index(drop=True)
    oos_cal = ctx.cal[ctx.cal["split"] == "oos"].copy().reset_index(drop=True)
    dev_sig_dates = pd.DatetimeIndex(ctx.cal.loc[ctx.cal["split"] == "dev", "signal_date"])
    oos_sig_dates = pd.DatetimeIndex(oos_cal["signal_date"])
    print(
        f"  Locked OOS window: {oos_sig_dates.min().date()} to "
        f"{oos_sig_dates.max().date()} ({len(oos_sig_dates)} rebalances)"
    )

    # 1. NIFTY 500 continuous causal Dev+OOS data & OOS-only factor battery
    d500_all = compute_split_forward_data(
        ctx,
        ctx.cal,
        universe=primary_uni,
        benchmark_index=bench_primary,
        exec_price="next_open",
        delisting_haircut=0.0,
    )
    d500_dev_oos = compute_split_forward_data(
        ctx,
        cal_dev_oos,
        universe=primary_uni,
        benchmark_index=bench_primary,
        exec_price="next_open",
        delisting_haircut=0.0,
    )
    d500_oos = compute_split_forward_data(
        ctx,
        oos_cal,
        universe=primary_uni,
        benchmark_index=bench_primary,
        exec_price="next_open",
        delisting_haircut=0.0,
    )

    # Save full delisting events across warmup+dev+oos
    d500_all["delist_df"].to_csv(tables_dir / "delisting_events.csv", index=False)

    # OOS-only factor IC & quintile evaluation
    _, _, ic_oos, _, _, q_oos, _ = run_factor_battery(
        d500_oos["raw_factors"],
        d500_oos["eligible_mask"],
        d500_oos["forward_returns"],
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
    )

    # Full Dev+OOS factor IC & quintile evaluation (68 months)
    _, _, ic_full, rank_ic_full, _, q_full, pearson_ic_full = run_factor_battery(
        d500_dev_oos["raw_factors"],
        d500_dev_oos["eligible_mask"],
        d500_dev_oos["forward_returns"],
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
    )

    # OOS portfolio backtest (causal portfolio drift across Dev -> OOS, sliced to OOS!)
    bt_oos = run_backtest_suite(
        d500_dev_oos["raw_factors"],
        d500_dev_oos["eligible_mask"],
        d500_dev_oos["forward_returns"],
        d500_dev_oos["benchmark_returns"],
        d500_dev_oos["delist_map"],
        costs_bps_list=sweep_bps,
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe=primary_uni,
        benchmark_label=f"{bench_primary} PR",
        exec_price="next_open",
        delisting_haircut=0.0,
        eval_slice=oos_sig_dates,
        ledger=ledger,
        stage="oos_holdout",
        dataset_tag="nse_pit_oos",
        include_long_short=True,
    )

    # Frozen Dev-ablation hysteresis buffer (30%) evaluated once on OOS
    bt_oos_buf = run_backtest_suite(
        d500_dev_oos["raw_factors"],
        d500_dev_oos["eligible_mask"],
        d500_dev_oos["forward_returns"],
        d500_dev_oos["benchmark_returns"],
        d500_dev_oos["delist_map"],
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        buffer_hold_pct=buffer_pct,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe=primary_uni,
        benchmark_label=f"{bench_primary} PR",
        exec_price="next_open",
        delisting_haircut=0.0,
        eval_slice=oos_sig_dates,
        ledger=ledger,
        stage="oos_holdout",
        dataset_tag="nse_pit_oos",
        include_long_short=False,
    )

    # Full Dev+OOS backtest (68 months)
    bt_full = run_backtest_suite(
        d500_dev_oos["raw_factors"],
        d500_dev_oos["eligible_mask"],
        d500_dev_oos["forward_returns"],
        d500_dev_oos["benchmark_returns"],
        d500_dev_oos["delist_map"],
        costs_bps_list=sweep_bps,
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe=primary_uni,
        benchmark_label=f"{bench_primary} PR",
        exec_price="next_open",
        delisting_haircut=0.0,
        eval_slice=None,
        ledger=None,
        include_long_short=True,
    )
    bt_full_buf = run_backtest_suite(
        d500_dev_oos["raw_factors"],
        d500_dev_oos["eligible_mask"],
        d500_dev_oos["forward_returns"],
        d500_dev_oos["benchmark_returns"],
        d500_dev_oos["delist_map"],
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        buffer_hold_pct=buffer_pct,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe=primary_uni,
        benchmark_label=f"{bench_primary} PR",
        exec_price="next_open",
        delisting_haircut=0.0,
        eval_slice=None,
        ledger=None,
        include_long_short=False,
    )

    # 2. Sub-universe NIFTY 100 OOS
    d100_dev_oos = compute_split_forward_data(
        ctx,
        cal_dev_oos,
        universe=sub_uni,
        benchmark_index=bench_sub,
        exec_price="next_open",
        delisting_haircut=0.0,
    )
    d100_oos = compute_split_forward_data(
        ctx,
        oos_cal,
        universe=sub_uni,
        benchmark_index=bench_sub,
        exec_price="next_open",
        delisting_haircut=0.0,
    )
    _, _, ic100_oos, _, _, _, _ = run_factor_battery(
        d100_oos["raw_factors"],
        d100_oos["eligible_mask"],
        d100_oos["forward_returns"],
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
    )
    bt100_oos = run_backtest_suite(
        d100_dev_oos["raw_factors"],
        d100_dev_oos["eligible_mask"],
        d100_dev_oos["forward_returns"],
        d100_dev_oos["benchmark_returns"],
        d100_dev_oos["delist_map"],
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe=sub_uni,
        benchmark_label=f"{bench_sub} PR",
        exec_price="next_open",
        delisting_haircut=0.0,
        eval_slice=oos_sig_dates,
        ledger=ledger,
        stage="oos_holdout",
        dataset_tag="nse_pit_oos",
        include_long_short=True,
    )

    # 3. Delisting haircut sensitivity on OOS
    delist_oos_rows = []
    for hc in haircuts:
        dh = compute_split_forward_data(
            ctx,
            cal_dev_oos,
            universe=primary_uni,
            benchmark_index=bench_primary,
            exec_price="next_open",
            delisting_haircut=hc,
        )
        res_hc = run_backtest_suite(
            dh["raw_factors"],
            dh["eligible_mask"],
            dh["forward_returns"],
            dh["benchmark_returns"],
            dh["delist_map"],
            costs_bps_list=[baseline_bps],
            baseline_bps=baseline_bps,
            min_assets=min_assets,
            winsor_quantiles=winsor_q,
            risk_free_rate_annual=rf_ann,
            universe=primary_uni,
            benchmark_label=f"{bench_primary} PR",
            exec_price="next_open",
            delisting_haircut=hc,
            eval_slice=oos_sig_dates,
            ledger=None,
            include_long_short=False,
        )
        sub_df = res_hc["portfolio_summary"]
        delist_oos_rows.append(sub_df[sub_df["portfolio_type"] == "Q5_long_only"])
    delist_oos_df = pd.concat(delist_oos_rows, ignore_index=True)

    # 4. Side-by-side IS (Dev) vs OOS Comparison table
    ic_dev = pd.read_csv(tables_dir / "ic_summary_dev.csv").set_index("factor")
    ic_oos_idx = ic_oos.set_index("factor")
    pt_dev = pd.read_csv(tables_dir / "portfolio_summary_dev.csv")
    buf_dev = pd.read_csv(tables_dir / "buffer_ablation_dev.csv")
    pt_oos = bt_oos["portfolio_summary"]
    pt_oos_buf = bt_oos_buf["portfolio_summary"]

    comp_rows = []
    for factor in CORE_FACTOR_NAMES:
        d_q5 = pt_dev[(pt_dev["strategy"] == factor) & (pt_dev["portfolio_type"] == "Q5_long_only")].iloc[0]
        o_q5 = pt_oos[(pt_oos["strategy"] == factor) & (pt_oos["portfolio_type"] == "Q5_long_only")].iloc[0]
        d_ls = pt_dev[pt_dev["strategy"] == f"{factor} (Q5-Q1 LS)"].iloc[0]
        o_ls = pt_oos[pt_oos["strategy"] == f"{factor} (Q5-Q1 LS)"].iloc[0]
        comp_rows.append(
            {
                "factor": factor,
                "variant": "Q5_standard",
                "is_mean_rank_ic": ic_dev.loc[factor, "mean_rank_ic"],
                "oos_mean_rank_ic": ic_oos_idx.loc[factor, "mean_rank_ic"],
                "is_nw_t": ic_dev.loc[factor, "nw_t_stat"],
                "oos_nw_t": ic_oos_idx.loc[factor, "nw_t_stat"],
                "is_q5_net_cagr_pct": d_q5["net_cagr_pct"],
                "oos_q5_net_cagr_pct": o_q5["net_cagr_pct"],
                "is_q5_net_sharpe": d_q5["net_sharpe_rf"],
                "oos_q5_net_sharpe": o_q5["net_sharpe_rf"],
                "is_active_vs_ew_pct": d_q5["active_cagr_vs_ew_pct"],
                "oos_active_vs_ew_pct": o_q5["active_cagr_vs_ew_pct"],
                "is_active_vs_ew_net_pct": d_q5["active_cagr_vs_ew_net_pct"],
                "oos_active_vs_ew_net_pct": o_q5["active_cagr_vs_ew_net_pct"],
                "is_q5_max_dd_pct": d_q5["max_drawdown_pct"],
                "oos_q5_max_dd_pct": o_q5["max_drawdown_pct"],
                "is_ls_net_cagr_pct": d_ls["net_cagr_pct"],
                "oos_ls_net_cagr_pct": o_ls["net_cagr_pct"],
            }
        )
    # Include frozen Dev-buffer variant row for mom_12_1 (and all factors)
    for factor in CORE_FACTOR_NAMES:
        d_b = buf_dev[(buf_dev["strategy"] == factor) & (buf_dev["portfolio_type"] == "Q5_buf30")].iloc[0]
        o_b = pt_oos_buf[(pt_oos_buf["strategy"] == factor) & (pt_oos_buf["portfolio_type"] == "Q5_buf30")].iloc[0]
        comp_rows.append(
            {
                "factor": factor,
                "variant": "Q5_buf30_frozen",
                "is_mean_rank_ic": ic_dev.loc[factor, "mean_rank_ic"],
                "oos_mean_rank_ic": ic_oos_idx.loc[factor, "mean_rank_ic"],
                "is_nw_t": ic_dev.loc[factor, "nw_t_stat"],
                "oos_nw_t": ic_oos_idx.loc[factor, "nw_t_stat"],
                "is_q5_net_cagr_pct": d_b["net_cagr_pct"],
                "oos_q5_net_cagr_pct": o_b["net_cagr_pct"],
                "is_q5_net_sharpe": d_b["net_sharpe_rf"],
                "oos_q5_net_sharpe": o_b["net_sharpe_rf"],
                "is_active_vs_ew_pct": d_b["active_cagr_vs_ew_pct"],
                "oos_active_vs_ew_pct": o_b["active_cagr_vs_ew_pct"],
                "is_active_vs_ew_net_pct": d_b["active_cagr_vs_ew_net_pct"],
                "oos_active_vs_ew_net_pct": o_b["active_cagr_vs_ew_net_pct"],
                "is_q5_max_dd_pct": d_b["max_drawdown_pct"],
                "oos_q5_max_dd_pct": o_b["max_drawdown_pct"],
                "is_ls_net_cagr_pct": np.nan,
                "oos_ls_net_cagr_pct": np.nan,
            }
        )
    oos_comp_df = pd.DataFrame(comp_rows)

    # 4b. Side-by-side NIFTY 500 vs NIFTY 100 Headline Summary (for Executive Summary & README)
    pt100_dev = pd.read_csv(tables_dir / "portfolio_summary_nifty100_dev.csv")
    pt100_oos = bt100_oos["portfolio_summary"]
    ic100_dev = pd.read_csv(tables_dir / "ic_summary_nifty100_dev.csv").set_index("factor")
    ic100_oos_idx = ic100_oos.set_index("factor")

    headline_rows = []
    for uni_lbl, d_pt, o_pt, d_ic, o_ic in [
        ("NIFTY 500", pt_dev, pt_oos, ic_dev, ic_oos_idx),
        ("NIFTY 100", pt100_dev, pt100_oos, ic100_dev, ic100_oos_idx),
    ]:
        for strat_lbl, ptype_filter, factor_key in [
            ("mom_12_1 Q5 (20bps)", "Q5_long_only", "mom_12_1"),
            ("EW-Universe (Net 20bps)", "benchmark_ew", None),
            ("EW-Universe (Gross)", "benchmark_ew", None),
            ("Price Return Index", "benchmark_index_pr", None),
        ]:
            if factor_key is not None:
                d_row = d_pt[(d_pt["strategy"] == factor_key) & (d_pt["portfolio_type"] == ptype_filter)].iloc[0]
                o_row = o_pt[(o_pt["strategy"] == factor_key) & (o_pt["portfolio_type"] == ptype_filter)].iloc[0]
                d_ric, o_ric = d_ic.loc[factor_key, "mean_rank_ic"], o_ic.loc[factor_key, "mean_rank_ic"]
            elif ptype_filter == "benchmark_ew":
                d_row = d_pt[d_pt["strategy"] == strat_lbl].iloc[0]
                o_row = o_pt[o_pt["strategy"] == strat_lbl].iloc[0]
                d_ric, o_ric = np.nan, np.nan
            else:
                d_row = d_pt[d_pt["portfolio_type"] == ptype_filter].iloc[0]
                o_row = o_pt[o_pt["portfolio_type"] == ptype_filter].iloc[0]
                d_ric, o_ric = np.nan, np.nan

            headline_rows.append(
                {
                    "universe": uni_lbl,
                    "strategy": strat_lbl,
                    "is_rank_ic": d_ric,
                    "oos_rank_ic": o_ric,
                    "is_net_cagr_pct": d_row["net_cagr_pct"],
                    "oos_net_cagr_pct": o_row["net_cagr_pct"],
                    "is_net_sharpe_rf": d_row["net_sharpe_rf"],
                    "oos_net_sharpe_rf": o_row["net_sharpe_rf"],
                    "is_active_vs_ew_net_pct": d_row.get("active_cagr_vs_ew_net_pct", np.nan),
                    "oos_active_vs_ew_net_pct": o_row.get("active_cagr_vs_ew_net_pct", np.nan),
                    "is_active_vs_index_pct": d_row.get("active_cagr_vs_index_pct", np.nan),
                    "oos_active_vs_index_pct": o_row.get("active_cagr_vs_index_pct", np.nan),
                    "is_max_dd_pct": d_row["max_drawdown_pct"],
                    "oos_max_dd_pct": o_row["max_drawdown_pct"],
                }
            )
    # Also include frozen NIFTY 500 mom_12_1 Q5_buf30 in headline table
    m_b_dev = buf_dev[(buf_dev["strategy"] == "mom_12_1") & (buf_dev["portfolio_type"] == "Q5_buf30")].iloc[0]
    m_b_oos = pt_oos_buf[(pt_oos_buf["strategy"] == "mom_12_1") & (pt_oos_buf["portfolio_type"] == "Q5_buf30")].iloc[0]
    headline_rows.insert(
        1,
        {
            "universe": "NIFTY 500",
            "strategy": "mom_12_1 Q5_buf30 (20bps)",
            "is_rank_ic": ic_dev.loc["mom_12_1", "mean_rank_ic"],
            "oos_rank_ic": ic_oos_idx.loc["mom_12_1", "mean_rank_ic"],
            "is_net_cagr_pct": m_b_dev["net_cagr_pct"],
            "oos_net_cagr_pct": m_b_oos["net_cagr_pct"],
            "is_net_sharpe_rf": m_b_dev["net_sharpe_rf"],
            "oos_net_sharpe_rf": m_b_oos["net_sharpe_rf"],
            "is_active_vs_ew_net_pct": m_b_dev["active_cagr_vs_ew_net_pct"],
            "oos_active_vs_ew_net_pct": m_b_oos["active_cagr_vs_ew_net_pct"],
            "is_active_vs_index_pct": m_b_dev["active_cagr_vs_index_pct"],
            "oos_active_vs_index_pct": m_b_oos["active_cagr_vs_index_pct"],
            "is_max_dd_pct": m_b_dev["max_drawdown_pct"],
            "oos_max_dd_pct": m_b_oos["max_drawdown_pct"],
        },
    )
    headline_df = pd.DataFrame(headline_rows)

    # 5. Multiple Testing: Active-Return DSR & PBO (Primary) + Q5-Q1 & Raw (Secondary)
    ew_gross_full = bt_full["ew_gross_monthly"]["net_return"]
    ew_net_full = bt_full["ew_monthly"]["net_return"]

    basis_trial_metrics = {
        "active_vs_ew_gross": "ir_ew_gross_monthly",
        "active_vs_ew_net": "ir_ew_net_monthly",
        "raw_long_only": "sharpe_monthly",
    }

    series_by_basis: dict[str, dict[str, dict[str, pd.Series]]] = {
        "active_vs_ew_gross": {"5f": {}, "10c": {}},
        "active_vs_ew_net": {"5f": {}, "10c": {}},
        "q5_minus_q1_diag": {"5f": {}, "10c": {}},
        "raw_long_only": {"5f": {}, "10c": {}},
    }
    for factor in CORE_FACTOR_NAMES:
        s_std = bt_full["q5_monthly"][factor]["net_return"]
        s_buf = bt_full_buf["q5_monthly"][factor]["net_return"]
        s_ls = bt_full["ls_monthly"][factor]["net_return"]

        series_by_basis["active_vs_ew_gross"]["5f"][f"{factor}_std"] = s_std - ew_gross_full
        series_by_basis["active_vs_ew_gross"]["10c"][f"{factor}_std"] = s_std - ew_gross_full
        series_by_basis["active_vs_ew_gross"]["10c"][f"{factor}_buf30"] = s_buf - ew_gross_full

        series_by_basis["active_vs_ew_net"]["5f"][f"{factor}_std"] = s_std - ew_net_full
        series_by_basis["active_vs_ew_net"]["10c"][f"{factor}_std"] = s_std - ew_net_full
        series_by_basis["active_vs_ew_net"]["10c"][f"{factor}_buf30"] = s_buf - ew_net_full

        series_by_basis["q5_minus_q1_diag"]["5f"][f"{factor}_ls"] = s_ls

        series_by_basis["raw_long_only"]["5f"][f"{factor}_std"] = s_std
        series_by_basis["raw_long_only"]["10c"][f"{factor}_std"] = s_std
        series_by_basis["raw_long_only"]["10c"][f"{factor}_buf30"] = s_buf

    pbo_by_basis: dict[str, dict[str, Any]] = {}
    for basis_name, mats in series_by_basis.items():
        df_5 = pd.DataFrame(mats["5f"]).dropna()
        pbo5 = probability_of_backtest_overfitting(df_5, n_blocks=pbo_blocks)
        if mats["10c"]:
            df_10 = pd.DataFrame(mats["10c"]).dropna()
            pbo10 = probability_of_backtest_overfitting(df_10, n_blocks=pbo_blocks)
        else:
            pbo10 = pbo5
        pbo_by_basis[basis_name] = {"pbo5": pbo5, "pbo10": pbo10}

    dsr_rows = []
    sample_specs = [
        ("dev", dev_sig_dates),
        ("oos", oos_sig_dates),
        ("full_dev_oos", cal_dev_oos["signal_date"]),
    ]
    for basis_name in ("active_vs_ew_gross", "active_vs_ew_net", "q5_minus_q1_diag", "raw_long_only"):
        if basis_name in basis_trial_metrics:
            mkey = basis_trial_metrics[basis_name]
            vals_pri = ledger.backtest_sharpes(
                dataset_tag="nse_pit_dev", metric_key=mkey, trial_type="primary_strategy"
            )
            vals_tot = ledger.backtest_sharpes(dataset_tag="nse_pit_dev", metric_key=mkey)
        else:
            # Q5-Q1 LS spread across the 5 factors evaluated in Dev
            vals_pri = [
                float(
                    (series_by_basis["q5_minus_q1_diag"]["5f"][f"{f}_ls"].loc[dev_sig_dates].mean())
                    / series_by_basis["q5_minus_q1_diag"]["5f"][f"{f}_ls"].loc[dev_sig_dates].std(ddof=1)
                )
                for f in CORE_FACTOR_NAMES
            ]
            vals_tot = vals_pri

        n_pri = max(len(vals_pri), 1)
        var_pri = float(np.var(vals_pri, ddof=1)) if len(vals_pri) > 1 else 0.0
        n_tot = max(len(vals_tot), 1)
        var_tot = float(np.var(vals_tot, ddof=1)) if len(vals_tot) > 1 else 0.0
        pbo5_val = round(pbo_by_basis[basis_name]["pbo5"].pbo, 4)
        pbo10_val = round(pbo_by_basis[basis_name]["pbo10"].pbo, 4)

        strat_items = [(f"{f}_Q5", series_by_basis[basis_name]["5f"][f"{f}_std" if basis_name != "q5_minus_q1_diag" else f"{f}_ls"]) for f in CORE_FACTOR_NAMES]
        if basis_name != "q5_minus_q1_diag":
            strat_items.append(("mom_12_1_Q5_buf30", series_by_basis[basis_name]["10c"]["mom_12_1_buf30"]))

        for sample_lbl, slc in sample_specs:
            slc_idx = pd.DatetimeIndex(slc)
            for strat_lbl, full_s in strat_items:
                r_sub = full_s.loc[slc_idx]
                d_pri = deflated_sharpe_ratio(r_sub, n_trials=n_pri, trial_variance=var_pri, periods_per_year=12)
                d_tot = deflated_sharpe_ratio(r_sub, n_trials=n_tot, trial_variance=var_tot, periods_per_year=12)
                dsr_rows.append(
                    {
                        "sample": sample_lbl,
                        "return_basis": basis_name,
                        "strategy": strat_lbl,
                        "n_months": int(len(r_sub)),
                        "ir_or_sr_annual": round(d_pri.sharpe_annual, 3),
                        "skewness": round(d_pri.skewness, 3),
                        "excess_kurtosis": round(d_pri.excess_kurtosis, 3),
                        "psr_vs_zero": round(d_pri.psr, 4),
                        "n_trials_primary": n_pri,
                        "expected_max_sr_primary": round(d_pri.hurdle_annual, 3),
                        "dsr_primary": round(d_pri.dsr, 4),
                        "n_trials_total": n_tot,
                        "expected_max_sr_total": round(d_tot.hurdle_annual, 3),
                        "dsr_total": round(d_tot.dsr, 4),
                        "pbo_5factor_cscv8": pbo5_val,
                        "pbo_10config_cscv8": pbo10_val,
                    }
                )
    dsr_pbo_df = pd.DataFrame(dsr_rows)

    pbo_detail_df = pd.DataFrame(
        {
            "split_id": np.arange(len(pbo_by_basis["active_vs_ew_gross"]["pbo10"].logits)),
            "logit_active_ew_gross_10c": np.round(pbo_by_basis["active_vs_ew_gross"]["pbo10"].logits, 4),
            "logit_active_ew_gross_5f": np.round(pbo_by_basis["active_vs_ew_gross"]["pbo5"].logits, 4),
            "logit_active_ew_net_10c": np.round(pbo_by_basis["active_vs_ew_net"]["pbo10"].logits, 4),
            "logit_raw_10c": np.round(pbo_by_basis["raw_long_only"]["pbo10"].logits, 4),
            "logit_raw_5f": np.round(pbo_by_basis["raw_long_only"]["pbo5"].logits, 4),
        }
    )

    # 6. Causal Market Regime Breakdown (Full Dev+OOS 68 months)
    full_sig_idx = pd.DatetimeIndex(cal_dev_oos["signal_date"])
    regimes_full = build_causal_regime_labels(
        ctx.bench_df, full_sig_idx, index_name=bench_primary
    )
    split_map = cal_dev_oos.set_index("signal_date")["split"].to_dict()
    regimes_full["split"] = [split_map[pd.Timestamp(dt)] for dt in regimes_full.index]

    q5_net_full_map = {
        factor: bt_full["q5_monthly"][factor]["net_return"] for factor in CORE_FACTOR_NAMES
    }
    regime_full_df = summarize_by_regime(rank_ic_full, q5_net_full_map, regimes_full)
    regime_full_df.insert(0, "sample", "full_dev_oos")

    regimes_oos = regimes_full.loc[oos_sig_dates]
    regime_oos_df = summarize_by_regime(
        rank_ic_full.loc[oos_sig_dates],
        {f: s.loc[oos_sig_dates] for f, s in q5_net_full_map.items()},
        regimes_oos,
    )
    regime_oos_df.insert(0, "sample", "oos")
    regime_perf_df = pd.concat([regime_full_df, regime_oos_df], ignore_index=True)

    # 7. Full monthly IC & Portfolio return timeseries for plotting/reproducibility
    ic_ts_full = rank_ic_full.add_suffix("_rank_ic").join(pearson_ic_full.add_suffix("_pearson_ic"))
    ic_ts_full["split"] = [split_map[pd.Timestamp(dt)] for dt in ic_ts_full.index]

    port_ret_full = pd.DataFrame(index=full_sig_idx)
    port_ret_full.index.name = "signal_date"
    port_ret_full["split"] = [split_map[pd.Timestamp(dt)] for dt in full_sig_idx]
    for factor in CORE_FACTOR_NAMES:
        port_ret_full[f"{factor}_q5_net"] = bt_full["q5_monthly"][factor]["net_return"]
        port_ret_full[f"{factor}_q5_gross"] = bt_full["q5_monthly"][factor]["gross_return"]
        port_ret_full[f"{factor}_q5_turnover_1way"] = bt_full["q5_monthly"][factor]["one_way_turnover"]
    port_ret_full["mom_12_1_q5_buf30_net"] = bt_full_buf["q5_monthly"]["mom_12_1"]["net_return"]
    port_ret_full["mom_12_1_q5_buf30_turnover_1way"] = bt_full_buf["q5_monthly"]["mom_12_1"]["one_way_turnover"]
    port_ret_full["ew_universe_gross"] = bt_full["ew_gross_monthly"]["net_return"]
    port_ret_full["ew_universe_net"] = bt_full["ew_monthly"]["net_return"]
    port_ret_full["benchmark_nifty500_pr"] = bt_full["benchmark_monthly"]
    port_ret_full["trend_regime"] = regimes_full["trend_regime"]
    port_ret_full["vol_regime"] = regimes_full["vol_regime"]

    # Export all OOS & full-validation tables
    ic_oos.to_csv(tables_dir / "ic_summary_oos.csv", index=False)
    ic100_oos.to_csv(tables_dir / "ic_summary_nifty100_oos.csv", index=False)
    ic_full.to_csv(tables_dir / "ic_summary_full.csv", index=False)
    q_oos.to_csv(tables_dir / "quintile_summary_oos.csv", index=False)
    q_full.to_csv(tables_dir / "quintile_summary_full.csv", index=False)
    bt_oos["portfolio_summary"].to_csv(tables_dir / "portfolio_summary_oos.csv", index=False)
    bt100_oos["portfolio_summary"].to_csv(tables_dir / "portfolio_summary_nifty100_oos.csv", index=False)
    bt_full["portfolio_summary"].to_csv(tables_dir / "portfolio_summary_full.csv", index=False)
    bt_full["cost_sweep"].to_csv(tables_dir / "cost_sensitivity_full.csv", index=False)
    delist_oos_df.to_csv(tables_dir / "delisting_sensitivity_oos.csv", index=False)
    oos_comp_df.to_csv(tables_dir / "oos_comparison.csv", index=False)
    headline_df.to_csv(tables_dir / "oos_headline_summary.csv", index=False)
    dsr_pbo_df.to_csv(tables_dir / "multiple_testing_dsr_pbo.csv", index=False)
    pbo_detail_df.to_csv(tables_dir / "pbo_detail.csv", index=False)
    regime_perf_df.to_csv(tables_dir / "regime_performance.csv", index=False)
    regimes_full.to_csv(tables_dir / "causal_regimes_full.csv", index_label="signal_date")
    ic_ts_full.to_csv(tables_dir / "ic_timeseries_full.csv", index_label="signal_date")
    port_ret_full.to_csv(tables_dir / "portfolio_returns_full.csv", index_label="signal_date")

    # Compute mom_12_1 Q5 standard continuous vs fresh-cash OOS note
    mom_prep = preprocess_cross_section(
        d500_oos["raw_factors"]["mom_12_1"],
        eligible_mask=d500_oos["eligible_mask"],
        quantiles=winsor_q,
        min_eligible=min_assets,
    )
    w_mom_fresh = build_q5_target_weights(
        mom_prep["raw"], eligible_mask=d500_oos["eligible_mask"], n_quantiles=5, min_assets=min_assets
    )
    bt_fresh = run_long_only_backtest(
        w_mom_fresh,
        d500_oos["forward_returns"],
        cost_per_side_bps=baseline_bps,
        delisted_entities_by_date=d500_oos["delist_map"],
    )
    fresh_cagr = ((1.0 + bt_fresh.monthly["net_return"]).prod() ** (12.0 / len(oos_sig_dates)) - 1.0) * 100.0

    print("\n=== IS (Dev) vs Locked OOS Comparison (NIFTY 500, 20 bps/side) ===")
    print(
        oos_comp_df[
            [
                "factor",
                "variant",
                "is_mean_rank_ic",
                "oos_mean_rank_ic",
                "is_nw_t",
                "oos_nw_t",
                "is_q5_net_cagr_pct",
                "oos_q5_net_cagr_pct",
                "is_q5_net_sharpe",
                "oos_q5_net_sharpe",
                "is_active_vs_ew_pct",
                "oos_active_vs_ew_pct",
            ]
        ].to_string(index=False)
    )
    print("\n=== OOS Portfolio Summary vs Benchmarks (NIFTY 500, 26 months) ===")
    print(
        bt_oos["portfolio_summary"][
            [
                "strategy",
                "is_tradable",
                "net_cagr_pct",
                "net_sharpe_rf",
                "max_drawdown_pct",
                "active_cagr_vs_index_pct",
                "active_cagr_vs_ew_pct",
            ]
        ].to_string(index=False)
    )
    print("\n=== Active & Raw DSR / PBO Audit (Full 68m vs Dev 42m vs OOS 26m) ===")
    print(
        dsr_pbo_df[
            (dsr_pbo_df["strategy"].isin(["mom_12_1_Q5", "mom_12_1_Q5_buf30"]))
            & (dsr_pbo_df["sample"].isin(["dev", "oos", "full_dev_oos"]))
        ][
            [
                "sample",
                "return_basis",
                "strategy",
                "ir_or_sr_annual",
                "psr_vs_zero",
                "n_trials_primary",
                "dsr_primary",
                "n_trials_total",
                "dsr_total",
                "pbo_5factor_cscv8",
                "pbo_10config_cscv8",
            ]
        ].to_string(index=False)
    )
    print("\n=== NIFTY 500 vs NIFTY 100 Side-by-Side Headline Comparison ===")
    print(headline_df.to_string(index=False))
    print(
        f"\nNote: mom_12_1 OOS fresh-cash start CAGR={fresh_cagr:.2f}% "
        f"| Total forced exits full panel={len(d500_all['delist_df'])} "
        f"| Ledger trials={ledger.n_trials}"
    )


if __name__ == "__main__":
    main()
