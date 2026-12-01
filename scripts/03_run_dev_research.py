"""Milestones 4 & 5: Run Dev-split factor research, portfolio backtesting, and sensitivity sweeps."""

from __future__ import annotations

import pandas as pd

from factor_lab.config import REPO_ROOT, load_experiment_config, load_factors_config
from factor_lab.evaluation.pipeline import (
    compute_split_forward_data,
    compute_strict_dev_decay,
    evaluate_mad_sensitivity,
    load_research_context,
    run_backtest_suite,
    run_factor_battery,
)
from factor_lab.reporting.trial_ledger import TrialLedger


def main() -> None:
    cfg = load_experiment_config()
    fcfg = load_factors_config()
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    tables_dir = REPO_ROOT / cfg["paths"]["outputs_dir"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    ledger = TrialLedger(REPO_ROOT / cfg["paths"]["trial_registry"])

    winsor_q = tuple(fcfg["preprocessing"]["winsorize_quantiles"])
    mad_mult = float(fcfg["preprocessing"]["mad_clip_multiple"])
    min_assets = int(fcfg["preprocessing"]["min_eligible_cross_section"])
    baseline_bps = float(cfg["costs"]["baseline_bps_per_side"])
    sweep_bps = [float(x) for x in cfg["costs"]["sweep_bps_per_side"]]
    haircuts = [float(x) for x in cfg["delisting"]["haircut_sensitivity"]]
    rf_ann = float(cfg["metrics"]["risk_free_rate_annual"])
    primary_uni = str(cfg["primary_universe"])
    sub_uni = str(cfg["sub_universes"][0])
    bench_primary = str(cfg["benchmark_index"])
    bench_sub = str(cfg["sub_benchmark_index"])

    print("[Milestones 4-5] Loading PIT grids and computing causal raw factor matrices...")
    ctx = load_research_context(processed_dir)
    dev_cal = ctx.cal[ctx.cal["split"] == "dev"].copy().reset_index(drop=True)
    print(
        f"  Dev window: {dev_cal['signal_date'].min().date()} to "
        f"{dev_cal['signal_date'].max().date()} ({len(dev_cal)} rebalances)"
    )

    # 1. Primary Universe (NIFTY 500) Dev evaluation at next_open
    d500 = compute_split_forward_data(
        ctx,
        dev_cal,
        universe=primary_uni,
        benchmark_index=bench_primary,
        exec_price="next_open",
        delisting_haircut=0.0,
    )
    diag500, corr500, ic500, rank_ic_ts, _, q500, pearson_ic_ts = run_factor_battery(
        d500["raw_factors"],
        d500["eligible_mask"],
        d500["forward_returns"],
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
    )
    decay500 = compute_strict_dev_decay(
        ctx,
        dev_cal,
        universe=primary_uni,
        horizons=(1, 5, 10, 21, 63, 126),
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
    )
    bt500 = run_backtest_suite(
        d500["raw_factors"],
        d500["eligible_mask"],
        d500["forward_returns"],
        d500["benchmark_returns"],
        d500["delist_map"],
        costs_bps_list=sweep_bps,
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe=primary_uni,
        benchmark_label=f"{bench_primary} PR",
        exec_price="next_open",
        delisting_haircut=0.0,
        ledger=ledger,
        stage="dev",
        dataset_tag="nse_pit_dev",
        include_long_short=True,
    )

    # 2. Sub-Universe (NIFTY 100) Dev evaluation at next_open
    d100 = compute_split_forward_data(
        ctx,
        dev_cal,
        universe=sub_uni,
        benchmark_index=bench_sub,
        exec_price="next_open",
        delisting_haircut=0.0,
    )
    _, _, ic100, _, _, q100, _ = run_factor_battery(
        d100["raw_factors"],
        d100["eligible_mask"],
        d100["forward_returns"],
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
    )
    bt100 = run_backtest_suite(
        d100["raw_factors"],
        d100["eligible_mask"],
        d100["forward_returns"],
        d100["benchmark_returns"],
        d100["delist_map"],
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe=sub_uni,
        benchmark_label=f"{bench_sub} PR",
        exec_price="next_open",
        delisting_haircut=0.0,
        ledger=ledger,
        stage="dev",
        dataset_tag="nse_pit_dev",
        include_long_short=True,
    )

    # 3. Delisting sensitivity across {0.0, -0.15, -0.30} on NIFTY 500 Dev
    delist_sens_rows = []
    for hc in haircuts:
        dh = compute_split_forward_data(
            ctx,
            dev_cal,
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
            ledger=ledger,
            stage="dev_sensitivity",
            dataset_tag="nse_pit_dev",
            include_long_short=False,
        )
        sub_df = res_hc["portfolio_summary"]
        delist_sens_rows.append(sub_df[sub_df["portfolio_type"] == "Q5_long_only"])
    delist_sens_df = pd.concat(delist_sens_rows, ignore_index=True)

    # 4. Execution timing sensitivity (next_open vs next_close) on NIFTY 500 Dev
    d500_close = compute_split_forward_data(
        ctx,
        dev_cal,
        universe=primary_uni,
        benchmark_index=bench_primary,
        exec_price="next_close",
        delisting_haircut=0.0,
    )
    _, _, ic500_close, _, _, _, _ = run_factor_battery(
        d500_close["raw_factors"],
        d500_close["eligible_mask"],
        d500_close["forward_returns"],
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
    )
    bt500_close = run_backtest_suite(
        d500_close["raw_factors"],
        d500_close["eligible_mask"],
        d500_close["forward_returns"],
        d500_close["benchmark_returns"],
        d500_close["delist_map"],
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe=primary_uni,
        benchmark_label=f"{bench_primary} PR",
        exec_price="next_close",
        delisting_haircut=0.0,
        ledger=ledger,
        stage="dev_sensitivity",
        dataset_tag="nse_pit_dev",
        include_long_short=False,
    )
    exec_df = pd.concat(
        [
            bt500["portfolio_summary"][bt500["portfolio_summary"]["portfolio_type"] == "Q5_long_only"].assign(
                mean_rank_ic=lambda x: x["strategy"].map(ic500.set_index("factor")["mean_rank_ic"])
            ),
            bt500_close["portfolio_summary"][bt500_close["portfolio_summary"]["portfolio_type"] == "Q5_long_only"].assign(
                mean_rank_ic=lambda x: x["strategy"].map(ic500_close.set_index("factor")["mean_rank_ic"])
            ),
        ],
        ignore_index=True,
    )

    # 5. Dev-only hysteresis buffer ablation (enter top 20%, hold top 30%)
    bt_buf = run_backtest_suite(
        d500["raw_factors"],
        d500["eligible_mask"],
        d500["forward_returns"],
        d500["benchmark_returns"],
        d500["delist_map"],
        costs_bps_list=[baseline_bps],
        baseline_bps=baseline_bps,
        min_assets=min_assets,
        buffer_hold_pct=0.30,
        winsor_quantiles=winsor_q,
        risk_free_rate_annual=rf_ann,
        universe=primary_uni,
        benchmark_label=f"{bench_primary} PR",
        exec_price="next_open",
        delisting_haircut=0.0,
        ledger=ledger,
        stage="dev_ablation",
        dataset_tag="nse_pit_dev",
        include_long_short=False,
    )
    buffer_ablation_df = pd.concat(
        [
            bt500["portfolio_summary"][bt500["portfolio_summary"]["portfolio_type"] == "Q5_long_only"],
            bt_buf["portfolio_summary"][bt_buf["portfolio_summary"]["portfolio_type"] == "Q5_buf30"],
        ],
        ignore_index=True,
    )

    # 6. Winsorization robustness ([1%, 99%] vs 5*MAD)
    winsor_df = evaluate_mad_sensitivity(
        d500["raw_factors"],
        d500["eligible_mask"],
        d500["forward_returns"],
        min_assets=min_assets,
        mad_multiple=mad_mult,
    )

    # Persist all Dev tables
    diag500.to_csv(tables_dir / "factor_diagnostics_dev.csv", index=False)
    corr500.to_csv(tables_dir / "factor_corr_dev.csv", index_label="factor")
    ic500.to_csv(tables_dir / "ic_summary_dev.csv", index=False)
    ic100.to_csv(tables_dir / "ic_summary_nifty100_dev.csv", index=False)

    ic_ts_out = rank_ic_ts.add_suffix("_rank_ic").join(pearson_ic_ts.add_suffix("_pearson_ic"))
    ic_ts_out.to_csv(tables_dir / "ic_timeseries_dev.csv", index_label="signal_date")

    decay500.to_csv(tables_dir / "factor_decay_dev.csv", index=False)
    q500.to_csv(tables_dir / "quintile_summary_dev.csv", index=False)
    q100.to_csv(tables_dir / "quintile_summary_nifty100_dev.csv", index=False)
    bt500["portfolio_summary"].to_csv(tables_dir / "portfolio_summary_dev.csv", index=False)
    bt100["portfolio_summary"].to_csv(tables_dir / "portfolio_summary_nifty100_dev.csv", index=False)
    bt500["cost_sweep"].to_csv(tables_dir / "cost_sensitivity_dev.csv", index=False)
    d500["delist_df"].to_csv(tables_dir / "delisting_events_dev.csv", index=False)
    delist_sens_df.to_csv(tables_dir / "delisting_sensitivity_dev.csv", index=False)
    exec_df.to_csv(tables_dir / "exec_timing_dev.csv", index=False)
    buffer_ablation_df.to_csv(tables_dir / "buffer_ablation_dev.csv", index=False)
    winsor_df.to_csv(tables_dir / "winsor_sensitivity_dev.csv", index=False)

    print("\n=== Dev Factor IC Summary (NIFTY 500) ===")
    print(
        ic500[
            [
                "factor",
                "mean_rank_ic",
                "icir_annual",
                "hit_rate_pct",
                "nw_t_stat",
                "nw_p_value",
                "bh_q_value",
                "sig_q05",
            ]
        ].to_string(index=False)
    )
    print("\n=== Dev Portfolio Summary (NIFTY 500, 20 bps/side) ===")
    print(
        bt500["portfolio_summary"][
            [
                "strategy",
                "is_tradable",
                "gross_cagr_pct",
                "net_cagr_pct",
                "net_sharpe_rf",
                "max_drawdown_pct",
                "avg_one_way_turnover_pct",
                "active_cagr_vs_ew_pct",
                "breakeven_vs_ew_bps",
            ]
        ].to_string(index=False)
    )
    print(f"\nDev forced-exit events logged: {len(d500['delist_df'])} | Total trials logged: {ledger.n_trials}")


if __name__ == "__main__":
    main()
