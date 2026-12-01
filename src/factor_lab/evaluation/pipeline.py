"""Shared research pipeline helpers for Dev, OOS holdout, and robustness evaluations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from factor_lab.backtest.metrics import compute_portfolio_metrics
from factor_lab.backtest.portfolio import (
    BacktestResult,
    build_ew_universe_weights,
    build_q5_target_weights,
    run_long_only_backtest,
    run_long_short_diagnostic,
)
from factor_lab.data.panel_builder import (
    DailyPanelGrids,
    build_daily_grids,
    compute_benchmark_monthly_returns,
    compute_monthly_forward_returns,
)
from factor_lab.evaluation.decay import evaluate_factor_decay
from factor_lab.evaluation.ic_analysis import evaluate_factors_ic
from factor_lab.evaluation.inference import (
    benjamini_hochberg,
    holm_bonferroni,
    newey_west_mean,
    sharpe_ratio,
)
from factor_lab.evaluation.quintiles import evaluate_quintile_sorts
from factor_lab.factors import CORE_FACTOR_NAMES, get_factor
from factor_lab.factors.preprocess import (
    compute_factor_diagnostics,
    preprocess_cross_section,
)
from factor_lab.reporting.trial_ledger import TrialLedger


@dataclass(frozen=True)
class ResearchContext:
    """Loaded PIT daily grids, full rebalance calendar, benchmarks, and causal factor matrices."""

    grids: DailyPanelGrids
    cal: pd.DataFrame
    bench_df: pd.DataFrame
    raw_factors_full: dict[str, pd.DataFrame]


def load_research_context(
    processed_dir: Path,
    factor_names: tuple[str, ...] = CORE_FACTOR_NAMES,
) -> ResearchContext:
    """Load processed parquet artifacts and compute causal raw factor grids at signal dates."""
    panel = pd.read_parquet(processed_dir / "pit_panel.parquet")
    keep_entities = panel.loc[
        panel["in_nifty500"].astype(bool) | panel["in_nifty100"].astype(bool),
        "entity_id",
    ].unique()
    panel_sub = panel[panel["entity_id"].isin(keep_entities)].copy()
    grids = build_daily_grids(panel_sub)

    cal = pd.read_parquet(processed_dir / "rebalance_dates.parquet")
    for col in ("signal_date", "exec_date", "next_signal_date", "exit_date"):
        cal[col] = pd.to_datetime(cal[col]).dt.normalize().astype("datetime64[ns]")
    cal = cal.sort_values("signal_date").reset_index(drop=True)

    bench_df = pd.read_parquet(processed_dir / "index_benchmarks.parquet")
    bench_df["date"] = pd.to_datetime(bench_df["date"]).dt.normalize().astype("datetime64[ns]")

    signal_dates = pd.DatetimeIndex(cal["signal_date"])
    raw_factors_full = {
        name: get_factor(name).compute_wide(grids).reindex(signal_dates)
        for name in factor_names
    }
    return ResearchContext(
        grids=grids,
        cal=cal,
        bench_df=bench_df,
        raw_factors_full=raw_factors_full,
    )


def delist_map_from_events(delist_df: pd.DataFrame) -> dict[pd.Timestamp, set[str]]:
    """Convert forced-exit event log rows into `{signal_date: set(entity_id)}`."""
    if delist_df.empty:
        return {}
    out: dict[pd.Timestamp, set[str]] = {}
    for dt, grp in delist_df.groupby("signal_date"):
        out[pd.Timestamp(dt)] = set(grp["entity_id"].astype(str))
    return out


def compute_split_forward_data(
    ctx: ResearchContext,
    cal_slice: pd.DataFrame,
    universe: str,
    benchmark_index: str,
    exec_price: Literal["next_open", "next_close"] = "next_open",
    delisting_haircut: float = 0.0,
) -> dict[str, Any]:
    """Compute aligned eligibility mask, forward returns, delist events, and benchmark returns."""
    sig_dates = pd.DatetimeIndex(cal_slice["signal_date"])
    elig_mask = ctx.grids.universe_mask(universe).reindex(sig_dates).fillna(False)
    fwd_ret, delist_df = compute_monthly_forward_returns(
        ctx.grids,
        cal_slice,
        exec_price=exec_price,
        delisting_haircut=delisting_haircut,
    )
    bench_ret = compute_benchmark_monthly_returns(
        ctx.bench_df,
        cal_slice,
        index_name=benchmark_index,
        exec_price=exec_price,
    )
    if not delist_df.empty:
        split_lookup = cal_slice.set_index("signal_date")["split"].to_dict()
        delist_df = delist_df.copy()
        delist_df["universe"] = universe
        delist_df["exec_price"] = exec_price
        delist_df["split"] = delist_df["signal_date"].map(split_lookup)
        keep_rows = [
            bool(elig_mask.at[pd.Timestamp(row["signal_date"]), str(row["entity_id"])])
            if (pd.Timestamp(row["signal_date"]) in elig_mask.index and str(row["entity_id"]) in elig_mask.columns)
            else False
            for _, row in delist_df.iterrows()
        ]
        delist_df = delist_df.loc[keep_rows].reset_index(drop=True)

    raw_factors = {
        k: v.reindex(sig_dates).where(elig_mask)
        for k, v in ctx.raw_factors_full.items()
    }
    return {
        "signal_dates": sig_dates,
        "eligible_mask": elig_mask,
        "forward_returns": fwd_ret,
        "delist_df": delist_df,
        "delist_map": delist_map_from_events(delist_df),
        "benchmark_returns": bench_ret,
        "raw_factors": raw_factors,
    }


def run_factor_battery(
    raw_factors: Mapping[str, pd.DataFrame],
    eligible_mask: pd.DataFrame,
    forward_returns: pd.DataFrame,
    min_assets: int = 20,
    winsor_quantiles: tuple[float, float] = (0.01, 0.99),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Run factor diagnostics, IC/RankIC summary, and quintile sorts on one slice."""
    diag_df, corr_df = compute_factor_diagnostics(dict(raw_factors), eligible_mask)
    ic_summary, rank_ic_ts, pearson_ic_ts = evaluate_factors_ic(
        raw_factors,
        eligible_mask,
        forward_returns,
        min_assets=min_assets,
        winsor_quantiles=winsor_quantiles,
    )
    if not ic_summary.empty:
        ic_summary["holm_p_value"] = holm_bonferroni(ic_summary["nw_p_value"].to_numpy())
        ic_summary["mean_rank_ic"] = ic_summary["mean_rank_ic"].round(4)
        ic_summary["mean_pearson_ic"] = ic_summary["mean_pearson_ic"].round(4)
        ic_summary["std_rank_ic"] = ic_summary["std_rank_ic"].round(4)
        ic_summary["icir_annual"] = ic_summary["icir_annual"].round(3)
        ic_summary["hit_rate_pct"] = ic_summary["hit_rate_pct"].round(1)
        ic_summary["nw_t_stat"] = ic_summary["nw_t_stat"].round(3)
        ic_summary["pearson_nw_t"] = ic_summary["pearson_nw_t"].round(3)
        ic_summary["nw_t_lag3"] = ic_summary["nw_t_lag3"].round(3)
        ic_summary["nw_t_lag6"] = ic_summary["nw_t_lag6"].round(3)
        ic_summary["nw_p_value"] = ic_summary["nw_p_value"].round(6)
        ic_summary["bh_q_value"] = ic_summary["bh_q_value"].round(6)
        ic_summary["holm_p_value"] = ic_summary["holm_p_value"].round(6)

    q_summary, q_rets_by_factor = evaluate_quintile_sorts(
        raw_factors,
        eligible_mask,
        forward_returns,
        n_quantiles=5,
        min_assets=min_assets,
    )
    if not q_summary.empty:
        q_summary["bh_q_value"] = np.round(
            benjamini_hochberg(q_summary["Q5_Q1_nw_p"].to_numpy()), 6
        )

    return diag_df, corr_df, ic_summary, rank_ic_ts, q_rets_by_factor, q_summary, pearson_ic_ts


def _record_trial(
    ledger: TrialLedger | None,
    stage: str,
    method: str,
    params: Mapping[str, Any],
    dataset_tag: str,
    metrics: Mapping[str, Any],
    trial_type: str = "primary_strategy",
) -> None:
    if ledger is not None:
        ledger.record_trial(
            stage=stage,
            method=method,
            params=params,
            dataset_tag=dataset_tag,
            metrics=metrics,
            trial_type=trial_type,
        )


def run_backtest_suite(
    raw_factors: Mapping[str, pd.DataFrame],
    eligible_mask: pd.DataFrame,
    forward_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    delist_map: dict[pd.Timestamp, set[str]],
    costs_bps_list: Iterable[float],
    baseline_bps: float = 20.0,
    min_assets: int = 20,
    n_quantiles: int = 5,
    buffer_hold_pct: float | None = None,
    risk_free_rate_annual: float = 0.06,
    winsor_quantiles: tuple[float, float] = (0.01, 0.99),
    universe: str = "nifty500",
    benchmark_label: str = "Nifty 500 PR",
    exec_price: str = "next_open",
    delisting_haircut: float = 0.0,
    eval_slice: pd.DatetimeIndex | None = None,
    ledger: TrialLedger | None = None,
    stage: str = "dev",
    dataset_tag: str = "nse_pit",
    include_long_short: bool = True,
) -> dict[str, Any]:
    """Run causal Q5 long-only backtests, EW-Universe, optional Q5-Q1 diag, and cost sweep.

    If `eval_slice` is provided (e.g., OOS dates after running continuously from Dev start),
    portfolio drift runs causally across the full `raw_factors.index` and metrics are computed
    strictly over `eval_slice`.
    """
    sig_idx = eligible_mask.index
    slice_idx = sig_idx if eval_slice is None else sig_idx.intersection(eval_slice)

    ew_weights = build_ew_universe_weights(eligible_mask, min_assets=min_assets)
    ew_gross_bt = run_long_only_backtest(
        ew_weights, forward_returns, cost_per_side_bps=0.0, delisted_entities_by_date=delist_map
    )
    ew_base_bt = run_long_only_backtest(
        ew_weights,
        forward_returns,
        cost_per_side_bps=baseline_bps,
        delisted_entities_by_date=delist_map,
    )
    ew_gross_ret = ew_gross_bt.monthly["net_return"].loc[slice_idx]
    ew_base_ret = ew_base_bt.monthly["net_return"].loc[slice_idx]
    ew_net_met = compute_portfolio_metrics(ew_base_ret, risk_free_rate_annual=risk_free_rate_annual)
    ew_net_cagr = float(ew_net_met.get("cagr_pct", np.nan))
    bench_sub = benchmark_returns.loc[slice_idx]

    baseline_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    q5_monthly_by_factor: dict[str, pd.DataFrame] = {}
    ls_monthly_by_factor: dict[str, pd.DataFrame] = {}

    for name, raw in raw_factors.items():
        prep = preprocess_cross_section(
            raw,
            eligible_mask=eligible_mask,
            quantiles=winsor_quantiles,
            min_eligible=min_assets,
        )
        w_q5 = build_q5_target_weights(
            prep["raw"],
            eligible_mask=eligible_mask,
            n_quantiles=n_quantiles,
            min_assets=min_assets,
            buffer_hold_pct=buffer_hold_pct,
        )
        for bps in costs_bps_list:
            bt: BacktestResult = run_long_only_backtest(
                w_q5,
                forward_returns,
                cost_per_side_bps=float(bps),
                delisted_entities_by_date=delist_map,
            )
            m_df = bt.monthly.loc[slice_idx]
            met = compute_portfolio_metrics(
                monthly_net=m_df["net_return"],
                monthly_gross=m_df["gross_return"],
                two_way_turnover=m_df["two_way_turnover"],
                benchmark_returns=bench_sub,
                ew_universe_returns=ew_gross_ret,
                risk_free_rate_annual=risk_free_rate_annual,
            )
            gross_met = compute_portfolio_metrics(
                monthly_net=m_df["gross_return"],
                benchmark_returns=bench_sub,
                ew_universe_returns=ew_gross_ret,
                risk_free_rate_annual=risk_free_rate_annual,
            )
            active_ew_gross_s = m_df["net_return"] - ew_gross_ret
            active_ew_net_s = m_df["net_return"] - ew_base_ret
            ir_ew_net_ann = float(sharpe_ratio(active_ew_net_s, periods_per_year=12))
            ir_ew_gross_m = float(sharpe_ratio(active_ew_gross_s, periods_per_year=1))
            ir_ew_net_m = float(sharpe_ratio(active_ew_net_s, periods_per_year=1))

            is_primary = (
                stage in ("dev", "dev_ablation", "oos_holdout")
                and universe == "nifty500"
                and abs(float(bps) - float(baseline_bps)) < 1e-9
                and exec_price == "next_open"
                and abs(float(delisting_haircut)) < 1e-9
            )
            trial_type = "primary_strategy" if is_primary else "robustness_sweep"

            row = {
                "strategy": name,
                "portfolio_type": "Q5_long_only" if buffer_hold_pct is None else f"Q5_buf{int(round(buffer_hold_pct * 100))}",
                "is_tradable": True,
                "universe": universe,
                "exec_price": exec_price,
                "delisting_haircut": float(delisting_haircut),
                "cost_per_side_bps": float(bps),
                "buffer_hold_pct": buffer_hold_pct if buffer_hold_pct is not None else np.nan,
                "gross_cagr_pct": round(gross_met["cagr_pct"], 2),
                "gross_sharpe_rf": round(gross_met["sharpe_rf"], 3),
                "net_cagr_pct": round(met["cagr_pct"], 2),
                "ann_vol_pct": round(met["ann_vol_pct"], 2),
                "net_sharpe_rf": round(met["sharpe_rf"], 3),
                "net_sharpe_raw": round(met["sharpe_raw"], 3),
                "sortino_rf": round(met["sortino_rf"], 3),
                "max_drawdown_pct": round(met["max_drawdown_pct"], 2),
                "calmar": round(met["calmar"], 3),
                "avg_one_way_turnover_pct": round(met["avg_one_way_turnover_pct"], 2),
                "avg_two_way_turnover_pct": round(met["avg_two_way_turnover_pct"], 2),
                "avg_n_holdings": round(float(m_df["n_holdings"].mean()), 1),
                "active_cagr_vs_index_pct": round(met.get("active_cagr_vs_index_pct", np.nan), 2),
                "info_ratio_vs_index": round(met.get("info_ratio_vs_index", np.nan), 3),
                "active_cagr_vs_ew_pct": round(met.get("active_cagr_vs_ew_pct", np.nan), 2),
                "info_ratio_vs_ew": round(met.get("info_ratio_vs_ew", np.nan), 3),
                "active_cagr_vs_ew_net_pct": round(float(met["cagr_pct"]) - ew_net_cagr, 2),
                "info_ratio_vs_ew_net": round(ir_ew_net_ann, 3),
                "breakeven_vs_index_bps": round(met.get("breakeven_vs_index_bps", np.nan), 1),
                "breakeven_vs_ew_bps": round(met.get("breakeven_vs_ew_bps", np.nan), 1),
                "n_months": int(met["n_months"]),
            }
            sweep_rows.append(row)
            if abs(float(bps) - float(baseline_bps)) < 1e-9:
                baseline_rows.append(row)
                q5_monthly_by_factor[name] = m_df.copy()

            _record_trial(
                ledger,
                stage=stage,
                method="backtest_q5",
                params={
                    "factor": name,
                    "universe": universe,
                    "cost_per_side_bps": float(bps),
                    "exec_price": exec_price,
                    "delisting_haircut": float(delisting_haircut),
                    "buffer_hold_pct": buffer_hold_pct,
                },
                dataset_tag=dataset_tag,
                metrics={
                    "sharpe_monthly": float(sharpe_ratio(m_df["net_return"], periods_per_year=1)),
                    "ir_ew_gross_monthly": ir_ew_gross_m,
                    "ir_ew_net_monthly": ir_ew_net_m,
                    "sharpe_rf": float(met["sharpe_rf"]),
                    "net_cagr_pct": float(met["cagr_pct"]),
                },
                trial_type=trial_type,
            )

        if include_long_short:
            ls_df = run_long_short_diagnostic(
                prep["raw"],
                eligible_mask=eligible_mask,
                asset_returns=forward_returns,
                cost_per_side_bps=float(baseline_bps),
                n_quantiles=n_quantiles,
                min_assets=min_assets,
            ).loc[slice_idx]
            ls_monthly_by_factor[name] = ls_df.copy()
            ls_met = compute_portfolio_metrics(
                monthly_net=ls_df["net_return"],
                monthly_gross=ls_df["gross_return"],
                two_way_turnover=ls_df["two_way_turnover"],
                risk_free_rate_annual=0.0,  # dollar-neutral zero-financing spread
            )
            ls_gross_met = compute_portfolio_metrics(
                monthly_net=ls_df["gross_return"],
                risk_free_rate_annual=0.0,
            )
            baseline_rows.append(
                {
                    "strategy": f"{name} (Q5-Q1 LS)",
                    "portfolio_type": "Q5_minus_Q1_diagnostic",
                    "is_tradable": False,
                    "universe": universe,
                    "exec_price": exec_price,
                    "delisting_haircut": float(delisting_haircut),
                    "cost_per_side_bps": float(baseline_bps),
                    "buffer_hold_pct": np.nan,
                    "gross_cagr_pct": round(ls_gross_met["cagr_pct"], 2),
                    "gross_sharpe_rf": round(ls_gross_met["sharpe_raw"], 3),
                    "net_cagr_pct": round(ls_met["cagr_pct"], 2),
                    "ann_vol_pct": round(ls_met["ann_vol_pct"], 2),
                    "net_sharpe_rf": round(ls_met["sharpe_raw"], 3),
                    "net_sharpe_raw": round(ls_met["sharpe_raw"], 3),
                    "sortino_rf": round(ls_met["sortino_rf"], 3),
                    "max_drawdown_pct": round(ls_met["max_drawdown_pct"], 2),
                    "calmar": round(ls_met["calmar"], 3),
                    "avg_one_way_turnover_pct": round(ls_met["avg_one_way_turnover_pct"], 2),
                    "avg_two_way_turnover_pct": round(ls_met["avg_two_way_turnover_pct"], 2),
                    "avg_n_holdings": np.nan,
                    "active_cagr_vs_index_pct": np.nan,
                    "info_ratio_vs_index": np.nan,
                    "active_cagr_vs_ew_pct": np.nan,
                    "info_ratio_vs_ew": np.nan,
                    "active_cagr_vs_ew_net_pct": np.nan,
                    "info_ratio_vs_ew_net": np.nan,
                    "breakeven_vs_index_bps": np.nan,
                    "breakeven_vs_ew_bps": np.nan,
                    "n_months": int(ls_met["n_months"]),
                }
            )

    # Append EW-Universe (gross & net at baseline) and Benchmark rows
    for lbl, r_series, bt_res, c_bps, tradable in [
        ("EW-Universe (Gross)", ew_gross_ret, ew_gross_bt.monthly.loc[slice_idx], 0.0, True),
        (f"EW-Universe (Net {int(baseline_bps)}bps)", ew_base_ret, ew_base_bt.monthly.loc[slice_idx], float(baseline_bps), True),
    ]:
        m_ew = compute_portfolio_metrics(
            monthly_net=r_series,
            monthly_gross=ew_gross_ret,
            two_way_turnover=bt_res["two_way_turnover"],
            benchmark_returns=bench_sub,
            ew_universe_returns=ew_gross_ret,
            risk_free_rate_annual=risk_free_rate_annual,
        )
        baseline_rows.append(
            {
                "strategy": lbl,
                "portfolio_type": "benchmark_ew",
                "is_tradable": tradable,
                "universe": universe,
                "exec_price": exec_price,
                "delisting_haircut": float(delisting_haircut),
                "cost_per_side_bps": c_bps,
                "buffer_hold_pct": np.nan,
                "gross_cagr_pct": round(compute_portfolio_metrics(ew_gross_ret, risk_free_rate_annual=risk_free_rate_annual)["cagr_pct"], 2),
                "gross_sharpe_rf": round(compute_portfolio_metrics(ew_gross_ret, risk_free_rate_annual=risk_free_rate_annual)["sharpe_rf"], 3),
                "net_cagr_pct": round(m_ew["cagr_pct"], 2),
                "ann_vol_pct": round(m_ew["ann_vol_pct"], 2),
                "net_sharpe_rf": round(m_ew["sharpe_rf"], 3),
                "net_sharpe_raw": round(m_ew["sharpe_raw"], 3),
                "sortino_rf": round(m_ew["sortino_rf"], 3),
                "max_drawdown_pct": round(m_ew["max_drawdown_pct"], 2),
                "calmar": round(m_ew["calmar"], 3),
                "avg_one_way_turnover_pct": round(m_ew["avg_one_way_turnover_pct"], 2),
                "avg_two_way_turnover_pct": round(m_ew["avg_two_way_turnover_pct"], 2),
                "avg_n_holdings": round(float(bt_res["n_holdings"].mean()), 1),
                "active_cagr_vs_index_pct": round(m_ew.get("active_cagr_vs_index_pct", np.nan), 2),
                "info_ratio_vs_index": round(m_ew.get("info_ratio_vs_index", np.nan), 3),
                "active_cagr_vs_ew_pct": round(m_ew.get("active_cagr_vs_ew_pct", np.nan), 2),
                "info_ratio_vs_ew": round(m_ew.get("info_ratio_vs_ew", np.nan), 3),
                "active_cagr_vs_ew_net_pct": round(float(m_ew["cagr_pct"]) - ew_net_cagr, 2),
                "info_ratio_vs_ew_net": np.nan,
                "breakeven_vs_index_bps": round(m_ew.get("breakeven_vs_index_bps", np.nan), 1),
                "breakeven_vs_ew_bps": np.nan,
                "n_months": int(m_ew["n_months"]),
            }
        )

    m_idx = compute_portfolio_metrics(
        monthly_net=bench_sub,
        risk_free_rate_annual=risk_free_rate_annual,
    )
    baseline_rows.append(
        {
            "strategy": benchmark_label,
            "portfolio_type": "benchmark_index_pr",
            "is_tradable": True,
            "universe": universe,
            "exec_price": exec_price,
            "delisting_haircut": 0.0,
            "cost_per_side_bps": 0.0,
            "buffer_hold_pct": np.nan,
            "gross_cagr_pct": round(m_idx["cagr_pct"], 2),
            "gross_sharpe_rf": round(m_idx["sharpe_rf"], 3),
            "net_cagr_pct": round(m_idx["cagr_pct"], 2),
            "ann_vol_pct": round(m_idx["ann_vol_pct"], 2),
            "net_sharpe_rf": round(m_idx["sharpe_rf"], 3),
            "net_sharpe_raw": round(m_idx["sharpe_raw"], 3),
            "sortino_rf": round(m_idx["sortino_rf"], 3),
            "max_drawdown_pct": round(m_idx["max_drawdown_pct"], 2),
            "calmar": round(m_idx["calmar"], 3),
            "avg_one_way_turnover_pct": 0.0,
            "avg_two_way_turnover_pct": 0.0,
            "avg_n_holdings": np.nan,
            "active_cagr_vs_index_pct": 0.0,
            "info_ratio_vs_index": np.nan,
            "active_cagr_vs_ew_pct": np.nan,
            "info_ratio_vs_ew": np.nan,
            "active_cagr_vs_ew_net_pct": np.nan,
            "info_ratio_vs_ew_net": np.nan,
            "breakeven_vs_index_bps": np.nan,
            "breakeven_vs_ew_bps": np.nan,
            "n_months": int(m_idx["n_months"]),
        }
    )

    return {
        "portfolio_summary": pd.DataFrame(baseline_rows),
        "cost_sweep": pd.DataFrame(sweep_rows),
        "q5_monthly": q5_monthly_by_factor,
        "ls_monthly": ls_monthly_by_factor,
        "ew_monthly": ew_base_bt.monthly.loc[slice_idx],
        "ew_gross_monthly": ew_gross_bt.monthly.loc[slice_idx],
        "benchmark_monthly": bench_sub,
    }


def compute_strict_dev_decay(
    ctx: ResearchContext,
    dev_cal: pd.DataFrame,
    universe: str = "nifty500",
    horizons: tuple[int, ...] = (1, 5, 10, 21, 63, 126),
    min_assets: int = 20,
    winsor_quantiles: tuple[float, float] = (0.01, 0.99),
) -> pd.DataFrame:
    """Compute multi-horizon decay strictly inside Dev price history (zero OOS peeking)."""
    dev_last_exit = pd.Timestamp(dev_cal["exit_date"].max())
    dev_grids_mask = ctx.grids.dates <= dev_last_exit

    # Mask prices strictly <= dev_last_exit so future OOS prices never enter h=63/126 exits
    pos_map = {pd.Timestamp(d): i for i, d in enumerate(ctx.grids.dates)}
    max_pos = int(np.flatnonzero(dev_grids_mask)[-1])
    arr_open = ctx.grids.adj_open.to_numpy(dtype=float)
    arr_close = ctx.grids.adj_close.to_numpy(dtype=float)
    arr_tradable = ctx.grids.is_tradable.to_numpy(dtype=bool)
    n_assets = arr_open.shape[1]

    sig_dates = pd.DatetimeIndex(dev_cal["signal_date"])
    elig_mask = ctx.grids.universe_mask(universe).reindex(sig_dates).fillna(False)
    raw_factors = {k: v.reindex(sig_dates).where(elig_mask) for k, v in ctx.raw_factors_full.items()}

    horizon_returns: dict[int, pd.DataFrame] = {}
    for h in horizons:
        rows = []
        valid_dates = []
        for dt in sig_dates:
            pos = pos_map[pd.Timestamp(dt)]
            ep = pos + 1
            xp = pos + 1 + h
            if ep > max_pos or xp > max_pos:
                continue
            valid_dates.append(pd.Timestamp(dt))
            p_in = arr_open[ep]
            p_out = arr_open[xp]
            entry_ok = np.isfinite(p_in) & (p_in > 0) & arr_tradable[ep]
            normal_ok = entry_ok & np.isfinite(p_out) & (p_out > 0)
            r = np.full(n_assets, np.nan, dtype=float)
            r[normal_ok] = p_out[normal_ok] / p_in[normal_ok] - 1.0
            forced = np.flatnonzero(entry_ok & ~normal_ok)
            for idx in forced:
                win = arr_close[ep:xp, idx]
                offs = np.flatnonzero(np.isfinite(win) & (win > 0))
                last_px = float(win[offs[-1]]) if offs.size > 0 else float(p_in[idx])
                r[idx] = last_px / float(p_in[idx]) - 1.0
            rows.append(r)

        horizon_returns[h] = pd.DataFrame(
            np.vstack(rows) if rows else np.empty((0, n_assets)),
            index=pd.DatetimeIndex(valid_dates, name="signal_date"),
            columns=ctx.grids.entities,
        )

    decay_df = evaluate_factor_decay(
        raw_factors,
        elig_mask,
        horizon_returns,
        min_assets=min_assets,
        winsor_quantiles=winsor_quantiles,
    )
    return decay_df


def evaluate_mad_sensitivity(
    raw_factors: Mapping[str, pd.DataFrame],
    eligible_mask: pd.DataFrame,
    forward_returns: pd.DataFrame,
    min_assets: int = 20,
    mad_multiple: float = 5.0,
) -> pd.DataFrame:
    """Compare [1%, 99%] quantile winsorization vs 5*MAD clipping on Dev RankIC."""
    from factor_lab.evaluation.ic_analysis import compute_ic_series

    rows = []
    for method in ("quantile", "mad"):
        for name, raw in raw_factors.items():
            prep = preprocess_cross_section(
                raw,
                eligible_mask=eligible_mask,
                method=method,
                quantiles=(0.01, 0.99),
                mad_multiple=mad_multiple,
                min_eligible=min_assets,
            )
            s_ic = compute_ic_series(
                prep["pct_rank"], forward_returns, method="spearman", min_assets=min_assets
            )
            nw = newey_west_mean(s_ic)
            rows.append(
                {
                    "factor": name,
                    "winsor_method": "quantile_1_99" if method == "quantile" else "mad_5x",
                    "mean_rank_ic": round(float(nw.mean), 4),
                    "nw_t_stat": round(float(nw.t_stat), 3),
                    "nw_p_value": round(float(nw.p_value), 6),
                    "n_months": nw.n_obs,
                }
            )
    return pd.DataFrame(rows)
