"""End-to-end synthetic pipeline verification (Mode A planted signal & Mode B null FPR)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_lab.data.panel_builder import build_rebalance_calendar, compute_monthly_forward_returns
from factor_lab.evaluation.ic_analysis import compute_ic_series, evaluate_factors_ic
from factor_lab.evaluation.inference import newey_west_mean
from factor_lab.evaluation.quintiles import evaluate_quintile_sorts
from factor_lab.factors import CORE_FACTOR_NAMES, compute_all_factors
from factor_lab.factors.preprocess import preprocess_cross_section
from factor_lab.synthetic.generator import generate_synthetic_daily_panel


def run_mode_a_planted_verification(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full factor evaluation + quintile sort on Mode A planted momentum + 4 noise factors."""
    ds = generate_synthetic_daily_panel(
        n_stocks=200,
        n_years=10,
        mode="planted",
        signal_strength=0.045,
        n_noise_factors=4,
        seed=seed,
    )
    cal = build_rebalance_calendar(ds.grids.dates)
    # Drop first 12 months warmup so mom_12_1 has full 252-day window
    eval_cal = cal.iloc[12:].reset_index(drop=True)
    sig_dates = pd.DatetimeIndex(eval_cal["signal_date"])

    fwd_rets, _ = compute_monthly_forward_returns(ds.grids, eval_cal, exec_price="next_open")
    elig_mask = ds.grids.universe_mask("nifty500").reindex(sig_dates).fillna(False)

    real_factors = compute_all_factors(
        ds.grids, dates=sig_dates, universe="nifty500", factor_names=("mom_12_1",)
    )
    factors = {
        "mom_12_1": real_factors["mom_12_1"],
        **{k: v.reindex(sig_dates) for k, v in ds.noise_factors.items()},
    }

    ic_summary, _, _ = evaluate_factors_ic(factors, elig_mask, fwd_rets)
    q_summary, _ = evaluate_quintile_sorts(factors, elig_mask, fwd_rets)
    merged = ic_summary.merge(
        q_summary[["factor", "Q1_ann_ret_pct", "Q5_ann_ret_pct", "Q5_Q1_ann_spread_pct", "monotonicity_spearman"]],
        on="factor",
        how="left",
    )
    merged["mode"] = "Mode_A_Planted"
    return merged, q_summary


def run_mode_b_null_calibration(
    n_seeds: int = 200,
    seed_offset: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Mode B pure-null calibration across `n_seeds` Monte Carlo return permutations.

    Generates a pure random-walk 10-year daily panel (`mode="null"`), computes all 5 real
    factors (`mom_12_1`, `rev_1m`, `low_vol_60d`, `amihud_60d`, `turnover_surprise`), and
    evaluates the empirical false-positive rate across `n_seeds` cross-sectional forward-return
    permutations (strict null hypothesis where predictive power is identically zero).
    """
    ds = generate_synthetic_daily_panel(
        n_stocks=200,
        n_years=10,
        mode="null",
        signal_strength=0.0,
        n_noise_factors=0,
        seed=seed_offset,
    )
    cal = build_rebalance_calendar(ds.grids.dates)
    eval_cal = cal.iloc[12:].reset_index(drop=True)
    sig_dates = pd.DatetimeIndex(eval_cal["signal_date"])

    fwd_rets, _ = compute_monthly_forward_returns(ds.grids, eval_cal, exec_price="next_open")
    elig_mask = ds.grids.universe_mask("nifty500").reindex(sig_dates).fillna(False)
    raw_factors = compute_all_factors(
        ds.grids, dates=sig_dates, universe="nifty500", factor_names=CORE_FACTOR_NAMES
    )
    prep_ranks = {
        name: preprocess_cross_section(raw_factors[name], eligible_mask=elig_mask)["pct_rank"]
        for name in CORE_FACTOR_NAMES
    }

    rng = np.random.default_rng(seed_offset)
    fwd_arr = fwd_rets.to_numpy(dtype=float)
    n_months, n_assets = fwd_arr.shape

    trial_rows = []
    for s in range(n_seeds):
        perm = np.empty_like(fwd_arr)
        for m in range(n_months):
            perm[m] = fwd_arr[m, rng.permutation(n_assets)]
        perm_df = pd.DataFrame(perm, index=fwd_rets.index, columns=fwd_rets.columns)

        for name in CORE_FACTOR_NAMES:
            ic_s = compute_ic_series(prep_ranks[name], perm_df, method="spearman")
            nw = newey_west_mean(ic_s)
            trial_rows.append(
                {
                    "seed": s,
                    "factor": name,
                    "mean_rank_ic": nw.mean,
                    "nw_t_stat": nw.t_stat,
                    "nw_p_value": nw.p_value,
                    "reject_05": bool(nw.p_value < 0.05),
                }
            )

    trials_df = pd.DataFrame(trial_rows)
    calib = (
        trials_df.groupby("factor", as_index=False)
        .agg(
            n_trials=("seed", "count"),
            mean_rank_ic=("mean_rank_ic", "mean"),
            empirical_fpr_at_05=("reject_05", "mean"),
            mean_abs_t=("nw_t_stat", lambda s: float(np.mean(np.abs(s)))),
        )
    )
    overall_row = pd.DataFrame(
        [
            {
                "factor": "ALL_5_POOLED",
                "n_trials": len(trials_df),
                "mean_rank_ic": float(trials_df["mean_rank_ic"].mean()),
                "empirical_fpr_at_05": float(trials_df["reject_05"].mean()),
                "mean_abs_t": float(trials_df["nw_t_stat"].abs().mean()),
            }
        ]
    )
    calib = pd.concat([calib, overall_row], ignore_index=True)
    return calib, trials_df
