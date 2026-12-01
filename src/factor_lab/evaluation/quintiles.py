"""Quintile portfolio sorts (Q1..Q5), Q5-Q1 spread, and monotonicity tests."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from factor_lab.evaluation.inference import newey_west_mean


def assign_quintiles(
    factor_values: pd.DataFrame,
    eligible_mask: pd.DataFrame | None = None,
    n_quantiles: int = 5,
    min_assets: int = 20,
) -> pd.DataFrame:
    """Assign each eligible asset into equal-count quintiles `1..n_quantiles` per date.

    Deterministic tie-breaking uses column order (`method='first'`), strictly within each date.
    """
    vals = factor_values.where(eligible_mask) if eligible_mask is not None else factor_values.copy()
    count = vals.notna().sum(axis=1)
    ranks = vals.rank(axis=1, method="first", ascending=True)
    q = np.ceil(ranks.mul(n_quantiles).div(count, axis=0))
    return q.where(count >= max(min_assets, n_quantiles), np.nan)


def compute_quintile_monthly_returns(
    factor_values: pd.DataFrame,
    eligible_mask: pd.DataFrame,
    forward_returns: pd.DataFrame,
    n_quantiles: int = 5,
    min_assets: int = 20,
) -> pd.DataFrame:
    """Equal-weighted gross monthly returns for Q1..Q5 and non-tradable Q5-Q1 spread."""
    common_dates = factor_values.index.intersection(forward_returns.index)
    common_cols = factor_values.columns.intersection(forward_returns.columns)
    f = factor_values.loc[common_dates, common_cols]
    m = eligible_mask.loc[common_dates, common_cols]
    r = forward_returns.loc[common_dates, common_cols]

    q = assign_quintiles(f, eligible_mask=m, n_quantiles=n_quantiles, min_assets=min_assets)
    cols = {}
    for k in range(1, n_quantiles + 1):
        cols[f"Q{k}"] = r.where(q == k).mean(axis=1, skipna=True)
    out = pd.DataFrame(cols, index=common_dates)
    out["Q5_minus_Q1"] = out[f"Q{n_quantiles}"] - out["Q1"]
    return out


def evaluate_quintile_sorts(
    raw_factors: Mapping[str, pd.DataFrame],
    eligible_mask: pd.DataFrame,
    forward_returns: pd.DataFrame,
    n_quantiles: int = 5,
    min_assets: int = 20,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate Q1..Q5 gross returns, monotonicity, and Q5-Q1 Newey-West stats."""
    rows = []
    returns_by_factor: dict[str, pd.DataFrame] = {}

    for name, raw in raw_factors.items():
        q_rets = compute_quintile_monthly_returns(
            raw, eligible_mask, forward_returns, n_quantiles=n_quantiles, min_assets=min_assets
        )
        returns_by_factor[name] = q_rets

        ann_means = {}
        for k in range(1, n_quantiles + 1):
            s = q_rets[f"Q{k}"].dropna()
            ann_means[f"Q{k}_ann_ret_pct"] = float(((1.0 + s).prod() ** (12.0 / len(s)) - 1.0) * 100.0) if len(s) > 0 else np.nan
            ann_means[f"Q{k}_mean_monthly_pct"] = float(s.mean() * 100.0) if len(s) > 0 else np.nan

        q_means_vec = [ann_means[f"Q{k}_ann_ret_pct"] for k in range(1, n_quantiles + 1)]
        mono_rho = float(spearmanr(np.arange(1, n_quantiles + 1), q_means_vec).statistic)
        adj_wins = int(
            sum(q_means_vec[i + 1] > q_means_vec[i] for i in range(n_quantiles - 1))
        )

        spread_nw = newey_west_mean(q_rets["Q5_minus_Q1"])
        rows.append(
            {
                "factor": name,
                **{f"Q{k}_ann_ret_pct": round(ann_means[f"Q{k}_ann_ret_pct"], 2) for k in range(1, n_quantiles + 1)},
                "Q5_Q1_mean_monthly_pct": round(spread_nw.mean * 100.0, 3),
                "Q5_Q1_ann_spread_pct": round(ann_means["Q5_ann_ret_pct"] - ann_means["Q1_ann_ret_pct"], 2),
                "Q5_Q1_nw_t": round(spread_nw.t_stat, 3),
                "Q5_Q1_nw_p": round(spread_nw.p_value, 4),
                "monotonicity_spearman": round(mono_rho, 3),
                "adjacent_step_wins": adj_wins,
                "n_months": spread_nw.n_obs,
                "is_tradable_long_short": False,
            }
        )

    return pd.DataFrame(rows), returns_by_factor
