"""Monthly Pearson IC, Spearman RankIC, ICIR, hit rate, and Newey-West factor screening."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from factor_lab.evaluation.inference import benjamini_hochberg, newey_west_mean
from factor_lab.factors.preprocess import preprocess_cross_section


def compute_ic_series(
    factor_values: pd.DataFrame,
    forward_returns: pd.DataFrame,
    method: str = "spearman",
    min_assets: int = 20,
) -> pd.Series:
    """Compute monthly cross-sectional IC between `factor_values` and `forward_returns`."""
    if method not in ("pearson", "spearman"):
        raise ValueError("method must be 'pearson' or 'spearman'")

    common_dates = factor_values.index.intersection(forward_returns.index)
    common_cols = factor_values.columns.intersection(forward_returns.columns)
    x = factor_values.loc[common_dates, common_cols]
    y = forward_returns.loc[common_dates, common_cols]

    both = x.notna() & y.notna()
    x = x.where(both)
    y = y.where(both)
    if method == "spearman":
        x = x.rank(axis=1, method="average")
        y = y.rank(axis=1, method="average")

    a = x.to_numpy(dtype=float)
    b = y.to_numpy(dtype=float)
    n = both.to_numpy().sum(axis=1)
    safe_n = np.where(n > 0, n, 1)
    a = a - (np.nansum(a, axis=1) / safe_n)[:, None]
    b = b - (np.nansum(b, axis=1) / safe_n)[:, None]
    cov = np.nansum(a * b, axis=1)
    scale = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / scale
    corr[(n < min_assets) | (scale == 0.0)] = np.nan
    return pd.Series(corr, index=common_dates, name=f"ic_{method}")


def evaluate_factors_ic(
    raw_factors: Mapping[str, pd.DataFrame],
    eligible_mask: pd.DataFrame,
    forward_returns: pd.DataFrame,
    min_assets: int = 20,
    winsor_quantiles: tuple[float, float] = (0.01, 0.99),
    nw_lags: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Pearson IC (on winsorized z-scores) and Spearman RankIC across factors.

    Returns `(summary_df, rank_ic_timeseries_df, pearson_ic_timeseries_df)`.
    """
    rank_ic_cols: dict[str, pd.Series] = {}
    pearson_ic_cols: dict[str, pd.Series] = {}
    rows = []

    for name, raw in raw_factors.items():
        prep = preprocess_cross_section(
            raw,
            eligible_mask=eligible_mask,
            quantiles=winsor_quantiles,
            min_eligible=min_assets,
        )
        s_rank = compute_ic_series(prep["pct_rank"], forward_returns, method="spearman", min_assets=min_assets)
        s_pear = compute_ic_series(prep["zscore"], forward_returns, method="pearson", min_assets=min_assets)
        rank_ic_cols[name] = s_rank
        pearson_ic_cols[name] = s_pear

        nw_auto = newey_west_mean(s_rank, lags=nw_lags, overlap_horizon=1)
        nw_pear = newey_west_mean(s_pear, lags=nw_lags, overlap_horizon=1)
        nw_l3 = newey_west_mean(s_rank, lags=3)
        nw_l6 = newey_west_mean(s_rank, lags=6)

        clean_rank = s_rank.dropna()
        sd_rank = float(clean_rank.std(ddof=1)) if len(clean_rank) > 1 else math.nan
        icir_ann = (nw_auto.mean / sd_rank * math.sqrt(12.0)) if sd_rank and np.isfinite(sd_rank) else math.nan
        hit_rate = float((clean_rank > 0).mean() * 100.0) if len(clean_rank) > 0 else math.nan

        rows.append(
            {
                "factor": name,
                "mean_pearson_ic": nw_pear.mean,
                "pearson_nw_t": nw_pear.t_stat,
                "mean_rank_ic": nw_auto.mean,
                "std_rank_ic": sd_rank,
                "icir_annual": icir_ann,
                "hit_rate_pct": hit_rate,
                "nw_t_stat": nw_auto.t_stat,
                "nw_p_value": nw_auto.p_value,
                "nw_lags": nw_auto.lags,
                "nw_t_lag3": nw_l3.t_stat,
                "nw_t_lag6": nw_l6.t_stat,
                "n_months": nw_auto.n_obs,
            }
        )

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["bh_q_value"] = benjamini_hochberg(summary["nw_p_value"].to_numpy())
        summary["sig_q05"] = summary["bh_q_value"] < 0.05
        summary["sig_q10"] = summary["bh_q_value"] < 0.10

    return (
        summary,
        pd.DataFrame(rank_ic_cols),
        pd.DataFrame(pearson_ic_cols),
    )
