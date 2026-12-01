"""Forward IC decay across horizons h in {1, 5, 10, 21, 63, 126} trading days."""

from __future__ import annotations

import math
from collections.abc import Mapping

import pandas as pd

from factor_lab.evaluation.ic_analysis import compute_ic_series
from factor_lab.evaluation.inference import default_nw_lags, newey_west_mean
from factor_lab.factors.preprocess import preprocess_cross_section


def evaluate_factor_decay(
    raw_factors: Mapping[str, pd.DataFrame],
    eligible_mask: pd.DataFrame,
    horizon_returns: Mapping[int, pd.DataFrame],
    min_assets: int = 20,
    winsor_quantiles: tuple[float, float] = (0.01, 0.99),
) -> pd.DataFrame:
    """Compute Mean RankIC, Newey-West SE, and t-stat across multi-day horizons."""
    rows = []
    for name, raw in raw_factors.items():
        prep = preprocess_cross_section(
            raw,
            eligible_mask=eligible_mask,
            quantiles=winsor_quantiles,
            min_eligible=min_assets,
        )
        for h, fwd in sorted(horizon_returns.items()):
            s_ic = compute_ic_series(
                prep["pct_rank"], fwd, method="spearman", min_assets=min_assets
            )
            # Monthly signal dates (~21 trading days apart): overlap is max(0, ceil(h/21) - 1)
            overlap_months = max(1, math.ceil(h / 21))
            lags = default_nw_lags(len(s_ic.dropna()), overlap_horizon=overlap_months)
            nw = newey_west_mean(s_ic, lags=lags)
            rows.append(
                {
                    "factor": name,
                    "horizon_days": int(h),
                    "mean_rank_ic": nw.mean,
                    "nw_se": nw.std_error,
                    "nw_t_stat": nw.t_stat,
                    "nw_p_value": nw.p_value,
                    "nw_lags": nw.lags,
                    "n_dates": nw.n_obs,
                }
            )
    return pd.DataFrame(rows)
