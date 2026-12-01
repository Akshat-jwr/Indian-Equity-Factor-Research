"""Strict cross-sectional winsorization, percentile rank, z-score, and diagnostics."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


def winsorize_cross_section(
    raw_wide: pd.DataFrame,
    method: Literal["quantile", "mad"] = "quantile",
    quantiles: tuple[float, float] = (0.01, 0.99),
    mad_multiple: float = 5.0,
) -> pd.DataFrame:
    """Clip factor values strictly within each cross-sectional date `t` (axis=1)."""
    if method == "quantile":
        lo = raw_wide.quantile(quantiles[0], axis=1)
        hi = raw_wide.quantile(quantiles[1], axis=1)
        return raw_wide.clip(lower=lo, upper=hi, axis=0)
    if method == "mad":
        med = raw_wide.median(axis=1)
        mad = raw_wide.sub(med, axis=0).abs().median(axis=1) * 1.4826
        lo = med - mad_multiple * mad
        hi = med + mad_multiple * mad
        return raw_wide.clip(lower=lo, upper=hi, axis=0)
    raise ValueError(f"Unknown winsorization method: {method!r}")


def rank_cross_section(wide: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank `u_{i,t} in (0, 1]` strictly per date."""
    n_valid = wide.notna().sum(axis=1)
    ranks = wide.rank(axis=1, method="average", ascending=True)
    return ranks.div(n_valid.where(n_valid > 0), axis=0)


def zscore_cross_section(wide: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score `(x - mean_t) / std_t` strictly per date."""
    mean = wide.mean(axis=1)
    std = wide.std(axis=1, ddof=1)
    centered = wide.sub(mean, axis=0)
    return centered.div(std.where(std > 0), axis=0).where(wide.notna())


def preprocess_cross_section(
    raw_wide: pd.DataFrame,
    eligible_mask: pd.DataFrame | None = None,
    method: Literal["quantile", "mad"] = "quantile",
    quantiles: tuple[float, float] = (0.01, 0.99),
    mad_multiple: float = 5.0,
    min_eligible: int = 20,
) -> dict[str, pd.DataFrame]:
    """Run full strictly-cross-sectional preprocessing at each date `t`.

    Non-eligible cells are masked out BEFORE computing winsorization bounds, ranks,
    and z-scores so excluded stocks never contaminate eligible cross-sections.
    """
    masked = raw_wide.where(eligible_mask) if eligible_mask is not None else raw_wide.copy()
    valid_cnt = masked.notna().sum(axis=1)
    masked = masked.where(valid_cnt >= min_eligible)

    wins = winsorize_cross_section(
        masked, method=method, quantiles=quantiles, mad_multiple=mad_multiple
    )
    pct_rank = rank_cross_section(wins)
    zscore = zscore_cross_section(wins)
    return {
        "raw": masked,
        "winsorized": wins,
        "pct_rank": pct_rank,
        "zscore": zscore,
    }


def compute_factor_diagnostics(
    factor_matrices: dict[str, pd.DataFrame],
    eligible_mask: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-factor coverage, distribution stats, rank autocorr, and 5x5 Spearman matrix."""
    names = list(factor_matrices.keys())
    elig_cnt = eligible_mask.sum(axis=1).replace(0, np.nan)

    diag_rows = []
    ranked_mats: dict[str, pd.DataFrame] = {}
    for name in names:
        raw = factor_matrices[name].where(eligible_mask)
        prep = preprocess_cross_section(raw, eligible_mask=eligible_mask)
        wins = prep["winsorized"]
        ranked = wins.rank(axis=1, method="average")
        ranked_mats[name] = ranked

        cov = (raw.notna().sum(axis=1) / elig_cnt).mean() * 100.0
        vals = wins.to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        s_vals = pd.Series(vals)

        # Month-to-month cross-sectional Spearman rank autocorrelation
        autocorr_series = ranked.corrwith(ranked.shift(1), axis=1)
        diag_rows.append(
            {
                "factor": name,
                "mean_coverage_pct": round(float(cov), 2),
                "mean_wins": round(float(s_vals.mean()), 4),
                "std_wins": round(float(s_vals.std(ddof=1)), 4),
                "skew_wins": round(float(s_vals.skew()), 3),
                "kurt_excess_wins": round(float(s_vals.kurt()), 3),
                "rank_autocorr_1m": round(float(autocorr_series.mean()), 4),
                "n_dates": int(wins.notna().any(axis=1).sum()),
            }
        )

    summary_df = pd.DataFrame(diag_rows)

    corr_mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for n1 in names:
        for n2 in names:
            if n1 == n2:
                corr_mat.loc[n1, n2] = 1.0
            else:
                c = ranked_mats[n1].corrwith(ranked_mats[n2], axis=1).mean()
                corr_mat.loc[n1, n2] = round(float(c), 4)

    return summary_df, corr_mat
