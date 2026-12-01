"""Monthly-rebalanced Indian cash-equity backtester with exact weight drift and delistings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from factor_lab.backtest.costs import apply_transaction_cost, compute_turnover
from factor_lab.evaluation.quintiles import assign_quintiles


@dataclass(frozen=True)
class BacktestResult:
    monthly: pd.DataFrame
    target_weights: pd.DataFrame
    drifted_weights: pd.DataFrame


def build_q5_target_weights(
    factor_scores: pd.DataFrame,
    eligible_mask: pd.DataFrame,
    n_quantiles: int = 5,
    min_assets: int = 20,
    buffer_hold_pct: float | None = None,
) -> pd.DataFrame:
    """Build equal-weight Q5 long-only target weights, with optional Dev-frozen hysteresis buffer.

    If `buffer_hold_pct` is None: standard equal-weight top quintile (`Q5`, top 20%).
    If `buffer_hold_pct` is set (e.g. `0.30`): stocks enter at top `1/n_quantiles` (top 20%),
    and currently held eligible stocks stay in the portfolio as long as their percentile rank
    is `>= 1 - buffer_hold_pct` (top 30%). All selected holdings are equal-weighted.
    """
    scores = factor_scores.where(eligible_mask)
    if buffer_hold_pct is None:
        q = assign_quintiles(scores, eligible_mask=eligible_mask, n_quantiles=n_quantiles, min_assets=min_assets)
        sel = q == n_quantiles
        row_sums = sel.sum(axis=1)
        weights = sel.astype(float).div(row_sums.where(row_sums > 0), axis=0).fillna(0.0)
        return weights

    # Hysteresis buffer path (strictly causal month-by-month loop)
    enter_cut = 1.0 - (1.0 / n_quantiles)
    hold_cut = 1.0 - float(buffer_hold_pct)
    n_valid = scores.notna().sum(axis=1)
    pct_rank = scores.rank(axis=1, method="first", ascending=True).div(
        n_valid.where(n_valid > 0), axis=0
    )

    weights_rows = []
    prev_held: set[str] = set()
    cols = scores.columns
    for dt in scores.index:
        if int(n_valid.loc[dt]) < max(min_assets, n_quantiles):
            weights_rows.append(np.zeros(len(cols), dtype=float))
            prev_held = set()
            continue
        r_row = pct_rank.loc[dt]
        enter = set(cols[r_row > enter_cut])
        hold = set(cols[r_row >= hold_cut]) & prev_held
        selected = enter | hold
        w = np.zeros(len(cols), dtype=float)
        if selected:
            sel_mask = cols.isin(selected)
            w[sel_mask] = 1.0 / len(selected)
        weights_rows.append(w)
        prev_held = selected

    return pd.DataFrame(np.vstack(weights_rows), index=scores.index, columns=cols)


def build_ew_universe_weights(
    eligible_mask: pd.DataFrame,
    min_assets: int = 20,
) -> pd.DataFrame:
    """Equal-weighted eligible universe target weights (separates equal-weight size effect)."""
    cnt = eligible_mask.sum(axis=1)
    valid = eligible_mask.where(cnt >= min_assets, False)
    w = valid.astype(float).div(cnt.where(cnt >= min_assets), axis=0).fillna(0.0)
    return w


def run_long_only_backtest(
    target_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    cost_per_side_bps: float = 20.0,
    delisted_entities_by_date: dict[pd.Timestamp, set[str]] | None = None,
) -> BacktestResult:
    """Simulate monthly-rebalanced portfolio with exact intra-month price drift & costs.

    At rebalance `m` (executed at `t_m + 1`):
    1. Compare `w_target[m]` against `w_drifted[m-]`.
    2. Compute `turnover_m = sum_i |w_target[i, m] - w_drifted[i, m-]|`.
    3. Earn gross return `R_gross[m+1] = sum_i w_target[i, m] * R[i, m+1]`.
    4. Net return `R_net[m+1] = R_gross[m+1] - (cost_per_side_bps / 10_000) * turnover_m`.
    5. Drift surviving positions forward: `w_drifted[i] = w_target[i] * (1 + R[i]) / (1 + R_gross)`.
       Assets that forced-exit mid-month leave zero share weight (`w_drifted = 0.0`).
    """
    common_dates = target_weights.index.intersection(asset_returns.index)
    common_cols = target_weights.columns.intersection(asset_returns.columns)
    w_tgt = target_weights.loc[common_dates, common_cols].fillna(0.0).to_numpy(dtype=float)
    r_mat = asset_returns.loc[common_dates, common_cols].to_numpy(dtype=float)

    n_months, n_assets = w_tgt.shape
    w_drifted_prev = np.zeros(n_assets, dtype=float)
    drifted_rows = np.zeros_like(w_tgt)
    records = []

    for m_idx, dt in enumerate(common_dates):
        wt = w_tgt[m_idx].copy()
        # Any target weight > 0 requires finite asset return in this holding window
        r_row = r_mat[m_idx]
        tradable = np.isfinite(r_row)
        wt = np.where(tradable, wt, 0.0)
        w_sum = wt.sum()
        if w_sum > 0:
            wt = wt / w_sum

        drifted_rows[m_idx] = w_drifted_prev
        turnover = compute_turnover(wt, w_drifted_prev)

        r_clean = np.where(tradable, r_row, 0.0)
        gross_ret = float(np.dot(wt, r_clean))
        net_ret, cost_drag = apply_transaction_cost(gross_ret, turnover, cost_per_side_bps)

        # Update drifted weights at the end of month m+1 (right before rebalance m+1)
        if w_sum > 0 and (1.0 + gross_ret) > 0:
            w_next = wt * (1.0 + r_clean) / (1.0 + gross_ret)
            if delisted_entities_by_date and pd.Timestamp(dt) in delisted_entities_by_date:
                gone = delisted_entities_by_date[pd.Timestamp(dt)]
                for col_i, eid in enumerate(common_cols):
                    if eid in gone:
                        w_next[col_i] = 0.0
        else:
            w_next = np.zeros(n_assets, dtype=float)

        records.append(
            {
                "signal_date": pd.Timestamp(dt),
                "gross_return": gross_ret,
                "net_return": net_ret,
                "cost_drag": cost_drag,
                "two_way_turnover": turnover,
                "one_way_turnover": turnover / 2.0,
                "n_holdings": int((wt > 0).sum()),
            }
        )
        w_drifted_prev = w_next

    monthly = pd.DataFrame(records).set_index("signal_date")
    return BacktestResult(
        monthly=monthly,
        target_weights=pd.DataFrame(w_tgt, index=common_dates, columns=common_cols),
        drifted_weights=pd.DataFrame(drifted_rows, index=common_dates, columns=common_cols),
    )


def run_long_short_diagnostic(
    factor_scores: pd.DataFrame,
    eligible_mask: pd.DataFrame,
    asset_returns: pd.DataFrame,
    cost_per_side_bps: float = 20.0,
    n_quantiles: int = 5,
    min_assets: int = 20,
) -> pd.DataFrame:
    """Compute Q5 - Q1 long-short spread (gross & net), labeled strictly non-tradable diagnostic."""
    q = assign_quintiles(
        factor_scores, eligible_mask=eligible_mask, n_quantiles=n_quantiles, min_assets=min_assets
    )
    common = q.index.intersection(asset_returns.index)
    cols = q.columns.intersection(asset_returns.columns)
    q = q.loc[common, cols]
    r = asset_returns.loc[common, cols]

    w_long = (q == n_quantiles).astype(float)
    w_long = w_long.div(w_long.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    w_short = (q == 1).astype(float)
    w_short = w_short.div(w_short.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    res_long = run_long_only_backtest(w_long, r, cost_per_side_bps=cost_per_side_bps)
    res_short = run_long_only_backtest(w_short, r, cost_per_side_bps=0.0)

    gross_ls = res_long.monthly["gross_return"] - res_short.monthly["gross_return"]
    tot_turnover = res_long.monthly["two_way_turnover"] + res_short.monthly["two_way_turnover"]
    cost_drag = (cost_per_side_bps / 10_000.0) * tot_turnover
    return pd.DataFrame(
        {
            "gross_return": gross_ls,
            "net_return": gross_ls - cost_drag,
            "cost_drag": cost_drag,
            "two_way_turnover": tot_turnover,
            "is_tradable_strategy": False,
        },
        index=common,
    )
