"""Portfolio performance, drawdown, benchmark active return, and breakeven cost metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def compute_portfolio_metrics(
    monthly_net: pd.Series,
    monthly_gross: pd.Series | None = None,
    two_way_turnover: pd.Series | None = None,
    benchmark_returns: pd.Series | None = None,
    ew_universe_returns: pd.Series | None = None,
    risk_free_rate_annual: float = 0.06,
) -> dict[str, float]:
    """Compute annualized return, vol, Sharpe, Sortino, MaxDD, Calmar, IR, and breakeven bps."""
    r = pd.Series(monthly_net, dtype=float).dropna()
    n = len(r)
    if n < 2:
        return {}

    rf_m = (1.0 + risk_free_rate_annual) ** (1.0 / 12.0) - 1.0
    wealth = (1.0 + r).cumprod()
    cagr = float(wealth.iloc[-1] ** (12.0 / n) - 1.0)
    ann_vol = float(r.std(ddof=1) * math.sqrt(12.0))

    ex_rf = r - rf_m
    sharpe = float(ex_rf.mean() / r.std(ddof=1) * math.sqrt(12.0)) if r.std(ddof=1) > 0 else math.nan

    downside = np.minimum(ex_rf.to_numpy(float), 0.0)
    down_dev = math.sqrt(float(np.mean(downside**2))) * math.sqrt(12.0)
    sortino = float(ex_rf.mean() * 12.0 / down_dev) if down_dev > 0 else math.nan

    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else math.nan

    metrics: dict[str, float] = {
        "n_months": float(n),
        "cagr_pct": cagr * 100.0,
        "ann_vol_pct": ann_vol * 100.0,
        "sharpe_rf": sharpe,
        "sharpe_raw": float(r.mean() / r.std(ddof=1) * math.sqrt(12.0)) if r.std(ddof=1) > 0 else math.nan,
        "sortino_rf": sortino,
        "max_drawdown_pct": max_dd * 100.0,
        "calmar": calmar,
    }

    if two_way_turnover is not None:
        t = two_way_turnover.reindex(r.index).dropna()
        metrics["avg_two_way_turnover_pct"] = float(t.mean() * 100.0) if not t.empty else 0.0
        metrics["avg_one_way_turnover_pct"] = float((t.mean() / 2.0) * 100.0) if not t.empty else 0.0

    if benchmark_returns is not None:
        b = benchmark_returns.reindex(r.index).dropna()
        common = r.index.intersection(b.index)
        if len(common) >= 2:
            active = r.loc[common] - b.loc[common]
            b_cagr = float((1.0 + b.loc[common]).prod() ** (12.0 / len(common)) - 1.0)
            te = float(active.std(ddof=1) * math.sqrt(12.0))
            metrics["active_cagr_vs_index_pct"] = (cagr - b_cagr) * 100.0
            metrics["info_ratio_vs_index"] = float(active.mean() / active.std(ddof=1) * math.sqrt(12.0)) if te > 0 else math.nan
            if monthly_gross is not None and two_way_turnover is not None:
                g = monthly_gross.reindex(common)
                t = two_way_turnover.reindex(common)
                mean_turn = float(t.mean())
                if mean_turn > 0:
                    metrics["breakeven_vs_index_bps"] = float(((g - b.loc[common]).mean() / mean_turn) * 10_000.0)
                else:
                    metrics["breakeven_vs_index_bps"] = math.inf

    if ew_universe_returns is not None:
        ew = ew_universe_returns.reindex(r.index).dropna()
        common = r.index.intersection(ew.index)
        if len(common) >= 2:
            active_ew = r.loc[common] - ew.loc[common]
            ew_cagr = float((1.0 + ew.loc[common]).prod() ** (12.0 / len(common)) - 1.0)
            te_ew = float(active_ew.std(ddof=1) * math.sqrt(12.0))
            metrics["active_cagr_vs_ew_pct"] = (cagr - ew_cagr) * 100.0
            metrics["info_ratio_vs_ew"] = float(active_ew.mean() / active_ew.std(ddof=1) * math.sqrt(12.0)) if te_ew > 0 else math.nan
            if monthly_gross is not None and two_way_turnover is not None:
                g = monthly_gross.reindex(common)
                t = two_way_turnover.reindex(common)
                mean_turn = float(t.mean())
                if mean_turn > 0:
                    metrics["breakeven_vs_ew_bps"] = float(((g - ew.loc[common]).mean() / mean_turn) * 10_000.0)
                else:
                    metrics["breakeven_vs_ew_bps"] = math.inf

    return metrics
