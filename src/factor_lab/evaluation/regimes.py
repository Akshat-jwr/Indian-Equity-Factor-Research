"""Causal market regime labeling (Bull/Bear, High-Vol/Low-Vol) and split evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_lab.evaluation.inference import newey_west_mean, sharpe_ratio


def build_causal_regime_labels(
    bench_df: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    index_name: str = "Nifty 500",
    trend_days: int = 252,
    vol_days: int = 60,
    min_expanding_obs: int = 126,
) -> pd.DataFrame:
    """Assign strictly causal regime labels as of each rebalance signal date `t_m`.

    - `trend_regime`: `Bull` if trailing 252d benchmark return >= 0 else `Bear`
    - `vol_regime`: `High-Vol` if trailing 60d benchmark vol > expanding median up to `t_m`
    """
    sub = bench_df[bench_df["index_name"] == index_name].copy()
    sub["date"] = pd.to_datetime(sub["date"]).dt.normalize().astype("datetime64[ns]")
    sub = sub.drop_duplicates(subset=["date"]).set_index("date").sort_index()

    ret = sub["close"].pct_change(fill_method=None)
    ret_12m = sub["close"] / sub["close"].shift(trend_days) - 1.0
    vol_60d = ret.rolling(vol_days, min_periods=45).std(ddof=1) * np.sqrt(252.0)
    vol_med_expanding = vol_60d.expanding(min_periods=min_expanding_obs).median()

    rows = []
    for dt in pd.DatetimeIndex(signal_dates):
        ts = pd.Timestamp(dt)
        # Use values strictly <= ts
        hist_ret12 = ret_12m.loc[:ts].dropna()
        hist_vol = vol_60d.loc[:ts].dropna()
        hist_med = vol_med_expanding.loc[:ts].dropna()

        r12 = float(hist_ret12.iloc[-1]) if not hist_ret12.empty else np.nan
        v60 = float(hist_vol.iloc[-1]) if not hist_vol.empty else np.nan
        vmed = float(hist_med.iloc[-1]) if not hist_med.empty else np.nan

        trend_lbl = "Bull" if (np.isfinite(r12) and r12 >= 0.0) else ("Bear" if np.isfinite(r12) else "Unknown")
        if np.isfinite(v60) and np.isfinite(vmed):
            vol_lbl = "High-Vol" if v60 > vmed else "Low-Vol"
        else:
            vol_lbl = "Unknown"

        rows.append(
            {
                "signal_date": ts,
                "bench_trailing_12m_ret": r12,
                "bench_trailing_60d_vol": v60,
                "bench_expanding_vol_median": vmed,
                "trend_regime": trend_lbl,
                "vol_regime": vol_lbl,
            }
        )
    return pd.DataFrame(rows).set_index("signal_date")


def summarize_by_regime(
    rank_ic_df: pd.DataFrame,
    q5_net_returns: dict[str, pd.Series],
    regimes: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize RankIC and Q5 net Sharpe across causal trend and volatility regimes."""
    rows = []
    for factor in rank_ic_df.columns:
        ic_s = rank_ic_df[factor]
        ret_s = q5_net_returns[factor]
        common = ic_s.index.intersection(ret_s.index).intersection(regimes.index)
        for regime_col in ("trend_regime", "vol_regime"):
            for lbl in regimes.loc[common, regime_col].unique():
                if lbl == "Unknown":
                    continue
                mask = regimes.loc[common, regime_col] == lbl
                sub_ic = ic_s.loc[common[mask]].dropna()
                sub_ret = ret_s.loc[common[mask]].dropna()
                nw = newey_west_mean(sub_ic)
                rows.append(
                    {
                        "factor": factor,
                        "regime_axis": regime_col,
                        "regime": lbl,
                        "n_months": int(len(sub_ic)),
                        "mean_rank_ic": round(float(nw.mean), 4) if np.isfinite(nw.mean) else np.nan,
                        "rank_ic_nw_t": round(float(nw.t_stat), 3) if np.isfinite(nw.t_stat) else np.nan,
                        "q5_net_ann_ret_pct": round(float(((1.0 + sub_ret).prod() ** (12.0 / len(sub_ret)) - 1.0) * 100.0), 2) if len(sub_ret) > 0 else np.nan,
                        "q5_net_sharpe": round(float(sharpe_ratio(sub_ret)), 3) if len(sub_ret) > 1 else np.nan,
                    }
                )
    return pd.DataFrame(rows)
