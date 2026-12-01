"""Canonical PIT daily panel matrices, monthly rebalance calendar, and zero-leakage forward returns."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DailyPanelGrids:
    """Wide `(dates x entity_id)` arrays aligned to the exact NSE trading calendar."""

    dates: pd.DatetimeIndex
    entities: pd.Index
    adj_close: pd.DataFrame
    adj_open: pd.DataFrame
    close: pd.DataFrame
    open: pd.DataFrame
    volume: pd.DataFrame
    turnover_inr: pd.DataFrame
    in_nifty100: pd.DataFrame
    in_nifty200: pd.DataFrame
    in_nifty500: pd.DataFrame
    is_tradable: pd.DataFrame

    def universe_mask(self, universe: str = "nifty500") -> pd.DataFrame:
        key = universe.lower().strip()
        if key == "nifty500":
            return self.in_nifty500 & self.is_tradable
        if key == "nifty100":
            return self.in_nifty100 & self.is_tradable
        if key == "nifty200":
            return self.in_nifty200 & self.is_tradable
        raise ValueError(f"Unknown universe: {universe!r}")


def build_daily_grids(
    panel_df: pd.DataFrame,
    universe_filter_any: str | None = None,
) -> DailyPanelGrids:
    """Pivot canonical long-format PIT panel into aligned `(date x entity_id)` grids.

    If `universe_filter_any` is given (e.g. `'in_nifty500'`), keeps only entities that
    appeared in that index at least once in `panel_df` (never drops an entity that is
    a member at any date in `panel_df`, while preserving all its historical lookback rows).
    """
    df = panel_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    if universe_filter_any is not None:
        keep_ids = df.loc[df[universe_filter_any].astype(bool), "entity_id"].unique()
        df = df[df["entity_id"].isin(keep_ids)].copy()

    dates = pd.DatetimeIndex(sorted(df["date"].unique()), name="date")
    entities = pd.Index(sorted(df["entity_id"].unique()), name="entity_id")

    def _pivot_float(col: str) -> pd.DataFrame:
        mat = df.pivot(index="date", columns="entity_id", values=col)
        return mat.reindex(index=dates, columns=entities).astype("float64")

    def _pivot_bool(col: str) -> pd.DataFrame:
        mat = df.pivot(index="date", columns="entity_id", values=col)
        return mat.reindex(index=dates, columns=entities).fillna(False).astype(bool)

    return DailyPanelGrids(
        dates=dates,
        entities=entities,
        adj_close=_pivot_float("adj_close"),
        adj_open=_pivot_float("adj_open"),
        close=_pivot_float("close"),
        open=_pivot_float("open"),
        volume=_pivot_float("volume"),
        turnover_inr=_pivot_float("turnover_inr"),
        in_nifty100=_pivot_bool("in_nifty100"),
        in_nifty200=_pivot_bool("in_nifty200"),
        in_nifty500=_pivot_bool("in_nifty500"),
        is_tradable=_pivot_bool("is_tradable"),
    )


def build_rebalance_calendar(
    trading_dates: pd.DatetimeIndex,
    splits: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Map each month-end signal date `t_m` to execution date `t_m + 1` and exit `t_{m+1} + 1`.

    Rebalances occur on the last NSE trading day of each calendar month that has a
    strictly subsequent trading day `t_m + 1` for trade execution.
    """
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(trading_dates).unique()))
    s = pd.Series(dates, index=dates)
    month_ends = pd.DatetimeIndex(s.groupby(dates.to_period("M")).max().to_numpy())

    pos_map = {d: i for i, d in enumerate(dates)}
    rows = []
    for m_idx in range(len(month_ends) - 1):
        sig_dt = pd.Timestamp(month_ends[m_idx])
        next_sig_dt = pd.Timestamp(month_ends[m_idx + 1])
        sig_pos = pos_map[sig_dt]
        next_sig_pos = pos_map[next_sig_dt]
        if sig_pos + 1 >= len(dates) or next_sig_pos + 1 >= len(dates):
            continue
        exec_dt = pd.Timestamp(dates[sig_pos + 1])
        exit_dt = pd.Timestamp(dates[next_sig_pos + 1])

        split_label = "unassigned"
        if splits is not None:
            w_s, w_e = pd.Timestamp(splits["warmup_start"]), pd.Timestamp(splits["warmup_end"])
            d_s, d_e = pd.Timestamp(splits["dev_start"]), pd.Timestamp(splits["dev_end"])
            o_s, o_e = pd.Timestamp(splits["oos_start"]), pd.Timestamp(splits["oos_end"])
            if w_s <= sig_dt <= w_e:
                split_label = "warmup"
            elif d_s <= sig_dt <= d_e:
                split_label = "dev"
            elif o_s <= sig_dt <= o_e:
                split_label = "oos"

        rows.append(
            {
                "signal_date": sig_dt,
                "exec_date": exec_dt,
                "next_signal_date": next_sig_dt,
                "exit_date": exit_dt,
                "signal_pos": sig_pos,
                "exec_pos": sig_pos + 1,
                "exit_pos": next_sig_pos + 1,
                "split": split_label,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        for col in ("signal_date", "exec_date", "next_signal_date", "exit_date"):
            out[col] = pd.to_datetime(out[col]).astype("datetime64[ns]")
    return out


def compute_monthly_forward_returns(
    grids: DailyPanelGrids,
    rebalance_cal: pd.DataFrame,
    exec_price: Literal["next_open", "next_close"] = "next_open",
    delisting_haircut: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact holding-period monthly returns and forced-delisting events.

    Entry occurs at `exec_date` (`t_m + 1`) and exit occurs at `exit_date` (`t_{m+1} + 1`).
    If a stock ceases trading before `exit_date`, we never forward-fill indefinitely or
    drop the observation: we exit at its last observed traded `adj_close` inside
    `[exec_date, exit_date]` and apply `delisting_haircut` (e.g. `0.0`, `-0.15`, `-0.30`).
    """
    price_frame = grids.adj_open if exec_price == "next_open" else grids.adj_close
    arr_entry = price_frame.to_numpy(dtype=float)
    arr_close = grids.adj_close.to_numpy(dtype=float)
    arr_tradable = grids.is_tradable.to_numpy(dtype=bool)
    dates = grids.dates
    entities = grids.entities

    ret_rows: list[np.ndarray] = []
    delist_events: list[dict[str, object]] = []
    signal_dates: list[pd.Timestamp] = []

    for _, reb in rebalance_cal.iterrows():
        sig_dt = pd.Timestamp(reb["signal_date"])
        ep = int(reb["exec_pos"])
        xp = int(reb["exit_pos"])
        signal_dates.append(sig_dt)

        p_in = arr_entry[ep]
        p_out = arr_entry[xp]
        entry_ok = np.isfinite(p_in) & (p_in > 0) & arr_tradable[ep]
        normal_exit_ok = entry_ok & np.isfinite(p_out) & (p_out > 0)

        month_ret = np.full(len(entities), np.nan, dtype=float)
        month_ret[normal_exit_ok] = p_out[normal_exit_ok] / p_in[normal_exit_ok] - 1.0

        # Handle stocks that entered at exec_pos but disappeared before exit_pos
        forced_idx = np.flatnonzero(entry_ok & ~normal_exit_ok)
        for idx in forced_idx:
            window_close = arr_close[ep:xp, idx]
            valid_offsets = np.flatnonzero(np.isfinite(window_close) & (window_close > 0))
            if valid_offsets.size > 0:
                last_off = int(valid_offsets[-1])
                last_px = float(window_close[last_off])
                last_dt = dates[ep + last_off]
            else:
                last_px = float(p_in[idx])
                last_dt = dates[ep]
            raw_r = last_px / float(p_in[idx]) - 1.0
            adj_r = (1.0 + raw_r) * (1.0 + delisting_haircut) - 1.0
            month_ret[idx] = adj_r
            delist_events.append(
                {
                    "signal_date": sig_dt,
                    "exec_date": dates[ep],
                    "expected_exit_date": dates[xp],
                    "last_observed_date": last_dt,
                    "entity_id": entities[idx],
                    "entry_adj_price": float(p_in[idx]),
                    "last_adj_close": last_px,
                    "raw_exit_return": raw_r,
                    "delisting_haircut": float(delisting_haircut),
                    "haircut_exit_return": adj_r,
                }
            )
        ret_rows.append(month_ret)

    fwd_df = pd.DataFrame(
        np.vstack(ret_rows) if ret_rows else np.empty((0, len(entities))),
        index=pd.DatetimeIndex(signal_dates, name="signal_date"),
        columns=entities,
    )
    delist_df = pd.DataFrame(delist_events)
    return fwd_df, delist_df


def compute_horizon_forward_returns(
    grids: DailyPanelGrids,
    signal_dates: pd.DatetimeIndex,
    horizons: tuple[int, ...] = (1, 5, 10, 21, 63, 126),
    delisting_haircut: float = 0.0,
) -> dict[int, pd.DataFrame]:
    """Compute multi-horizon forward returns `h in {1, 5, 10, 21, 63, 126}` from `t+1` open.

    For signal date at trading-day index `pos`, entry is at `pos + 1` open (`adj_open`)
    and exit is at `pos + 1 + h` open (`adj_open`), with fallback to the last observed
    `adj_close` in `[pos + 1, pos + 1 + h)` if the stock stops trading before `pos + 1 + h`.
    """
    arr_open = grids.adj_open.to_numpy(dtype=float)
    arr_close = grids.adj_close.to_numpy(dtype=float)
    arr_tradable = grids.is_tradable.to_numpy(dtype=bool)
    pos_map = {pd.Timestamp(d): i for i, d in enumerate(grids.dates)}
    n_days, n_assets = arr_open.shape

    out: dict[int, pd.DataFrame] = {}
    for h in horizons:
        rows = []
        valid_dates = []
        for dt in signal_dates:
            pos = pos_map[pd.Timestamp(dt)]
            ep = pos + 1
            xp = pos + 1 + h
            if ep >= n_days or xp >= n_days:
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
                r[idx] = (last_px / float(p_in[idx])) * (1.0 + delisting_haircut) - 1.0
            rows.append(r)

        out[h] = pd.DataFrame(
            np.vstack(rows) if rows else np.empty((0, n_assets)),
            index=pd.DatetimeIndex(valid_dates, name="signal_date"),
            columns=grids.entities,
        )
    return out


def compute_benchmark_monthly_returns(
    bench_df: pd.DataFrame,
    rebalance_cal: pd.DataFrame,
    index_name: str = "Nifty 500",
    exec_price: Literal["next_open", "next_close"] = "next_open",
) -> pd.Series:
    """Compute monthly index benchmark returns aligned to `rebalance_cal` execution dates."""
    sub = bench_df[bench_df["index_name"] == index_name].copy()
    sub["date"] = pd.to_datetime(sub["date"]).dt.normalize().astype("datetime64[ns]")
    sub = sub.drop_duplicates(subset=["date"]).set_index("date").sort_index()

    col = "open" if exec_price == "next_open" else "close"
    rets = []
    for _, reb in rebalance_cal.iterrows():
        ed = pd.Timestamp(reb["exec_date"])
        xd = pd.Timestamp(reb["exit_date"])
        p_in = sub.loc[ed, col] if ed in sub.index else np.nan
        p_out = sub.loc[xd, col] if xd in sub.index else np.nan
        if not np.isfinite(p_in) or p_in <= 0:
            p_in = sub.loc[ed, "close"] if ed in sub.index else np.nan
        if not np.isfinite(p_out) or p_out <= 0:
            p_out = sub.loc[xd, "close"] if xd in sub.index else np.nan
        rets.append((p_out / p_in - 1.0) if np.isfinite(p_in) and np.isfinite(p_out) else np.nan)
    return pd.Series(
        rets,
        index=pd.DatetimeIndex(rebalance_cal["signal_date"], name="signal_date"),
        name=f"bench_{index_name.lower().replace(' ', '_')}",
    )


def save_rebalance_artifacts(
    panel_path: Path,
    processed_dir: Path,
    splits: dict[str, str],
) -> Path:
    """Persist `rebalance_dates.parquet` from `pit_panel.parquet`."""
    panel = pd.read_parquet(panel_path, columns=["date"])
    trading_dates = pd.DatetimeIndex(sorted(pd.to_datetime(panel["date"]).unique()))
    cal = build_rebalance_calendar(trading_dates, splits=splits)
    out_path = Path(processed_dir) / "rebalance_dates.parquet"
    cal.to_parquet(out_path, index=False)
    return out_path
