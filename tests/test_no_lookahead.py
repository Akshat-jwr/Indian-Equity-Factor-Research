"""Milestone 1 Gate Tests: Strict Zero-Look-Ahead Causality & Anti-Leakage Suite.

Implements the five mandatory causality invariants from IMPLEMENTATION_PLAN.md:
1. Truncation Invariance Test
2. Future Shock Immunity Test
3. Execution Lag Test
4. PIT Membership Test
5. Delisted Stock Retention Test
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_lab.config import REPO_ROOT, load_experiment_config
from factor_lab.data.panel_builder import (
    build_daily_grids,
    build_rebalance_calendar,
    compute_monthly_forward_returns,
)
from factor_lab.factors import CORE_FACTOR_NAMES, compute_all_factors, preprocess_cross_section


@pytest.fixture(scope="module")
def real_panel_df() -> pd.DataFrame:
    cfg = load_experiment_config()
    path = REPO_ROOT / cfg["paths"]["processed_dir"] / "pit_panel.parquet"
    if not path.exists():
        pytest.skip("pit_panel.parquet not built yet")
    df = pd.read_parquet(path)
    # Use ever-NIFTY-500 subset for fast deterministic causality checks across 2020-2026
    keep_ids = df.loc[df["in_nifty500"], "entity_id"].unique()
    return df[df["entity_id"].isin(keep_ids)].copy()


def _synthetic_toy_panel() -> pd.DataFrame:
    """Create a deterministic multi-month synthetic panel with late additions & delistings."""
    dates = pd.bdate_range("2022-01-03", "2022-06-30")
    rows = []
    rng = np.random.default_rng(123)
    for eid, sym, add_after, delist_before in [
        ("INE0001", "STOCK_A", 0, None),
        ("INE0002", "STOCK_B", 0, None),
        ("INE0003", "STOCK_C", 0, pd.Timestamp("2022-04-15")),  # delisted mid-April
        ("INE0004", "STOCK_D", 65, None),  # joined index later (around April)
    ]:
        px = 100.0
        for i, d in enumerate(dates):
            if delist_before is not None and d > delist_before:
                continue
            px = px * (1.0 + 0.001 + float(rng.normal(0.0, 0.01)))
            open_px = px * (1.0 + float(rng.normal(0.0, 0.002)))
            rows.append(
                {
                    "date": d,
                    "entity_id": eid,
                    "symbol": sym,
                    "open": open_px,
                    "high": max(open_px, px) * 1.005,
                    "low": min(open_px, px) * 0.995,
                    "close": px,
                    "adj_close": px,
                    "adj_open": open_px,
                    "volume": 10_000.0,
                    "turnover_inr": px * 10_000.0,
                    "in_nifty100": i >= add_after,
                    "in_nifty200": False,
                    "in_nifty500": i >= add_after,
                    "is_tradable": True,
                }
            )
    return pd.DataFrame(rows)


def test_truncation_invariance_real_pit_masks(real_panel_df: pd.DataFrame) -> None:
    """1. Truncation Invariance Test across 5 random rebalance dates & all 5 factors."""
    full_grids = build_daily_grids(real_panel_df)
    cal = build_rebalance_calendar(full_grids.dates)
    # Pick 5 random rebalance dates after 1-year warmup so factor windows are populated
    mature_dates = cal.loc[cal["signal_date"] >= pd.Timestamp("2021-01-29"), "signal_date"].to_numpy()
    rng = np.random.default_rng(42)
    sample_dates = sorted(rng.choice(mature_dates, size=5, replace=False))

    full_mask = full_grids.universe_mask("nifty500")
    full_factors = compute_all_factors(full_grids, dates=cal["signal_date"], universe="nifty500")
    for dt in sample_dates:
        ts = pd.Timestamp(dt)
        trunc_df = real_panel_df[real_panel_df["date"] <= ts].copy()
        trunc_grids = build_daily_grids(trunc_df)
        trunc_mask = trunc_grids.universe_mask("nifty500")
        trunc_cal = build_rebalance_calendar(trunc_grids.dates)
        # Include ts itself if truncated at month-end (trunc_cal only keeps months with t+1)
        eval_idx = pd.DatetimeIndex([ts])
        trunc_factors = compute_all_factors(trunc_grids, dates=eval_idx, universe="nifty500")

        common = trunc_mask.columns
        pd.testing.assert_frame_equal(full_mask.loc[:ts, common], trunc_mask.loc[:ts, common])
        for name in CORE_FACTOR_NAMES:
            full_row = full_factors[name].loc[ts, common].to_numpy(dtype=float)
            trunc_row = trunc_factors[name].loc[ts, common].to_numpy(dtype=float)
            np.testing.assert_allclose(full_row, trunc_row, rtol=1e-12, atol=1e-12, equal_nan=True)
        _ = trunc_cal


def test_future_shock_immunity(real_panel_df: pd.DataFrame) -> None:
    """2. Future Shock Immunity Test: corrupting date > t must not alter anything at <= t."""
    cutoff = pd.Timestamp("2023-06-30")
    base_grids = build_daily_grids(real_panel_df)
    base_mask = base_grids.universe_mask("nifty500")

    shocked = real_panel_df.copy()
    future = shocked["date"] > cutoff
    for col in ("open", "high", "low", "close", "adj_close", "adj_open", "volume", "turnover_inr"):
        shocked.loc[future, col] = shocked.loc[future, col] * 100.0
    shocked.loc[future, "in_nifty500"] = ~shocked.loc[future, "in_nifty500"]
    shocked.loc[future, "is_tradable"] = False

    shocked_grids = build_daily_grids(shocked)
    shocked_mask = shocked_grids.universe_mask("nifty500")

    pd.testing.assert_frame_equal(base_mask.loc[:cutoff], shocked_mask.loc[:cutoff])
    pd.testing.assert_frame_equal(
        base_grids.adj_close.loc[:cutoff], shocked_grids.adj_close.loc[:cutoff]
    )
    pd.testing.assert_frame_equal(
        base_grids.turnover_inr.loc[:cutoff], shocked_grids.turnover_inr.loc[:cutoff]
    )

    eval_dates = pd.DatetimeIndex(["2022-06-30", "2023-06-30"])
    base_f = compute_all_factors(base_grids, dates=eval_dates, universe="nifty500")
    shocked_f = compute_all_factors(shocked_grids, dates=eval_dates, universe="nifty500")
    for name in CORE_FACTOR_NAMES:
        pd.testing.assert_frame_equal(base_f[name], shocked_f[name])
        b_z = preprocess_cross_section(base_f[name])["zscore"]
        s_z = preprocess_cross_section(shocked_f[name])["zscore"]
        pd.testing.assert_frame_equal(b_z, s_z)


def test_execution_lag_excludes_signal_day_and_overnight_gap() -> None:
    """3. Execution Lag Test: next_open returns exclude t_m-1->t_m and t_m close->t_m+1 open."""
    dates = pd.bdate_range("2023-01-25", "2023-03-05")
    # Signal date 1 = 2023-01-31 -> exec_date 1 = 2023-02-01
    # Signal date 2 = 2023-02-28 -> exec_date 2 = 2023-03-01
    rows = []
    for d in dates:
        # Huge spike on signal date 2023-01-31 close AND huge overnight gap into 2023-02-01 open
        if d == pd.Timestamp("2023-01-31"):
            op, cl = 100.0, 500.0
        elif d == pd.Timestamp("2023-02-01"):
            op, cl = 200.0, 210.0  # t_m + 1 open = 200.0
        elif d == pd.Timestamp("2023-03-01"):
            op, cl = 250.0, 260.0  # t_{m+1} + 1 open = 250.0
        else:
            op, cl = 100.0, 100.0
        rows.append(
            {
                "date": d,
                "entity_id": "INE_TEST",
                "symbol": "TEST",
                "open": op,
                "high": max(op, cl),
                "low": min(op, cl),
                "close": cl,
                "adj_close": cl,
                "adj_open": op,
                "volume": 1000.0,
                "turnover_inr": cl * 1000.0,
                "in_nifty100": True,
                "in_nifty200": False,
                "in_nifty500": True,
                "is_tradable": True,
            }
        )
    grids = build_daily_grids(pd.DataFrame(rows))
    cal = build_rebalance_calendar(grids.dates)
    fwd, _ = compute_monthly_forward_returns(grids, cal, exec_price="next_open")

    # Exact return for signal_date 2023-01-31 must be 250 / 200 - 1 = +0.25 (unaffected by 500 close or 100->200 gap)
    assert fwd.loc[pd.Timestamp("2023-01-31"), "INE_TEST"] == pytest.approx(0.25, abs=1e-12)


def test_pit_membership_excludes_future_additions() -> None:
    """4. PIT Membership Test: a stock added at t_m + 5 is excluded from universe, winsor, and z-score on t_m."""
    df = _synthetic_toy_panel()
    # Add 25 extra baseline members + make STOCK_D an extreme outlier before its addition date
    dates = sorted(df["date"].unique())
    extra_rows = []
    for k in range(25):
        for d in dates:
            extra_rows.append(
                {
                    "date": d,
                    "entity_id": f"INE_EXTRA_{k}",
                    "symbol": f"EX{k}",
                    "open": 100.0 + k,
                    "high": 101.0 + k,
                    "low": 99.0 + k,
                    "close": 100.0 + k + 0.05 * dates.index(d),
                    "adj_close": 100.0 + k + 0.05 * dates.index(d),
                    "adj_open": 100.0 + k,
                    "volume": 10_000.0,
                    "turnover_inr": 1_000_000.0,
                    "in_nifty100": True,
                    "in_nifty200": False,
                    "in_nifty500": True,
                    "is_tradable": True,
                }
            )
    full_df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)
    # Give STOCK_D (INE0004) a huge +500% move before addition so it would skew winsor/zscore if leaked
    full_df.loc[(full_df["entity_id"] == "INE0004") & (full_df["date"] == pd.Timestamp("2022-02-28")), "adj_close"] *= 5.0

    grids = build_daily_grids(full_df)
    mask = grids.universe_mask("nifty500")
    t_early = pd.Timestamp("2022-02-28")
    t_late = pd.Timestamp("2022-05-31")
    assert not bool(mask.loc[t_early, "INE0004"])
    assert bool(mask.loc[t_late, "INE0004"])

    f_with_d = compute_all_factors(grids, dates=pd.DatetimeIndex([t_early]), universe="nifty500", factor_names=("rev_1m",))
    z_with_d = preprocess_cross_section(f_with_d["rev_1m"], min_eligible=20)["zscore"]
    assert np.isnan(z_with_d.loc[t_early, "INE0004"])

    grids_no_d = build_daily_grids(full_df[full_df["entity_id"] != "INE0004"])
    f_no_d = compute_all_factors(grids_no_d, dates=pd.DatetimeIndex([t_early]), universe="nifty500", factor_names=("rev_1m",))
    z_no_d = preprocess_cross_section(f_no_d["rev_1m"], min_eligible=20)["zscore"]
    pd.testing.assert_frame_equal(z_with_d.drop(columns=["INE0004"]), z_no_d)


def test_delisted_stock_retention(real_panel_df: pd.DataFrame) -> None:
    """5. Delisted Stock Retention Test: later-exited stocks remain present & eligible earlier."""
    grids = build_daily_grids(real_panel_df)
    mask = grids.universe_mask("nifty500")

    # HDFC (INE001A01036) merged into HDFCBANK in July 2023: must be active in 2021, absent in 2024
    assert "INE001A01036" in mask.columns
    assert bool(mask.loc[pd.Timestamp("2021-06-30"), "INE001A01036"])
    assert not bool(mask.loc[pd.Timestamp("2024-06-28"), "INE001A01036"])

    # DHFL (INE202B01012) exited June 2020: must be active in Jan 2020, absent in Dec 2020
    assert "INE202B01012" in mask.columns
    assert bool(mask.loc[pd.Timestamp("2020-01-31"), "INE202B01012"])
    assert not bool(mask.loc[pd.Timestamp("2020-12-31"), "INE202B01012"])
