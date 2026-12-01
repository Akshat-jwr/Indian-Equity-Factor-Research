"""Milestone 5 Gate Tests: Drift, turnover, round-trip costs, and delisting haircut accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_lab.backtest.costs import apply_transaction_cost, compute_turnover
from factor_lab.backtest.metrics import compute_portfolio_metrics
from factor_lab.backtest.portfolio import run_long_only_backtest
from factor_lab.data.panel_builder import (
    build_daily_grids,
    build_rebalance_calendar,
    compute_monthly_forward_returns,
)


def test_buy_and_hold_zero_rebalance_has_zero_turnover_and_cost() -> None:
    dates = pd.DatetimeIndex(["2022-01-31", "2022-02-28", "2022-03-31"])
    assets = ["A", "B"]
    # Month 1 returns: A = +20%, B = -10% -> drifted weights after month 1:
    # start 0.5 / 0.5 -> gross = 0.05 -> w_drifted_A = 0.5*1.2/1.05, w_drifted_B = 0.5*0.9/1.05
    rets = pd.DataFrame([[0.20, -0.10], [0.05, 0.05], [0.0, 0.0]], index=dates, columns=assets)
    w_a_1 = 0.5 * 1.20 / 1.05
    w_b_1 = 0.5 * 0.90 / 1.05
    w_a_2 = w_a_1 * 1.05 / 1.05
    w_b_2 = w_b_1 * 1.05 / 1.05
    targets = pd.DataFrame(
        [[0.5, 0.5], [w_a_1, w_b_1], [w_a_2, w_b_2]], index=dates, columns=assets
    )

    res = run_long_only_backtest(targets, rets, cost_per_side_bps=20.0)
    # After initial entry at month 0, months 1 and 2 have exact 0.0 turnover and 0.0 cost
    assert res.monthly["two_way_turnover"].iloc[1] == pytest.approx(0.0, abs=1e-12)
    assert res.monthly["two_way_turnover"].iloc[2] == pytest.approx(0.0, abs=1e-12)
    assert res.monthly["cost_drag"].iloc[1] == pytest.approx(0.0, abs=1e-12)
    assert res.monthly["cost_drag"].iloc[2] == pytest.approx(0.0, abs=1e-12)


def test_full_100pct_replacement_incurs_exact_40bps_round_trip() -> None:
    dates = pd.DatetimeIndex(["2022-01-31", "2022-02-28"])
    assets = ["A", "B"]
    rets = pd.DataFrame([[0.0, 0.0], [0.10, 0.10]], index=dates, columns=assets)
    targets = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=dates, columns=assets)

    res = run_long_only_backtest(targets, rets, cost_per_side_bps=20.0)
    # Month 1 switches 100% from A to B: two-way turnover = |0 - 1| + |1 - 0| = 2.0
    assert res.monthly["two_way_turnover"].iloc[1] == pytest.approx(2.0, abs=1e-12)
    assert res.monthly["one_way_turnover"].iloc[1] == pytest.approx(1.0, abs=1e-12)
    assert res.monthly["cost_drag"].iloc[1] == pytest.approx(0.0040, abs=1e-12)  # 40 bps
    assert res.monthly["net_return"].iloc[1] == pytest.approx(0.10 - 0.0040, abs=1e-12)

    assert compute_turnover(targets.iloc[1], targets.iloc[0]) == pytest.approx(2.0)
    net, drag = apply_transaction_cost(0.10, 2.0, cost_per_side_bps=20.0)
    assert drag == pytest.approx(0.0040)
    assert net == pytest.approx(0.0960)


def test_weight_drift_matches_single_asset_compound_return() -> None:
    dates = pd.DatetimeIndex(["2022-01-31", "2022-02-28", "2022-03-31"])
    assets = ["A", "B"]
    rets = pd.DataFrame([[0.25, -0.05], [0.10, 0.0], [0.0, 0.0]], index=dates, columns=assets)
    targets = pd.DataFrame([[0.4, 0.6], [0.4, 0.6], [0.4, 0.6]], index=dates, columns=assets)
    res = run_long_only_backtest(targets, rets, cost_per_side_bps=0.0)

    g0 = 0.4 * 0.25 + 0.6 * (-0.05)  # +0.07
    expected_drift_a = 0.4 * 1.25 / (1.0 + g0)
    expected_drift_b = 0.6 * 0.95 / (1.0 + g0)
    assert res.drifted_weights.loc[dates[1], "A"] == pytest.approx(expected_drift_a, abs=1e-12)
    assert res.drifted_weights.loc[dates[1], "B"] == pytest.approx(expected_drift_b, abs=1e-12)


def test_delisting_haircut_triggers_cleanly_when_stock_vanishes_mid_month() -> None:
    dates = pd.bdate_range("2022-01-25", "2022-03-05")
    rows = []
    for d in dates:
        # DELIST_ME stops trading on 2022-02-15
        for eid, px in [("STAY", 100.0), ("DELIST_ME", 100.0)]:
            if eid == "DELIST_ME" and d > pd.Timestamp("2022-02-15"):
                continue
            # DELIST_ME drops to 80.0 by its last traded close 2022-02-15
            close_px = 80.0 if (eid == "DELIST_ME" and d == pd.Timestamp("2022-02-15")) else px
            rows.append(
                {
                    "date": d,
                    "entity_id": eid,
                    "symbol": eid,
                    "open": px,
                    "high": max(px, close_px),
                    "low": min(px, close_px),
                    "close": close_px,
                    "adj_close": close_px,
                    "adj_open": px,
                    "volume": 10_000.0,
                    "turnover_inr": close_px * 10_000.0,
                    "in_nifty100": True,
                    "in_nifty200": False,
                    "in_nifty500": True,
                    "is_tradable": True,
                }
            )
    grids = build_daily_grids(pd.DataFrame(rows))
    cal = build_rebalance_calendar(grids.dates)

    fwd0, events0 = compute_monthly_forward_returns(grids, cal, delisting_haircut=0.0)
    fwd30, events30 = compute_monthly_forward_returns(grids, cal, delisting_haircut=-0.30)

    assert len(events0) == 1
    assert events0.iloc[0]["entity_id"] == "DELIST_ME"
    assert fwd0.loc[pd.Timestamp("2022-01-31"), "DELIST_ME"] == pytest.approx(-0.20, abs=1e-12)
    # With -30% delisting haircut: (1 - 0.20) * (1 - 0.30) - 1 = 0.56 - 1 = -0.44
    assert fwd30.loc[pd.Timestamp("2022-01-31"), "DELIST_ME"] == pytest.approx(-0.44, abs=1e-12)
    assert len(events30) == 1


def test_portfolio_metrics_breakeven_and_sharpe() -> None:
    idx = pd.date_range("2021-01-31", periods=24, freq="ME")
    gross = pd.Series(0.02, index=idx)
    bench = pd.Series(0.01, index=idx)
    turn = pd.Series(1.0, index=idx)  # 100% two-way (50% one-way)
    net = gross - 0.0020 * turn  # 20 bps/side -> 0.018
    m = compute_portfolio_metrics(
        net,
        monthly_gross=gross,
        two_way_turnover=turn,
        benchmark_returns=bench,
        risk_free_rate_annual=0.06,
    )
    # Excess gross over bench is +0.01/mo on turnover 1.0 -> breakeven is 100 bps/side
    assert m["breakeven_vs_index_bps"] == pytest.approx(100.0, abs=1e-8)
    assert np.isfinite(m["cagr_pct"]) and m["max_drawdown_pct"] == pytest.approx(0.0)
