"""Milestone 2 Gate Tests: Hand-calculated exact numerical assertions for all 5 factors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_lab.data.panel_builder import build_daily_grids
from factor_lab.factors import (
    AmihudIlliquidity60d,
    LowVolatility60d,
    Momentum12_1,
    ShortTermReversal1m,
    TurnoverSurprise,
    preprocess_cross_section,
)


def _make_single_stock_grids(
    adj_close: np.ndarray,
    turnover_inr: np.ndarray | None = None,
    n_extra_dummy: int = 0,
) -> object:
    n = len(adj_close)
    dates = pd.bdate_range("2020-01-01", periods=n)
    if turnover_inr is None:
        turnover_inr = np.full(n, 1_000_000.0)
    rows = []
    for i, d in enumerate(dates):
        px = float(adj_close[i])
        tv = float(turnover_inr[i])
        rows.append(
            {
                "date": d,
                "entity_id": "INE_STOCK_0",
                "symbol": "STK0",
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "adj_close": px,
                "adj_open": px,
                "volume": tv / px if px > 0 else 0.0,
                "turnover_inr": tv,
                "in_nifty100": True,
                "in_nifty200": False,
                "in_nifty500": True,
                "is_tradable": True,
            }
        )
        for j in range(1, n_extra_dummy + 1):
            rows.append(
                {
                    "date": d,
                    "entity_id": f"INE_STOCK_{j}",
                    "symbol": f"STK{j}",
                    "open": 100.0 + j,
                    "high": 100.0 + j,
                    "low": 100.0 + j,
                    "close": 100.0 + j,
                    "adj_close": 100.0 + j,
                    "adj_open": 100.0 + j,
                    "volume": 10_000.0,
                    "turnover_inr": 1_000_000.0,
                    "in_nifty100": True,
                    "in_nifty200": False,
                    "in_nifty500": True,
                    "is_tradable": True,
                }
            )
    return build_daily_grids(pd.DataFrame(rows))


def test_mom_12_1_exact_math_and_min_obs() -> None:
    # 260 trading days, constant 0.2% daily growth
    px = 100.0 * (1.002 ** np.arange(260))
    grids = _make_single_stock_grids(px)
    res = Momentum12_1().compute_wide(grids)["INE_STOCK_0"]

    # At index 251 (252 observations: indices 0..251), shift(252) is NaN -> must be NaN
    assert np.isnan(res.iloc[251])
    # At index 252: P[252 - 21] / P[252 - 252] - 1 = P[231] / P[0] - 1 = 1.002^231 - 1
    expected = (1.002**231) - 1.0
    assert res.iloc[252] == pytest.approx(expected, rel=1e-12, abs=1e-12)
    # Also check index 259: P[238] / P[7] - 1
    assert res.iloc[259] == pytest.approx(px[238] / px[7] - 1.0, rel=1e-12, abs=1e-12)


def test_rev_1m_exact_math_and_negated_sign() -> None:
    px = np.linspace(100.0, 140.0, 30)
    grids = _make_single_stock_grids(px)
    res = ShortTermReversal1m().compute_wide(grids)["INE_STOCK_0"]

    assert np.isnan(res.iloc[20])  # only 21 pts, shift(21) missing
    # At index 25: -(P[25] / P[4] - 1)
    expected = -(px[25] / px[4] - 1.0)
    assert res.iloc[25] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_low_vol_60d_exact_annualized_std() -> None:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0005, 0.015, size=70)
    px = 100.0 * np.cumprod(1.0 + rets)
    grids = _make_single_stock_grids(px)
    res = LowVolatility60d().compute_wide(grids)["INE_STOCK_0"]

    # Index 49 has only 49 returns -> must be NaN (min_obs = 50)
    assert np.isnan(res.iloc[49])
    # Index 65 uses returns [6..65] (60 daily returns)
    expected = -np.sqrt(252.0) * np.std(rets[6:66], ddof=1)
    assert res.iloc[65] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_amihud_60d_handles_zero_turnover_days_and_min_obs() -> None:
    px = np.array([100.0 * (1.01 if i % 2 == 0 else 0.995) ** i for i in range(65)])
    # Use deterministic alternating returns
    rets = np.where(np.arange(65) % 2 == 0, 0.02, -0.01)
    px = 100.0 * np.cumprod(1.0 + rets)
    turnover = np.full(65, 2_000_000.0)
    # Set 10 days to zero turnover -> 55 valid positive-turnover days (>= 45 min_obs)
    turnover[5:15] = 0.0
    grids = _make_single_stock_grids(px, turnover_inr=turnover)
    res = AmihudIlliquidity60d().compute_wide(grids)["INE_STOCK_0"]

    # At index 64, window is returns [5..64] (60 days); days 5..14 have turnover=0 -> excluded
    valid_slice = slice(15, 65)
    manual_ratios = np.abs(rets[valid_slice]) / turnover[valid_slice]
    expected = float(np.log(np.mean(manual_ratios) + 1e-15))
    assert res.iloc[64] == pytest.approx(expected, rel=1e-12, abs=1e-12)

    # If >15 zero-turnover days in window (<45 valid), must be NaN
    turnover2 = turnover.copy()
    turnover2[15:25] = 0.0  # now 20 zero days -> only 40 valid in 60d window
    grids2 = _make_single_stock_grids(px, turnover_inr=turnover2)
    res2 = AmihudIlliquidity60d().compute_wide(grids2)["INE_STOCK_0"]
    assert np.isnan(res2.iloc[64])


def test_turnover_surprise_exact_21d_vs_231d_ratio() -> None:
    n = 260
    px = np.full(n, 100.0)
    turnover = np.full(n, 1_000_000.0)
    # Make last 21 days (indices 239..259) have 3x turnover -> log(3)
    turnover[239:] = 3_000_000.0
    grids = _make_single_stock_grids(px, turnover_inr=turnover)
    res = TurnoverSurprise().compute_wide(grids)["INE_STOCK_0"]

    # At index 259: numerator = mean(turnover[239:260]) = 3e6, denom = mean(turnover[8:239]) = 1e6
    assert res.iloc[259] == pytest.approx(np.log(3.0), rel=1e-12, abs=1e-12)
    # Before enough denominator history (e.g. index 190), must be NaN (min_long_obs = 180 + gap 21)
    assert np.isnan(res.iloc[190])


def test_cross_sectional_winsorization_rank_and_zscore() -> None:
    dates = pd.DatetimeIndex(["2023-01-31", "2023-02-28"])
    cols = [f"E{i:02d}" for i in range(100)]
    vals = np.vstack([np.arange(1, 101, dtype=float), np.arange(100, 0, -1, dtype=float)])
    # Inject extreme outlier in E99 on date 0 and ensure eligible mask excludes E99 if ineligible
    vals[0, 99] = 10_000.0
    raw = pd.DataFrame(vals, index=dates, columns=cols)
    mask = pd.DataFrame(True, index=dates, columns=cols)
    mask.iloc[0, 99] = False  # E99 ineligible on date 0 -> must NOT pollute winsor/zscore!

    out = preprocess_cross_section(raw, eligible_mask=mask, quantiles=(0.01, 0.99), min_eligible=20)
    assert np.isnan(out["winsorized"].iloc[0, 99])
    # Max winsorized on date 0 among E00..E98 must be <= 99 (unaffected by 10,000!)
    assert out["winsorized"].iloc[0, :99].max() <= 99.0
    assert out["zscore"].iloc[0, :99].mean() == pytest.approx(0.0, abs=1e-12)
    assert out["zscore"].iloc[0, :99].std(ddof=1) == pytest.approx(1.0, abs=1e-12)
    assert out["pct_rank"].iloc[0, :99].max() == pytest.approx(1.0, abs=1e-12)
    assert out["pct_rank"].iloc[0, :99].min() == pytest.approx(1.0 / 99.0, abs=1e-12)
