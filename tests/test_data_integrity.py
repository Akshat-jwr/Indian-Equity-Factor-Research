"""Milestone 0 Gate Tests: Canonical PIT panel schema & data integrity invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_lab.config import REPO_ROOT, load_experiment_config

EXPECTED_COLUMNS = [
    "date",
    "entity_id",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "adj_open",
    "volume",
    "turnover_inr",
    "in_nifty100",
    "in_nifty200",
    "in_nifty500",
    "is_tradable",
]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    cfg = load_experiment_config()
    path = REPO_ROOT / cfg["paths"]["processed_dir"] / "pit_panel.parquet"
    if not path.exists():
        pytest.skip("pit_panel.parquet not built yet")
    return pd.read_parquet(path)


def test_canonical_schema_and_dtypes(panel: pd.DataFrame) -> None:
    assert list(panel.columns) == EXPECTED_COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(panel["date"])
    for col in ("open", "high", "low", "close", "adj_close", "adj_open", "volume", "turnover_inr"):
        assert pd.api.types.is_float_dtype(panel[col]), f"{col} must be float64"
    for col in ("in_nifty100", "in_nifty200", "in_nifty500", "is_tradable"):
        assert pd.api.types.is_bool_dtype(panel[col]), f"{col} must be bool"


def test_no_duplicate_date_entity_rows(panel: pd.DataFrame) -> None:
    assert panel.duplicated(subset=["date", "entity_id"]).sum() == 0


def test_monotonic_trading_calendar_no_weekends(panel: pd.DataFrame) -> None:
    dates = pd.Index(panel["date"].unique())
    assert dates.is_monotonic_increasing
    # Allow only known Diwali Muhurat special weekend sessions (e.g. 2020-11-14, 2023-11-12)
    weekends = dates[dates.day_of_week >= 5]
    assert len(weekends) <= 3


def test_price_and_volume_positivity_and_consistency(panel: pd.DataFrame) -> None:
    for col in ("open", "high", "low", "close", "adj_close", "adj_open"):
        assert (panel[col] > 0).all(), f"Non-positive values found in {col}"
        assert np.isfinite(panel[col]).all(), f"Non-finite values found in {col}"
    assert (panel["volume"] >= 0).all()
    assert (panel["turnover_inr"] >= 0).all()
    assert (panel["high"] >= panel["close"]).all()
    assert (panel["close"] >= panel["low"]).all()
    assert np.allclose(
        panel["adj_open"],
        panel["open"] * (panel["adj_close"] / panel["close"]),
        rtol=1e-10,
        atol=1e-10,
    )


def test_pit_membership_sanity_and_renames(panel: pd.DataFrame) -> None:
    # NIFTY 500 & NIFTY 100 counts on 2021-01-29 and 2025-09-30 must be near target size
    for dt_str, exp500, exp100 in [("2021-01-29", 500, 100), ("2025-09-30", 500, 100)]:
        sub = panel[panel["date"] == pd.Timestamp(dt_str)]
        if sub.empty:
            continue
        assert abs(int(sub["in_nifty500"].sum()) - exp500) <= 15
        assert abs(int(sub["in_nifty100"].sum()) - exp100) <= 6

    # Known rename continuity: ZOMATO -> ETERNAL keeps the same entity_id (ISIN)
    zomato_ids = panel.loc[panel["symbol"] == "ZOMATO", "entity_id"].unique()
    eternal_ids = panel.loc[panel["symbol"] == "ETERNAL", "entity_id"].unique()
    if len(zomato_ids) > 0 and len(eternal_ids) > 0:
        assert set(zomato_ids) & set(eternal_ids)

    # Known merger separation: HDFC must be absent after 2023-07-13
    hdfc_post = panel[(panel["symbol"] == "HDFC") & (panel["date"] >= pd.Timestamp("2023-07-14"))]
    assert hdfc_post["in_nifty500"].sum() == 0


def test_corporate_action_and_isin_split_continuity(panel: pd.DataFrame) -> None:
    full = panel.sort_values(["entity_id", "date"]).copy()
    full["adj_ret"] = full["adj_close"] / full.groupby("entity_id")["adj_close"].shift(1) - 1.0

    # Split ISIN reissues must preserve a single continuous entity_id
    for sym in ("EICHERMOT", "HAL", "TATASTEEL", "BAJFINANCE", "MCX", "CAMS", "BEML"):
        sub = full[full["symbol"] == sym]
        if not sub.empty:
            assert sub["entity_id"].nunique() == 1, f"{sym} fragmented across ISINs"

    # Specific previously problematic split/bonus/deferred-ex-date events must have |adj_ret| < 0.25
    checks = [
        ("AJANTPHARM", "2022-06-22"),
        ("HAL", "2023-09-29"),
        ("INOXWIND", "2024-05-17"),
        ("INOXWIND", "2024-05-24"),
        ("BEML", "2025-03-11"),
        ("BEML", "2025-11-03"),
        ("CAMS", "2025-05-12"),
        ("CAMS", "2025-12-05"),
        ("MCX", "2026-01-02"),
        ("MCX", "2026-02-02"),
        ("ANANDRATHI", "2026-03-06"),
        ("ANANDRATHI", "2026-06-03"),
        ("TRENT", "2026-04-06"),
        ("TRENT", "2026-06-04"),
        ("360ONE", "2023-03-02"),
        ("SHRIRAMFIN", "2025-01-10"),
    ]
    for sym, dt_str in checks:
        row = full[(full["symbol"] == sym) & (full["date"] == pd.Timestamp(dt_str))]
        if not row.empty:
            r = float(row["adj_ret"].iloc[0])
            assert abs(r) < 0.25, f"{sym} on {dt_str} has residual |adj_ret|={r:.4f}"
