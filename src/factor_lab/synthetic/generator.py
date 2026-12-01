"""Deterministic synthetic daily OHLCV generator for planted-signal and pure-null checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from factor_lab.data.panel_builder import DailyPanelGrids


@dataclass(frozen=True)
class SyntheticDailyDataset:
    grids: DailyPanelGrids
    noise_factors: dict[str, pd.DataFrame]
    latent_alpha: pd.DataFrame
    mode: str
    seed: int


def generate_synthetic_daily_panel(
    n_stocks: int = 200,
    n_years: int = 10,
    mode: Literal["planted", "null"] = "planted",
    signal_strength: float = 0.045,
    alpha_persistence_daily: float = 0.994,
    n_noise_factors: int = 4,
    seed: int = 42,
) -> SyntheticDailyDataset:
    """Generate realistic daily OHLCV grids with market factor, log-normal turnover, and optional planted drift.

    In `mode="planted"`, stock returns have a small persistent expected-return drift
    `signal_strength * alpha[t, i]` so `Momentum12_1` computed directly from the daily
    `adj_close` achieves monthly RankIC around `0.06–0.08`, while `n_noise_factors`
    have strictly zero predictive power.
    In `mode="null"`, `signal_strength` is forced to `0.0` (pure random walk).
    """
    rng = np.random.default_rng(seed)
    n_days = n_years * 252
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    entities = pd.Index([f"SYN_{i:04d}" for i in range(n_stocks)], name="entity_id")

    # Latent persistent alpha state AR(1)
    alpha = np.zeros((n_days, n_stocks), dtype=float)
    alpha[0] = rng.standard_normal(n_stocks)
    alpha_innov_scale = np.sqrt(1.0 - alpha_persistence_daily**2)
    for t in range(1, n_days):
        alpha[t] = alpha_persistence_daily * alpha[t - 1] + alpha_innov_scale * rng.standard_normal(
            n_stocks
        )

    gamma = float(signal_strength) if mode == "planted" else 0.0
    resid_scale = np.sqrt(max(1.0 - gamma**2, 1e-8))

    mkt_ret = rng.normal(0.00035, 0.010, size=(n_days, 1))
    idio_vol = rng.lognormal(mean=np.log(0.018), sigma=0.25, size=(1, n_stocks))
    eps = rng.standard_normal((n_days, n_stocks))

    daily_ret = np.zeros((n_days, n_stocks), dtype=float)
    daily_ret[0] = mkt_ret[0] + idio_vol[0] * eps[0]
    daily_ret[1:] = mkt_ret[1:] + idio_vol * (gamma * alpha[:-1] + resid_scale * eps[1:])
    daily_ret = np.clip(daily_ret, -0.45, 0.45)

    # Split each day's return cleanly into overnight open gap + intraday move
    overnight_share = 0.35
    open_ret = daily_ret * overnight_share + rng.normal(0.0, 0.002, size=(n_days, n_stocks))
    open_ret[0] = 0.0

    close_px = 100.0 * np.cumprod(1.0 + daily_ret, axis=0)
    prev_close = np.vstack([np.full((1, n_stocks), 100.0), close_px[:-1]])
    open_px = np.maximum(prev_close * (1.0 + open_ret), 0.01)

    # Log-normal realistic INR turnover (₹5 Cr – ₹200 Cr)
    base_turn = rng.lognormal(mean=np.log(2.5e8), sigma=0.8, size=(1, n_stocks))
    turnover_inr = base_turn * np.exp(rng.normal(0.0, 0.35, size=(n_days, n_stocks)))
    volume = turnover_inr / close_px

    def _df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=dates, columns=entities)

    bool_true = _df(np.ones((n_days, n_stocks), dtype=bool))
    bool_false = _df(np.zeros((n_days, n_stocks), dtype=bool))

    grids = DailyPanelGrids(
        dates=dates,
        entities=entities,
        adj_close=_df(close_px),
        adj_open=_df(open_px),
        close=_df(close_px),
        open=_df(open_px),
        volume=_df(volume),
        turnover_inr=_df(turnover_inr),
        in_nifty100=bool_false,
        in_nifty200=bool_false,
        in_nifty500=bool_true,
        is_tradable=bool_true,
    )

    # Pure AR(1) noise factors independent of returns
    noise_factors: dict[str, pd.DataFrame] = {}
    rho_noise = 0.99
    n_innov = np.sqrt(1.0 - rho_noise**2)
    for k in range(1, n_noise_factors + 1):
        nf = np.zeros((n_days, n_stocks), dtype=float)
        nf[0] = rng.standard_normal(n_stocks)
        for t in range(1, n_days):
            nf[t] = rho_noise * nf[t - 1] + n_innov * rng.standard_normal(n_stocks)
        noise_factors[f"noise_{k}"] = _df(nf)

    return SyntheticDailyDataset(
        grids=grids,
        noise_factors=noise_factors,
        latent_alpha=_df(alpha),
        mode=mode,
        seed=seed,
    )
