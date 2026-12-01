"""Technical price-based factors: mom_12_1, rev_1m, low_vol_60d."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_lab.data.panel_builder import DailyPanelGrids
from factor_lab.factors.base import Factor, register_factor


@register_factor
class Momentum12_1(Factor):
    """12-month minus 1-month price momentum using corporate-action adjusted close.

    Formula: `P_adj[t - 21] / P_adj[t - 252] - 1`, minimum 220 valid observations
    in the 252-day trailing window. Higher score = stronger intermediate momentum.
    """

    name = "mom_12_1"
    display_name = "Momentum (12-1m)"
    category = "technical"

    def __init__(self, lookback_days: int = 252, skip_days: int = 21, min_obs: int = 220) -> None:
        self.lookback_days = lookback_days
        self.skip_days = skip_days
        self.min_obs = min_obs

    def compute_wide(self, grids: DailyPanelGrids) -> pd.DataFrame:
        px = grids.adj_close
        p_skip = px.shift(self.skip_days)
        p_base = px.shift(self.lookback_days)
        valid_obs = px.notna().rolling(self.lookback_days, min_periods=1).sum()
        mom = p_skip / p_base - 1.0
        return mom.where((valid_obs >= self.min_obs) & (p_base > 0) & (p_skip > 0))


@register_factor
class ShortTermReversal1m(Factor):
    """Negated 21-trading-day return using corporate-action adjusted close.

    Formula: `-(P_adj[t] / P_adj[t - 21] - 1)`, minimum 18 valid observations
    in the 21-day trailing window. Past 1m losers receive the highest score.
    """

    name = "rev_1m"
    display_name = "Short-Term Reversal (1m)"
    category = "technical"

    def __init__(self, lookback_days: int = 21, min_obs: int = 18) -> None:
        self.lookback_days = lookback_days
        self.min_obs = min_obs

    def compute_wide(self, grids: DailyPanelGrids) -> pd.DataFrame:
        px = grids.adj_close
        p_base = px.shift(self.lookback_days)
        valid_obs = px.notna().rolling(self.lookback_days, min_periods=1).sum()
        ret_1m = px / p_base - 1.0
        return (-ret_1m).where((valid_obs >= self.min_obs) & (p_base > 0) & (px > 0))


@register_factor
class LowVolatility60d(Factor):
    """Negated 60-trading-day annualized realized volatility from adjusted simple daily returns.

    Formula: `-sqrt(252) * std(r[t-59 : t])`, minimum 50 valid daily returns.
    Lowest volatility receives the highest score.
    """

    name = "low_vol_60d"
    display_name = "Low Volatility (60d)"
    category = "technical"

    def __init__(
        self, lookback_days: int = 60, min_obs: int = 50, annualization_days: int = 252
    ) -> None:
        self.lookback_days = lookback_days
        self.min_obs = min_obs
        self.annualization_days = annualization_days

    def compute_wide(self, grids: DailyPanelGrids) -> pd.DataFrame:
        daily_ret = grids.adj_close.pct_change(fill_method=None)
        vol = daily_ret.rolling(self.lookback_days, min_periods=self.min_obs).std(ddof=1)
        return -np.sqrt(float(self.annualization_days)) * vol
