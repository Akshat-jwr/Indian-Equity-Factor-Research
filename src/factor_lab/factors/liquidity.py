"""Liquidity and volume-flow factors: amihud_60d, turnover_surprise."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_lab.data.panel_builder import DailyPanelGrids
from factor_lab.factors.base import Factor, register_factor


@register_factor
class AmihudIlliquidity60d(Factor):
    """Log-transformed 60-day Amihud illiquidity using unadjusted INR traded value.

    Formula: `log(mean_{s=t-59..t}(|r_s| / turnover_inr_s) + 1e-15)`, requiring at
    least 45 days with `turnover_inr > 0`. More illiquid stocks receive higher scores.
    """

    name = "amihud_60d"
    display_name = "Amihud Illiquidity (60d)"
    category = "liquidity"

    def __init__(
        self, lookback_days: int = 60, min_obs: int = 45, epsilon: float = 1e-15
    ) -> None:
        self.lookback_days = lookback_days
        self.min_obs = min_obs
        self.epsilon = epsilon

    def compute_wide(self, grids: DailyPanelGrids) -> pd.DataFrame:
        daily_ret = grids.adj_close.pct_change(fill_method=None)
        valid_turn = grids.turnover_inr.where(grids.turnover_inr > 0)
        ratio = daily_ret.abs().div(valid_turn)
        mean_illiq = ratio.rolling(self.lookback_days, min_periods=self.min_obs).mean()
        return np.log(mean_illiq + self.epsilon)


@register_factor
class TurnoverSurprise(Factor):
    """Log ratio of trailing 21d mean INR turnover to prior 231d mean INR turnover.

    Formula: `log(mean(turnover_inr[t-20:t]) / mean(turnover_inr[t-251:t-21]))`,
    requiring >= 18 valid days in numerator and >= 180 valid days in denominator.
    """

    name = "turnover_surprise"
    display_name = "Turnover Surprise (21d/231d)"
    category = "liquidity"

    def __init__(
        self,
        short_window_days: int = 21,
        long_window_days: int = 252,
        long_gap_days: int = 21,
        min_short_obs: int = 18,
        min_long_obs: int = 180,
    ) -> None:
        self.short_window_days = short_window_days
        self.long_window_days = long_window_days
        self.long_gap_days = long_gap_days
        self.min_short_obs = min_short_obs
        self.min_long_obs = min_long_obs

    def compute_wide(self, grids: DailyPanelGrids) -> pd.DataFrame:
        turn = grids.turnover_inr
        denom_window = self.long_window_days - self.long_gap_days
        num = turn.rolling(self.short_window_days, min_periods=self.min_short_obs).mean()
        den = (
            turn.shift(self.long_gap_days)
            .rolling(denom_window, min_periods=self.min_long_obs)
            .mean()
        )
        ratio = num.where(num > 0) / den.where(den > 0)
        return np.log(ratio)
