"""Abstract Factor protocol, registry, and long/wide factor evaluation helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from factor_lab.data.panel_builder import DailyPanelGrids


class Factor(ABC):
    """Base contract for point-in-time cross-sectional equity factors."""

    name: str
    display_name: str
    category: str

    @abstractmethod
    def compute_wide(self, grids: DailyPanelGrids) -> pd.DataFrame:
        """Return causal raw factor scores as a `(dates x entity_id)` DataFrame."""

    def compute(
        self,
        grids: DailyPanelGrids,
        dates: pd.DatetimeIndex | None = None,
        universe: str = "nifty500",
    ) -> pd.DataFrame:
        """Compute factor scores at requested dates masked by PIT eligibility.

        Returns long-format `(date, entity_id, raw_value)` rows for eligible members.
        """
        wide = self.compute_wide(grids)
        mask = grids.universe_mask(universe)
        if dates is not None:
            idx = pd.DatetimeIndex(dates)
            wide = wide.reindex(idx)
            mask = mask.reindex(idx).fillna(False)
        masked = wide.where(mask)
        stacked = masked.stack(future_stack=True).dropna().rename("raw_value").reset_index()
        return stacked.rename(columns={"level_0": "date"}) if "level_0" in stacked.columns else stacked


FACTOR_REGISTRY: dict[str, Factor] = {}
CORE_FACTOR_NAMES: tuple[str, ...] = (
    "mom_12_1",
    "rev_1m",
    "low_vol_60d",
    "amihud_60d",
    "turnover_surprise",
)


def register_factor(factor_cls: type[Factor]) -> type[Factor]:
    inst = factor_cls()
    FACTOR_REGISTRY[inst.name] = inst
    return factor_cls


def get_factor(name: str) -> Factor:
    if name not in FACTOR_REGISTRY:
        raise KeyError(f"Unknown factor {name!r}; registered: {sorted(FACTOR_REGISTRY)}")
    return FACTOR_REGISTRY[name]


def compute_all_factors(
    grids: DailyPanelGrids,
    dates: pd.DatetimeIndex | None = None,
    universe: str = "nifty500",
    factor_names: tuple[str, ...] = CORE_FACTOR_NAMES,
) -> dict[str, pd.DataFrame]:
    """Compute wide raw score matrices for all requested factors, masked by PIT eligibility.

    If `dates` is provided, slices the wide matrices to those signal dates without
    altering the underlying daily rolling computations.
    """
    mask = grids.universe_mask(universe)
    if dates is not None:
        idx = pd.DatetimeIndex(dates)
        mask = mask.reindex(idx).fillna(False)

    out: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        raw_wide = get_factor(name).compute_wide(grids)
        if dates is not None:
            raw_wide = raw_wide.reindex(pd.DatetimeIndex(dates))
        out[name] = raw_wide.where(mask)
    return out
