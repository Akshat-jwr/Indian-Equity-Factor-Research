"""Factor computation, registry, and cross-sectional preprocessing."""

from factor_lab.factors.base import (
    CORE_FACTOR_NAMES,
    FACTOR_REGISTRY,
    Factor,
    compute_all_factors,
    get_factor,
    register_factor,
)
from factor_lab.factors.liquidity import AmihudIlliquidity60d, TurnoverSurprise
from factor_lab.factors.preprocess import (
    compute_factor_diagnostics,
    preprocess_cross_section,
    rank_cross_section,
    winsorize_cross_section,
    zscore_cross_section,
)
from factor_lab.factors.technical import LowVolatility60d, Momentum12_1, ShortTermReversal1m

__all__ = [
    "AmihudIlliquidity60d",
    "CORE_FACTOR_NAMES",
    "FACTOR_REGISTRY",
    "Factor",
    "LowVolatility60d",
    "Momentum12_1",
    "ShortTermReversal1m",
    "TurnoverSurprise",
    "compute_all_factors",
    "compute_factor_diagnostics",
    "get_factor",
    "preprocess_cross_section",
    "rank_cross_section",
    "register_factor",
    "winsorize_cross_section",
    "zscore_cross_section",
]
