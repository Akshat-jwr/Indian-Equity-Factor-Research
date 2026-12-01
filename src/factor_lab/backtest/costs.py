"""Indian delivery-equity transaction cost model."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_turnover(
    target_weights: pd.Series | np.ndarray,
    drifted_weights: pd.Series | np.ndarray,
) -> float:
    """Compute total portfolio traded notional fraction `sum_i |w_target[i] - w_drifted[i]|`.

    Counts both buys and sells. Multiplying this value by `cost_per_side_bps / 10_000`
    ensures a 100% portfolio replacement (`turnover = 2.0`) incurs `2 * cost_per_side_bps`
    round-trip cost (e.g. `2 * 20 = 40 bps`).
    """
    if isinstance(target_weights, pd.Series) and isinstance(drifted_weights, pd.Series):
        aligned_t, aligned_d = target_weights.align(drifted_weights, fill_value=0.0)
        return float(np.abs(aligned_t.to_numpy(float) - aligned_d.to_numpy(float)).sum())
    t = np.asarray(target_weights, dtype=float)
    d = np.asarray(drifted_weights, dtype=float)
    return float(np.abs(t - d).sum())


def apply_transaction_cost(
    gross_return: float,
    turnover: float,
    cost_per_side_bps: float = 20.0,
) -> tuple[float, float]:
    """Return `(net_return, cost_drag)` for a rebalance period."""
    cost_drag = (cost_per_side_bps / 10_000.0) * turnover
    return float(gross_return - cost_drag), float(cost_drag)
