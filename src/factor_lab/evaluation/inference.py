"""Newey-West HAC, Benjamini-Hochberg FDR, Deflated Sharpe Ratio, and PBO (CSCV)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from statistics import NormalDist

import numpy as np
import pandas as pd

EULER_GAMMA = 0.5772156649015329
_NORMAL = NormalDist()


def default_nw_lags(n_obs: int, overlap_horizon: int = 1) -> int:
    """Automatic Andrews/Newey-West Bartlett lag rule: `max(h - 1, floor(4*(T/100)^(2/9)))`."""
    if n_obs <= 1:
        return 0
    rule_of_thumb = math.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0))
    return max(max(0, overlap_horizon - 1), rule_of_thumb)


def two_sided_p_value(t_stat: float) -> float:
    if not np.isfinite(t_stat):
        return math.nan
    return math.erfc(abs(t_stat) / math.sqrt(2.0))


@dataclass(frozen=True)
class NeweyWestResult:
    mean: float
    std_error: float
    t_stat: float
    p_value: float
    n_obs: int
    lags: int


def newey_west_mean(
    values,
    lags: int | None = None,
    overlap_horizon: int = 1,
) -> NeweyWestResult:
    """Test whether a time series mean equals zero using Newey-West HAC errors."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return NeweyWestResult(math.nan, math.nan, math.nan, math.nan, n, 0)

    if lags is None:
        lags = default_nw_lags(n, overlap_horizon)
    lags = max(0, min(int(lags), n - 1))

    mean = float(x.mean())
    d = x - mean
    lrv = float(d @ d) / n
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1.0)
        lrv += 2.0 * w * float(d[j:] @ d[:-j]) / n
    lrv = max(lrv, 0.0)
    se = math.sqrt(lrv / n)
    if se == 0.0:
        return NeweyWestResult(mean, 0.0, math.nan, math.nan, n, lags)
    t_stat = mean / se
    return NeweyWestResult(mean, se, t_stat, two_sided_p_value(t_stat), n, lags)


def benjamini_hochberg(p_values) -> np.ndarray:
    """Benjamini-Hochberg (1995) step-up FDR q-values preserving NaN slots."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    present = ~np.isnan(p)
    m = int(present.sum())
    if m == 0:
        return out
    vals = p[present]
    order = np.argsort(vals, kind="stable")
    p_sorted = vals[order]
    ranks = np.arange(1, m + 1, dtype=float)
    scaled = p_sorted * m / ranks
    q_sorted = np.minimum.accumulate(np.clip(scaled, 0.0, 1.0)[::-1])[::-1]
    q = np.empty(m, dtype=float)
    q[order] = q_sorted
    out[present] = q
    return out


def holm_bonferroni(p_values) -> np.ndarray:
    """Holm step-down family-wise error adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    present = ~np.isnan(p)
    m = int(present.sum())
    if m == 0:
        return out
    vals = p[present]
    order = np.argsort(vals, kind="stable")
    p_sorted = vals[order]
    scaled = np.clip(p_sorted * (m - np.arange(m, dtype=float)), 0.0, 1.0)
    adj_sorted = np.maximum.accumulate(scaled)
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    out[present] = adj
    return out


def sharpe_ratio(returns, periods_per_year: int = 12) -> float:
    """Sample Sharpe ratio scaled by `sqrt(periods_per_year)`."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return math.nan
    sd = float(r.std(ddof=1))
    if sd == 0.0:
        return math.nan
    return float(r.mean() / sd * math.sqrt(periods_per_year))


def sharpe_standard_error(returns) -> float:
    """Non-normal Mertens/Bailey-Lopez de Prado SE of the per-period Sharpe ratio."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    sr = sharpe_ratio(r, periods_per_year=1)
    if n < 3 or math.isnan(sr):
        return math.nan
    centred = r - r.mean()
    scale = float(r.std(ddof=0))
    if scale == 0.0:
        return math.nan
    skew = float(np.mean(centred**3) / (scale**3))
    kurt = float(np.mean(centred**4) / (scale**4))  # plain kurtosis (3 for Gaussian)
    var = (1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr**2)) / (n - 1)
    return math.sqrt(max(var, 0.0))


def probabilistic_sharpe_ratio(returns, benchmark_sr: float = 0.0) -> float:
    sr = sharpe_ratio(returns, periods_per_year=1)
    se = sharpe_standard_error(returns)
    if math.isnan(sr) or math.isnan(se) or se == 0.0:
        return math.nan
    return _NORMAL.cdf((sr - benchmark_sr) / se)


def expected_max_sharpe(n_trials: int, trial_variance: float) -> float:
    """Expected maximum per-period Sharpe across `n_trials` null strategies."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if n_trials == 1 or trial_variance <= 0.0:
        return 0.0
    a = _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    b = _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(trial_variance) * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b)


@dataclass(frozen=True)
class DeflatedSharpeResult:
    sharpe_monthly: float
    sharpe_annual: float
    skewness: float
    excess_kurtosis: float
    psr: float
    n_trials: int
    trial_variance: float
    hurdle_monthly: float
    hurdle_annual: float
    dsr: float


def deflated_sharpe_ratio(
    returns,
    n_trials: int,
    trial_variance: float,
    periods_per_year: int = 12,
) -> DeflatedSharpeResult:
    """Compute Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    sr_m = sharpe_ratio(r, periods_per_year=1)
    if r.size >= 3 and r.std(ddof=0) > 0:
        c = r - r.mean()
        sd0 = float(r.std(ddof=0))
        skew = float(np.mean(c**3) / (sd0**3))
        ex_kurt = float(np.mean(c**4) / (sd0**4)) - 3.0
    else:
        skew, ex_kurt = math.nan, math.nan

    hurdle_m = expected_max_sharpe(n_trials, trial_variance)
    psr = probabilistic_sharpe_ratio(r, 0.0)
    dsr = probabilistic_sharpe_ratio(r, hurdle_m)
    scale_ann = math.sqrt(periods_per_year)
    return DeflatedSharpeResult(
        sharpe_monthly=sr_m,
        sharpe_annual=sr_m * scale_ann if np.isfinite(sr_m) else math.nan,
        skewness=skew,
        excess_kurtosis=ex_kurt,
        psr=psr,
        n_trials=n_trials,
        trial_variance=float(trial_variance),
        hurdle_monthly=hurdle_m,
        hurdle_annual=hurdle_m * scale_ann,
        dsr=dsr,
    )


@dataclass(frozen=True)
class PboResult:
    pbo: float
    logits: np.ndarray
    in_sample_sharpe: np.ndarray
    out_of_sample_sharpe: np.ndarray
    n_splits: int
    n_configurations: int


def probability_of_backtest_overfitting(
    returns: pd.DataFrame,
    n_blocks: int = 8,
) -> PboResult:
    """Combinatorially Symmetric Cross-Validation (CSCV) PBO (Bailey et al. 2017)."""
    if n_blocks < 2 or n_blocks % 2 != 0:
        raise ValueError("n_blocks must be an even integer >= 2")
    values = returns.dropna().to_numpy(dtype=float)
    n_configs = values.shape[1]
    if n_configs < 2:
        raise ValueError("need at least two configurations for PBO")
    block_len = values.shape[0] // n_blocks
    if block_len < 2:
        raise ValueError("not enough observations per block")
    values = values[values.shape[0] - block_len * n_blocks :]

    blocks = values.reshape(n_blocks, block_len, n_configs)
    sums = blocks.sum(axis=1)
    squares = (blocks**2).sum(axis=1)
    half = n_blocks // 2
    n_obs = half * block_len

    def _sr(idx: np.ndarray) -> np.ndarray:
        mean = sums[idx].sum(axis=0) / n_obs
        var = (squares[idx].sum(axis=0) - n_obs * (mean**2)) / (n_obs - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(var > 0, mean / np.sqrt(var), -np.inf)

    all_blocks = np.arange(n_blocks)
    logits, is_sr, oos_sr = [], [], []
    for chosen in combinations(range(n_blocks), half):
        inside = np.array(chosen, dtype=int)
        outside = np.setdiff1d(all_blocks, inside, assume_unique=True)
        sr_in = _sr(inside)
        sr_out = _sr(outside)
        winner = int(np.argmax(sr_in))
        rank = 1 + int((sr_out < sr_out[winner]).sum())
        omega = rank / (n_configs + 1)
        logits.append(math.log(omega / (1.0 - omega)))
        is_sr.append(float(sr_in[winner]))
        oos_sr.append(float(sr_out[winner]))

    logits_arr = np.asarray(logits, dtype=float)
    return PboResult(
        pbo=float((logits_arr <= 0.0).mean()),
        logits=logits_arr,
        in_sample_sharpe=np.asarray(is_sr, dtype=float),
        out_of_sample_sharpe=np.asarray(oos_sr, dtype=float),
        n_splits=len(logits),
        n_configurations=n_configs,
    )
