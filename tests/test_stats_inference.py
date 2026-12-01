"""Milestone 4/6 Gate Tests: Known-answer tests for Newey-West, BH, DSR, and PBO."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from factor_lab.evaluation.inference import (
    benjamini_hochberg,
    default_nw_lags,
    deflated_sharpe_ratio,
    newey_west_mean,
    probability_of_backtest_overfitting,
    sharpe_ratio,
)
from factor_lab.reporting.trial_ledger import TrialLedger


def _ar1(n: int, rho: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = rng.standard_normal()
    for t in range(1, n):
        x[t] = rho * x[t - 1] + rng.standard_normal()
    return x + 0.3


@pytest.mark.parametrize("lags", [0, 1, 3, 6])
def test_newey_west_matches_statsmodels_exact(lags: int) -> None:
    x = _ar1(250, 0.55, seed=7)
    ours = newey_west_mean(x, lags=lags)
    fit = sm.OLS(x, np.ones_like(x)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False}
    )
    assert ours.mean == pytest.approx(fit.params[0], rel=1e-12)
    assert ours.std_error == pytest.approx(fit.bse[0], rel=1e-10)
    assert ours.t_stat == pytest.approx(fit.tvalues[0], rel=1e-10)
    assert ours.p_value == pytest.approx(fit.pvalues[0], rel=1e-8)


def test_default_nw_lags_formula() -> None:
    assert default_nw_lags(100, overlap_horizon=1) == 4
    assert default_nw_lags(42, overlap_horizon=1) == 3
    assert default_nw_lags(100, overlap_horizon=6) == 5


def test_benjamini_hochberg_matches_statsmodels_and_monotonic() -> None:
    p = np.array([0.001, 0.04, 0.02, 0.50, 0.15])
    q = benjamini_hochberg(p)
    _, q_sm, _, _ = multipletests(p, method="fdr_bh")
    np.testing.assert_allclose(q, q_sm, rtol=1e-12)
    # Monotonicity in sorted order & never below raw p
    order = np.argsort(p)
    assert np.all(np.diff(q[order]) >= -1e-15)
    assert np.all(q >= p - 1e-15)

    # Preserves NaN without inflating m
    q_nan = benjamini_hochberg([0.01, np.nan, 0.03])
    assert np.isnan(q_nan[1])
    np.testing.assert_allclose(q_nan[[0, 2]], [0.02, 0.03])


def test_deflated_sharpe_ratio_monotonic_in_n_trials(tmp_path) -> None:
    rng = np.random.default_rng(11)
    rets = rng.normal(0.012, 0.04, size=120)
    d1 = deflated_sharpe_ratio(rets, n_trials=1, trial_variance=0.01)
    d5 = deflated_sharpe_ratio(rets, n_trials=5, trial_variance=0.01)
    d50 = deflated_sharpe_ratio(rets, n_trials=50, trial_variance=0.01)
    assert d1.dsr == pytest.approx(d1.psr)
    assert d1.dsr > d5.dsr > d50.dsr

    # Ledger integration deduplicates identical trials and counts distinct trials
    ledger = TrialLedger(tmp_path / "trials.jsonl")
    for k in range(5):
        ledger.record_trial(
            stage="dev",
            method=f"backtest_q5_{k}",
            params={"cost": 20.0},
            dataset_tag="test",
            metrics={"sharpe_monthly": float(sharpe_ratio(rets, 1) * (0.5 + 0.1 * k))},
        )
    # Duplicate call with same metrics must neither inflate trials nor bloat lines
    n_lines_before = len((tmp_path / "trials.jsonl").read_text(encoding="utf-8").splitlines())
    ledger.record_trial(
        stage="dev",
        method="backtest_q5_0",
        params={"cost": 20.0},
        dataset_tag="test",
        metrics={"sharpe_monthly": float(sharpe_ratio(rets, 1) * 0.5)},
    )
    n_lines_after = len((tmp_path / "trials.jsonl").read_text(encoding="utf-8").splitlines())
    assert n_lines_after == n_lines_before
    # Different metrics updates result without inflating trial count
    ledger.record_trial(
        stage="dev",
        method="backtest_q5_0",
        params={"cost": 20.0},
        dataset_tag="test",
        metrics={"sharpe_monthly": 0.1},
    )
    sharpes = ledger.backtest_sharpes(dataset_tag="test")
    assert len(sharpes) == 5


def test_pbo_approaches_half_on_noise_and_zero_on_skill() -> None:
    rng = np.random.default_rng(5)
    pbos = []
    for _ in range(25):
        noise = pd.DataFrame(rng.normal(0.0, 0.04, size=(96, 12)))
        pbos.append(probability_of_backtest_overfitting(noise, n_blocks=8).pbo)
    assert 0.35 <= np.mean(pbos) <= 0.65

    # One truly skilled configuration
    skilled = pd.DataFrame(rng.normal(0.0, 0.04, size=(96, 12)))
    skilled[3] += 0.03
    res_skill = probability_of_backtest_overfitting(skilled, n_blocks=8)
    assert res_skill.pbo < 0.05
    assert res_skill.n_splits == math.comb(8, 4)
