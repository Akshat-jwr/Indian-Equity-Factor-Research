"""Milestone 3 Gate Tests: Synthetic planted-signal recovery & null-FPR calibration."""

from __future__ import annotations

from factor_lab.synthetic.verification import (
    run_mode_a_planted_verification,
    run_mode_b_null_calibration,
)


def test_mode_a_planted_signal_recovered_and_noise_rejected() -> None:
    summary, _ = run_mode_a_planted_verification(seed=42)
    planted = summary[summary["factor"] == "mom_12_1"].iloc[0]
    noise = summary[summary["factor"].str.startswith("noise_")]

    assert planted["mean_rank_ic"] > 0.04
    assert planted["nw_p_value"] < 0.01
    assert planted["bh_q_value"] < 0.05
    assert bool(planted["sig_q05"]) is True
    assert planted["Q5_ann_ret_pct"] > planted["Q1_ann_ret_pct"]
    assert planted["monotonicity_spearman"] >= 0.8

    assert len(noise) == 4
    assert not noise["sig_q05"].any()
    assert (noise["bh_q_value"] >= 0.05).all()


def test_mode_b_null_empirical_false_positive_rate_is_calibrated() -> None:
    calib, _ = run_mode_b_null_calibration(n_seeds=120, seed_offset=2025)
    pooled = calib[calib["factor"] == "ALL_5_POOLED"].iloc[0]
    # Empirical FPR at alpha=0.05 across 120 x 5 = 600 tests should stay calibrated near 3%-8%
    assert 0.025 <= float(pooled["empirical_fpr_at_05"]) <= 0.085
