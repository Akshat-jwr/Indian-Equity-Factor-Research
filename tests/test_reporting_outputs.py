"""Milestone 7 Gate Tests: Report completeness, figure generation, and regime causality."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from factor_lab.config import REPO_ROOT, load_experiment_config
from factor_lab.evaluation.regimes import build_causal_regime_labels


def test_causal_regime_labels_no_future_leakage() -> None:
    dates = pd.bdate_range("2020-01-01", periods=320)
    close = pd.Series(1000.0 + pd.RangeIndex(len(dates)) * 1.5, index=dates)
    bench = pd.DataFrame(
        {
            "date": dates,
            "index_name": "Nifty 500",
            "open": close,
            "close": close,
        }
    )
    sig_dates = pd.DatetimeIndex([dates[280]])
    r1 = build_causal_regime_labels(bench, sig_dates, index_name="Nifty 500")

    # Mutate benchmark severely after sig_dates[0] -> labels must be identical
    bench_mut = bench.copy()
    bench_mut.loc[bench_mut["date"] > sig_dates[0], "close"] = 1.0
    r2 = build_causal_regime_labels(bench_mut, sig_dates, index_name="Nifty 500")
    pd.testing.assert_frame_equal(r1, r2)


def test_generated_figures_and_research_report_exist_and_resolve() -> None:
    cfg = load_experiment_config()
    outputs_dir = REPO_ROOT / cfg["paths"]["outputs_dir"]
    figures_dir = outputs_dir / "figures"
    report_path = outputs_dir / "RESEARCH_REPORT.md"

    expected_figs = [
        "01_pit_universe_coverage.png",
        "02_factor_correlation_heatmap.png",
        "03_ic_timeseries_and_cumic.png",
        "04_factor_decay_curves.png",
        "05_quintile_monotonicity.png",
        "06_equity_curves_net_vs_bench.png",
        "07_cost_sensitivity_decay.png",
        "08_synthetic_validation.png",
    ]
    for fname in expected_figs:
        fp = figures_dir / fname
        assert fp.exists(), f"Missing figure {fp}"
        assert fp.stat().st_size > 10_000, f"Figure too small: {fp}"

    assert report_path.exists(), "RESEARCH_REPORT.md missing"
    text = report_path.read_text(encoding="utf-8")
    assert "Executive Summary" in text
    assert "Locked Out-of-Sample Holdout" in text
    assert "Long-Horizon Cross-Dataset Check" in text
    assert "Active-Return" in text
    for match in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        resolved = (report_path.parent / Path(match)).resolve()
        assert resolved.exists(), f"Broken image link in report: {match}"

    readme_path = REPO_ROOT / "README.md"
    assert readme_path.exists(), "README.md missing"
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "Key Empirical Findings" in readme_text
    assert "NIFTY 100" in readme_text
    for match in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme_text):
        resolved = (REPO_ROOT / Path(match)).resolve()
        assert resolved.exists(), f"Broken image link in README: {match}"
