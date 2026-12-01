"""Synthetic daily OHLCV panel generator and end-to-end statistical recovery checks."""

from factor_lab.synthetic.generator import (
    SyntheticDailyDataset,
    generate_synthetic_daily_panel,
)
from factor_lab.synthetic.verification import (
    run_mode_a_planted_verification,
    run_mode_b_null_calibration,
)

__all__ = [
    "SyntheticDailyDataset",
    "generate_synthetic_daily_panel",
    "run_mode_a_planted_verification",
    "run_mode_b_null_calibration",
]
