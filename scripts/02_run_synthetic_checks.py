"""Milestone 3: Run synthetic planted-signal and pure-null verification checks."""

from __future__ import annotations

from factor_lab.config import REPO_ROOT, load_experiment_config
from factor_lab.synthetic.verification import (
    run_mode_a_planted_verification,
    run_mode_b_null_calibration,
)


def main() -> None:
    cfg = load_experiment_config()
    tables_dir = REPO_ROOT / cfg["paths"]["outputs_dir"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["seeds"]["synthetic"])
    n_null = int(cfg["inference"]["synthetic_null_trials"])

    print("[Milestone 3] Running Mode A (Planted Momentum + 4 Noise Factors)...")
    mode_a_df, _ = run_mode_a_planted_verification(seed=seed)
    mode_a_df.to_csv(tables_dir / "synthetic_validation_summary.csv", index=False)
    print(mode_a_df[["factor", "mean_rank_ic", "nw_t_stat", "nw_p_value", "bh_q_value", "sig_q05", "Q5_Q1_ann_spread_pct"]].to_string(index=False))

    print(f"\n[Milestone 3] Running Mode B (Pure Null Calibration across {n_null} Monte Carlo seeds)...")
    calib_df, _ = run_mode_b_null_calibration(n_seeds=n_null, seed_offset=seed + 1000)
    calib_df.to_csv(tables_dir / "synthetic_null_calibration.csv", index=False)
    print(calib_df.to_string(index=False))


if __name__ == "__main__":
    main()
