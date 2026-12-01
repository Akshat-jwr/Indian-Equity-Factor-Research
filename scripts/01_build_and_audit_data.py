"""Milestone 0: Ingest NSE PIT data, resolve entities, and generate audit report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from factor_lab.config import REPO_ROOT, load_experiment_config
from factor_lab.data.audit import run_milestone0_audit
from factor_lab.data.entity_resolver import extract_observed_symbol_renames, load_symbol_renames
from factor_lab.data.ingest_nifty500 import build_nifty500_pit_intervals
from factor_lab.data.ingest_nse_pit import ingest_nse_pit_universe
from factor_lab.data.panel_builder import save_rebalance_artifacts


def main() -> None:
    cfg = load_experiment_config()
    raw_dir = REPO_ROOT / cfg["paths"]["raw_dir"]
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    references_dir = REPO_ROOT / cfg["paths"]["references_dir"]
    audit_dir = REPO_ROOT / cfg["paths"]["outputs_dir"] / "audit"

    start = cfg["data_window"]["start"]
    end = cfg["data_window"]["end"]

    print(f"[Milestone 0] Ingesting NSE PIT dataset ({start} to {end})...")
    outputs = ingest_nse_pit_universe(
        start_date=start,
        end_date=end,
        raw_nse_dir=raw_dir / "nse",
        references_dir=references_dir,
        processed_dir=processed_dir,
        audit_dir=audit_dir,
    )

    membership_csv = (
        references_dir
        / "nse-historical-membership"
        / "index_history"
        / "data"
        / "index_membership_history.csv"
    )
    current_500_csv = (
        references_dir
        / "nse-historical-membership"
        / "index_history"
        / "data"
        / "current_snapshot"
        / "nifty_500.csv"
    )
    manual_renames = (
        references_dir
        / "nse-historical-membership"
        / "index_history"
        / "data"
        / "manual_overrides"
        / "symbol_renames.json"
    )
    observed_renames = extract_observed_symbol_renames(pd.read_parquet(outputs["pit_panel"]))
    canonical_map, _ = load_symbol_renames(
        raw_dir / "nse" / "symbolchange.csv",
        manual_renames,
        observed_renames=observed_renames,
    )

    print("[Milestone 0] Building Nifty500_Pit_data snapshot intervals for cross-check...")
    nifty500_intervals = build_nifty500_pit_intervals(
        cache_dir=raw_dir / "nifty500_pit",
        nse_membership_csv=membership_csv,
        current_snapshot_csv=current_500_csv,
    )

    print("[Milestone 0] Running automated data quality & overlap audit...")
    audit_paths = run_milestone0_audit(
        panel_path=outputs["pit_panel"],
        membership_csv=membership_csv,
        nifty500_intervals_df=nifty500_intervals,
        canonical_map=canonical_map,
        audit_dir=audit_dir,
    )
    reb_path = save_rebalance_artifacts(
        panel_path=outputs["pit_panel"],
        processed_dir=processed_dir,
        splits=cfg["splits"],
    )
    print(f"Done. Report written to: {Path(audit_paths['report'])}")
    print(f"Rebalance calendar written to: {reb_path}")


if __name__ == "__main__":
    main()
