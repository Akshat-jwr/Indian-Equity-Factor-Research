"""Milestone 7: Generate all 8 figures and compile outputs/RESEARCH_REPORT.md and README.md."""

from __future__ import annotations

from factor_lab.config import REPO_ROOT, load_experiment_config
from factor_lab.reporting.plots import generate_all_figures
from factor_lab.reporting.report_builder import build_readme, build_research_report


def main() -> None:
    cfg = load_experiment_config()
    outputs_dir = REPO_ROOT / cfg["paths"]["outputs_dir"]
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    audit_dir = outputs_dir / "audit"
    tables_dir = outputs_dir / "tables"
    figures_dir = outputs_dir / "figures"
    ledger_path = REPO_ROOT / cfg["paths"]["trial_registry"]
    report_path = outputs_dir / "RESEARCH_REPORT.md"
    readme_path = REPO_ROOT / "README.md"

    print("[Milestone 7] Rendering figures 01-08...")
    figs = generate_all_figures(audit_dir=audit_dir, tables_dir=tables_dir, figures_dir=figures_dir)
    for fp in figs:
        print(f"  wrote {fp.relative_to(REPO_ROOT)}")

    print("[Milestone 7] Programmatically compiling RESEARCH_REPORT.md and README.md...")
    out_report = build_research_report(
        audit_dir=audit_dir,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        ledger_path=ledger_path,
        processed_dir=processed_dir,
        output_path=report_path,
    )
    out_readme = build_readme(
        tables_dir=tables_dir,
        ledger_path=ledger_path,
        output_path=readme_path,
    )
    print(f"  wrote {out_report.relative_to(REPO_ROOT)} ({out_report.stat().st_size:,} bytes)")
    print(f"  wrote {out_readme.relative_to(REPO_ROOT)} ({out_readme.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
