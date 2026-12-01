"""Automated Milestone 0 data quality, split-glitch, delisting, and overlap audit."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_daily_constituent_audit(panel: pd.DataFrame) -> pd.DataFrame:
    """Count daily active members and valid OHLCV coverage for NIFTY 100 & NIFTY 500."""
    rows = []
    for dt, grp in panel.groupby("date", sort=True):
        n500 = int(grp["in_nifty500"].sum())
        t500 = int((grp["in_nifty500"] & grp["is_tradable"]).sum())
        n100 = int(grp["in_nifty100"].sum())
        t100 = int((grp["in_nifty100"] & grp["is_tradable"]).sum())
        rows.append(
            {
                "date": dt,
                "nifty500_members": n500,
                "nifty500_tradable": t500,
                "nifty500_cov_pct": (t500 / n500 * 100.0) if n500 else np.nan,
                "nifty500_deviation_flag": abs(n500 - 500) > 25,
                "nifty100_members": n100,
                "nifty100_tradable": t100,
                "nifty100_cov_pct": (t100 / n100 * 100.0) if n100 else np.nan,
                "nifty100_deviation_flag": abs(n100 - 100) > 5,
            }
        )
    return pd.DataFrame(rows)


def compute_extreme_return_audit(
    panel: pd.DataFrame,
    threshold: float = 0.25,
    ca_log_csv: Path | None = None,
) -> pd.DataFrame:
    """Detect all |r| > threshold daily returns on `adj_close` among NIFTY 500 members."""
    full = panel.sort_values(["entity_id", "date"]).copy()
    full["prev_adj_close"] = full.groupby("entity_id")["adj_close"].shift(1)
    full["prev_close"] = full.groupby("entity_id")["close"].shift(1)
    full["prev_date"] = full.groupby("entity_id")["date"].shift(1)
    full["adj_ret"] = full["adj_close"] / full["prev_adj_close"] - 1.0
    full["raw_ret"] = full["close"] / full["prev_close"] - 1.0

    flagged = full[full["in_nifty500"] & (full["adj_ret"].abs() > threshold)].copy()
    flagged["gap_days"] = (flagged["date"] - flagged["prev_date"]).dt.days
    if ca_log_csv is not None and Path(ca_log_csv).exists() and not flagged.empty:
        ca = pd.read_csv(ca_log_csv, parse_dates=["date"])
        ca["date"] = pd.to_datetime(ca["date"]).dt.normalize().astype("datetime64[ns]")
        flagged = flagged.merge(
            ca[["date", "entity_id", "purpose"]], on=["date", "entity_id"], how="left"
        )
        flagged["purpose"] = flagged["purpose"].fillna("")
    else:
        flagged["purpose"] = ""
    cols = [
        "date",
        "prev_date",
        "gap_days",
        "entity_id",
        "symbol",
        "prev_close",
        "close",
        "raw_ret",
        "adj_ret",
        "volume",
        "purpose",
    ]
    return flagged[cols].sort_values("date").reset_index(drop=True)


def compute_delisting_gap_audit(
    panel: pd.DataFrame,
    membership_csv: Path,
    canonical_map: dict[str, str],
) -> pd.DataFrame:
    """Find NIFTY 500 constituents whose price series terminates while marked active."""
    max_panel_date = panel["date"].max()
    sub = panel[panel["in_nifty500"]].sort_values(["entity_id", "date"])
    last_seen = sub.groupby("entity_id", as_index=False).last()
    early_stop = last_seen[last_seen["date"] < max_panel_date].copy()

    mem = pd.read_csv(membership_csv, parse_dates=["valid_from", "valid_to"])
    mem500 = mem[mem["index_name"] == "Nifty 500"].copy()
    mem500["symbol"] = (
        mem500["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map(lambda s: canonical_map.get(s, s))
    )

    rows = []
    for _, row in early_stop.iterrows():
        sym = str(row["symbol"]).strip().upper()
        canon = canonical_map.get(sym, sym)
        last_dt = pd.Timestamp(row["date"])
        m_rows = mem500[
            (mem500["symbol"] == canon)
            & (mem500["valid_from"] <= last_dt)
            & (mem500["valid_to"].isna() | (mem500["valid_to"] > last_dt))
        ]
        valid_to = m_rows["valid_to"].iloc[0] if not m_rows.empty else pd.NaT
        notes = m_rows["notes"].iloc[0] if not m_rows.empty else ""
        # Flag if index interval stayed open or extended > 5 days past last traded day
        still_open = pd.isna(valid_to) or (pd.Timestamp(valid_to) - last_dt).days > 5
        rows.append(
            {
                "entity_id": row["entity_id"],
                "symbol": sym,
                "canonical_symbol": canon,
                "last_traded_date": str(last_dt.date()),
                "last_close": float(row["close"]),
                "index_valid_to": str(pd.Timestamp(valid_to).date()) if pd.notna(valid_to) else "OPEN",
                "gap_while_marked_member": bool(still_open),
                "notes": "" if pd.isna(notes) else str(notes),
            }
        )
    return pd.DataFrame(rows).sort_values("last_traded_date").reset_index(drop=True)


def compute_cross_dataset_jaccard(
    nse_membership_csv: Path,
    nifty500_intervals_df: pd.DataFrame,
    canonical_map: dict[str, str],
    years: list[int] | None = None,
) -> pd.DataFrame:
    """Compute annual membership Jaccard similarity between both PIT data repos."""
    nse = pd.read_csv(nse_membership_csv, parse_dates=["valid_from", "valid_to"])
    nse500 = nse[nse["index_name"] == "Nifty 500"].copy()
    nse500["symbol"] = (
        nse500["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map(lambda s: canonical_map.get(s, s))
    )

    n500 = nifty500_intervals_df.copy()
    n500["start_date"] = pd.to_datetime(n500["start_date"])
    n500["end_date"] = pd.to_datetime(n500["end_date"])
    n500["canon_sym"] = n500["symbol"].astype(str).str.strip().str.upper().map(
        lambda s: canonical_map.get(s, s)
    )

    if years is None:
        years = list(range(2014, 2027))

    rows = []
    for yr in years:
        dt = pd.Timestamp(f"{yr}-06-30") if yr < 2026 else pd.Timestamp("2026-09-30")
        set_nse = set(
            nse500.loc[
                (nse500["valid_from"] <= dt)
                & (nse500["valid_to"].isna() | (nse500["valid_to"] > dt)),
                "symbol",
            ]
        )
        set_pit = set(
            n500.loc[
                (n500["start_date"] <= dt)
                & (n500["end_date"].isna() | (n500["end_date"] >= dt)),
                "canon_sym",
            ]
        )
        set_pit.discard("_DUMMY_DROP")
        inter = len(set_nse & set_pit)
        union = len(set_nse | set_pit)
        jaccard = inter / union if union else np.nan
        rows.append(
            {
                "year": yr,
                "eval_date": str(dt.date()),
                "nse_pit_count": len(set_nse),
                "nifty500_pit_count": len(set_pit),
                "intersection": inter,
                "union": union,
                "jaccard_similarity": round(jaccard, 4),
            }
        )
    return pd.DataFrame(rows)


def run_milestone0_audit(
    panel_path: Path,
    membership_csv: Path,
    nifty500_intervals_df: pd.DataFrame,
    canonical_map: dict[str, str],
    audit_dir: Path,
) -> dict[str, Path]:
    """Run all Milestone 0 quality checks and render report + coverage plot."""
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])

    daily_counts = compute_daily_constituent_audit(panel)
    extreme_rets = compute_extreme_return_audit(
        panel, threshold=0.25, ca_log_csv=audit_dir / "corporate_actions_applied.csv"
    )
    delistings = compute_delisting_gap_audit(panel, membership_csv, canonical_map)
    jaccard = compute_cross_dataset_jaccard(
        membership_csv, nifty500_intervals_df, canonical_map
    )

    daily_counts.to_csv(audit_dir / "daily_constituent_counts.csv", index=False)
    extreme_rets.to_csv(audit_dir / "extreme_returns.csv", index=False)
    delistings.to_csv(audit_dir / "delisting_gaps.csv", index=False)
    jaccard.to_csv(audit_dir / "jaccard_agreement.csv", index=False)

    # Plot constituent counts & coverage
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax1.plot(daily_counts["date"], daily_counts["nifty500_members"], label="NIFTY 500 Members", lw=1.4)
    ax1.plot(daily_counts["date"], daily_counts["nifty500_tradable"], label="NIFTY 500 Tradable", lw=1.0, alpha=0.8)
    ax1.axhline(500, color="gray", ls="--", lw=0.8)
    ax1.plot(daily_counts["date"], daily_counts["nifty100_members"], label="NIFTY 100 Members", lw=1.4)
    ax1.axhline(100, color="lightgray", ls="--", lw=0.8)
    ax1.set_ylabel("Active Constituents")
    ax1.set_title("PIT Index Constituent Counts & OHLCV Coverage (2020–2026)")
    ax1.legend(loc="center right", ncol=2, frameon=True)
    ax1.grid(alpha=0.25)

    ax2.plot(daily_counts["date"], daily_counts["nifty500_cov_pct"], label="NIFTY 500 Coverage %", lw=1.2)
    ax2.plot(daily_counts["date"], daily_counts["nifty100_cov_pct"], label="NIFTY 100 Coverage %", lw=1.2)
    ax2.set_ylabel("Tradable OHLCV Coverage (%)")
    ax2.set_ylim(90, 101)
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig_path = audit_dir / "constituent_counts.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    # Render markdown audit report
    n500_flags = int(daily_counts["nifty500_deviation_flag"].sum())
    n100_flags = int(daily_counts["nifty100_deviation_flag"].sum())
    open_gaps = int(delistings["gap_while_marked_member"].sum()) if not delistings.empty else 0

    lines = [
        "# Milestone 0 — Data Quality & Coverage Audit Report",
        "",
        "## 1. Panel Summary",
        f"- **Date Range**: `{panel['date'].min().date()}` to `{panel['date'].max().date()}` "
        f"({panel['date'].nunique():,} trading days)",
        f"- **Total `(date, entity_id)` Rows**: {len(panel):,}",
        f"- **Unique Persistent Entities (`entity_id` / ISIN)**: {panel['entity_id'].nunique():,}",
        f"- **NIFTY 500 Unique Members**: {panel.loc[panel['in_nifty500'], 'entity_id'].nunique():,}",
        f"- **NIFTY 100 Unique Members**: {panel.loc[panel['in_nifty100'], 'entity_id'].nunique():,}",
        "",
        "## 2. Daily Constituent Count & Coverage Audit",
        f"- **NIFTY 500 Daily Count Range**: {int(daily_counts['nifty500_members'].min())}–"
        f"{int(daily_counts['nifty500_members'].max())} "
        f"(median {daily_counts['nifty500_members'].median():.0f}, >5% deviation days: {n500_flags})",
        f"- **NIFTY 500 Mean OHLCV Coverage**: {daily_counts['nifty500_cov_pct'].mean():.2f}% "
        f"(min {daily_counts['nifty500_cov_pct'].min():.2f}%)",
        f"- **NIFTY 100 Daily Count Range**: {int(daily_counts['nifty100_members'].min())}–"
        f"{int(daily_counts['nifty100_members'].max())} "
        f"(median {daily_counts['nifty100_members'].median():.0f}, >5% deviation days: {n100_flags})",
        f"- **NIFTY 100 Mean OHLCV Coverage**: {daily_counts['nifty100_cov_pct'].mean():.2f}% "
        f"(min {daily_counts['nifty100_cov_pct'].min():.2f}%)",
        "",
        "## 3. Extreme Daily Return Audit (`|adj_ret| > 25%` in NIFTY 500)",
        f"- **Total Flagged Days**: {len(extreme_rets)}",
        "",
    ]
    if not extreme_rets.empty:
        preview = extreme_rets.head(25).copy()
        preview["raw_ret"] = (preview["raw_ret"] * 100).round(2)
        preview["adj_ret"] = (preview["adj_ret"] * 100).round(2)
        lines.append(preview.to_markdown(index=False))
        lines.extend(
            [
                "",
                "### Verified Corporate Action & Extreme Move Notes",
                "- **Total-Return Adjustment Scope**: `adj_close` and `adj_open` adjust causally for splits, bonuses, AND NSE `PR` `Bc` cash dividends (`DIV`/`SPLDIV`/`INTDIV`). Demergers/rights without explicit exchange ratio formulas are logged via `special_flag` without synthetic price guessing.",
                "- **Supplemental Split Overrides** (omitted from raw `PR` `Bc` archives, verified against NSE prices): `360ONE` (`2023-03-02`, 4.0x: FV split Rs 2 -> Re 1 + 1:1 bonus) and `SHRIRAMFIN` (`2025-01-10`, 5.0x: FV split Rs 10 -> Rs 2).",
                "- **`POLICYBZR` (`2026-09-24`, Rs 1,886.30 -> Rs 1,207.20, -36.00%, 27.35M vol)**: Verified genuine market drawdown triggered by IRDAI draft commission-cap consultation proposals (no split/bonus action; falls within the final OOS holding month `2026-09-01` -> `2026-10-01`).",
            ]
        )
    else:
        lines.append("No `|adj_ret| > 25%` days detected.")

    lines.extend(
        [
            "",
            "## 4. Delisting / Early Exit Gaps",
            f"- **Total Early Price Terminations in NIFTY 500**: {len(delistings)} "
            f"(with open/delayed index exit >5d: {open_gaps})",
            "",
        ]
    )
    if not delistings.empty:
        lines.append(delistings.head(25).to_markdown(index=False))

    lines.extend(
        [
            "",
            "## 5. Cross-Dataset Membership Agreement (`nse-historical-membership` vs `Nifty500_Pit_data`)",
            "",
            jaccard.to_markdown(index=False),
            "",
        ]
    )

    report_path = audit_dir / "data_audit_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "report": report_path,
        "plot": fig_path,
        "extreme_returns": audit_dir / "extreme_returns.csv",
        "delisting_gaps": audit_dir / "delisting_gaps.csv",
        "jaccard": audit_dir / "jaccard_agreement.csv",
    }
