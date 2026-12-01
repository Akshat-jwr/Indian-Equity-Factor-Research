"""Publication-grade research figures (01-08) generated strictly from saved tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FACTOR_LABELS = {
    "mom_12_1": "Momentum (12-1m)",
    "rev_1m": "Reversal (1m)",
    "low_vol_60d": "Low Vol (60d)",
    "amihud_60d": "Amihud Illiq (60d)",
    "turnover_surprise": "Turnover Surprise",
}

FACTOR_COLORS = {
    "mom_12_1": "#0072B2",       # Blue
    "rev_1m": "#D55E00",         # Vermilion
    "low_vol_60d": "#009E73",    # Teal-green
    "amihud_60d": "#CC79A7",     # Purple
    "turnover_surprise": "#E69F00",  # Amber
}

FACTOR_ORDER = [
    "mom_12_1",
    "rev_1m",
    "low_vol_60d",
    "amihud_60d",
    "turnover_surprise",
]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.fontsize": 9,
        }
    )


def plot_01_pit_universe_coverage(audit_dir: Path, figures_dir: Path) -> Path:
    counts = pd.read_csv(audit_dir / "daily_constituent_counts.csv", parse_dates=["date"])
    jaccard = pd.read_csv(audit_dir / "jaccard_agreement.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax = axes[0]
    ax.plot(counts["date"], counts["nifty500_members"], color="#0072B2", lw=1.4, label="NIFTY 500 Members")
    ax.plot(counts["date"], counts["nifty500_tradable"], color="#56B4E9", lw=1.0, ls="--", label="NIFTY 500 Tradable")
    ax.plot(counts["date"], counts["nifty100_members"], color="#009E73", lw=1.4, label="NIFTY 100 Members")
    ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31"), color="#E69F00", alpha=0.10, label="Warmup (2020)")
    ax.axvspan(pd.Timestamp("2024-07-01"), counts["date"].max(), color="#CC79A7", alpha=0.12, label="Locked OOS (2024-07+)")
    ax.axvline(pd.Timestamp("2021-01-01"), color="#444444", ls=":", lw=1.0)
    ax.axvline(pd.Timestamp("2024-07-01"), color="#444444", ls="--", lw=1.0)
    ax.set_title("Daily Point-in-Time Constituent & Tradability Coverage")
    ax.set_ylabel("Stock Count")
    ax.set_ylim(0, 540)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.45), ncol=2, fontsize=8.5)

    ax2 = axes[1]
    colors = ["#999999" if y < 2018 else ("#E69F00" if y < 2020 else "#0072B2") for y in jaccard["year"]]
    bars = ax2.bar(jaccard["year"].astype(str), jaccard["jaccard_similarity"], color=colors, edgecolor="#222222", lw=0.6)
    ax2.axhline(0.90, color="#009E73", ls="--", lw=1.1, label="Clean Cutoff (0.90)")
    for b, val in zip(bars, jaccard["jaccard_similarity"], strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val - 0.11,
            f"{val:.2f}",
            ha="center",
            va="top",
            fontsize=7.5,
            color="white",
            fontweight="bold",
            rotation=90,
        )
    ax2.set_title("PIT Cross-Check Agreement (NSE vs Nifty500_Pit)")
    ax2.set_ylabel("Jaccard Similarity")
    ax2.set_ylim(0, 1.15)
    ax2.tick_params(axis="x", rotation=45)
    ax2.legend(loc="lower right")

    fig.suptitle("PIT Universe Audit: Complete Coverage (2020-2026) & Historical Cross-Dataset Agreement", fontweight="bold", y=1.02)
    fig.tight_layout()
    out = figures_dir / "01_pit_universe_coverage.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_02_factor_correlation_heatmap(tables_dir: Path, figures_dir: Path) -> Path:
    corr = pd.read_csv(tables_dir / "factor_corr_dev.csv").set_index("factor")
    corr = corr.loc[FACTOR_ORDER, FACTOR_ORDER]
    labels = [FACTOR_LABELS[f] for f in FACTOR_ORDER]

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    im = ax.imshow(corr.to_numpy(float), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Cross-Sectional Spearman Corr", fontsize=9.5)

    ax.set_xticks(range(len(labels)), labels=labels, rotation=28, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.grid(False)

    vals = corr.to_numpy(float)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            txt_col = "white" if abs(v) > 0.55 else "#111111"
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", color=txt_col, fontweight="bold" if i == j else "normal")

    ax.set_title("Dev Period (2021-2024H1) Pairwise Factor Rank Correlation")
    fig.tight_layout()
    out = figures_dir / "02_factor_correlation_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_03_ic_timeseries_and_cumic(tables_dir: Path, figures_dir: Path) -> Path:
    ic_ts = pd.read_csv(tables_dir / "ic_timeseries_full.csv", parse_dates=["signal_date"]).sort_values("signal_date")
    oos_mask = ic_ts["split"] == "oos"
    oos_start = ic_ts.loc[oos_mask, "signal_date"].min()
    dev_mom = ic_ts.loc[~oos_mask, "mom_12_1_rank_ic"].mean()
    oos_mom = ic_ts.loc[oos_mask, "mom_12_1_rank_ic"].mean()

    fig, axes = plt.subplots(2, 1, figsize=(12.2, 7.2), sharex=True)

    # Top panel: mom_12_1 monthly RankIC bars + rolling mean
    ax = axes[0]
    vals = ic_ts["mom_12_1_rank_ic"]
    bar_colors = ["#009E73" if v >= 0 else "#D55E00" for v in vals]
    ax.bar(ic_ts["signal_date"], vals, width=20, color=bar_colors, alpha=0.65, label="Monthly RankIC (Momentum 12-1m)")
    ax.plot(ic_ts["signal_date"], vals.rolling(6, min_periods=3).mean(), color="#111111", lw=1.8, label="6m Rolling Mean")
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.axvspan(oos_start, ic_ts["signal_date"].max() + pd.Timedelta(days=15), color="#CC79A7", alpha=0.10, label="Locked OOS Holdout")
    ax.axvline(oos_start - pd.Timedelta(days=15), color="#333333", ls="--", lw=1.1)
    ax.set_title(
        f"Momentum (12-1m) Monthly Spearman RankIC | Dev Mean: {dev_mom:+.4f} vs OOS Mean: {oos_mom:+.4f}"
    )
    ax.set_ylabel("Spearman RankIC")
    ax.legend(loc="lower left", ncol=3)

    # Bottom panel: Cumulative RankIC across all 5 factors
    ax2 = axes[1]
    for f in FACTOR_ORDER:
        cum = ic_ts[f"{f}_rank_ic"].cumsum()
        ax2.plot(
            ic_ts["signal_date"],
            cum,
            color=FACTOR_COLORS[f],
            lw=2.3 if f == "mom_12_1" else 1.5,
            label=f"{FACTOR_LABELS[f]} (Full={cum.iloc[-1]:+.2f})",
        )
    ax2.axhline(0.0, color="#333333", lw=0.9)
    ax2.axvspan(oos_start, ic_ts["signal_date"].max() + pd.Timedelta(days=15), color="#CC79A7", alpha=0.10)
    ax2.axvline(oos_start - pd.Timedelta(days=15), color="#333333", ls="--", lw=1.1)
    ax2.set_title("Cumulative Monthly RankIC Across All Five Factors (Dev 2021-2024H1 -> OOS 2024H2-2026)")
    ax2.set_ylabel("Cumulative RankIC")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.legend(loc="upper left", ncol=2)

    fig.tight_layout()
    out = figures_dir / "03_ic_timeseries_and_cumic.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_04_factor_decay_curves(tables_dir: Path, figures_dir: Path) -> Path:
    decay = pd.read_csv(tables_dir / "factor_decay_dev.csv")
    horizons = sorted(decay["horizon_days"].unique())
    x_pos = np.arange(len(horizons))

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for f in FACTOR_ORDER:
        sub = decay[decay["factor"] == f].sort_values("horizon_days")
        y = sub["mean_rank_ic"].to_numpy(float)
        se = sub["nw_se"].to_numpy(float)
        ax.errorbar(
            x_pos,
            y,
            yerr=se,
            marker="o",
            capsize=3,
            lw=2.3 if f == "mom_12_1" else 1.5,
            color=FACTOR_COLORS[f],
            label=FACTOR_LABELS[f],
        )
    ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
    ax.set_xticks(x_pos, [f"{h}d" for h in horizons])
    ax.set_xlabel("Forward Holding Horizon from t+1 Open (Trading Days)")
    ax.set_ylabel("Mean Spearman RankIC (+/- 1 NW SE)")
    ax.set_title("Dev Period Multi-Horizon Signal Decay: Microstructure Reversal vs Persistent Momentum")
    ax.legend(loc="upper left", ncol=2)

    fig.tight_layout()
    out = figures_dir / "04_factor_decay_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_05_quintile_monotonicity(tables_dir: Path, figures_dir: Path) -> Path:
    q_dev = pd.read_csv(tables_dir / "quintile_summary_dev.csv").set_index("factor")
    q_oos = pd.read_csv(tables_dir / "quintile_summary_oos.csv").set_index("factor")

    fig, axes = plt.subplots(2, 5, figsize=(16.0, 6.8), sharey="row")
    q_cols = [f"Q{k}_ann_ret_pct" for k in range(1, 6)]
    q_lbls = ["Q1\n(Low)", "Q2", "Q3", "Q4", "Q5\n(High)"]

    for col_i, f in enumerate(FACTOR_ORDER):
        for row_i, (df, split_lbl) in enumerate([(q_dev, "Dev (2021-2024H1)"), (q_oos, "Locked OOS (2024H2-2026)")]):
            ax = axes[row_i, col_i]
            vals = [float(df.loc[f, c]) for c in q_cols]
            bar_cols = ["#999999", "#999999", "#999999", "#56B4E9", FACTOR_COLORS[f]]
            ax.bar(q_lbls, vals, color=bar_cols, edgecolor="#222222", lw=0.6)
            ax.axhline(0.0, color="#333333", lw=0.8)
            rho = float(df.loc[f, "monotonicity_spearman"])
            spread = float(df.loc[f, "Q5_Q1_ann_spread_pct"])
            nw_t = float(df.loc[f, "Q5_Q1_nw_t"])
            if row_i == 0:
                ax.set_title(f"{FACTOR_LABELS[f]}\nrho={rho:+.2f} | L/S={spread:+.1f}% (t={nw_t:+.2f})", fontsize=9.2)
            else:
                ax.set_title(f"OOS: rho={rho:+.2f} | L/S={spread:+.1f}% (t={nw_t:+.2f})", fontsize=8.8)
            if col_i == 0:
                ax.set_ylabel(f"{split_lbl}\nAnn Gross Return (%)", fontsize=9.5)

    fig.suptitle("Quintile Sort Annualized Returns (Gross): In-Sample Dev vs Locked OOS", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = figures_dir / "05_quintile_monotonicity.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_06_equity_curves_net_vs_bench(tables_dir: Path, figures_dir: Path) -> Path:
    df = pd.read_csv(tables_dir / "portfolio_returns_full.csv", parse_dates=["signal_date"]).sort_values("signal_date")
    oos_start = df.loc[df["split"] == "oos", "signal_date"].min()
    dates = df["signal_date"]

    series_spec = [
        ("mom_12_1_q5_net", "Mom (12-1m) Q5 Net", "#0072B2", 2.4, "-"),
        ("mom_12_1_q5_buf30_net", "Mom Q5 Buf30 Net (Frozen)", "#004B7A", 1.8, "--"),
        ("amihud_60d_q5_net", "Amihud Q5 Net", "#CC79A7", 1.3, "-"),
        ("turnover_surprise_q5_net", "Turnover Surp. Q5 Net", "#E69F00", 1.3, "-"),
        ("rev_1m_q5_net", "Reversal (1m) Q5 Net", "#D55E00", 1.3, "-"),
        ("low_vol_60d_q5_net", "Low Vol (60d) Q5 Net", "#009E73", 1.3, "-"),
        ("ew_universe_gross", "EW-Universe Gross", "#444444", 1.8, "-."),
        ("benchmark_nifty500_pr", "NIFTY 500 PR", "#000000", 1.8, ":"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(12.2, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.7, 1.0]})

    ax = axes[0]
    dd_map: dict[str, pd.Series] = {}
    for col, lbl, colr, lw, ls in series_spec:
        wealth = (1.0 + df[col]).cumprod()
        peak = wealth.cummax()
        dd_map[col] = (wealth / peak - 1.0) * 100.0
        cagr = (wealth.iloc[-1] ** (12.0 / len(df)) - 1.0) * 100.0
        ax.plot(dates, wealth, color=colr, lw=lw, ls=ls, label=f"{lbl} ({cagr:.1f}%/yr)")

    ax.set_yscale("log")
    ax.axvspan(oos_start, dates.max() + pd.Timedelta(days=15), color="#CC79A7", alpha=0.10, label="Locked OOS Holdout")
    ax.axvline(oos_start - pd.Timedelta(days=15), color="#333333", ls="--", lw=1.1)
    ax.set_ylabel("Wealth Index (2021-01 = 1.0, Log Scale)")
    ax.set_title("Q5 Long-Only Net Wealth Curves (20 bps/side) vs EW-Universe & NIFTY 500 PR (Full 68 Months)")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)

    ax2 = axes[1]
    for col, lbl, colr, lw, ls in [
        ("mom_12_1_q5_net", "Mom Q5 Net", "#0072B2", 2.0, "-"),
        ("mom_12_1_q5_buf30_net", "Mom Q5 Buf30 Net", "#004B7A", 1.6, "--"),
        ("ew_universe_gross", "EW-Universe Gross", "#444444", 1.5, "-."),
        ("benchmark_nifty500_pr", "NIFTY 500 PR", "#000000", 1.5, ":"),
    ]:
        ax2.plot(dates, dd_map[col], color=colr, lw=lw, ls=ls, label=lbl)
    ax2.axvspan(oos_start, dates.max() + pd.Timedelta(days=15), color="#CC79A7", alpha=0.10)
    ax2.axvline(oos_start - pd.Timedelta(days=15), color="#333333", ls="--", lw=1.1)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_title("Underwater Drawdown Comparison")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.legend(loc="lower left", ncol=4, fontsize=8.5)

    fig.tight_layout()
    out = figures_dir / "06_equity_curves_net_vs_bench.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_07_cost_sensitivity_decay(tables_dir: Path, figures_dir: Path) -> Path:
    sweep = pd.read_csv(tables_dir / "cost_sensitivity_full.csv")
    pt_full = pd.read_csv(tables_dir / "portfolio_summary_full.csv")
    ew_cagr = float(pt_full.loc[pt_full["strategy"] == "EW-Universe (Gross)", "net_cagr_pct"].iloc[0])
    idx_cagr = float(pt_full.loc[pt_full["portfolio_type"] == "benchmark_index_pr", "net_cagr_pct"].iloc[0])
    ew_sr = float(pt_full.loc[pt_full["strategy"] == "EW-Universe (Gross)", "net_sharpe_rf"].iloc[0])
    idx_sr = float(pt_full.loc[pt_full["portfolio_type"] == "benchmark_index_pr", "net_sharpe_rf"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for f in FACTOR_ORDER:
        sub = sweep[sweep["strategy"] == f].sort_values("cost_per_side_bps")
        turn = float(sub["avg_one_way_turnover_pct"].iloc[0])
        be_ew = float(sub["breakeven_vs_ew_bps"].iloc[0])
        axes[0].plot(
            sub["cost_per_side_bps"],
            sub["net_cagr_pct"],
            marker="o",
            lw=2.3 if f == "mom_12_1" else 1.5,
            color=FACTOR_COLORS[f],
            label=f"{FACTOR_LABELS[f]} (Turn={turn:.1f}%/m, BE={be_ew:.0f}bps)",
        )
        axes[1].plot(
            sub["cost_per_side_bps"],
            sub["net_sharpe_rf"],
            marker="o",
            lw=2.3 if f == "mom_12_1" else 1.5,
            color=FACTOR_COLORS[f],
            label=FACTOR_LABELS[f],
        )

    axes[0].axhline(ew_cagr, color="#444444", ls="-.", lw=1.4, label=f"EW-Universe Gross ({ew_cagr:.1f}%)")
    axes[0].axhline(idx_cagr, color="#000000", ls=":", lw=1.4, label=f"NIFTY 500 PR ({idx_cagr:.1f}%)")
    axes[0].axvline(20.0, color="#888888", ls="--", lw=1.0)
    axes[0].set_title("Net CAGR (%) Across One-Way Cost Assumptions (Full 68m)")
    axes[0].set_xlabel("One-Way Transaction Cost (bps/side)")
    axes[0].set_ylabel("Net CAGR (%)")
    axes[0].legend(loc="lower left", fontsize=8.0)

    axes[1].axhline(ew_sr, color="#444444", ls="-.", lw=1.4, label=f"EW-Universe Gross ({ew_sr:.2f})")
    axes[1].axhline(idx_sr, color="#000000", ls=":", lw=1.4, label=f"NIFTY 500 PR ({idx_sr:.2f})")
    axes[1].axvline(20.0, color="#888888", ls="--", lw=1.0, label="Baseline 20 bps/side")
    axes[1].set_title("Net Sharpe Ratio (rf=6%) Across Transaction Costs")
    axes[1].set_xlabel("One-Way Transaction Cost (bps/side)")
    axes[1].set_ylabel("Annualized Net Sharpe")
    axes[1].legend(loc="lower left", fontsize=8.2)

    fig.tight_layout()
    out = figures_dir / "07_cost_sensitivity_decay.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_08_synthetic_validation(tables_dir: Path, figures_dir: Path) -> Path:
    mode_a = pd.read_csv(tables_dir / "synthetic_validation_summary.csv")
    calib = pd.read_csv(tables_dir / "synthetic_null_calibration.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    ax = axes[0]
    a_cols = ["#0072B2" if s else "#999999" for s in mode_a["sig_q05"]]
    bars = ax.bar(mode_a["factor"], mode_a["nw_t_stat"], color=a_cols, edgecolor="#222222", lw=0.7)
    ax.axhline(1.96, color="#D55E00", ls="--", lw=1.1, label="|z|=1.96")
    ax.axhline(-1.96, color="#D55E00", ls="--", lw=1.1)
    ax.axhline(0.0, color="#333333", lw=0.8)
    for b, qv in zip(bars, mode_a["bh_q_value"], strict=True):
        y = b.get_height()
        off = 0.25 if y >= 0 else -0.65
        q_lbl = f"q={qv:.1e}" if qv < 0.001 else f"q={qv:.2f}"
        ax.text(b.get_x() + b.get_width() / 2, y + off, q_lbl, ha="center", va="bottom", fontsize=8.2)
    ax.set_title("Mode A: Planted Signal Recovery (1 True Signal + 4 Noise)")
    ax.set_ylabel("Newey-West t-statistic")
    ax.set_ylim(min(-3.5, mode_a["nw_t_stat"].min() - 1.0), mode_a["nw_t_stat"].max() + 1.4)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="upper right")

    ax2 = axes[1]
    sub_b = calib[calib["factor"] != "ALL_5_POOLED"].copy()
    pooled = calib[calib["factor"] == "ALL_5_POOLED"].iloc[0]
    b_cols = [FACTOR_COLORS.get(f, "#777777") for f in sub_b["factor"]]
    ax2.bar([FACTOR_LABELS.get(f, f) for f in sub_b["factor"]], sub_b["empirical_fpr_at_05"], color=b_cols, edgecolor="#222222", lw=0.7)
    ax2.axhline(0.05, color="#111111", ls="--", lw=1.3, label="Nominal alpha = 0.05")
    ax2.axhline(float(pooled["empirical_fpr_at_05"]), color="#D55E00", ls=":", lw=1.5, label=f"Pooled FPR ({pooled['empirical_fpr_at_05']:.3f}, 1000 tests)")
    ax2.set_title("Mode B: Pure Null Calibration (200 Seeds x 5 Factors)")
    ax2.set_ylabel("Empirical False Positive Rate (alpha=0.05)")
    ax2.set_ylim(0, 0.12)
    ax2.tick_params(axis="x", rotation=25)
    ax2.legend(loc="upper right")

    fig.suptitle("Pipeline Verification: Synthetic Signal Recovery & False Discovery Calibration", fontweight="bold", y=1.02)
    fig.tight_layout()
    out = figures_dir / "08_synthetic_validation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_figures(audit_dir: Path, tables_dir: Path, figures_dir: Path) -> list[Path]:
    """Generate all 8 Milestone-7 PNG figures strictly from saved CSV artifacts."""
    _setup_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_01_pit_universe_coverage(audit_dir, figures_dir),
        plot_02_factor_correlation_heatmap(tables_dir, figures_dir),
        plot_03_ic_timeseries_and_cumic(tables_dir, figures_dir),
        plot_04_factor_decay_curves(tables_dir, figures_dir),
        plot_05_quintile_monotonicity(tables_dir, figures_dir),
        plot_06_equity_curves_net_vs_bench(tables_dir, figures_dir),
        plot_07_cost_sensitivity_decay(tables_dir, figures_dir),
        plot_08_synthetic_validation(tables_dir, figures_dir),
    ]
