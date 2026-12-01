"""Ingestion and corporate-action adjustment for NSE EOD + PIT membership data."""

from __future__ import annotations

import csv
import io
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from factor_lab.data.entity_resolver import (
    attach_pit_index_membership,
    build_isin_symbol_audit,
    extract_observed_symbol_renames,
    link_isin_split_chains,
    load_symbol_renames,
)

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

EQUITY_L_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
SYMBOLCHANGE_URL = "https://nsearchives.nseindia.com/content/equities/symbolchange.csv"
CM_BHAV_URL = (
    "https://nsearchives.nseindia.com/content/historical/EQUITIES/"
    "{yyyy}/{MMM}/cm{dd}{MMM}{yyyy}bhav.csv.zip"
)
UDIFF_BHAV_URL = (
    "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"
)
PR_ZIP_URL = "https://nsearchives.nseindia.com/archives/equities/bhavcopy/pr/PR{ddmmyy}.zip"
IND_CLOSE_URL = "https://nsearchives.nseindia.com/content/indices/ind_close_all_{ddmmyyyy}.csv"

UDIFF_SWITCH_DATE = date(2024, 7, 8)
KEEP_SERIES = {"EQ", "BE", "BZ", "SM", "ST"}

# Special weekend Diwali Muhurat trading sessions (2020-2026)
SPECIAL_WEEKEND_SESSIONS = {
    date(2020, 11, 14),
    date(2023, 11, 12),
    date(2025, 10, 21),  # weekday, included safely
}

_THREAD_LOCAL = threading.local()

_BONUS_RE = re.compile(r"BONUS\s*[-:]?\s*(\d+)\s*:\s*(\d+)")
_SPLIT_RE = re.compile(
    r"(?:F\s*V\s*SPL\w*|FACE\s*VALUE\s*SPLIT|SPLIT)\s*(?:FRM|FROM)?\s*R[SE]\.?\s*([\d.]+)\s*(?:/-)?\s*TO\s*R[SE]\.?\s*([\d.]+)"
)
_DIV_RE = re.compile(r"(?:DIV|DIVIDEND|SPLDIV|INTDIV|SPDV)\s*[-:]?\s*R[SE]\.?\s*([\d.]+)")
_CA_DATE_RE = re.compile(r"^\s*(\d{2}/\d{2}/\d{4}|\d{4}-\d{2}-\d{2})\s*$")
_UNKNOWN_CA_RE = re.compile(r"DEMERGER|CAPITAL\s+REDUCTION|CONSOLIDAT|RIGHTS|AMALGAMAT|MERGER")

# Verified NSE corporate actions omitted from PR Bc*.csv snapshots (cross-checked via Milestone 0 audit & yfinance)
SUPPLEMENTAL_CORPORATE_ACTIONS: tuple[dict[str, object], ...] = (
    {
        "symbol": "360ONE",
        "ex_date": "2023-03-02",
        "split_factor": 4.0,
        "cash_dividend": 0.0,
        "special_flag": False,
        "purpose": "SUPPLEMENTAL: FV SPLIT RS 2 TO RE 1 + BONUS 1:1 (4.0x)",
    },
    {
        "symbol": "SHRIRAMFIN",
        "ex_date": "2025-01-10",
        "split_factor": 5.0,
        "cash_dividend": 0.0,
        "special_flag": False,
        "purpose": "SUPPLEMENTAL: FV SPLIT RS 10 TO RS 2 (5.0x)",
    },
)


def _session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "sess"):
        s = requests.Session()
        s.headers.update(
            {
                "User-Agent": UA,
                "Accept": "*/*",
                "Referer": "https://www.nseindia.com/",
            }
        )
        _THREAD_LOCAL.sess = s
    return _THREAD_LOCAL.sess


def _trading_candidates(start: date, end: date) -> list[date]:
    days: list[date] = []
    cur = start
    step = timedelta(days=1)
    while cur <= end:
        if cur.weekday() < 5 or cur in SPECIAL_WEEKEND_SESSIONS:
            days.append(cur)
        cur += step
    return days


def _download_with_retry(url: str, timeout: int = 20, retries: int = 3) -> requests.Response | None:
    s = _session()
    for attempt in range(retries):
        try:
            r = s.get(url, timeout=timeout)
            if r.status_code in (200, 404):
                return r
        except requests.RequestException:
            if attempt == retries - 1:
                return None
    return None


def _fetch_reference_csv(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    r = _download_with_retry(url, timeout=30)
    if r is not None and r.status_code == 200 and len(r.content) > 1000:
        dest.write_bytes(r.content)
    if not dest.exists():
        raise RuntimeError(f"Failed to download {url} to {dest}")
    return dest


def _fetch_one_day(d: date, raw_nse_dir: Path) -> dict[str, str]:
    bhav_dir = raw_nse_dir / "bhavcopy"
    pr_dir = raw_nse_dir / "pr"
    ind_dir = raw_nse_dir / "indices"
    bhav_dir.mkdir(parents=True, exist_ok=True)
    pr_dir.mkdir(parents=True, exist_ok=True)
    ind_dir.mkdir(parents=True, exist_ok=True)

    iso = d.strftime("%Y-%m-%d")
    bhav_parquet = bhav_dir / f"bhav_{iso}.parquet"
    bhav_hol = bhav_dir / f"bhav_{iso}.holiday"
    bc_csv = pr_dir / f"bc_{iso}.csv"
    bc_hol = pr_dir / f"bc_{iso}.holiday"
    ind_csv = ind_dir / f"ind_{iso}.csv"
    ind_hol = ind_dir / f"ind_{iso}.holiday"

    status = "ok"

    # 1. Equity Bhavcopy (cm pre-2024-07-08, UDiFF from 2024-07-08 onward)
    if not bhav_parquet.exists() and not bhav_hol.exists():
        if d < UDIFF_SWITCH_DATE:
            mmm = d.strftime("%b").upper()
            url = CM_BHAV_URL.format(yyyy=d.strftime("%Y"), MMM=mmm, dd=d.strftime("%d"))
        else:
            url = UDIFF_BHAV_URL.format(yyyymmdd=d.strftime("%Y%m%d"))
        r = _download_with_retry(url)
        if r is None:
            return {"date": iso, "status": "net_error"}
        if r.status_code == 404 or r.content[:2] != b"PK":
            bhav_hol.write_text("", encoding="utf-8")
            bc_hol.write_text("", encoding="utf-8")
            ind_hol.write_text("", encoding="utf-8")
            return {"date": iso, "status": "holiday"}
        df_day = _parse_bhav_zip_bytes(r.content, d)
        if df_day.empty:
            bhav_hol.write_text("", encoding="utf-8")
            return {"date": iso, "status": "empty"}
        df_day.to_parquet(bhav_parquet, index=False)

    # 2. Corporate Actions from PR zip (`Bc*.csv`)
    if not bc_csv.exists() and not bc_hol.exists() and not bhav_hol.exists():
        pr_url = PR_ZIP_URL.format(ddmmyy=d.strftime("%d%m%y"))
        r_pr = _download_with_retry(pr_url)
        if r_pr is not None and r_pr.status_code == 200 and r_pr.content[:2] == b"PK":
            extracted = False
            with zipfile.ZipFile(io.BytesIO(r_pr.content)) as zf:
                for name in zf.namelist():
                    if name.lower().startswith("bc") and name.lower().endswith(".csv"):
                        bc_csv.write_bytes(zf.read(name))
                        extracted = True
                        break
            if not extracted:
                bc_hol.write_text("", encoding="utf-8")
        elif r_pr is not None and r_pr.status_code == 404:
            bc_hol.write_text("", encoding="utf-8")

    # 3. Index closing values (`ind_close_all`)
    if not ind_csv.exists() and not ind_hol.exists() and not bhav_hol.exists():
        ind_url = IND_CLOSE_URL.format(ddmmyyyy=d.strftime("%d%m%Y"))
        r_ind = _download_with_retry(ind_url)
        if r_ind is not None and r_ind.status_code == 200 and "Index Name" in r_ind.text[:160]:
            ind_csv.write_bytes(r_ind.content)
        elif r_ind is not None and r_ind.status_code == 404:
            ind_hol.write_text("", encoding="utf-8")

    return {"date": iso, "status": status}


def _parse_bhav_zip_bytes(blob: bytes, expected_date: date) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            return pd.DataFrame()
        raw = zf.read(csv_names[0])

    df = pd.read_csv(io.BytesIO(raw), dtype=str, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]

    if "TckrSymb" in df.columns:
        # Post-UDiFF schema
        if "FinInstrmTp" in df.columns:
            df = df[df["FinInstrmTp"].str.strip() == "STK"]
        df["series"] = df["SctySrs"].astype(str).str.strip().str.upper()
        df = df[df["series"].isin(KEEP_SERIES)].copy()
        if df.empty:
            return pd.DataFrame()
        out = pd.DataFrame(
            {
                "date": pd.Timestamp(expected_date),
                "entity_id": df["ISIN"].astype(str).str.strip().str.upper(),
                "symbol": df["TckrSymb"].astype(str).str.strip().str.upper(),
                "series": df["series"],
                "open": pd.to_numeric(df["OpnPric"], errors="coerce"),
                "high": pd.to_numeric(df["HghPric"], errors="coerce"),
                "low": pd.to_numeric(df["LwPric"], errors="coerce"),
                "close": pd.to_numeric(df["ClsPric"], errors="coerce"),
                "prev_close": pd.to_numeric(df["PrvsClsgPric"], errors="coerce"),
                "volume": pd.to_numeric(df["TtlTradgVol"], errors="coerce"),
                "turnover_inr": pd.to_numeric(df["TtlTrfVal"], errors="coerce"),
            }
        )
    else:
        # Pre-UDiFF legacy `cm` bhavcopy schema
        df["series"] = df["SERIES"].astype(str).str.strip().str.upper()
        df = df[df["series"].isin(KEEP_SERIES)].copy()
        if df.empty:
            return pd.DataFrame()
        out = pd.DataFrame(
            {
                "date": pd.Timestamp(expected_date),
                "entity_id": df["ISIN"].astype(str).str.strip().str.upper(),
                "symbol": df["SYMBOL"].astype(str).str.strip().str.upper(),
                "series": df["series"],
                "open": pd.to_numeric(df["OPEN"], errors="coerce"),
                "high": pd.to_numeric(df["HIGH"], errors="coerce"),
                "low": pd.to_numeric(df["LOW"], errors="coerce"),
                "close": pd.to_numeric(df["CLOSE"], errors="coerce"),
                "prev_close": pd.to_numeric(df["PREVCLOSE"], errors="coerce"),
                "volume": pd.to_numeric(df["TOTTRDQTY"], errors="coerce"),
                "turnover_inr": pd.to_numeric(df["TOTTRDVAL"], errors="coerce"),
            }
        )

    out = out[out["entity_id"].str.startswith("IN") & out["close"].gt(0) & out["open"].gt(0)].copy()
    # Keep single canonical series per (date, entity_id), preferring EQ then highest turnover.
    out["_eq_rank"] = (out["series"] == "EQ").astype(int)
    out = (
        out.sort_values(
            ["date", "entity_id", "_eq_rank", "turnover_inr"],
            ascending=[True, True, False, False],
        )
        .drop_duplicates(subset=["date", "entity_id"], keep="first")
        .drop(columns=["_eq_rank"])
        .reset_index(drop=True)
    )
    return out


def fetch_nse_raw_data(
    start_date: str,
    end_date: str,
    raw_nse_dir: Path,
    max_workers: int = 8,
) -> dict[str, Path]:
    """Download and cache NSE raw bhavcopies, corporate actions, indices, and metadata."""
    raw_nse_dir = Path(raw_nse_dir)
    raw_nse_dir.mkdir(parents=True, exist_ok=True)
    equity_l = _fetch_reference_csv(EQUITY_L_URL, raw_nse_dir / "EQUITY_L.csv")
    symbolchange = _fetch_reference_csv(SYMBOLCHANGE_URL, raw_nse_dir / "symbolchange.csv")

    start_d = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_d = datetime.strptime(end_date, "%Y-%m-%d").date()
    candidates = _trading_candidates(start_d, end_d)

    pending = []
    for d in candidates:
        iso = d.strftime("%Y-%m-%d")
        bhav_ok = (raw_nse_dir / "bhavcopy" / f"bhav_{iso}.parquet").exists() or (
            raw_nse_dir / "bhavcopy" / f"bhav_{iso}.holiday"
        ).exists()
        bc_ok = (raw_nse_dir / "pr" / f"bc_{iso}.csv").exists() or (
            raw_nse_dir / "pr" / f"bc_{iso}.holiday"
        ).exists()
        ind_ok = (raw_nse_dir / "indices" / f"ind_{iso}.csv").exists() or (
            raw_nse_dir / "indices" / f"ind_{iso}.holiday"
        ).exists()
        if not (bhav_ok and bc_ok and ind_ok):
            pending.append(d)

    if pending:
        print(f"Fetching {len(pending)} trading-day candidates from NSE archives...")
        n_err = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch_one_day, d, raw_nse_dir) for d in pending]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                if res["status"] == "net_error":
                    n_err += 1
                if i % 200 == 0 or i == len(pending):
                    print(f"  [{i}/{len(pending)}] completed (net_errors={n_err})", flush=True)

    return {"equity_l": equity_l, "symbolchange": symbolchange, "raw_nse_dir": raw_nse_dir}


def _parse_bc_row(fields: list[str]) -> tuple[str, str, str, str] | None:
    if len(fields) < 10:
        return None
    for i in range(3, len(fields) - 6):
        block = fields[i : i + 6]
        if all(_CA_DATE_RE.match(x) or not x.strip() for x in block) and _CA_DATE_RE.match(
            fields[i + 3] or "x"
        ):
            series = fields[0].strip().upper()
            symbol = fields[1].strip().upper()
            ex_dt = fields[i + 3].strip()
            purpose = ",".join(fields[i + 6 :]).strip()
            return series, symbol, ex_dt, purpose
    return None


def _parse_bc_ex_date(raw: str) -> pd.Timestamp:
    s = str(raw or "").strip()
    if "-" in s:
        return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    if "/" in s:
        return pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return pd.NaT


def parse_corporate_actions(pr_dir: Path) -> pd.DataFrame:
    """Parse deduplicated split, bonus, dividend, and special corporate actions from `bc_*.csv`.

    Uses explicit ISO vs DD/MM/YYYY date formats (preventing `dayfirst` inversion on
    post-Oct-2025 YYYY-MM-DD files) and keeps only the latest `bc` revision within a
    45-day window when NSE defers an `EX_DT` (e.g. HAL Sep 2023, INOXWIND May 2024).
    """
    rows: list[tuple[str, str, str, str, str]] = []
    for path in sorted(Path(pr_dir).glob("bc_*.csv")):
        if path.stat().st_size == 0:
            continue
        bc_date_str = path.stem.replace("bc_", "")
        lines = list(csv.reader(path.read_text(encoding="latin-1", errors="ignore").splitlines()))
        for fields in lines[1:]:
            parsed = _parse_bc_row(fields)
            if parsed is not None and parsed[0] in KEEP_SERIES:
                rows.append((bc_date_str, *parsed))

    if not rows:
        return pd.DataFrame(
            columns=["symbol", "ex_date", "purpose", "split_factor", "cash_dividend", "special_flag"]
        )

    df = pd.DataFrame(rows, columns=["bc_date_raw", "series", "symbol", "ex_dt_raw", "purpose"])
    df["bc_date"] = pd.to_datetime(df["bc_date_raw"], format="%Y-%m-%d", errors="coerce").astype(
        "datetime64[ns]"
    )
    df["ex_date"] = df["ex_dt_raw"].map(_parse_bc_ex_date).dt.normalize().astype("datetime64[ns]")
    df = df.dropna(subset=["ex_date", "bc_date"]).copy()
    # Strictly keep announcements made on or before ex_date
    df = df[df["bc_date"] <= df["ex_date"]].copy()
    df["purpose_norm"] = df["purpose"].astype(str).str.upper().str.replace(r"\s+", " ", regex=True).str.strip()

    # For identical (symbol, purpose_norm) announced repeatedly, keep the latest bc_date revision
    # if ex_dates are within 45 days of each other (handles NSE deferred ex-dates cleanly).
    df = df.sort_values(["symbol", "purpose_norm", "bc_date", "ex_date"]).reset_index(drop=True)
    keep_rows: list[dict] = []
    for (_, _), grp in df.groupby(["symbol", "purpose_norm"], sort=False):
        recs = grp.to_dict("records")
        clusters: list[list[dict]] = []
        for rec in recs:
            if not clusters:
                clusters.append([rec])
            else:
                prev_ex = clusters[-1][-1]["ex_date"]
                if abs((rec["ex_date"] - prev_ex).days) <= 45:
                    clusters[-1].append(rec)
                else:
                    clusters.append([rec])
        for cl in clusters:
            keep_rows.append(cl[-1])  # latest bc_date announcement in cluster

    df = pd.DataFrame(keep_rows).drop_duplicates(subset=["symbol", "ex_date", "purpose_norm"])

    split_factors: list[float] = []
    cash_divs: list[float] = []
    specials: list[bool] = []
    for purpose in df["purpose_norm"]:
        sf = 1.0
        if m := _BONUS_RE.search(purpose):
            a, b = int(m.group(1)), int(m.group(2))
            if b > 0:
                sf *= (a + b) / b
        if m := _SPLIT_RE.search(purpose):
            old_fv, new_fv = float(m.group(1)), float(m.group(2))
            if new_fv > 0:
                sf *= old_fv / new_fv
        div_amt = 0.0
        for dm in _DIV_RE.finditer(purpose):
            div_amt += float(dm.group(1))
        split_factors.append(sf)
        cash_divs.append(div_amt)
        specials.append(bool(_UNKNOWN_CA_RE.search(purpose)))

    df["split_factor"] = split_factors
    df["cash_dividend"] = cash_divs
    df["special_flag"] = specials

    agg = (
        df.groupby(["symbol", "ex_date"], as_index=False)
        .agg(
            split_factor=("split_factor", "prod"),
            cash_dividend=("cash_dividend", "sum"),
            special_flag=("special_flag", "max"),
            purpose=("purpose", lambda s: " | ".join(dict.fromkeys(s))),
        )
        .sort_values(["symbol", "ex_date"])
        .reset_index(drop=True)
    )
    if SUPPLEMENTAL_CORPORATE_ACTIONS:
        supp = pd.DataFrame(SUPPLEMENTAL_CORPORATE_ACTIONS)
        supp["ex_date"] = pd.to_datetime(supp["ex_date"], format="%Y-%m-%d").astype("datetime64[ns]")
        existing_keys = set(zip(agg["symbol"], agg["ex_date"], strict=False))
        supp = supp[
            ~supp.apply(lambda r: (r["symbol"], r["ex_date"]) in existing_keys, axis=1)
        ]
        if not supp.empty:
            agg = (
                pd.concat([agg, supp], ignore_index=True)
                .sort_values(["symbol", "ex_date"])
                .reset_index(drop=True)
            )
    return agg


def apply_causal_corporate_action_adjustment(
    ohlcv: pd.DataFrame,
    actions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal forward-cumulative corporate-action adjusted prices.

    Forward-cumulative adjustment guarantees that `adj_close` at date `t` depends ONLY
    on corporate actions with `ex_date <= t` (zero look-ahead under truncation!).
    All price ratios `adj_close[t] / adj_close[t-k]` match backward adjustment identically.

    Adjusts for splits, bonuses, and cash dividends (`1 / (1 - D_t / (prev_close / k_t))`
    clipped safely), and sets `adj_open = open * (adj_close / close)`.
    """
    df = ohlcv.sort_values(["entity_id", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    actions = actions.copy()
    actions["ex_date"] = pd.to_datetime(actions["ex_date"]).dt.normalize().astype("datetime64[ns]")

    # Map actions (symbol, ex_date) to the entity_id trading that symbol on or immediately before ex_date
    sym_entity = df[["entity_id", "symbol", "date"]].copy()
    act_merged = actions.merge(
        sym_entity,
        left_on=["symbol", "ex_date"],
        right_on=["symbol", "date"],
        how="left",
    )
    # Fallback for ex_dates where symbol didn't trade on ex_date itself (e.g. weekend/holiday ex_date):
    missing_eid = act_merged["entity_id"].isna()
    if missing_eid.any():
        latest_sym_eid = (
            sym_entity.sort_values("date")
            .drop_duplicates(subset=["symbol"], keep="last")
            .set_index("symbol")["entity_id"]
        )
        act_merged.loc[missing_eid, "entity_id"] = act_merged.loc[missing_eid, "symbol"].map(
            latest_sym_eid
        )
    act_merged = act_merged.dropna(subset=["entity_id"]).copy()

    # Map each action to the first trading date >= ex_date for that entity
    df_dates = df[["entity_id", "date"]].copy()
    act_dated = pd.merge_asof(
        act_merged.sort_values("ex_date"),
        df_dates.sort_values("date").rename(columns={"date": "eff_trade_date"}),
        left_on="ex_date",
        right_on="eff_trade_date",
        by="entity_id",
        direction="forward",
        allow_exact_matches=True,
    ).dropna(subset=["eff_trade_date"])

    act_agg = (
        act_dated.groupby(["entity_id", "eff_trade_date"], as_index=False)
        .agg(
            split_factor=("split_factor", "prod"),
            cash_dividend=("cash_dividend", "sum"),
            special_flag=("special_flag", "max"),
            purpose=("purpose", lambda s: " | ".join(dict.fromkeys(s))),
        )
        .rename(columns={"eff_trade_date": "date"})
    )

    df = df.merge(act_agg, on=["entity_id", "date"], how="left")
    df["split_factor"] = df["split_factor"].fillna(1.0)
    df["cash_dividend"] = df["cash_dividend"].fillna(0.0)
    df["special_flag"] = df["special_flag"].fillna(False)

    # Prior close of the entity (used for causal split verification & dividend yield)
    prev_close = df.groupby("entity_id")["close"].shift(1)
    # Causal verification: if a split/bonus >= 1.25x is listed, verify raw close dropped on eff_date
    raw_ratio = df["close"] / prev_close
    verified_split = df["split_factor"].where(
        (df["split_factor"] == 1.0)
        | (prev_close.isna())
        | (raw_ratio < np.minimum(0.88, 1.35 / df["split_factor"])),
        1.0,
    )
    df["split_factor"] = verified_split

    ex_base = prev_close / df["split_factor"]
    div_ratio = (df["cash_dividend"] / ex_base).where(
        (df["cash_dividend"] > 0) & (ex_base > df["cash_dividend"]) & (ex_base > 0), 0.0
    )
    # Guard against extreme malformed dividend strings (>50% of share price)
    div_ratio = div_ratio.where(div_ratio < 0.50, 0.0)
    div_factor = 1.0 / (1.0 - div_ratio)

    df["_daily_mult"] = df["split_factor"] * div_factor
    df["_cum_mult"] = df.groupby("entity_id")["_daily_mult"].cumprod()

    df["adj_close"] = df["close"] * df["_cum_mult"]
    df["adj_open"] = df["open"] * (df["adj_close"] / df["close"])

    ca_log = df[
        (df["split_factor"] != 1.0) | (df["cash_dividend"] > 0) | df["special_flag"]
    ][["date", "entity_id", "symbol", "split_factor", "cash_dividend", "special_flag", "purpose"]]

    df = df.drop(columns=["split_factor", "cash_dividend", "special_flag", "purpose", "_daily_mult", "_cum_mult"])
    return df, ca_log.reset_index(drop=True)


def build_index_benchmarks(indices_dir: Path, out_parquet: Path) -> pd.DataFrame:
    """Consolidate daily NSE index closes (`Nifty 500`, `Nifty 100`, `Nifty 50`) from `ind_*.csv`."""
    target_indices = {"Nifty 500", "Nifty 100", "Nifty 50"}
    frames = []
    for path in sorted(Path(indices_dir).glob("ind_*.csv")):
        if path.stat().st_size == 0:
            continue
        iso = path.stem.replace("ind_", "")
        df = pd.read_csv(path, dtype=str, skipinitialspace=True)
        df.columns = [c.strip() for c in df.columns]
        if "Index Name" not in df.columns:
            continue
        df["index_name"] = df["Index Name"].astype(str).str.strip()
        sub = df[df["index_name"].isin(target_indices)].copy()
        if sub.empty:
            continue
        sub["date"] = pd.Timestamp(iso).as_unit("ns")
        sub["open"] = pd.to_numeric(sub["Open Index Value"], errors="coerce")
        sub["high"] = pd.to_numeric(sub["High Index Value"], errors="coerce")
        sub["low"] = pd.to_numeric(sub["Low Index Value"], errors="coerce")
        sub["close"] = pd.to_numeric(sub["Closing Index Value"], errors="coerce")
        sub["div_yield_pct"] = pd.to_numeric(sub.get("Div Yield"), errors="coerce")
        frames.append(sub[["date", "index_name", "open", "high", "low", "close", "div_yield_pct"]])

    if not frames:
        return pd.DataFrame(
            columns=["date", "index_name", "open", "high", "low", "close", "div_yield_pct"]
        )
    out = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["date", "index_name"])
        .sort_values(["index_name", "date"])
        .reset_index(drop=True)
    )
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_parquet, index=False)
    return out


def ingest_nse_pit_universe(
    start_date: str,
    end_date: str,
    raw_nse_dir: Path,
    references_dir: Path,
    processed_dir: Path,
    audit_dir: Path,
    max_workers: int = 8,
) -> dict[str, Path]:
    """Full Milestone 0 ingestion pipeline for `nse-historical-membership` + NSE bhavcopies."""
    meta = fetch_nse_raw_data(start_date, end_date, raw_nse_dir, max_workers=max_workers)
    bhav_files = sorted((raw_nse_dir / "bhavcopy").glob("bhav_*.parquet"))
    if not bhav_files:
        raise RuntimeError("No NSE bhavcopy parquet files downloaded.")

    ohlcv = pd.concat([pd.read_parquet(p) for p in bhav_files], ignore_index=True)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.normalize().astype("datetime64[ns]")
    ohlcv = ohlcv.sort_values(["entity_id", "date"]).drop_duplicates(
        subset=["date", "entity_id"], keep="first"
    )
    ohlcv, split_chain_log = link_isin_split_chains(ohlcv)

    actions = parse_corporate_actions(raw_nse_dir / "pr")
    ohlcv, ca_log = apply_causal_corporate_action_adjustment(ohlcv, actions)

    manual_renames = (
        references_dir
        / "nse-historical-membership"
        / "index_history"
        / "data"
        / "manual_overrides"
        / "symbol_renames.json"
    )
    membership_csv = (
        references_dir
        / "nse-historical-membership"
        / "index_history"
        / "data"
        / "index_membership_history.csv"
    )

    observed_renames = extract_observed_symbol_renames(ohlcv)
    canonical_map, rename_log = load_symbol_renames(
        meta["symbolchange"], manual_renames, observed_renames=observed_renames
    )
    ohlcv = attach_pit_index_membership(
        ohlcv,
        membership_csv=membership_csv,
        canonical_map=canonical_map,
        equity_master_csv=meta["equity_l"],
    )

    # Enforce canonical schema & dtypes
    ohlcv["volume"] = ohlcv["volume"].fillna(0.0).astype("float64")
    ohlcv["turnover_inr"] = ohlcv["turnover_inr"].fillna(ohlcv["close"] * ohlcv["volume"]).astype("float64")
    for col in ("open", "high", "low", "close", "adj_close", "adj_open"):
        ohlcv[col] = ohlcv[col].astype("float64")
    # Ensure high >= max(open, close) >= min(open, close) >= low strictly holds if NSE prints minor rounding quirks
    ohlcv["high"] = np.maximum(ohlcv["high"], np.maximum(ohlcv["open"], ohlcv["close"]))
    ohlcv["low"] = np.minimum(ohlcv["low"], np.minimum(ohlcv["open"], ohlcv["close"]))

    ohlcv["is_tradable"] = (
        ohlcv["volume"].gt(0)
        & np.isfinite(ohlcv["open"])
        & np.isfinite(ohlcv["close"])
        & np.isfinite(ohlcv["adj_close"])
        & ohlcv["open"].gt(0)
        & ohlcv["close"].gt(0)
        & ohlcv["adj_close"].gt(0)
    )
    ohlcv["entity_id"] = ohlcv["entity_id"].astype("string")
    ohlcv["symbol"] = ohlcv["symbol"].astype("string")

    canonical_cols = [
        "date",
        "entity_id",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "adj_open",
        "volume",
        "turnover_inr",
        "in_nifty100",
        "in_nifty200",
        "in_nifty500",
        "is_tradable",
    ]
    panel_df = ohlcv[canonical_cols].sort_values(["date", "entity_id"]).reset_index(drop=True)

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    panel_path = processed_dir / "pit_panel.parquet"
    panel_df.to_parquet(panel_path, index=False)

    bench_path = processed_dir / "index_benchmarks.parquet"
    build_index_benchmarks(raw_nse_dir / "indices", bench_path)

    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    isin_renames = build_isin_symbol_audit(panel_df, equity_master_csv=meta["equity_l"])
    isin_renames.to_csv(audit_dir / "entity_renames.csv", index=False)
    split_chain_log.to_csv(audit_dir / "isin_split_chains.csv", index=False)
    rename_log.to_csv(audit_dir / "symbol_rename_rules.csv", index=False)
    ca_log.to_csv(audit_dir / "corporate_actions_applied.csv", index=False)

    return {
        "pit_panel": panel_path,
        "index_benchmarks": bench_path,
        "entity_renames": audit_dir / "entity_renames.csv",
        "corporate_actions": audit_dir / "corporate_actions_applied.csv",
    }
