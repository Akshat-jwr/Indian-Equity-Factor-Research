"""Adapter for ShubhN05/Nifty500_Pit_data (Wayback + PR intervals + long-horizon OHLCV)."""

from __future__ import annotations

import csv
import gzip
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

WAYBACK_PATTERNS = [
    "nseindia.com/content/indices/ind_cnx500list.csv",
    "nseindia.com/content/indices/ind_nifty500list.csv",
    "niftyindices.com/IndexConstituent/ind_nifty500list.csv",
]


def wayback_cdx_search(url_pattern: str, from_year: int = 2010, to_year: int = 2026) -> list[dict]:
    cdx_url = "https://web.archive.org/cdx/search/cdx"
    params = {
        "url": url_pattern,
        "output": "json",
        "from": str(from_year),
        "to": str(to_year),
        "limit": 300,
        "filter": "statuscode:200",
    }
    r = requests.get(cdx_url, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    rows = r.json()
    if len(rows) <= 1:
        return []
    header, *data = rows
    return [dict(zip(header, row, strict=False)) for row in data]


def _load_constituent_csv(path: Path) -> dict[str, dict[str, str]]:
    lines = path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("company name"):
            start = i
            break
    rows = list(csv.DictReader(lines[start:]))
    out: dict[str, dict[str, str]] = {}
    for r in rows:
        isin = (r.get("ISIN Code") or "").strip().upper()
        if isin:
            out[isin] = {
                "isin": isin,
                "symbol": (r.get("Symbol") or "").strip().upper(),
                "company_name": (r.get("Company Name") or "").strip(),
            }
    return out


def _norm_symbol(s: str) -> str:
    return re.sub(r"\s+", "", s.strip().upper())


def _norm_name(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\.", "", s)
    s = re.sub(r"\blimited\b", "ltd", s)
    s = re.sub(r"\bltd\b\.?", "ltd", s)
    s = re.sub(r"&", "and", s)
    return re.sub(r"\s+", " ", s).strip()


def fetch_wayback_snapshots(cache_dir: Path, from_year: int = 2010, to_year: int = 2026) -> list[Path]:
    """Download and cache historical NIFTY 500 CSV snapshots from Wayback Machine."""
    snap_dir = Path(cache_dir) / "constituent_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(snap_dir.glob("nifty500_*.csv"))
    if len(existing) >= 8:
        return existing

    candidates: list[dict] = []
    for pat in WAYBACK_PATTERNS:
        try:
            candidates.extend(wayback_cdx_search(pat, from_year, to_year))
        except Exception:
            continue

    seen_dates = {p.stem.replace("nifty500_", "") for p in existing}
    # Sample distinct months to avoid spamming Wayback with duplicate daily captures
    by_month: dict[str, dict] = {}
    for c in candidates:
        ts = c["timestamp"]
        ym = ts[:6]
        if ym not in by_month:
            by_month[ym] = c

    for c in sorted(by_month.values(), key=lambda x: x["timestamp"]):
        date_str = datetime.strptime(c["timestamp"], "%Y%m%d%H%M%S").strftime("%Y-%m-%d")
        if date_str in seen_dates:
            continue
        out_path = snap_dir / f"nifty500_{date_str}.csv"
        wb_url = f"https://web.archive.org/web/{c['timestamp']}id_/{c['original']}"
        try:
            r = requests.get(wb_url, headers=HEADERS, timeout=30)
            if r.status_code != 200:
                continue
            content = r.content
            if content[:2] == b"\x1f\x8b":
                content = gzip.decompress(content)
            text = content.decode("utf-8", errors="ignore")
            if "ISIN" not in text or text.count("\n") < 400:
                continue
            out_path.write_bytes(content)
            seen_dates.add(date_str)
            time.sleep(0.25)
        except Exception:
            continue
    return sorted(snap_dir.glob("nifty500_*.csv"))


def build_nifty500_pit_intervals(
    cache_dir: Path,
    nse_membership_csv: Path | None = None,
    current_snapshot_csv: Path | None = None,
) -> pd.DataFrame:
    """Reproduce Nifty500_Pit_data's snapshot-anchored membership interval table.

    Uses cached Wayback snapshots (supplemented by the latest authoritative NSE snapshot
    if supplied) and ISIN-migration detection matching `references/Nifty500_Pit_data`.
    """
    cache_dir = Path(cache_dir)
    out_csv = cache_dir / "membership_intervals.csv"
    if out_csv.exists() and out_csv.stat().st_size > 500:
        return pd.read_csv(out_csv)

    snap_files = fetch_wayback_snapshots(cache_dir)
    snapshots: list[tuple[datetime, dict[str, dict[str, str]]]] = []
    for fp in snap_files:
        d_str = fp.stem.replace("nifty500_", "")
        parsed = _load_constituent_csv(fp)
        if len(parsed) >= 400:
            snapshots.append((datetime.strptime(d_str, "%Y-%m-%d"), parsed))

    # Optionally append current snapshot if Wayback lacks 2025-2026 coverage
    if current_snapshot_csv is not None and Path(current_snapshot_csv).exists():
        cur_rows = _load_constituent_csv(current_snapshot_csv)
        if len(cur_rows) >= 400:
            snapshots.append((datetime(2026, 10, 13), cur_rows))

    snapshots.sort(key=lambda x: x[0])
    if not snapshots:
        raise RuntimeError("No Wayback NIFTY 500 snapshots available for Nifty500_Pit_data adapter.")

    # Optional exact press-release event dates from nse-historical-membership if provided
    events_by_sym: dict[str, list[tuple[datetime, str]]] = {}
    if nse_membership_csv is not None and Path(nse_membership_csv).exists():
        m_df = pd.read_csv(nse_membership_csv, parse_dates=["valid_from", "valid_to"])
        m500 = m_df[m_df["index_name"] == "Nifty 500"]
        for _, r in m500.iterrows():
            sym = _norm_symbol(str(r["symbol"]))
            if r["source"] == "press_release":
                events_by_sym.setdefault(sym, []).append(
                    (pd.Timestamp(r["valid_from"]).to_pydatetime(), "include")
                )
            if pd.notna(r["valid_to"]):
                events_by_sym.setdefault(sym, []).append(
                    (pd.Timestamp(r["valid_to"]).to_pydatetime(), "exclude")
                )

    def _find_event_date(symbol: str, action: str, w_start: datetime, w_end: datetime):
        matches = [
            d
            for d, a in events_by_sym.get(_norm_symbol(symbol), [])
            if a == action and w_start <= d <= w_end
        ]
        return min(matches) if matches else None

    open_intervals: dict[str, dict] = {}
    closed_intervals: list[dict] = []
    first_dt, first_snap = snapshots[0]
    for isin, info in first_snap.items():
        open_intervals[isin] = {**info, "start_date": first_dt, "start_confidence": "left_censored"}

    for i in range(1, len(snapshots)):
        prev_dt, prev_snap = snapshots[i - 1]
        curr_dt, curr_snap = snapshots[i]
        prev_isins, curr_isins = set(prev_snap), set(curr_snap)
        exited, entered = prev_isins - curr_isins, curr_isins - prev_isins
        gap_conf = "snapshot_adjacent" if (curr_dt - prev_dt).days <= 220 else "long_gap"

        exited_by_key: dict[tuple[str, str], list[str]] = {}
        for isin in exited:
            info = open_intervals[isin]
            exited_by_key.setdefault(
                (_norm_symbol(info["symbol"]), _norm_name(info["company_name"])), []
            ).append(isin)

        migrations: list[tuple[str, str]] = []
        for isin in list(entered):
            info = curr_snap[isin]
            key = (_norm_symbol(info["symbol"]), _norm_name(info["company_name"]))
            cands = exited_by_key.get(key, [])
            if cands:
                old_isin = cands.pop(0)
                migrations.append((old_isin, isin))
                exited.discard(old_isin)
                entered.discard(isin)

        for old_isin, new_isin in migrations:
            old_info = open_intervals.pop(old_isin)
            closed_intervals.append(
                {**old_info, "end_date": curr_dt, "end_confidence": f"isin_migration_to_{new_isin}"}
            )
            open_intervals[new_isin] = {
                **curr_snap[new_isin],
                "start_date": old_info["start_date"],
                "start_confidence": f"isin_migration_from_{old_isin}",
            }

        for isin in exited:
            info = open_intervals.pop(isin)
            ev = _find_event_date(info["symbol"], "exclude", prev_dt, curr_dt)
            end_dt = ev if ev else prev_dt + (curr_dt - prev_dt) / 2
            conf = "press_release_exact" if ev else f"interpolated_{gap_conf}"
            closed_intervals.append({**info, "end_date": end_dt, "end_confidence": conf})

        for isin in entered:
            info = curr_snap[isin]
            ev = _find_event_date(info["symbol"], "include", prev_dt, curr_dt)
            start_dt = ev if ev else prev_dt + (curr_dt - prev_dt) / 2
            conf = "press_release_exact" if ev else f"interpolated_{gap_conf}"
            open_intervals[isin] = {**info, "start_date": start_dt, "start_confidence": conf}

        for isin in prev_isins & curr_isins:
            open_intervals[isin]["symbol"] = curr_snap[isin]["symbol"]
            open_intervals[isin]["company_name"] = curr_snap[isin]["company_name"]

    for _, info in open_intervals.items():
        closed_intervals.append({**info, "end_date": None, "end_confidence": "still_active"})

    intervals_df = pd.DataFrame(closed_intervals)
    intervals_df["start_date"] = pd.to_datetime(intervals_df["start_date"]).dt.strftime("%Y-%m-%d")
    intervals_df["end_date"] = pd.to_datetime(intervals_df["end_date"]).dt.strftime("%Y-%m-%d")
    intervals_df = intervals_df[
        ["isin", "symbol", "company_name", "start_date", "start_confidence", "end_date", "end_confidence"]
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    intervals_df.to_csv(out_csv, index=False)
    return intervals_df


def build_long_horizon_nifty500_panel(
    cache_dir: Path,
    intervals_df: pd.DataFrame,
    canonical_map: dict[str, str],
    start_date: str = "2010-01-01",
    end_date: str = "2025-12-31",
    max_workers: int = 8,
) -> pd.DataFrame:
    """Build the long-horizon (`2010-2025`) cross-check PIT panel via yfinance + NSE fallback."""
    import yfinance as yf

    out_parquet = Path(cache_dir) / "nifty500_long_horizon_pit.parquet"
    if out_parquet.exists() and out_parquet.stat().st_size > 1000:
        return pd.read_parquet(out_parquet)

    ohlcv_dir = Path(cache_dir) / "ohlcv_yf"
    ohlcv_dir.mkdir(parents=True, exist_ok=True)

    # Collapse ISIN chains to unique entities with start/end bounds
    mig: dict[str, str] = {}
    for _, row in intervals_df.iterrows():
        m = re.match(r"isin_migration_to_(\S+)", str(row["end_confidence"]))
        if m:
            mig[row["isin"]] = m.group(1)

    def _head(isin: str) -> str:
        seen = set()
        while isin in mig and isin not in seen:
            seen.add(isin)
            isin = mig[isin]
        return isin

    intervals_df = intervals_df.copy()
    intervals_df["head_isin"] = intervals_df["isin"].map(_head)
    intervals_df["s_dt"] = pd.to_datetime(intervals_df["start_date"])
    intervals_df["e_dt"] = pd.to_datetime(intervals_df["end_date"])

    # Look up current NSE symbols for live tickers
    entities = []
    for head_isin, grp in intervals_df.groupby("head_isin"):
        last_sym = str(grp.sort_values("s_dt")["symbol"].iloc[-1]).strip().upper()
        if last_sym.startswith("DUMMY"):
            continue
        cur_sym = canonical_map.get(last_sym, last_sym)
        if cur_sym == "_DUMMY_DROP":
            continue
        entities.append(
            {
                "entity_id": head_isin,
                "symbol": cur_sym,
                "alt_symbol": last_sym,
                "intervals": list(
                    zip(
                        grp["s_dt"],
                        grp["e_dt"].fillna(pd.Timestamp(end_date)),
                        strict=True,
                    )
                ),
            }
        )

    def _fetch_yf(ent: dict) -> Path | None:
        eid = ent["entity_id"]
        fp = ohlcv_dir / f"{eid}.parquet"
        if fp.exists():
            return fp
        for sym in dict.fromkeys([ent["symbol"], ent["alt_symbol"]]):
            try:
                hist = yf.Ticker(f"{sym}.NS").history(
                    start=start_date, end=end_date, auto_adjust=False, actions=True
                )
                if hist is not None and not hist.empty and len(hist) > 20:
                    hist = hist.reset_index()
                    date_col = "Date" if "Date" in hist.columns else hist.columns[0]
                    sub = pd.DataFrame(
                        {
                            "date": pd.to_datetime(hist[date_col]).dt.tz_localize(None).dt.normalize(),
                            "entity_id": eid,
                            "symbol": sym,
                            "open": pd.to_numeric(hist["Open"], errors="coerce"),
                            "high": pd.to_numeric(hist["High"], errors="coerce"),
                            "low": pd.to_numeric(hist["Low"], errors="coerce"),
                            "close": pd.to_numeric(hist["Close"], errors="coerce"),
                            "adj_close": pd.to_numeric(
                                hist.get("Adj Close", hist["Close"]), errors="coerce"
                            ),
                            "volume": pd.to_numeric(hist["Volume"], errors="coerce").fillna(0.0),
                        }
                    )
                    sub = sub[sub["close"].gt(0) & sub["open"].gt(0) & sub["adj_close"].gt(0)]
                    if not sub.empty:
                        sub.to_parquet(fp, index=False)
                        return fp
            except Exception:
                continue
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_yf, ent) for ent in entities]
        for fut in as_completed(futs):
            fut.result()

    iv_map = {e["entity_id"]: e["intervals"] for e in entities}
    frames = []
    for ent in entities:
        fp = ohlcv_dir / f"{ent['entity_id']}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        ivs = iv_map[ent["entity_id"]]
        dates = df["date"].to_numpy()
        df["in_nifty500"] = [any(s <= d <= e for s, e in ivs) for d in dates]
        df["in_nifty100"] = False
        df["in_nifty200"] = False
        df["adj_open"] = df["open"] * (df["adj_close"] / df["close"])
        df["turnover_inr"] = df["close"] * df["volume"]
        df["is_tradable"] = df["volume"].gt(0) & df["open"].gt(0) & df["close"].gt(0)
        frames.append(df)

    panel = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["date", "entity_id"])
        .sort_values(["date", "entity_id"])
        .reset_index(drop=True)
    )
    panel["entity_id"] = panel["entity_id"].astype("string")
    panel["symbol"] = panel["symbol"].astype("string")
    panel.to_parquet(out_parquet, index=False)
    return panel


# Silence unused import warning for html if kept for HTML title unescape helpers
_ = html
