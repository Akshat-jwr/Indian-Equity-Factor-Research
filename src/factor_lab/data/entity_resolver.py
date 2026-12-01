"""Entity identity resolution across ISINs, split-reissue chains, symbol changes, and index intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_symbol_renames(
    symbolchange_csv: Path | None,
    manual_renames_json: Path | None,
    observed_renames: dict[str, str] | None = None,
) -> tuple[dict[str, str], pd.DataFrame]:
    """Build transitive old -> terminal canonical symbol map from NSE circular tables.

    Respects `_DUMMY_DROP` and `_PVR_RENAME_DISABLED` conventions from
    `nse-historical-membership/index_history/data/manual_overrides/symbol_renames.json`.
    """
    records: list[dict[str, str | None]] = []
    direct: dict[str, str] = {}

    if observed_renames:
        for old, new in observed_renames.items():
            o = old.strip().upper()
            n = new.strip().upper()
            if o and n and o != n and o != "PVR":
                direct[o] = n
                records.append(
                    {
                        "old_symbol": o,
                        "new_symbol": n,
                        "effective_date": "",
                        "source": "isin_observed",
                    }
                )

    if symbolchange_csv is not None and Path(symbolchange_csv).exists():
        sc = pd.read_csv(symbolchange_csv, dtype=str, encoding="latin-1")
        sc.columns = [c.strip() for c in sc.columns]
        if {"OLD SYMBOL", "NEW SYMBOL"}.issubset(sc.columns):
            if "EFFECTIVE DATE" in sc.columns:
                sc["_eff"] = pd.to_datetime(
                    sc["EFFECTIVE DATE"].str.strip(), format="%d-%b-%Y", errors="coerce"
                )
                sc = sc.sort_values("_eff", na_position="first")
            for _, row in sc.iterrows():
                old = str(row.get("OLD SYMBOL") or "").strip().upper()
                new = str(row.get("NEW SYMBOL") or "").strip().upper()
                eff = str(row.get("EFFECTIVE DATE") or "").strip()
                if not old or not new or old == new or old == "NAN" or new == "NAN":
                    continue
                if old == "PVR" and new == "PVRINOX":
                    continue  # Preserve pre-merger PVR vs post-merger PVRINOX index boundary
                direct[old] = new
                records.append(
                    {
                        "old_symbol": old,
                        "new_symbol": new,
                        "effective_date": eff,
                        "source": "nse_symbolchange",
                    }
                )

    if manual_renames_json is not None and Path(manual_renames_json).exists():
        payload = json.loads(Path(manual_renames_json).read_text(encoding="utf-8"))
        for entry in payload.get("renames", []):
            old = str(entry.get("old") or "").strip().upper()
            new = str(entry.get("new") or "").strip().upper()
            if not old or not new or old == new or old.startswith("_"):
                continue
            direct[old] = new
            records.append(
                {
                    "old_symbol": old,
                    "new_symbol": new,
                    "effective_date": str(entry.get("effective_date") or ""),
                    "source": "manual_overrides",
                }
            )

    resolved: dict[str, str] = {}
    for old in direct:
        cur = direct[old]
        seen = {old}
        while cur in direct and cur not in seen:
            seen.add(cur)
            cur = direct[cur]
        resolved[old] = cur

    log_df = pd.DataFrame(records).drop_duplicates(subset=["old_symbol", "new_symbol", "source"])
    return resolved, log_df


def link_isin_split_chains(ohlcv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causally link sequential ISIN reissues caused by face-value splits.

    In India, NSDL/CDSL frequently issue a new ISIN (sharing the 7-char issuer prefix
    `INE....`) when a company splits its face value (e.g. `EICHERMOT`, `HAL`,
    `TATASTEEL`, `BAJFINANCE`, `NESTLEIND`). Mapping later ISINs in a sequential
    same-symbol, same-issuer-prefix handoff (zero overlap, gap <= 15 calendar days)
    back to the earliest ISIN in the chain keeps `entity_id` continuous and strictly
    causal under chronological truncation.
    """
    if ohlcv.empty:
        return ohlcv, pd.DataFrame(
            columns=["entity_id", "raw_isin", "symbol", "handoff_date", "gap_days"]
        )

    df = ohlcv.copy()
    df["raw_isin"] = df["entity_id"].astype(str).str.strip().str.upper()
    df["symbol_upper"] = df["symbol"].astype(str).str.strip().str.upper()

    spans = (
        df.groupby(["raw_isin", "symbol_upper"], as_index=False)
        .agg(min_dt=("date", "min"), max_dt=("date", "max"))
        .sort_values(["symbol_upper", "min_dt", "max_dt"])
    )
    spans["issuer7"] = spans["raw_isin"].str[:7]

    parent_map: dict[str, str] = {}
    chain_rows: list[dict[str, object]] = []

    for (sym, issuer7), grp in spans.groupby(["symbol_upper", "issuer7"], sort=False):
        if len(grp) < 2 or not str(issuer7).startswith("INE"):
            continue
        recs = grp.sort_values("min_dt").to_dict("records")
        for prev, curr in zip(recs[:-1], recs[1:], strict=True):
            if prev["raw_isin"] == curr["raw_isin"]:
                continue
            gap = (pd.Timestamp(curr["min_dt"]) - pd.Timestamp(prev["max_dt"])).days
            if 0 < gap <= 15:
                # Verify zero overlap across the entire panel between the two ISINs
                prev_dates = set(df.loc[df["raw_isin"] == prev["raw_isin"], "date"])
                curr_dates = set(df.loc[df["raw_isin"] == curr["raw_isin"], "date"])
                if prev_dates.isdisjoint(curr_dates):
                    parent_map[curr["raw_isin"]] = prev["raw_isin"]
                    chain_rows.append(
                        {
                            "raw_isin": curr["raw_isin"],
                            "prev_isin": prev["raw_isin"],
                            "symbol": sym,
                            "handoff_date": str(pd.Timestamp(curr["min_dt"]).date()),
                            "gap_days": gap,
                        }
                    )

    root_map: dict[str, str] = {}
    for isin in parent_map:
        cur = isin
        seen = {cur}
        while cur in parent_map and parent_map[cur] not in seen:
            cur = parent_map[cur]
            seen.add(cur)
        root_map[isin] = cur

    df["entity_id"] = df["raw_isin"].map(lambda x: root_map.get(x, x))
    df = (
        df.drop(columns=["raw_isin", "symbol_upper"])
        .sort_values(["entity_id", "date"])
        .drop_duplicates(subset=["date", "entity_id"], keep="first")
        .reset_index(drop=True)
    )

    chain_df = pd.DataFrame(chain_rows)
    if not chain_df.empty:
        chain_df["entity_id"] = chain_df["raw_isin"].map(lambda x: root_map.get(x, x))
        chain_df = chain_df[["entity_id", "prev_isin", "raw_isin", "symbol", "handoff_date", "gap_days"]]
    return df, chain_df


def extract_observed_symbol_renames(ohlcv: pd.DataFrame) -> dict[str, str]:
    """Extract chronological old_symbol -> new_symbol transitions sharing one entity_id."""
    ordered = ohlcv.sort_values(["entity_id", "date"])
    out: dict[str, str] = {}
    for _, grp in ordered.groupby("entity_id", sort=False):
        syms = list(dict.fromkeys(grp["symbol"].astype(str).str.strip().str.upper().tolist()))
        if len(syms) > 1:
            for o, n in zip(syms[:-1], syms[1:], strict=True):
                if o != n:
                    out[o] = n
    return out


def build_isin_symbol_audit(
    ohlcv: pd.DataFrame,
    equity_master_csv: Path | None = None,
) -> pd.DataFrame:
    """Summarize every entity_id that traded under multiple NSE symbols."""
    if ohlcv.empty:
        return pd.DataFrame(
            columns=["entity_id", "symbols_observed", "first_date", "last_date", "latest_symbol"]
        )

    ordered = ohlcv.sort_values(["entity_id", "date"])
    grouped = ordered.groupby("entity_id", sort=False)
    rows = []
    for entity_id, grp in grouped:
        syms = list(dict.fromkeys(grp["symbol"].astype(str).tolist()))
        if len(syms) > 1:
            rows.append(
                {
                    "entity_id": entity_id,
                    "symbols_observed": " -> ".join(syms),
                    "first_date": str(grp["date"].iloc[0].date()),
                    "last_date": str(grp["date"].iloc[-1].date()),
                    "latest_symbol": syms[-1],
                }
            )

    out = pd.DataFrame(rows)
    if equity_master_csv is not None and Path(equity_master_csv).exists() and not out.empty:
        eq = pd.read_csv(equity_master_csv, dtype=str, encoding="latin-1")
        eq.columns = [c.strip() for c in eq.columns]
        if {"ISIN NUMBER", "SYMBOL"}.issubset(eq.columns):
            eq_map = dict(
                zip(
                    eq["ISIN NUMBER"].str.strip(),
                    eq["SYMBOL"].str.strip().str.upper(),
                    strict=False,
                )
            )
            out["equity_master_symbol"] = out["entity_id"].map(eq_map)
    return out


def attach_pit_index_membership(
    ohlcv: pd.DataFrame,
    membership_csv: Path,
    canonical_map: dict[str, str],
    equity_master_csv: Path | None = None,
) -> pd.DataFrame:
    """Attach strictly point-in-time index membership flags to daily OHLCV rows.

    Canonicalizes both `ohlcv["symbol"]` and `membership["symbol"]` via `canonical_map`
    purely for matching half-open `[valid_from, valid_to)` intervals, while retaining each
    row's true `entity_id` and active `symbol` on `date`.
    """
    mem = pd.read_csv(membership_csv, parse_dates=["valid_from", "valid_to"])
    mem["valid_from"] = pd.to_datetime(mem["valid_from"]).dt.normalize().astype("datetime64[ns]")
    mem["valid_to"] = pd.to_datetime(mem["valid_to"]).dt.normalize().astype("datetime64[ns]")
    mem["symbol"] = (
        mem["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map(lambda s: canonical_map.get(s, s))
    )

    target_map = {
        "Nifty 100": "in_nifty100",
        "Nifty 200": "in_nifty200",
        "Nifty 500": "in_nifty500",
    }
    mem = mem[mem["index_name"].isin(target_map)].copy()

    eq_isin_by_sym: dict[str, str] = {}
    if equity_master_csv is not None and Path(equity_master_csv).exists():
        eq = pd.read_csv(equity_master_csv, dtype=str, encoding="latin-1")
        eq.columns = [c.strip() for c in eq.columns]
        if {"SYMBOL", "ISIN NUMBER"}.issubset(eq.columns):
            eq_isin_by_sym = dict(
                zip(
                    eq["SYMBOL"].str.strip().str.upper(),
                    eq["ISIN NUMBER"].str.strip(),
                    strict=False,
                )
            )

    df = ohlcv.copy()
    df["_lookup_sym"] = df["symbol"].astype(str).str.strip().str.upper().map(
        lambda s: canonical_map.get(s, s)
    )
    df.loc[df["_lookup_sym"] == "_DUMMY_DROP", "_lookup_sym"] = "__DUMMY_DROP__"

    for col in target_map.values():
        df[col] = False

    for index_name, col in target_map.items():
        sub = mem[mem["index_name"] == index_name]
        if sub.empty:
            continue
        intervals_by_sym: dict[str, list[tuple[np.datetime64, np.datetime64 | None]]] = {}
        for _, row in sub.iterrows():
            vfrom = pd.Timestamp(row["valid_from"]).as_unit("ns").to_datetime64()
            vto = (
                None
                if pd.isna(row["valid_to"])
                else pd.Timestamp(row["valid_to"]).as_unit("ns").to_datetime64()
            )
            intervals_by_sym.setdefault(row["symbol"], []).append((vfrom, vto))

        cand_mask = df["_lookup_sym"].isin(intervals_by_sym)
        if not cand_mask.any():
            continue

        cand_idx = df.index[cand_mask]
        dates = df.loc[cand_idx, "date"].to_numpy(dtype="datetime64[ns]")
        syms = df.loc[cand_idx, "_lookup_sym"].to_numpy()
        matched = [
            any(vf <= d and (vt is None or d < vt) for vf, vt in intervals_by_sym[s])
            for d, s in zip(dates, syms, strict=True)
        ]
        df.loc[cand_idx, col] = matched

        active = df[df[col]]
        dup_mask = active.duplicated(subset=["date", "_lookup_sym"], keep=False)
        if dup_mask.any():
            dups = active[dup_mask].copy()
            dups["_pref"] = [
                1 if eq_isin_by_sym.get(ls) == eid else 0
                for ls, eid in zip(dups["_lookup_sym"], dups["entity_id"], strict=True)
            ]
            dups = dups.sort_values(
                ["date", "_lookup_sym", "_pref", "turnover_inr"],
                ascending=[True, True, False, False],
            )
            drop_idx = dups[dups.duplicated(subset=["date", "_lookup_sym"], keep="first")].index
            df.loc[drop_idx, col] = False

    return df.drop(columns=["_lookup_sym"])
