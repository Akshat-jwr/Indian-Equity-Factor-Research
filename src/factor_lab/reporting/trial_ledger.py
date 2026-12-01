"""Append-only JSONL trial registry for honest multiple-testing and DSR accounting."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


@dataclass(frozen=True)
class TrialLedger:
    """Append-only JSONL log of every evaluated factor or portfolio configuration."""

    path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))

    def record_trial(
        self,
        stage: str,
        method: str,
        params: Mapping[str, Any],
        dataset_tag: str,
        metrics: Mapping[str, Any] | None = None,
        trial_type: str = "primary_strategy",
    ) -> str:
        """Append a trial entry if its unique `(stage, method, params, dataset_tag)` is new.

        Result lines are appended only if missing or materially changed, so repeated
        idempotent runs (`make reproduce`) do not bloat `trial_registry.jsonl`.
        """
        core = {
            "stage": stage,
            "method": method,
            "params": _plain(params),
            "dataset_tag": dataset_tag,
            "trial_type": trial_type,
        }
        canonical = json.dumps(core, sort_keys=True)
        trial_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

        existing_trials = {t["id"] for t in self.trials()}
        if trial_id not in existing_trials:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            entry = {"id": trial_id, "record_type": "trial", **core}
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")

        if metrics is not None:
            plain_metrics = _plain(metrics)
            existing_results = self.results()
            if existing_results.get(trial_id) != plain_metrics:
                res_entry = {
                    "record_type": "result",
                    "result_for": trial_id,
                    "metrics": plain_metrics,
                }
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res_entry, sort_keys=True) + "\n")
        return trial_id

    def _lines(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def trials(
        self,
        dataset_tag: str | None = None,
        trial_type: str | None = None,
    ) -> list[dict[str, Any]]:
        items = [ln for ln in self._lines() if ln.get("record_type") == "trial"]
        if dataset_tag is not None:
            items = [ln for ln in items if ln.get("dataset_tag") == dataset_tag]
        if trial_type is not None:
            items = [ln for ln in items if ln.get("trial_type", "primary_strategy") == trial_type]
        return items

    def results(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for ln in self._lines():
            if ln.get("record_type") == "result":
                out[ln["result_for"]] = ln["metrics"]
        return out

    def backtest_sharpes(
        self,
        dataset_tag: str | None = None,
        stage: str | None = None,
        metric_key: str = "sharpe_monthly",
        trial_type: str | None = None,
    ) -> list[float]:
        """Collect per-period Sharpe or Information Ratio values from logged backtest trials."""
        trials = self.trials(dataset_tag=dataset_tag, trial_type=trial_type)
        res = self.results()
        sharpes: list[float] = []
        for t in trials:
            if stage is not None and t.get("stage") != stage:
                continue
            if not str(t.get("method", "")).startswith("backtest"):
                continue
            m = res.get(t["id"])
            if m and metric_key in m and np.isfinite(m[metric_key]):
                sharpes.append(float(m[metric_key]))
        return sharpes

    @property
    def n_trials(self) -> int:
        return len(self.trials())
