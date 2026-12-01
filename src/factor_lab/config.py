"""Configuration loaders for experiment and factor YAML specifications."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT_CFG = REPO_ROOT / "config" / "experiment.yaml"
DEFAULT_FACTORS_CFG = REPO_ROOT / "config" / "factors.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_experiment_config(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or DEFAULT_EXPERIMENT_CFG)


def load_factors_config(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or DEFAULT_FACTORS_CFG)
