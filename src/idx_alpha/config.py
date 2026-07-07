"""Config loading. All tunable parameters live in config/config.yaml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Repo root, resolved relative to this file (src/idx_alpha/config.py)."""
    return Path(__file__).resolve().parents[2]


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else project_root() / p


@lru_cache(maxsize=8)
def load_config(path: str | Path = "config/config.yaml") -> dict[str, Any]:
    """Load the YAML config as a plain dict. Cached per path."""
    cfg_path = _resolve(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {cfg_path} did not parse to a mapping.")
    return cfg


def resolve_data_path(rel: str | Path) -> Path:
    """Resolve a data path from config against the project root."""
    return _resolve(rel)
