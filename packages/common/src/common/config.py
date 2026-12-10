"""YAML configuration loader helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def find_config_dir(start: Path | None = None) -> Path:
    """Locate the repository ``config/`` directory by walking up from ``start``."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        cfg = candidate / "config"
        if cfg.is_dir():
            return cfg
    raise FileNotFoundError(f"Could not locate 'config/' directory from {current}")


def load_yaml_config(filename: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file from ``config/`` as a dictionary."""
    directory = config_dir or find_config_dir()
    path = directory / filename
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {path}, got {type(data).__name__}")
    return data
