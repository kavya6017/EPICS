"""Configuration loader and path resolution utilities."""

from pathlib import Path
from typing import Any, Dict

import yaml


def get_project_root() -> Path:
    """Return the root directory of the medical_watermarking project."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load YAML configuration, defaulting to configs/default.yaml."""
    project_root = get_project_root()
    resolved_path = (
        Path(config_path)
        if config_path is not None
        else project_root / "configs" / "default.yaml"
    )
    if not resolved_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML configuration structure in {resolved_path}")
    return config
