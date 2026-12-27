"""Configuration loading and path helpers for NEXUS Trade."""

from pathlib import Path
from typing import Any
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_project_root() -> Path:
    """Return the repository root directory."""
    return PROJECT_ROOT


def load_yaml_config(relative_path: str) -> dict[str, Any]:
    """Load a YAML configuration file relative to the project root."""
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data


def load_all_configs() -> dict[str, dict[str, Any]]:
    """Load settings, risk, and model configurations."""
    return {
        "settings": load_yaml_config("config/settings.yaml"),
        "risk": load_yaml_config("config/risk_config.yaml"),
        "model": load_yaml_config("config/model_config.yaml"),
    }


def ensure_directories(paths: list[str | Path]) -> None:
    """Ensure each directory path (relative to root or absolute) exists."""
    for p in paths:
        target = Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p
        target.mkdir(parents=True, exist_ok=True)
