"""Model checkpointing and metadata registry (preserves all previous versions)."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib

from src.models.ensemble import NexusEnsemble
from src.utils.helpers import ensure_directories, get_project_root


def save_model_version(
    ensemble: NexusEnsemble,
    version: str,
    training_start: str,
    training_end: str,
    validation_metrics: dict[str, Any],
    base_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Save ensemble checkpoint and metadata JSON without overwriting existing versions."""
    root = base_dir if base_dir is not None else get_project_root() / "models"
    ckpt_dir = root / "checkpoints" / version
    meta_dir = root / "metadata"
    ensure_directories([ckpt_dir, meta_dir])

    ckpt_path = ckpt_dir / "ensemble.joblib"
    meta_path = meta_dir / f"{version}.json"

    joblib.dump(ensemble, ckpt_path)
    metadata = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_start": training_start,
        "training_end": training_end,
        "features": ensemble.feature_cols,
        "hyperparameters": ensemble.xgb_cfg,
        "calibration_method": ensemble.cal_method,
        "validation_metrics": validation_metrics,
        "calibration_metrics": ensemble.training_metrics,
        "checkpoint_path": str(ckpt_path),
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return ckpt_path, meta_path


def load_model_version(version: str, base_dir: Path | None = None) -> tuple[NexusEnsemble, dict[str, Any]]:
    """Load ensemble checkpoint and its metadata."""
    root = base_dir if base_dir is not None else get_project_root() / "models"
    ckpt_path = root / "checkpoints" / version / "ensemble.joblib"
    meta_path = root / "metadata" / f"{version}.json"
    ensemble = joblib.load(ckpt_path)
    with meta_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return ensemble, metadata


def list_model_versions(base_dir: Path | None = None) -> list[dict[str, Any]]:
    """List all saved model metadata entries sorted by creation time."""
    root = base_dir if base_dir is not None else get_project_root() / "models"
    meta_dir = root / "metadata"
    if not meta_dir.exists():
        return []
    items = []
    for path in sorted(meta_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            items.append(json.load(handle))
    return items
