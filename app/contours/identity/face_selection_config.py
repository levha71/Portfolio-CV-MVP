"""Read the local experimental face-selection profile."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.face_candidates import FaceSelectionProfile


@dataclass(frozen=True)
class FaceSelectionConfig:
    profile_id: str
    version: str
    selection: FaceSelectionProfile


def load_face_selection_config(path: Path) -> FaceSelectionConfig:
    """Load versioned thresholds without exposing local paths in errors."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) != {
            "profile_id", "version", "status", "max_selected",
            "min_spacing_seconds", "thresholds",
        }:
            raise ValueError
        if data["status"] != "experimental":
            raise ValueError
        if not all(isinstance(data[key], str) and data[key] for key in ("profile_id", "version")):
            raise ValueError
        thresholds = data["thresholds"]
        names = {
            "min_face_edge_px", "min_detection_confidence", "min_blur_variance",
            "min_luminance", "max_luminance", "max_abs_roll_degrees",
        }
        if not isinstance(thresholds, dict) or set(thresholds) != names:
            raise ValueError
        if type(data["max_selected"]) is not int:
            raise ValueError
        spacing = data["min_spacing_seconds"]
        if isinstance(spacing, bool) or not isinstance(spacing, (int, float)):
            raise ValueError
        edge = thresholds["min_face_edge_px"]
        if edge is not None and type(edge) is not int:
            raise ValueError
        for name in names - {"min_face_edge_px"}:
            value = thresholds[name]
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError
        return FaceSelectionConfig(
            profile_id=data["profile_id"],
            version=data["version"],
            selection=FaceSelectionProfile(
                max_selected=data["max_selected"],
                min_spacing_seconds=float(spacing),
                **thresholds,
            ),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        raise ValueError("face_selection_config_invalid") from None
