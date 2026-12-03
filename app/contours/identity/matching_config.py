"""Load threshold-free, versioned matching parameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.similarity import MatchingError, MatchingProfile


@dataclass(frozen=True)
class MatchingConfig:
    profile_id: str
    version: str
    matching: MatchingProfile


def load_matching_config(path: Path) -> MatchingConfig:
    """Reject decision thresholds until benchmark and calibration approve them."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        required = {
            "profile_id", "version", "status", "metric", "method",
            "min_frames", "max_frames", "max_dimensions", "threshold",
        }
        if not isinstance(data, dict) or set(data) != required:
            raise ValueError
        if data["status"] != "experimental" or data["metric"] != "cosine_similarity":
            raise ValueError
        if data["threshold"] is not None:
            raise ValueError
        if not all(
            isinstance(data[name], str) and data[name].strip()
            for name in ("profile_id", "version")
        ):
            raise ValueError
        return MatchingConfig(
            profile_id=data["profile_id"],
            version=data["version"],
            matching=MatchingProfile(
                method=data["method"],
                min_frames=data["min_frames"],
                max_frames=data["max_frames"],
                max_dimensions=data["max_dimensions"],
            ),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError, MatchingError):
        raise MatchingError("matching_config_invalid") from None
