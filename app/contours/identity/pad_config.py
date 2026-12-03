"""Load experimental PAD profile while refusing an uncalibrated threshold."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.pad import PadProfile


@dataclass(frozen=True)
class PadConfig:
    profile_id: str
    version: str
    pad: PadProfile


def load_pad_config(path: Path) -> PadConfig:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        required = {
            "profile_id", "version", "status", "score_semantics",
            "min_frames", "max_frames", "bona_fide_threshold",
        }
        if not isinstance(data, dict) or set(data) != required:
            raise ValueError
        if (
            data["status"] != "experimental"
            or data["score_semantics"] != "higher_is_more_bona_fide"
            or data["bona_fide_threshold"] is not None
        ):
            raise ValueError
        if not all(
            isinstance(data[name], str) and data[name].strip()
            for name in ("profile_id", "version")
        ):
            raise ValueError
        return PadConfig(
            profile_id=data["profile_id"],
            version=data["version"],
            pad=PadProfile(data["min_frames"], data["max_frames"]),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        raise ValueError("pad_config_invalid") from None
