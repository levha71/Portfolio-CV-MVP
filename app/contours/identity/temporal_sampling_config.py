"""Load a local, versioned experimental PAD temporal sampling profile."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.frame_sampler import TemporalSamplingProfile


@dataclass(frozen=True)
class TemporalSamplingConfig:
    profile_id: str
    version: str
    sampling: TemporalSamplingProfile


def load_temporal_sampling_config(path: Path) -> TemporalSamplingConfig:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
        if (
            not isinstance(data, dict)
            or set(data) != {"profile_id", "version", "status", "frame_count", "interval_seconds"}
            or data["status"] != "experimental"
            or not all(isinstance(data[name], str) and data[name].strip()
                       for name in ("profile_id", "version"))
        ):
            raise ValueError
        return TemporalSamplingConfig(
            profile_id=data["profile_id"], version=data["version"],
            sampling=TemporalSamplingProfile(
                frame_count=data["frame_count"],
                interval_seconds=data["interval_seconds"],
            ),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        raise ValueError("temporal_sampling_config_invalid") from None
