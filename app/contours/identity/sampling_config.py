"""Load the versioned V0 sampling and resource profile from local YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.frame_sampler import SamplingProfile
from app.contours.identity.video_decoder import VideoLimits


@dataclass(frozen=True)
class SamplingConfig:
    profile_id: str
    version: str
    sampling: SamplingProfile
    limits: VideoLimits


def load_sampling_config(path: Path) -> SamplingConfig:
    """Read trusted local config; errors never include paths or media content."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("status") != "experimental":
            raise ValueError
        expected = {
            "profile_id", "version", "status", "interval_seconds",
            "max_candidates", "video_limits",
        }
        if set(data) != expected:
            raise ValueError
        resource = data["video_limits"]
        if not isinstance(resource, dict) or set(resource) != {
            "max_bytes", "max_frame_pixels", "max_duration_seconds"
        }:
            raise ValueError
        profile_id, version = data["profile_id"], data["version"]
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError
        if not isinstance(version, str) or not version:
            raise ValueError
        integer_fields = (
            data["max_candidates"], resource["max_bytes"], resource["max_frame_pixels"]
        )
        real_fields = (data["interval_seconds"], resource["max_duration_seconds"])
        if any(type(value) is not int for value in integer_fields):
            raise ValueError
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in real_fields):
            raise ValueError
        return SamplingConfig(
            profile_id=profile_id,
            version=version,
            sampling=SamplingProfile(
                interval_seconds=float(data["interval_seconds"]),
                max_candidates=int(data["max_candidates"]),
            ),
            limits=VideoLimits(
                max_bytes=int(resource["max_bytes"]),
                max_frame_pixels=int(resource["max_frame_pixels"]),
                max_duration_seconds=float(resource["max_duration_seconds"]),
            ),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        raise ValueError("sampling_config_invalid") from None
