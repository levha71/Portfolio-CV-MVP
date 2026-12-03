"""Deterministic, bounded candidate-frame selection for 1:1 video verification."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite


@dataclass(frozen=True)
class SamplingProfile:
    """Technical sampling budget, not a calibrated biometric threshold."""

    interval_seconds: float = 0.5
    max_candidates: int = 16

    def __post_init__(self) -> None:
        if not isfinite(self.interval_seconds) or self.interval_seconds <= 0:
            raise ValueError("interval_seconds must be finite and positive")
        if type(self.max_candidates) is not int or not 2 <= self.max_candidates <= 100:
            raise ValueError("max_candidates must be an integer from two to 100")


def candidate_frame_indices(
    frame_count: int, fps: float, profile: SamplingProfile
) -> tuple[int, ...]:
    """Spread sampled frames across the recording without reading every frame.

    Decoding and face-quality filtering happen later. Candidate count is a
    resource bound; it does not establish how many good frames are sufficient.
    """
    if frame_count <= 0 or not isfinite(fps) or fps <= 0:
        raise ValueError("valid frame count and FPS are required")

    step = max(1, ceil(fps * profile.interval_seconds))
    candidate_count = (frame_count - 1) // step + 1
    if candidate_count <= profile.max_candidates:
        return tuple(i * step for i in range(candidate_count))

    last = candidate_count - 1
    slots = profile.max_candidates - 1
    return tuple((i * last // slots) * step for i in range(profile.max_candidates))


@dataclass(frozen=True)
class TemporalSamplingProfile:
    """Fixed central PAD window budget; model cadence still needs validation."""

    frame_count: int = 6
    interval_seconds: float = 0.5

    def __post_init__(self) -> None:
        if (
            type(self.frame_count) is not int or not 2 <= self.frame_count <= 32
            or isinstance(self.interval_seconds, bool)
            or not isinstance(self.interval_seconds, (int, float))
            or not isfinite(self.interval_seconds)
            or self.interval_seconds <= 0
        ):
            raise ValueError("temporal_sampling_config_invalid")


def temporal_frame_indices(
    frame_count: int, fps: float, profile: TemporalSamplingProfile
) -> tuple[int, ...]:
    """Choose at most T adjacent sampled positions around the recording centre."""
    if type(frame_count) is not int or frame_count <= 0 or not isfinite(fps) or fps <= 0:
        raise ValueError("temporal_sampling_input_invalid")
    step = max(1, ceil(fps * profile.interval_seconds))
    available_count = (frame_count - 1) // step + 1
    count = min(profile.frame_count, available_count)
    start = (available_count - count) // 2
    return tuple((start + offset) * step for offset in range(count))
