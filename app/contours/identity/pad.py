"""Separate, threshold-free PAD contract and fail-closed experimental assessment."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from numbers import Real
from typing import Protocol

from app.contours.identity.face_geometry import FaceDetection
from app.contours.identity.video_decoder import SampledVideo


@dataclass(repr=False)
class PadInput:
    """Sampled video plus detections for model-specific crops and time context."""

    video: SampledVideo = field(repr=False)
    detections_by_frame: tuple[tuple[FaceDetection, ...], ...] = field(repr=False)


class LivenessPadAdapter(Protocol):
    """Produce a normalized score; higher means more bona fide evidence."""

    def score(self, pad_input: PadInput) -> float: ...


class PadState(StrEnum):
    UNCALIBRATED = "uncalibrated"
    UNAVAILABLE = "unavailable"
    INSUFFICIENT_FRAMES = "insufficient_frames"
    INVALID_OUTPUT = "invalid_output"
    INVALID_INPUT = "invalid_input"


@dataclass(frozen=True)
class PadProfile:
    """Resource budget only; no threshold or bona fide decision."""

    min_frames: int = 5
    max_frames: int = 16

    def __post_init__(self) -> None:
        if (
            type(self.min_frames) is not int
            or type(self.max_frames) is not int
            or self.min_frames < 1
            or self.max_frames < self.min_frames
            or self.max_frames > 32
        ):
            raise ValueError("pad_config_invalid")


@dataclass(frozen=True, repr=False)
class PadEvidence:
    state: PadState
    frame_count: int
    bona_fide_score: float | None = field(default=None, repr=False)

    @property
    def is_validated_bona_fide(self) -> bool:
        """No V2 calibration exists, so this gate must remain closed."""
        return False


def assess_pad(
    pad_input: PadInput, adapter: LivenessPadAdapter, profile: PadProfile
) -> PadEvidence:
    """Pass bounded video, timestamps and face detections; never infer a PAD pass."""
    try:
        count = len(pad_input.video.frames)
    except Exception:
        return PadEvidence(PadState.INSUFFICIENT_FRAMES, 0)
    try:
        observations = pad_input.detections_by_frame
        if len(observations) != count or any(len(faces) > 1 for faces in observations):
            return PadEvidence(PadState.INVALID_INPUT, count)
        if count < profile.min_frames or count > profile.max_frames:
            return PadEvidence(PadState.INSUFFICIENT_FRAMES, count)
        if sum(len(faces) == 1 for faces in observations) < profile.min_frames:
            return PadEvidence(PadState.INSUFFICIENT_FRAMES, count)
    except Exception:
        return PadEvidence(PadState.INVALID_INPUT, count)
    try:
        score = adapter.score(pad_input)
    except Exception:
        # Adapter errors may include media or model paths.
        return PadEvidence(PadState.UNAVAILABLE, count)
    if (
        isinstance(score, bool)
        or not isinstance(score, Real)
        or not isfinite(score)
        or not 0 <= score <= 1
    ):
        return PadEvidence(PadState.INVALID_OUTPUT, count)
    return PadEvidence(PadState.UNCALIBRATED, count, float(score))
