"""Threshold-free 1:1 cosine evidence from one shared face encoder."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import fsum, hypot, isfinite
from numbers import Real
from statistics import median
from typing import Any, Sequence

from app.contours.identity.face_encoder import FaceEncoderAdapter


class MatchingError(Exception):
    """Fixed reason code without pixels, vectors, or model internals."""

    _REASONS = frozenset({
        "matching_config_invalid", "insufficient_frames", "embedding_invalid",
        "encoder_unavailable",
    })

    def __init__(self, reason_code: str) -> None:
        if reason_code not in self._REASONS:
            raise ValueError("matching_reason_invalid")
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True)
class MatchingProfile:
    method: str = "median"
    min_frames: int = 5
    max_frames: int = 5
    max_dimensions: int = 4096

    def __post_init__(self) -> None:
        if (
            self.method != "median"
            or type(self.min_frames) is not int
            or type(self.max_frames) is not int
            or type(self.max_dimensions) is not int
            or self.min_frames < 1
            or self.max_frames < self.min_frames
            or self.max_frames > 32
            or not 1 <= self.max_dimensions <= 4096
        ):
            raise MatchingError("matching_config_invalid")


@dataclass(frozen=True, repr=False)
class MatchingEvidence:
    """Scalar evidence only; never a biometric decision or retained embeddings."""

    frame_scores: tuple[float, ...] = field(repr=False)
    aggregate_score: float = field(repr=False)
    frame_count: int
    method: str


def _normalized(vector: Sequence[float], max_dimensions: int) -> tuple[float, ...]:
    try:
        if not 1 <= len(vector) <= max_dimensions:
            raise ValueError
        values = tuple(vector)
        if len(values) != len(vector):
            raise ValueError
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
            raise ValueError
        floats = tuple(float(value) for value in values)
        if not all(isfinite(value) for value in floats):
            raise ValueError
        length = hypot(*floats)
        if not isfinite(length) or length <= 0:
            raise ValueError
        return tuple(value / length for value in floats)
    except Exception:
        raise MatchingError("embedding_invalid") from None


def cosine_similarity(
    reference: Sequence[float], frame: Sequence[float], *, max_dimensions: int = 4096
) -> float:
    """Validate and compare two vectors; no threshold or status is applied."""
    if type(max_dimensions) is not int or not 1 <= max_dimensions <= 4096:
        raise MatchingError("matching_config_invalid")
    a = _normalized(reference, max_dimensions)
    b = _normalized(frame, max_dimensions)
    if len(a) != len(b):
        raise MatchingError("embedding_invalid")
    return max(-1.0, min(1.0, fsum(x * y for x, y in zip(a, b))))


def compare_aligned_faces(
    reference_face: Any,
    frame_faces: Sequence[Any],
    encoder: FaceEncoderAdapter,
    profile: MatchingProfile,
) -> MatchingEvidence:
    """Encode both sides with one adapter and aggregate per-frame cosine scores."""
    try:
        count = len(frame_faces)
    except Exception:
        raise MatchingError("insufficient_frames") from None
    if count < profile.min_frames or count > profile.max_frames:
        raise MatchingError("insufficient_frames")
    try:
        reference_embedding = encoder.encode(reference_face)
    except Exception:
        raise MatchingError("encoder_unavailable") from None
    normalized_reference = _normalized(reference_embedding, profile.max_dimensions)
    scores: list[float] = []
    for face in frame_faces:
        try:
            frame_embedding = encoder.encode(face)
        except Exception:
            raise MatchingError("encoder_unavailable") from None
        normalized_frame = _normalized(frame_embedding, profile.max_dimensions)
        if len(normalized_reference) != len(normalized_frame):
            raise MatchingError("embedding_invalid")
        score = fsum(a * b for a, b in zip(normalized_reference, normalized_frame))
        scores.append(max(-1.0, min(1.0, score)))
    return MatchingEvidence(tuple(scores), float(median(scores)), count, profile.method)
