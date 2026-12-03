"""V0b reference-face assessment in memory; no identity decision or persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.contours.identity.face_candidates import (
    FacePipelineError,
    FaceSelectionProfile,
    passes_face_quality,
)
from app.contours.identity.reference_image_decoder import (
    ReferenceImageDecodeError,
    ReferenceImageLimits,
    decode_reference_image,
)
from app.contours.identity.reference_source import ReferenceImageSource, ReferenceSourceError
from app.contours.identity.face_geometry import (
    FaceDetection,
    FaceDetectorAdapter,
    FaceGeometryError,
    FaceMetrics,
    measure_face,
)


class ReferenceFaceError(Exception):
    """Fixed failure code without pixels, coordinates, or file paths."""

    _REASONS = frozenset({
        "reference_no_face",
        "reference_multiple_faces",
        "reference_geometry_invalid",
        "reference_quality_low",
    })

    def __init__(self, reason_code: str) -> None:
        if reason_code not in self._REASONS:
            raise ValueError("reference_reason_invalid")
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(repr=False)
class PreparedReference:
    """Ephemeral reference and measurements, ready for model-specific alignment."""

    pixels: Any = field(repr=False)
    detection: FaceDetection = field(repr=False)
    metrics: FaceMetrics


def prepare_reference_face(
    pixels: Any,
    detector: FaceDetectorAdapter,
    profile: FaceSelectionProfile,
) -> PreparedReference:
    """Require exactly one measurable face passing the experimental profile."""
    try:
        detections = tuple(detector.detect(pixels))
    except Exception:
        raise FacePipelineError() from None
    if not detections:
        raise ReferenceFaceError("reference_no_face")
    if len(detections) != 1:
        raise ReferenceFaceError("reference_multiple_faces")
    detection = detections[0]
    try:
        metrics = measure_face(pixels, detection)
    except FaceGeometryError:
        raise ReferenceFaceError("reference_geometry_invalid") from None
    if not passes_face_quality(metrics, profile):
        raise ReferenceFaceError("reference_quality_low")
    return PreparedReference(pixels, detection, metrics)


def prepare_reference_from_local_path(
    path: Path,
    detector: FaceDetectorAdapter,
    profile: FaceSelectionProfile,
    limits: ReferenceImageLimits | None = None,
) -> PreparedReference:
    """Decode a bounded local reference and assess it without storing the image."""
    decoded = decode_reference_image(path, limits)
    return prepare_reference_face(decoded.pixels, detector, profile)


def prepare_reference_from_source(
    reference_image_ref: str,
    source: ReferenceImageSource,
    detector: FaceDetectorAdapter,
    profile: FaceSelectionProfile,
    limits: ReferenceImageLimits | None = None,
) -> PreparedReference:
    """Process one upstream-selected reference through a replaceable source."""
    try:
        decoded = source.load(reference_image_ref, limits)
    except (ReferenceSourceError, ReferenceImageDecodeError):
        raise
    except Exception:
        raise ReferenceSourceError() from None
    return prepare_reference_face(decoded.pixels, detector, profile)
