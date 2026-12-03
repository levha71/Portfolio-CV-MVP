"""Face detection contract, measurable quality features, and landmark alignment."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees, isfinite
from typing import Any, Protocol, Sequence


class FaceGeometryError(Exception):
    """Safe error without pixel data or face coordinates."""

    def __init__(self) -> None:
        super().__init__("face_geometry_invalid")
        self.reason_code = "face_geometry_invalid"


@dataclass(frozen=True, repr=False)
class Point:
    x: float
    y: float


@dataclass(frozen=True, repr=False)
class FaceDetection:
    """One detector result; five landmarks are eyes, nose, mouth corners."""

    x: float
    y: float
    width: float
    height: float
    confidence: float
    landmarks: tuple[Point, Point, Point, Point, Point]


class FaceDetectorAdapter(Protocol):
    """Replaceable local detector, with SCRFD as the documented candidate."""

    def detect(self, pixels: Any) -> Sequence[FaceDetection]: ...


@dataclass(frozen=True)
class FaceMetrics:
    blur_variance: float
    mean_luminance: float
    absolute_roll_degrees: float
    face_width: int
    face_height: int
    detection_confidence: float


def _validated_box(frame: Any, detection: FaceDetection) -> tuple[int, int, int, int]:
    try:
        height, width = frame.shape[:2]
        coords = (
            detection.x, detection.y, detection.width, detection.height,
            detection.confidence,
        )
        if not all(isfinite(value) for value in coords):
            raise ValueError
        if detection.width <= 0 or detection.height <= 0:
            raise ValueError
        if not 0 <= detection.confidence <= 1:
            raise ValueError
        if detection.x < 0 or detection.y < 0:
            raise ValueError
        if detection.x + detection.width > width or detection.y + detection.height > height:
            raise ValueError
        x1, y1 = int(detection.x), int(detection.y)
        x2, y2 = int(detection.x + detection.width), int(detection.y + detection.height)
        if x1 >= x2 or y1 >= y2 or x2 > width or y2 > height:
            raise ValueError
        if len(detection.landmarks) != 5:
            raise ValueError
        for point in detection.landmarks:
            if not isfinite(point.x) or not isfinite(point.y):
                raise ValueError
            if not (detection.x <= point.x <= detection.x + detection.width):
                raise ValueError
            if not (detection.y <= point.y <= detection.y + detection.height):
                raise ValueError
        return x1, y1, x2, y2
    except (AttributeError, IndexError, TypeError, ValueError):
        raise FaceGeometryError() from None


def measure_face(frame: Any, detection: FaceDetection) -> FaceMetrics:
    """Measure interpretable features; thresholds are supplied separately."""
    x1, y1, x2, y2 = _validated_box(frame, detection)
    try:
        import cv2

        crop = frame[y1:y2, x1:x2]
        if crop.ndim == 3 and crop.shape[2] == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        elif crop.ndim == 2:
            gray = crop
        else:
            raise ValueError
        if gray.size == 0:
            raise ValueError
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_luminance = float(gray.mean())
        left_eye, right_eye = detection.landmarks[:2]
        roll = abs(degrees(atan2(right_eye.y - left_eye.y, right_eye.x - left_eye.x)))
        if not all(isfinite(value) for value in (blur_variance, mean_luminance, roll)):
            raise ValueError
        return FaceMetrics(
            blur_variance=blur_variance,
            mean_luminance=mean_luminance,
            absolute_roll_degrees=roll,
            face_width=x2 - x1,
            face_height=y2 - y1,
            detection_confidence=detection.confidence,
        )
    except Exception:
        raise FaceGeometryError() from None


def align_face(
    frame: Any,
    detection: FaceDetection,
    template_landmarks: tuple[Point, Point, Point, Point, Point],
    output_size: tuple[int, int],
) -> Any:
    """Align with a caller-supplied model-specific five-point template."""
    _validated_box(frame, detection)
    try:
        import cv2
        import numpy as np

        out_width, out_height = output_size
        if not (1 <= out_width <= 512 and 1 <= out_height <= 512):
            raise ValueError
        if len(template_landmarks) != 5:
            raise ValueError
        source = np.asarray([(p.x, p.y) for p in detection.landmarks], dtype=np.float32)
        target = np.asarray([(p.x, p.y) for p in template_landmarks], dtype=np.float32)
        if not np.isfinite(target).all():
            raise ValueError
        if not ((target[:, 0] >= 0).all() and (target[:, 0] < out_width).all()):
            raise ValueError
        if not ((target[:, 1] >= 0).all() and (target[:, 1] < out_height).all()):
            raise ValueError
        transform, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
        if transform is None or not np.isfinite(transform).all():
            raise ValueError
        return cv2.warpAffine(frame, transform, (out_width, out_height))
    except Exception:
        raise FaceGeometryError() from None
