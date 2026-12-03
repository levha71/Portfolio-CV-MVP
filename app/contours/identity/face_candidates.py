"""V0b candidate assessment and time-diverse selection; no identity decision."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from app.contours.identity.face_geometry import (
    FaceDetection,
    FaceDetectorAdapter,
    FaceGeometryError,
    FaceMetrics,
    measure_face,
)
from app.contours.identity.video_decoder import SampledFrame, SampledVideo


class FacePipelineError(Exception):
    """Safe detector failure; original exceptions may contain sensitive content."""

    def __init__(self) -> None:
        super().__init__("detector_unavailable")
        self.reason_code = "detector_unavailable"


@dataclass(frozen=True)
class FaceSelectionProfile:
    """Experimental thresholds; None means that feature is measured only."""

    max_selected: int = 5
    min_spacing_seconds: float = 0.5
    min_face_edge_px: int | None = None
    min_detection_confidence: float | None = None
    min_blur_variance: float | None = None
    min_luminance: float | None = None
    max_luminance: float | None = None
    max_abs_roll_degrees: float | None = None

    def __post_init__(self) -> None:
        if type(self.max_selected) is not int or self.max_selected < 1:
            raise ValueError("face_selection_config_invalid")
        if not isfinite(self.min_spacing_seconds) or self.min_spacing_seconds < 0:
            raise ValueError("face_selection_config_invalid")
        for value in (
            self.min_detection_confidence, self.min_blur_variance,
            self.min_luminance, self.max_luminance, self.max_abs_roll_degrees,
        ):
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError("face_selection_config_invalid")
        if self.min_face_edge_px is not None and self.min_face_edge_px < 1:
            raise ValueError("face_selection_config_invalid")
        if self.min_detection_confidence is not None and self.min_detection_confidence > 1:
            raise ValueError("face_selection_config_invalid")
        if self.max_luminance is not None and self.max_luminance > 255:
            raise ValueError("face_selection_config_invalid")
        if self.min_luminance is not None and self.min_luminance > 255:
            raise ValueError("face_selection_config_invalid")
        if (
            self.min_luminance is not None and self.max_luminance is not None
            and self.min_luminance > self.max_luminance
        ):
            raise ValueError("face_selection_config_invalid")


@dataclass(repr=False)
class FaceCandidate:
    frame: SampledFrame = field(repr=False)
    detection: FaceDetection = field(repr=False)
    metrics: FaceMetrics


@dataclass(frozen=True)
class FaceCandidateSummary:
    sampled_frames: int
    no_face: int
    multiple_faces: int
    invalid_geometry: int
    quality_rejected: int
    eligible: int
    selected: int
    track_assessed: bool = False
    face_too_small: int = 0
    low_detector_confidence: int = 0
    low_sharpness: int = 0
    first_multiple_faces_timestamp_seconds: float | None = None


@dataclass(repr=False)
class PreparedVideo:
    selected: tuple[FaceCandidate, ...] = field(repr=False)
    summary: FaceCandidateSummary
    detections_by_frame: tuple[tuple[FaceDetection, ...], ...] = field(repr=False)
    quality_eligible: tuple[FaceCandidate, ...] = field(default=(), repr=False)


def passes_face_quality(metrics: FaceMetrics, profile: FaceSelectionProfile) -> bool:
    return not (
        (profile.min_face_edge_px is not None and
         min(metrics.face_width, metrics.face_height) < profile.min_face_edge_px)
        or (profile.min_detection_confidence is not None and
            metrics.detection_confidence < profile.min_detection_confidence)
        or (profile.min_blur_variance is not None and
            metrics.blur_variance < profile.min_blur_variance)
        or (profile.min_luminance is not None and
            metrics.mean_luminance < profile.min_luminance)
        or (profile.max_luminance is not None and
            metrics.mean_luminance > profile.max_luminance)
        or (profile.max_abs_roll_degrees is not None and
            metrics.absolute_roll_degrees > profile.max_abs_roll_degrees)
    )


def prepare_face_candidates(
    video: SampledVideo,
    detector: FaceDetectorAdapter,
    profile: FaceSelectionProfile,
) -> PreparedVideo:
    """Filter measurable faults and spread candidates over time.

    This does not prove that detections across frames are the same person.
    Occlusion, pose beyond eye roll, PAD, and matching remain unassessed.
    """
    eligible: list[FaceCandidate] = []
    detections_by_frame: list[tuple[FaceDetection, ...]] = []
    no_face = multiple_faces = invalid_geometry = quality_rejected = 0
    face_too_small = low_detector_confidence = low_sharpness = 0
    first_multiple_faces_timestamp_seconds = None
    for frame in video.frames:
        try:
            detections = tuple(detector.detect(frame.pixels))
        except Exception:
            raise FacePipelineError() from None
        detections_by_frame.append(detections)
        if not detections:
            no_face += 1
            continue
        if len(detections) != 1:
            multiple_faces += 1
            if first_multiple_faces_timestamp_seconds is None:
                first_multiple_faces_timestamp_seconds = frame.timestamp_seconds
            continue
        detection = detections[0]
        try:
            metrics = measure_face(frame.pixels, detection)
        except FaceGeometryError:
            invalid_geometry += 1
            continue
        face_too_small += int(profile.min_face_edge_px is not None and
                              min(metrics.face_width, metrics.face_height) < profile.min_face_edge_px)
        low_detector_confidence += int(profile.min_detection_confidence is not None and
                                       metrics.detection_confidence < profile.min_detection_confidence)
        low_sharpness += int(profile.min_blur_variance is not None and
                             metrics.blur_variance < profile.min_blur_variance)
        if not passes_face_quality(metrics, profile):
            quality_rejected += 1
            continue
        eligible.append(FaceCandidate(frame, detection, metrics))

    ranked = sorted(
        eligible,
        key=lambda candidate: (
            -candidate.metrics.blur_variance,
            candidate.frame.timestamp_seconds,
            candidate.frame.index,
        ),
    )
    chosen: list[FaceCandidate] = []
    for candidate in ranked:
        if all(
            abs(candidate.frame.timestamp_seconds - prior.frame.timestamp_seconds)
            >= profile.min_spacing_seconds
            for prior in chosen
        ):
            chosen.append(candidate)
            if len(chosen) == profile.max_selected:
                break
    chosen.sort(key=lambda candidate: candidate.frame.timestamp_seconds)
    summary = FaceCandidateSummary(
        sampled_frames=len(video.frames),
        no_face=no_face,
        multiple_faces=multiple_faces,
        invalid_geometry=invalid_geometry,
        quality_rejected=quality_rejected,
        eligible=len(eligible),
        selected=len(chosen),
        face_too_small=face_too_small,
        low_detector_confidence=low_detector_confidence,
        low_sharpness=low_sharpness,
        first_multiple_faces_timestamp_seconds=first_multiple_faces_timestamp_seconds,
    )
    return PreparedVideo(tuple(chosen), summary, tuple(detections_by_frame), tuple(eligible))
