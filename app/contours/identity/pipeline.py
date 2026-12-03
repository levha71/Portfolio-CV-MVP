"""Local evidence-only CV pipeline; no model weights or biometric decision."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Callable, TypeVar

from app.contours.identity.decision import (
    DecisionOutcome,
    RoutingProfile,
    route_experimental_decision,
    route_pipeline_failure,
)
from app.contours.identity.face_candidates import (
    FaceCandidateSummary,
    FacePipelineError,
    FaceSelectionProfile,
    PreparedVideo,
    prepare_face_candidates,
)
from app.contours.identity.face_encoder import FaceEncoderAdapter
from app.contours.identity.face_geometry import (
    FaceDetectorAdapter,
    FaceGeometryError,
    Point,
    align_face,
)
from app.contours.identity.frame_sampler import SamplingProfile, TemporalSamplingProfile
from app.contours.identity.pad import LivenessPadAdapter, PadInput, PadProfile, PadState, assess_pad
from app.contours.identity.reference_face import (
    ReferenceFaceError,
    prepare_reference_from_source,
)
from app.contours.identity.reference_image_decoder import (
    ReferenceImageDecodeError,
    ReferenceImageLimits,
)
from app.contours.identity.reference_source import ReferenceImageSource, ReferenceSourceError
from app.contours.identity.similarity import (
    MatchingError,
    MatchingProfile,
    compare_aligned_faces,
)
from app.contours.identity.video_decoder import (
    MediaDecodeError,
    SampledFrame,
    SampledVideo,
    VideoLimits,
    decode_sampled_video,
)


@dataclass(frozen=True, repr=False)
class ExperimentalPipelineConfig:
    """Versioned profiles plus a caller-supplied, model-specific alignment template."""

    sampling: SamplingProfile
    video_limits: VideoLimits
    reference_limits: ReferenceImageLimits
    face_selection: FaceSelectionProfile
    matching: MatchingProfile
    pad: PadProfile
    routing: RoutingProfile
    routing_profile_id: str
    routing_profile_version: str
    alignment_landmarks: tuple[Point, Point, Point, Point, Point]
    aligned_size: tuple[int, int]
    pad_sampling: TemporalSamplingProfile | None = None
    pad_use_quality_frames: bool = False


@dataclass(frozen=True)
class TimedPipelineResult:
    """Only fixed stage names, elapsed milliseconds, and a safe outcome."""

    outcome: DecisionOutcome
    stages_ms: tuple[tuple[str, float], ...]
    total_ms: float | None


@dataclass(frozen=True, repr=False)
class LocalPipelineScores:
    """Internal evidence; selected raw frames are opt-in and request-scoped."""

    outcome: DecisionOutcome
    matching_score: float | None = field(repr=False)
    pad_score: float | None = field(repr=False)
    selected_frames: tuple[SampledFrame, ...] = field(default=(), repr=False)
    video_summary: FaceCandidateSummary | None = None


@dataclass(repr=False)
class _ScoreCapture:
    matching_score: float | None = field(default=None, repr=False)
    pad_score: float | None = field(default=None, repr=False)
    include_selected_frames: bool = False
    selected_frames: tuple[SampledFrame, ...] = field(default=(), repr=False)
    video_summary: FaceCandidateSummary | None = None


class _TimingRecorder:
    def __init__(self, clock: Callable[[], float]) -> None:
        self.clock = clock
        self.stages: list[tuple[str, float]] = []

    def record(self, stage: str, start: float) -> None:
        elapsed = (self.clock() - start) * 1000.0
        if isfinite(elapsed) and elapsed >= 0:
            self.stages.append((stage, elapsed))


_Result = TypeVar("_Result")


def _measure(
    recorder: _TimingRecorder | None, stage: str, operation: Callable[[], _Result]
) -> _Result:
    if recorder is None:
        return operation()
    start = recorder.clock()
    try:
        return operation()
    finally:
        recorder.record(stage, start)


def _pad_setup_compatible(
    adapter: LivenessPadAdapter, config: ExperimentalPipelineConfig
) -> bool:
    """Preflight only static profile constraints, without touching media."""
    sampling = config.pad_sampling
    if sampling is None:
        return True
    try:
        if (
            not isinstance(sampling, TemporalSamplingProfile)
            or not config.pad.min_frames <= sampling.frame_count <= config.pad.max_frames
        ):
            return False
        validator = getattr(adapter, "validate_sampling_profile", None)
        return validator is None or (callable(validator) and validator(sampling) is True)
    except Exception:
        return False


def _pad_input(video: SampledVideo, prepared: PreparedVideo,
               use_quality_frames: bool, max_frames: int) -> PadInput:
    if not use_quality_frames or any(len(faces) > 1 for faces in prepared.detections_by_frame):
        # Ambiguous multi-person evidence must remain visible to the PAD gate.
        return PadInput(video, prepared.detections_by_frame)
    eligible = prepared.quality_eligible
    if len(eligible) > max_frames:
        indices = ((len(eligible) // 2,) if max_frames == 1 else
                   tuple(index * (len(eligible) - 1) // (max_frames - 1)
                         for index in range(max_frames)))
        eligible = tuple(eligible[index] for index in indices)
    return PadInput(
        SampledVideo(video.metadata, tuple(item.frame for item in eligible)),
        tuple((item.detection,) for item in eligible),
    )


def _run_pipeline(
    *,
    reference_image_ref: str,
    video_path: Path,
    source: ReferenceImageSource,
    detector: FaceDetectorAdapter,
    encoder: FaceEncoderAdapter,
    pad_adapter: LivenessPadAdapter,
    config: ExperimentalPipelineConfig,
    recorder: _TimingRecorder | None,
    capture: _ScoreCapture | None = None,
) -> DecisionOutcome:
    if not _pad_setup_compatible(pad_adapter, config):
        return route_pipeline_failure(
            "pad_config_incompatible",
            profile_id=config.routing_profile_id,
            profile_version=config.routing_profile_version,
        )
    try:
        reference = _measure(
            recorder, "reference",
            lambda: prepare_reference_from_source(
                reference_image_ref,
                source,
                detector,
                config.face_selection,
                config.reference_limits,
            ),
        )
        video = _measure(
            recorder, "video_decode",
            lambda: decode_sampled_video(video_path, config.sampling, config.video_limits),
        )
        prepared_video = _measure(
            recorder, "face_candidates",
            lambda: prepare_face_candidates(video, detector, config.face_selection),
        )
        if capture is not None:
            capture.video_summary = prepared_video.summary
        pad_video = video
        pad_prepared = prepared_video
        if config.pad_sampling is not None:
            pad_video = _measure(
                recorder, "pad_video_decode",
                lambda: decode_sampled_video(
                    video_path, config.pad_sampling, config.video_limits
                ),
            )
            pad_prepared = _measure(
                recorder, "pad_face_candidates",
                lambda: prepare_face_candidates(
                    pad_video, detector, config.face_selection
                ),
            )
        pad_input = _pad_input(pad_video, pad_prepared, config.pad_use_quality_frames,
                               config.pad.max_frames)
        pad_evidence = _measure(
            recorder, "pad",
            lambda: assess_pad(
                pad_input, pad_adapter, config.pad
            ),
        )
        if capture is not None and pad_evidence.state is PadState.UNCALIBRATED:
            capture.pad_score = pad_evidence.bona_fide_score
        matching_evidence = None
        if config.matching.min_frames <= len(prepared_video.selected) <= config.matching.max_frames:
            def compare_selected():
                aligned_reference = align_face(
                    reference.pixels,
                    reference.detection,
                    config.alignment_landmarks,
                    config.aligned_size,
                )
                aligned_frames = tuple(
                    align_face(
                        candidate.frame.pixels,
                        candidate.detection,
                        config.alignment_landmarks,
                        config.aligned_size,
                    )
                    for candidate in prepared_video.selected
                )
                return compare_aligned_faces(
                    aligned_reference, aligned_frames, encoder, config.matching
                )

            matching_evidence = _measure(recorder, "matching", compare_selected)
            if capture is not None:
                capture.matching_score = matching_evidence.aggregate_score
                if capture.include_selected_frames:
                    capture.selected_frames = tuple(
                        candidate.frame for candidate in prepared_video.selected
                    )
        return _measure(
            recorder, "routing",
            lambda: route_experimental_decision(
                reference_ready=True,
                video_summary=prepared_video.summary,
                matching=matching_evidence,
                pad=pad_evidence,
                pad_sampled_frames=len(pad_input.video.frames),
                profile=config.routing,
                profile_id=config.routing_profile_id,
                profile_version=config.routing_profile_version,
            ),
        )
    except (
        ReferenceSourceError, ReferenceImageDecodeError, ReferenceFaceError,
        MediaDecodeError, FacePipelineError, FaceGeometryError, MatchingError,
    ) as error:
        return route_pipeline_failure(
            error.reason_code,
            profile_id=config.routing_profile_id,
            profile_version=config.routing_profile_version,
        )
    except Exception:
        # Backend exceptions may contain paths, pixels or embeddings.
        return route_pipeline_failure(
            "pipeline_unavailable",
            profile_id=config.routing_profile_id,
            profile_version=config.routing_profile_version,
        )


def run_experimental_pipeline(
    *,
    reference_image_ref: str,
    video_path: Path,
    source: ReferenceImageSource,
    detector: FaceDetectorAdapter,
    encoder: FaceEncoderAdapter,
    pad_adapter: LivenessPadAdapter,
    config: ExperimentalPipelineConfig,
) -> DecisionOutcome:
    """Process one local reference and video; return only safe technical reasons."""
    return _run_pipeline(
        reference_image_ref=reference_image_ref,
        video_path=video_path,
        source=source,
        detector=detector,
        encoder=encoder,
        pad_adapter=pad_adapter,
        config=config,
        recorder=None,
    )


def run_local_pipeline_scores(
    *, reference_image_ref: str, video_path: Path,
    source: ReferenceImageSource, detector: FaceDetectorAdapter,
    encoder: FaceEncoderAdapter, pad_adapter: LivenessPadAdapter,
    config: ExperimentalPipelineConfig,
    include_selected_frames: bool = False,
) -> LocalPipelineScores:
    """Return scalar evidence, with opt-in selected frames for local preview."""
    capture = _ScoreCapture(include_selected_frames=include_selected_frames)
    outcome = _run_pipeline(
        reference_image_ref=reference_image_ref, video_path=video_path,
        source=source, detector=detector, encoder=encoder,
        pad_adapter=pad_adapter, config=config, recorder=None, capture=capture,
    )
    return LocalPipelineScores(
        outcome, capture.matching_score, capture.pad_score, capture.selected_frames,
        capture.video_summary,
    )


def run_experimental_pipeline_timed(
    *,
    reference_image_ref: str,
    video_path: Path,
    source: ReferenceImageSource,
    detector: FaceDetectorAdapter,
    encoder: FaceEncoderAdapter,
    pad_adapter: LivenessPadAdapter,
    config: ExperimentalPipelineConfig,
    _clock: Callable[[], float] = perf_counter,
) -> TimedPipelineResult:
    """Measure wall time locally; these are not target-hardware benchmarks."""
    recorder = _TimingRecorder(_clock)
    start = _clock()
    outcome = _run_pipeline(
        reference_image_ref=reference_image_ref,
        video_path=video_path,
        source=source,
        detector=detector,
        encoder=encoder,
        pad_adapter=pad_adapter,
        config=config,
        recorder=recorder,
    )
    total = (_clock() - start) * 1000.0
    if not isfinite(total) or total < 0:
        total = None
    return TimedPipelineResult(outcome, tuple(recorder.stages), total)
