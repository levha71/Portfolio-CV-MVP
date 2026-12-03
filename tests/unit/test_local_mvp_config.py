"""Synthetic configuration wiring for the request-scoped operator pipeline."""

from app.api.verification_service import LocalVerificationService, TEMPLATE
from app.contours.identity.decision import RoutingProfile
from app.contours.identity.decision_thresholds import DraftDecisionThresholds
from app.contours.identity.face_candidates import FaceSelectionProfile
from app.contours.identity.frame_sampler import SamplingProfile
from app.contours.identity.pad import PadProfile
from app.contours.identity.pipeline import ExperimentalPipelineConfig
from app.contours.identity.reference_image_decoder import ReferenceImageLimits
from app.contours.identity.similarity import MatchingProfile
from app.contours.identity.video_decoder import VideoLimits


def test_mvp_settings_reconfigure_each_request_without_mutating_base() -> None:
    base = ExperimentalPipelineConfig(
        sampling=SamplingProfile(), video_limits=VideoLimits(),
        reference_limits=ReferenceImageLimits(), face_selection=FaceSelectionProfile(),
        matching=MatchingProfile(), pad=PadProfile(), routing=RoutingProfile(),
        routing_profile_id="evidence_only_v0", routing_profile_version="0.1.0",
        alignment_landmarks=TEMPLATE, aligned_size=(112, 112),
    )
    service = LocalVerificationService(None, None, None, base)  # type: ignore[arg-type]
    changed = DraftDecisionThresholds(
        "ukz17", "0.4.0", 0.27, 0.32, 0.1,
        min_blur_variance=75, min_face_edge_px=100,
        min_detection_confidence=0.7, frames_for_analysis=6, candidate_frames=12,
    )
    configured = service._configured(changed)
    assert configured.sampling.max_candidates == 12
    assert configured.face_selection.max_selected == 6
    assert configured.face_selection.min_blur_variance == 75
    assert configured.face_selection.min_face_edge_px == 100
    assert configured.face_selection.min_detection_confidence == 0.7
    assert configured.matching.min_frames == configured.matching.max_frames == 6
    assert configured.routing.min_selected_frames == 6
    assert base.sampling.max_candidates == 16
    assert base.face_selection.min_blur_variance is None

    expanded = service._configured(DraftDecisionThresholds(
        "ukz17", "0.5.0", 0.27, 0.32, 0.1, candidate_frames=100,
    ))
    assert expanded.sampling.max_candidates == 100
