"""Local CPU verification evidence for the operator UI; no identity verdict.

Model paths come only from UKZ17_MODEL_DIR. Media supplied by the API lives in
its request-scoped temporary directory and is never retained by this service.
"""

from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass, replace
from pathlib import Path

from app.contours.identity.decision_config import load_routing_config
from app.contours.identity.decision import matching_pilot_band, route_matching_pilot_decision
from app.contours.identity.decision_thresholds import DraftDecisionThresholds
from app.contours.identity.encoder_config import load_encoder_config
from app.contours.identity.face_geometry import Point
from app.contours.identity.face_selection_config import load_face_selection_config
from app.contours.identity.matching_config import load_matching_config
from app.contours.identity.onnx_face_encoder import OnnxFaceEncoder
from app.contours.identity.onnx_pad import OnnxFramePad
from app.contours.identity.onnx_pad_config import load_onnx_pad_config
from app.contours.identity.pad_config import load_pad_config
from app.contours.identity.pipeline import ExperimentalPipelineConfig, run_local_pipeline_scores
from app.contours.identity.reference_face import prepare_reference_from_local_path
from app.contours.identity.reference_image_decoder import ReferenceImageLimits
from app.contours.identity.reference_source import LocalMappedReferenceSource
from app.contours.identity.sampling_config import load_sampling_config
from app.contours.identity.scrfd_adapter import ScrfdFaceDetector
from app.contours.identity.scrfd_config import load_scrfd_config
from app.contours.identity.video_decoder import VideoLimits


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = tuple(Point(x, y) for x, y in (
    (38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366),
    (41.5493, 92.3655), (70.7299, 92.2041),
))


@dataclass(repr=False)
class LocalVerificationService:
    detector: ScrfdFaceDetector
    encoder: OnnxFaceEncoder
    pad_adapter: OnnxFramePad
    config: ExperimentalPipelineConfig

    def _configured(self, settings: DraftDecisionThresholds | None) -> ExperimentalPipelineConfig:
        if settings is None or self.config is None:
            return self.config
        return replace(
            self.config,
            sampling=replace(self.config.sampling, max_candidates=settings.candidate_frames),
            face_selection=replace(
                self.config.face_selection,
                max_selected=settings.frames_for_analysis,
                min_face_edge_px=settings.min_face_edge_px,
                min_detection_confidence=settings.min_detection_confidence,
                min_blur_variance=settings.min_blur_variance,
            ),
            matching=replace(self.config.matching,
                             min_frames=settings.frames_for_analysis,
                             max_frames=settings.frames_for_analysis),
            routing=replace(self.config.routing, min_selected_frames=settings.frames_for_analysis),
        )

    def inspect_reference(self, photo_path: Path,
                          settings: DraftDecisionThresholds | None = None) -> dict:
        try:
            prepare_reference_from_local_path(
                photo_path, self.detector, self._configured(settings).face_selection,
                self.config.reference_limits,
            )
            return {"state": "face_found", "reason_code": None,
                    "quality_calibrated": False}
        except Exception as error:
            code = getattr(error, "reason_code", "reference_unavailable")
            if code not in {
                "reference_no_face", "reference_multiple_faces",
                "reference_geometry_invalid", "reference_quality_low",
                "reference_image_invalid", "reference_unavailable",
                "detector_unavailable",
            }:
                code = "reference_unavailable"
            return {"state": "warning", "reason_code": code,
                    "quality_calibrated": False}

    def check(self, photo_path: Path, video_path: Path,
              thresholds: DraftDecisionThresholds | None = None) -> dict:
        source = LocalMappedReferenceSource(photo_path.parent, {"reference": photo_path.name})
        scores = run_local_pipeline_scores(
            reference_image_ref="reference", video_path=video_path,
            source=source, detector=self.detector, encoder=self.encoder,
            pad_adapter=self.pad_adapter, config=self._configured(thresholds),
            include_selected_frames=True,
        )
        outcome = (route_matching_pilot_decision(
            scores.outcome, scores.matching_score, thresholds, scores.pad_score,
        ) if thresholds is not None else scores.outcome)
        pilot_active = (
            thresholds is not None
            and thresholds.matching_reject_below is not None
            and thresholds.matching_accept_at_or_above is not None
        )
        matching_band = (matching_pilot_band(scores.matching_score, thresholds)
                         if thresholds is not None
                         and "matching_uncalibrated" in scores.outcome.reason_codes
                         else None)
        summary = scores.video_summary
        reasons = list(outcome.reason_codes)
        if pilot_active and matching_band is not None and "matching_uncalibrated" in reasons:
            band_reason = {
                "low": "match_below_pilot_reject",
                "borderline": "match_borderline",
                "high": "match_above_pilot_accept",
            }[matching_band]
            reasons = [band_reason if code == "matching_uncalibrated" else code
                       for code in reasons]
        multiple_faces = bool(summary and summary.multiple_faces > 0
                              and "pad_input_invalid" in reasons)
        if multiple_faces:
            reasons = ["pad_multiple_faces" if code == "pad_input_invalid" else code
                       for code in reasons]
        pad_threshold = thresholds.pad_bona_fide_at_or_above if thresholds else None
        if multiple_faces:
            pad_state = "ambiguous_faces"
        elif scores.pad_score is None or pad_threshold is None:
            pad_state = "insufficient_data"
        elif scores.pad_score < pad_threshold:
            pad_state = "possible_spoof"
        else:
            pad_state = "no_spoof_indicators"
        frames = []
        for frame in scores.selected_frames:
            try:
                import cv2

                height, width = frame.pixels.shape[:2]
                scaled_width = min(width, 300)
                scaled_height = max(1, round(height * scaled_width / width))
                preview = cv2.resize(frame.pixels, (scaled_width, scaled_height))
                ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 72])
                if not ok:
                    continue
                frames.append({
                    "index": frame.index,
                    "timestamp_seconds": round(frame.timestamp_seconds, 3),
                    "image_data_url": "data:image/jpeg;base64," + b64encode(encoded.tobytes()).decode("ascii"),
                })
            except Exception:
                # Preview failure does not change a biometric result.
                continue
        return {
            "status": outcome.status.value,
            "reason_codes": reasons,
            "matching_score": scores.matching_score,
            "matching_calibrated": False,
            "matching_pilot_active": pilot_active,
            "matching_band": matching_band,
            "pad_state": pad_state,
            "pad_calibrated": False,
            "pad_pilot_active": pad_threshold is not None,
            "quality_state": ("sufficient" if summary is not None
                              and summary.selected >= (thresholds.frames_for_analysis if thresholds else 5)
                              else "insufficient"),
            "analyzed_frame_count": summary.sampled_frames if summary else 0,
            "eligible_frame_count": summary.eligible if summary else 0,
            "quality_rejected_count": summary.quality_rejected if summary else 0,
            "no_face_frame_count": summary.no_face if summary else 0,
            "multiple_faces_frame_count": summary.multiple_faces if summary else 0,
            "first_multiple_faces_timestamp_seconds": (
                round(summary.first_multiple_faces_timestamp_seconds, 1)
                if summary and summary.first_multiple_faces_timestamp_seconds is not None
                else None
            ),
            "invalid_geometry_frame_count": summary.invalid_geometry if summary else 0,
            "face_too_small_count": summary.face_too_small if summary else 0,
            "low_detector_confidence_count": summary.low_detector_confidence if summary else 0,
            "low_sharpness_count": summary.low_sharpness if summary else 0,
            "selected_frame_count": len(scores.selected_frames),
            "selected_frames": frames,
        }


def build_local_service(model_dir: Path) -> LocalVerificationService:
    """Bind pinned local ONNX files; never download or inspect customer media."""
    if not model_dir.is_absolute() or str(model_dir).startswith("\\\\"):
        raise ValueError("model_dir_invalid")
    detector_config = load_scrfd_config(
        ROOT / "configs/models/scrfd_500m_buffalo_sc.experimental.yaml",
        model_path=model_dir / "det_500m.onnx",
        expected_sha256="5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a",
        license_review_ref="internal-noncommercial-mvp",
    )
    encoder_config = load_encoder_config(
        ROOT / "configs/models/mbf_buffalo_sc.experimental.yaml",
        model_path=model_dir / "w600k_mbf.onnx",
        expected_sha256="9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
        license_review_ref="internal-noncommercial-mvp",
    )
    pad_config = load_onnx_pad_config(
        ROOT / "configs/models/minifasnetv2_2p7.experimental.yaml",
        model_path=model_dir / "minifasnetv2_2.7_80x80.onnx",
        expected_sha256="8ea5552624053fef892a77e7d40b7ade37e996a94efdcbab352179cb9c46ae73",
        license_review_ref="internal-noncommercial-mvp",
    )
    sampling = load_sampling_config(ROOT / "configs/quality_profiles/frame_sampling_v0.example.yaml")
    selection = load_face_selection_config(ROOT / "configs/quality_profiles/face_selection_v0.example.yaml")
    matching = load_matching_config(ROOT / "configs/matching/median_v0.example.yaml")
    pad = load_pad_config(ROOT / "configs/pad/pad_v0.example.yaml")
    routing = load_routing_config(ROOT / "configs/routing/evidence_only_v0.example.yaml")
    # The customer videos run up to ~207 s. This bounded operator profile
    # samples the same 16 candidates without relaxing size or pixel ceilings.
    video_limits = VideoLimits(sampling.limits.max_bytes,
                               sampling.limits.max_frame_pixels, 240.0)
    config = ExperimentalPipelineConfig(
        sampling=sampling.sampling, video_limits=video_limits,
        reference_limits=ReferenceImageLimits(), face_selection=selection.selection,
        matching=matching.matching, pad=pad.pad, routing=routing.routing,
        routing_profile_id=routing.profile_id, routing_profile_version=routing.version,
        alignment_landmarks=TEMPLATE, aligned_size=(112, 112),
        pad_use_quality_frames=True,
    )
    return LocalVerificationService(
        ScrfdFaceDetector(detector_config.model),
        OnnxFaceEncoder(encoder_config.model),
        OnnxFramePad(pad_config.model), config,
    )
