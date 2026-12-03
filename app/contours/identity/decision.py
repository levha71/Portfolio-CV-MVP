"""Evidence router and local matching pilot; PAD gate remains closed."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from numbers import Real
from statistics import median

from app.contours.identity.face_candidates import FaceCandidateSummary
from app.contours.identity.pad import PadEvidence, PadState
from app.contours.identity.similarity import MatchingEvidence
from app.contours.identity.decision_thresholds import DraftDecisionThresholds


class VerificationStatus(StrEnum):
    VERIFIED = "verified"
    MANUAL_REVIEW = "manual_review"
    NOT_VERIFIED = "not_verified"
    NOT_EVALUABLE = "not_evaluable"


@dataclass(frozen=True)
class RoutingProfile:
    """Experimental evidence-only policy; no biometric operating point."""

    min_selected_frames: int = 5
    mode: str = "evidence_only"

    def __post_init__(self) -> None:
        if (
            type(self.min_selected_frames) is not int
            or not 1 <= self.min_selected_frames <= 32
            or self.mode != "evidence_only"
        ):
            raise ValueError("routing_config_invalid")


@dataclass(frozen=True)
class DecisionOutcome:
    status: VerificationStatus
    reason_codes: tuple[str, ...]
    routing_profile_id: str
    routing_profile_version: str


def _video_summary_valid(summary: FaceCandidateSummary) -> bool:
    try:
        values = (
            summary.sampled_frames, summary.no_face, summary.multiple_faces,
            summary.invalid_geometry, summary.quality_rejected,
            summary.eligible, summary.selected,
        )
        timestamp = summary.first_multiple_faces_timestamp_seconds
        return (
            all(type(value) is int and value >= 0 for value in values)
            and sum(values[1:6]) == summary.sampled_frames
            and summary.selected <= summary.eligible
            and (timestamp is None or (not isinstance(timestamp, bool)
                 and isinstance(timestamp, Real) and isfinite(timestamp)
                 and timestamp >= 0))
        )
    except Exception:
        return False


def _matching_valid(evidence: MatchingEvidence, selected: int) -> bool:
    try:
        scores = evidence.frame_scores
        return (
            type(evidence.frame_count) is int
            and evidence.frame_count == selected
            and evidence.method == "median"
            and len(scores) == selected
            and all(
                not isinstance(score, bool)
                and isinstance(score, Real)
                and isfinite(score)
                and -1 <= score <= 1
                for score in scores
            )
            and not isinstance(evidence.aggregate_score, bool)
            and isinstance(evidence.aggregate_score, Real)
            and isfinite(evidence.aggregate_score)
            and abs(evidence.aggregate_score - median(scores)) <= 1e-6
        )
    except Exception:
        return False


def _pad_reason(evidence: PadEvidence, sampled_frames: int) -> str:
    try:
        if type(evidence.frame_count) is not int or evidence.frame_count != sampled_frames:
            return "pad_evidence_invalid"
        if evidence.state == PadState.UNCALIBRATED:
            score = evidence.bona_fide_score
            if (
                isinstance(score, bool) or not isinstance(score, Real)
                or not isfinite(score) or not 0 <= score <= 1
            ):
                return "pad_evidence_invalid"
            return "pad_uncalibrated"
        if evidence.bona_fide_score is not None:
            return "pad_evidence_invalid"
        return {
            PadState.UNAVAILABLE: "pad_unavailable",
            PadState.INSUFFICIENT_FRAMES: "pad_insufficient_frames",
            PadState.INVALID_OUTPUT: "pad_invalid_output",
            PadState.INVALID_INPUT: "pad_input_invalid",
        }.get(evidence.state, "pad_evidence_invalid")
    except Exception:
        return "pad_evidence_invalid"


def route_experimental_decision(
    *,
    reference_ready: bool,
    video_summary: FaceCandidateSummary | None,
    matching: MatchingEvidence | None,
    pad: PadEvidence | None,
    profile: RoutingProfile,
    profile_id: str,
    profile_version: str,
    pad_sampled_frames: int | None = None,
) -> DecisionOutcome:
    """Return safe reasons; verified/not_verified require future calibrated profiles."""
    if not profile_id or not profile_version:
        raise ValueError("routing_config_invalid")
    reasons: list[str] = []
    if reference_ready is not True:
        reasons.append("reference_unavailable")
    if video_summary is None:
        reasons.append("video_unavailable")
        sampled_frames = selected = 0
    elif not _video_summary_valid(video_summary):
        reasons.append("video_evidence_invalid")
        sampled_frames = selected = 0
    else:
        sampled_frames = video_summary.sampled_frames
        selected = video_summary.selected
        if selected < profile.min_selected_frames:
            reasons.append("insufficient_good_frames")
    if matching is None:
        reasons.append("matching_unavailable")
    elif not _matching_valid(matching, selected):
        reasons.append("matching_evidence_invalid")
    else:
        reasons.append("matching_uncalibrated")
    if pad is None:
        reasons.append("pad_unavailable")
    else:
        reasons.append(_pad_reason(
            pad, sampled_frames if pad_sampled_frames is None else pad_sampled_frames
        ))
    return DecisionOutcome(
        VerificationStatus.NOT_EVALUABLE,
        tuple(reasons),
        profile_id,
        profile_version,
    )


def matching_pilot_band(
    matching_score: float | None, thresholds: DraftDecisionThresholds,
) -> str | None:
    """Return only a matching category; this is not an identity verdict."""
    reject = thresholds.matching_reject_below
    accept = thresholds.matching_accept_at_or_above
    if (reject is None or accept is None
            or type(matching_score) not in (int, float)
            or not isfinite(matching_score) or not -1 <= matching_score <= 1):
        return None
    if matching_score < reject:
        return "low"
    if matching_score < accept:
        return "borderline"
    return "high"


def route_matching_pilot_decision(
    evidence_outcome: DecisionOutcome,
    matching_score: float | None,
    thresholds: DraftDecisionThresholds,
    pad_score: float | None = None,
) -> DecisionOutcome:
    """Apply the local MVP policy only to complete, validated pipeline evidence."""
    band = matching_pilot_band(matching_score, thresholds)
    if (band is None or evidence_outcome.status != VerificationStatus.NOT_EVALUABLE
            or evidence_outcome.reason_codes != ("matching_uncalibrated", "pad_uncalibrated")
            ):
        return evidence_outcome
    pad_threshold = thresholds.pad_bona_fide_at_or_above
    if (pad_threshold is None or type(pad_score) not in (int, float)
            or not isfinite(pad_score) or not 0 <= pad_score <= 1):
        return evidence_outcome
    if pad_score < pad_threshold:
        return DecisionOutcome(
            VerificationStatus.MANUAL_REVIEW,
            ("pad_possible_spoof", "matching_" + band),
            "local_mvp_v0", thresholds.version,
        )
    if band == "low":
        status = VerificationStatus.NOT_VERIFIED
        reason = "match_below_pilot_reject"
    elif band == "borderline":
        status = VerificationStatus.MANUAL_REVIEW
        reason = "match_borderline"
    else:
        status = VerificationStatus.VERIFIED
        reason = "match_above_pilot_accept"
    return DecisionOutcome(
        status, (reason, "pad_passed_mvp"),
        "local_mvp_v0", thresholds.version,
    )


_PIPELINE_FAILURES = frozenset({
    "reference_unavailable", "reference_image_invalid", "reference_no_face",
    "reference_multiple_faces", "reference_geometry_invalid",
    "reference_quality_low", "media_invalid", "detector_unavailable",
    "face_geometry_invalid", "insufficient_frames", "embedding_invalid",
    "encoder_unavailable", "pad_config_incompatible",
})


def route_pipeline_failure(
    reason_code: str, *, profile_id: str, profile_version: str
) -> DecisionOutcome:
    """Turn a known stage failure into a safe technical outcome."""
    if not profile_id or not profile_version:
        raise ValueError("routing_config_invalid")
    safe_reason = reason_code if reason_code in _PIPELINE_FAILURES else "pipeline_unavailable"
    return DecisionOutcome(
        VerificationStatus.NOT_EVALUABLE,
        (safe_reason,),
        profile_id,
        profile_version,
    )
