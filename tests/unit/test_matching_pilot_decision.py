"""Pilot matching bands use synthetic scalar evidence only."""

from app.contours.identity.decision import (
    DecisionOutcome, VerificationStatus, matching_pilot_band, route_matching_pilot_decision,
)
from app.contours.identity.decision_thresholds import DraftDecisionThresholds


THRESHOLDS = DraftDecisionThresholds("pilot", "0.4.0", 0.27, 0.32, 0.1)
READY = DecisionOutcome(
    VerificationStatus.NOT_EVALUABLE,
    ("matching_uncalibrated", "pad_uncalibrated"),
    "evidence_only_v0", "0.1.0",
)


def test_mvp_bands_with_passing_pad() -> None:
    low = route_matching_pilot_decision(READY, 0.1, THRESHOLDS, 0.5)
    border = route_matching_pilot_decision(READY, 0.3, THRESHOLDS, 0.5)
    high = route_matching_pilot_decision(READY, 0.8, THRESHOLDS, 0.5)
    assert low.status is VerificationStatus.NOT_VERIFIED
    assert low.reason_codes == ("match_below_pilot_reject", "pad_passed_mvp")
    assert border.status is VerificationStatus.MANUAL_REVIEW
    assert border.reason_codes == ("match_borderline", "pad_passed_mvp")
    assert high.status is VerificationStatus.VERIFIED
    assert high.reason_codes == ("match_above_pilot_accept", "pad_passed_mvp")
    assert route_matching_pilot_decision(READY, 0.2699, THRESHOLDS, 0.5).status is VerificationStatus.NOT_VERIFIED
    assert route_matching_pilot_decision(READY, 0.27, THRESHOLDS, 0.5).reason_codes[0] == "match_borderline"
    assert route_matching_pilot_decision(READY, 0.3199, THRESHOLDS, 0.5).reason_codes[0] == "match_borderline"
    assert route_matching_pilot_decision(READY, 0.32, THRESHOLDS, 0.5).reason_codes[0] == "match_above_pilot_accept"


def test_spoof_and_missing_pad_never_verify() -> None:
    suspicious = route_matching_pilot_decision(READY, 0.8, THRESHOLDS, 0.05)
    assert suspicious.status is VerificationStatus.MANUAL_REVIEW
    assert suspicious.reason_codes[0] == "pad_possible_spoof"
    assert route_matching_pilot_decision(READY, 0.8, THRESHOLDS) == READY


def test_pilot_requires_complete_valid_evidence_and_thresholds() -> None:
    for reasons in (("matching_uncalibrated", "pad_unavailable"),
                    ("matching_evidence_invalid", "pad_uncalibrated"),
                    ("insufficient_good_frames", "matching_uncalibrated", "pad_uncalibrated")):
        evidence = DecisionOutcome(VerificationStatus.NOT_EVALUABLE, reasons, "v0", "0.1")
        assert route_matching_pilot_decision(evidence, 0.8, THRESHOLDS, 0.5) == evidence
    assert route_matching_pilot_decision(READY, float("nan"), THRESHOLDS, 0.5) == READY
    assert route_matching_pilot_decision(READY, None, THRESHOLDS, 0.5) == READY
    empty = DraftDecisionThresholds("pilot", "0.2.0")
    assert route_matching_pilot_decision(READY, 0.8, empty, 0.5) == READY
    assert matching_pilot_band(0.8, THRESHOLDS) == "high"
    assert matching_pilot_band(float("nan"), THRESHOLDS) is None
