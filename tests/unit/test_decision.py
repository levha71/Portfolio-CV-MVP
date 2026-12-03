"""Decision routing tests use synthetic scalar evidence only."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.contours.identity.decision import (
    RoutingProfile,
    VerificationStatus,
    route_experimental_decision,
)
from app.contours.identity.decision_config import load_routing_config
from app.contours.identity.face_candidates import FaceCandidateSummary
from app.contours.identity.pad import PadEvidence, PadState
from app.contours.identity.similarity import MatchingEvidence


CONFIG = Path(__file__).resolve().parents[2] / "configs/routing/evidence_only_v0.example.yaml"


def summary(selected=5, sampled=5):
    return FaceCandidateSummary(
        sampled_frames=sampled,
        no_face=sampled - selected,
        multiple_faces=0,
        invalid_geometry=0,
        quality_rejected=0,
        eligible=selected,
        selected=selected,
    )


def matching(count=5, score=0.99):
    return MatchingEvidence((score,) * count, score, count, "median")


def route(*, reference_ready=True, video_summary=None, match=None, pad=None):
    config = load_routing_config(CONFIG)
    return route_experimental_decision(
        reference_ready=reference_ready,
        video_summary=video_summary if video_summary is not None else summary(),
        matching=match if match is not None else matching(),
        pad=pad if pad is not None else PadEvidence(PadState.UNCALIBRATED, 5, 0.99),
        profile=config.routing,
        profile_id=config.profile_id,
        profile_version=config.version,
    )


class DecisionTests(unittest.TestCase):
    def test_high_matching_and_pad_scores_never_verify_without_calibration(self) -> None:
        outcome = route()
        self.assertEqual(outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertEqual(
            outcome.reason_codes, ("matching_uncalibrated", "pad_uncalibrated")
        )
        self.assertEqual(outcome.routing_profile_id, "evidence_only_v0")
        self.assertNotIn("0.99", repr(outcome))

    def test_reference_and_frame_shortfall_are_distinct_from_mismatch(self) -> None:
        outcome = route(
            reference_ready=False,
            video_summary=summary(selected=2, sampled=5),
            match=matching(count=2),
        )
        self.assertEqual(outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertIn("reference_unavailable", outcome.reason_codes)
        self.assertIn("insufficient_good_frames", outcome.reason_codes)
        self.assertNotIn("not_verified", outcome.reason_codes)

    def test_unavailable_pad_and_invalid_evidence_fail_closed(self) -> None:
        unavailable = route(pad=PadEvidence(PadState.UNAVAILABLE, 5))
        self.assertIn("pad_unavailable", unavailable.reason_codes)
        self.assertEqual(unavailable.status, VerificationStatus.NOT_EVALUABLE)
        invalid_input = route(pad=PadEvidence(PadState.INVALID_INPUT, 5))
        self.assertIn("pad_input_invalid", invalid_input.reason_codes)
        invalid = route(
            video_summary=FaceCandidateSummary(5, 0, 0, 0, 0, 6, 5),
            match=MatchingEvidence((1.0,) * 5, float("nan"), 5, "median"),
            pad=PadEvidence(PadState.UNCALIBRATED, 5, 1.1),
        )
        self.assertIn("video_evidence_invalid", invalid.reason_codes)
        self.assertIn("matching_evidence_invalid", invalid.reason_codes)
        self.assertIn("pad_evidence_invalid", invalid.reason_codes)
        self.assertEqual(invalid.status, VerificationStatus.NOT_EVALUABLE)

    def test_separate_pad_frame_count_must_match_its_own_sampling(self) -> None:
        config = load_routing_config(CONFIG)
        common = dict(
            reference_ready=True,
            video_summary=summary(selected=5, sampled=16),
            matching=matching(),
            pad=PadEvidence(PadState.UNCALIBRATED, 6, 0.9),
            profile=config.routing,
            profile_id=config.profile_id,
            profile_version=config.version,
        )
        accepted = route_experimental_decision(**common, pad_sampled_frames=6)
        self.assertEqual(accepted.reason_codes,
                         ("matching_uncalibrated", "pad_uncalibrated"))
        rejected = route_experimental_decision(**common, pad_sampled_frames=5)
        self.assertEqual(rejected.reason_codes,
                         ("matching_uncalibrated", "pad_evidence_invalid"))
        self.assertEqual(accepted.status, VerificationStatus.NOT_EVALUABLE)

    def test_config_refuses_mode_that_could_enable_automatic_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private.yaml"
            path.write_text(
                CONFIG.read_text(encoding="utf-8").replace(
                    "mode: evidence_only", "mode: automatic"
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as raised:
                load_routing_config(path)
            self.assertEqual(str(raised.exception), "routing_config_invalid")
            self.assertNotIn(str(path), str(raised.exception))
        with self.assertRaises(ValueError):
            RoutingProfile(min_selected_frames=0)


if __name__ == "__main__":
    unittest.main()
