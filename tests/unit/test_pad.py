"""PAD contract tests use synthetic frame tokens, never biometric media."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from app.contours.identity.face_geometry import FaceDetection, Point
from app.contours.identity.face_geometry import FaceMetrics
from app.contours.identity.face_candidates import FaceCandidate, FaceCandidateSummary, PreparedVideo
from app.contours.identity.pad import PadInput, PadProfile, PadState, assess_pad
from app.contours.identity.pipeline import _pad_input
from app.contours.identity.pad_config import load_pad_config
from app.contours.identity.video_decoder import SampledFrame, SampledVideo, VideoMetadata


CONFIG = Path(__file__).resolve().parents[2] / "configs/pad/pad_v0.example.yaml"


class FakePad:
    def __init__(self, score):
        self.value = score
        self.calls = 0

    def score(self, pad_input):
        self.calls += 1
        self.timestamps = tuple(frame.timestamp_seconds for frame in pad_input.video.frames)
        return self.value


FACE = FaceDetection(
    8, 8, 48, 48, 0.9,
    (Point(20, 22), Point(44, 22), Point(32, 33), Point(23, 45), Point(41, 45)),
)


def synthetic_pad_input(count, *, face_count=None):
    video = SampledVideo(
        VideoMetadata(count, 10.0, 64, 64, count / 10.0),
        tuple(SampledFrame(index, index / 10.0, "synthetic-frame") for index in range(count)),
    )
    face_count = count if face_count is None else face_count
    return PadInput(video, tuple((FACE,) if index < face_count else () for index in range(count)))


class PadTests(unittest.TestCase):
    def test_high_score_is_still_uncalibrated_and_cannot_pass_gate(self) -> None:
        adapter = FakePad(0.999)
        evidence = assess_pad(synthetic_pad_input(5), adapter, PadProfile())
        self.assertEqual(evidence.state, PadState.UNCALIBRATED)
        self.assertEqual(evidence.frame_count, 5)
        self.assertEqual(evidence.bona_fide_score, 0.999)
        self.assertFalse(evidence.is_validated_bona_fide)
        self.assertEqual(adapter.calls, 1)
        self.assertEqual(adapter.timestamps, (0.0, 0.1, 0.2, 0.3, 0.4))
        self.assertNotIn("0.999", repr(evidence))

    def test_insufficient_frames_skips_adapter(self) -> None:
        adapter = FakePad(1.0)
        evidence = assess_pad(synthetic_pad_input(4), adapter, PadProfile())
        self.assertEqual(evidence.state, PadState.INSUFFICIENT_FRAMES)
        self.assertIsNone(evidence.bona_fide_score)
        self.assertEqual(adapter.calls, 0)
        self.assertFalse(evidence.is_validated_bona_fide)

    def test_missing_or_ambiguous_face_context_skips_adapter(self) -> None:
        adapter = FakePad(1.0)
        insufficient = assess_pad(
            synthetic_pad_input(5, face_count=4), adapter, PadProfile()
        )
        self.assertEqual(insufficient.state, PadState.INSUFFICIENT_FRAMES)
        ambiguous = synthetic_pad_input(5)
        ambiguous.detections_by_frame = ((FACE, FACE),) + ambiguous.detections_by_frame[1:]
        invalid = assess_pad(ambiguous, adapter, PadProfile())
        self.assertEqual(invalid.state, PadState.INVALID_INPUT)
        self.assertEqual(adapter.calls, 0)
        self.assertNotIn("synthetic-frame", repr(invalid))

        many = synthetic_pad_input(100)
        many.detections_by_frame = many.detections_by_frame[:-1] + ((FACE, FACE),)
        self.assertEqual(assess_pad(many, adapter, PadProfile()).state,
                         PadState.INVALID_INPUT)

    def test_pad_quality_frames_are_spread_and_bounded(self) -> None:
        video = synthetic_pad_input(100).video
        metrics = FaceMetrics(100.0, 120.0, 0.0, 48, 48, 0.9)
        eligible = tuple(FaceCandidate(frame, FACE, metrics) for frame in video.frames)
        prepared = PreparedVideo((), FaceCandidateSummary(100, 0, 0, 0, 0, 100, 0),
                                 tuple((FACE,) for _ in video.frames), eligible)
        pad_input = _pad_input(video, prepared, True, 16)
        indices = tuple(frame.index for frame in pad_input.video.frames)
        self.assertEqual(len(indices), 16)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 99)
        self.assertEqual(len(set(indices)), 16)
        self.assertEqual(assess_pad(pad_input, FakePad(0.9), PadProfile()).state,
                         PadState.UNCALIBRATED)

    def test_adapter_failure_and_invalid_output_fail_closed(self) -> None:
        class BrokenPad:
            def score(self, pad_input):
                raise RuntimeError("private frame bytes")

        unavailable = assess_pad(synthetic_pad_input(5), BrokenPad(), PadProfile())
        self.assertEqual(unavailable.state, PadState.UNAVAILABLE)
        self.assertNotIn("private", repr(unavailable))
        for value in (float("nan"), float("inf"), -0.1, 1.1, True, "1.0"):
            with self.subTest(value=value):
                invalid = assess_pad(synthetic_pad_input(5), FakePad(value), PadProfile())
                self.assertEqual(invalid.state, PadState.INVALID_OUTPUT)
                self.assertIsNone(invalid.bona_fide_score)
                self.assertFalse(invalid.is_validated_bona_fide)

    def test_profile_refuses_invalid_budget_and_threshold(self) -> None:
        config = load_pad_config(CONFIG)
        self.assertEqual(config.pad.min_frames, 5)
        for changes in ({"min_frames": 0}, {"max_frames": 33}, {"min_frames": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                PadProfile(**changes)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private.yaml"
            path.write_text(
                CONFIG.read_text(encoding="utf-8").replace(
                    "bona_fide_threshold: null", "bona_fide_threshold: 0.5"
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as raised:
                load_pad_config(path)
            self.assertEqual(str(raised.exception), "pad_config_invalid")
            self.assertNotIn(str(path), str(raised.exception))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is optional")
    def test_numpy_float32_score_is_accepted_as_uncalibrated(self) -> None:
        import numpy as np

        evidence = assess_pad(synthetic_pad_input(5), FakePad(np.float32(0.8)), PadProfile())
        self.assertEqual(evidence.state, PadState.UNCALIBRATED)
        self.assertFalse(evidence.is_validated_bona_fide)


if __name__ == "__main__":
    unittest.main()
