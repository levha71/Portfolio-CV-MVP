"""V0b uses synthetic frames and a fake detector; no customer media or weights."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.contours.identity.face_candidates import (
    FacePipelineError,
    FaceSelectionProfile,
    prepare_face_candidates,
)
from app.contours.identity.face_geometry import (
    FaceDetection,
    FaceGeometryError,
    Point,
    align_face,
    measure_face,
)
from app.contours.identity.face_selection_config import load_face_selection_config
from app.contours.identity.reference_face import (
    ReferenceFaceError,
    prepare_reference_face,
)
from app.contours.identity.video_decoder import (
    SampledFrame,
    SampledVideo,
    VideoMetadata,
)


CONFIG = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "quality_profiles"
    / "face_selection_v0.example.yaml"
)


def synthetic_frame():
    import numpy as np

    grid = np.indices((64, 64)).sum(axis=0) % 2
    return np.repeat((grid * 255).astype(np.uint8)[:, :, None], 3, axis=2)


def detection(**changes):
    values = {
        "x": 8.0,
        "y": 8.0,
        "width": 48.0,
        "height": 48.0,
        "confidence": 0.9,
        "landmarks": (
            Point(20, 22), Point(44, 22), Point(32, 33),
            Point(23, 45), Point(41, 45),
        ),
    }
    values.update(changes)
    return FaceDetection(**values)


def sampled_video(times):
    frame = synthetic_frame()
    return SampledVideo(
        VideoMetadata(len(times), 10.0, 64, 64, len(times) / 10.0),
        tuple(SampledFrame(i, time, frame.copy()) for i, time in enumerate(times)),
    )


class SequenceDetector:
    def __init__(self, results):
        self.results = iter(results)

    def detect(self, pixels):
        return next(self.results)


class V0bTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import cv2
            import numpy
        except ImportError:
            self.skipTest("optional CV dependencies are not installed")

    def test_reference_requires_exactly_one_face_and_keeps_pixels_out_of_repr(self) -> None:
        frame = synthetic_frame()
        result = prepare_reference_face(
            frame, SequenceDetector([[detection()]]), FaceSelectionProfile()
        )
        self.assertIs(result.pixels, frame)
        self.assertEqual(result.metrics.detection_confidence, 0.9)
        self.assertNotIn("pixels", repr(result))
        for found, reason in (
            ([], "reference_no_face"),
            ([detection(), detection()], "reference_multiple_faces"),
            ([detection(x=40.0)], "reference_geometry_invalid"),
        ):
            with self.subTest(reason=reason), self.assertRaises(ReferenceFaceError) as raised:
                prepare_reference_face(
                    frame, SequenceDetector([found]), FaceSelectionProfile()
                )
            self.assertEqual(raised.exception.reason_code, reason)

    def test_reference_uses_same_quality_policy_as_video(self) -> None:
        frame = synthetic_frame()
        measured = measure_face(frame, detection())
        strict = FaceSelectionProfile(min_blur_variance=measured.blur_variance + 1)
        with self.assertRaises(ReferenceFaceError) as raised:
            prepare_reference_face(frame, SequenceDetector([[detection()]]), strict)
        self.assertEqual(str(raised.exception), "reference_quality_low")

    def test_reference_detector_failure_is_sanitized(self) -> None:
        class BrokenDetector:
            def detect(self, pixels):
                raise RuntimeError("private media location")

        with self.assertRaises(FacePipelineError) as raised:
            prepare_reference_face(
                synthetic_frame(), BrokenDetector(), FaceSelectionProfile()
            )
        self.assertEqual(str(raised.exception), "detector_unavailable")
        self.assertNotIn("private", str(raised.exception))

    def test_measures_geometry_and_aligns_with_caller_template(self) -> None:
        frame = synthetic_frame()
        found = detection()
        metrics = measure_face(frame, found)
        self.assertGreater(metrics.blur_variance, 0)
        self.assertAlmostEqual(metrics.absolute_roll_degrees, 0)
        aligned = align_face(frame, found, found.landmarks, (64, 64))
        self.assertEqual(aligned.shape, frame.shape)
        self.assertNotIn("pixels", repr(found))

    def test_missing_multiple_and_invalid_faces_are_counted(self) -> None:
        video = sampled_video([0.0, 0.5, 1.0, 1.5])
        invalid = detection(x=40.0)
        detector = SequenceDetector([
            [detection()], [], [detection(), detection()], [invalid]
        ])
        result = prepare_face_candidates(video, detector, FaceSelectionProfile())
        self.assertEqual(result.summary.sampled_frames, 4)
        self.assertEqual(result.summary.no_face, 1)
        self.assertEqual(result.summary.multiple_faces, 1)
        self.assertEqual(result.summary.first_multiple_faces_timestamp_seconds, 1.0)
        self.assertEqual(result.summary.invalid_geometry, 1)
        self.assertEqual(result.summary.eligible, 1)
        self.assertEqual(result.summary.selected, 1)
        self.assertFalse(result.summary.track_assessed)
        self.assertNotIn("pixels", repr(result))

    def test_selects_temporally_diverse_candidates(self) -> None:
        video = sampled_video([0.0, 0.1, 0.6, 1.2, 1.8])
        detector = SequenceDetector([[detection()] for _ in video.frames])
        profile = FaceSelectionProfile(max_selected=3, min_spacing_seconds=0.5)
        result = prepare_face_candidates(video, detector, profile)
        self.assertEqual(
            [item.frame.timestamp_seconds for item in result.selected],
            [0.0, 0.6, 1.2],
        )
        self.assertEqual(result.summary.eligible, 5)
        self.assertEqual(result.summary.selected, 3)

    def test_configured_quality_threshold_can_reject(self) -> None:
        video = sampled_video([0.0])
        detector = SequenceDetector([[detection()]])
        measured = measure_face(video.frames[0].pixels, detection())
        profile = FaceSelectionProfile(min_blur_variance=measured.blur_variance + 1)
        result = prepare_face_candidates(video, detector, profile)
        self.assertEqual(result.summary.quality_rejected, 1)
        self.assertEqual(result.summary.low_sharpness, 1)
        self.assertEqual(result.selected, ())

    def test_quality_rejection_reasons_are_counted_without_media(self) -> None:
        video = sampled_video([0.0])
        found = detection()
        measured = measure_face(video.frames[0].pixels, found)
        detector = SequenceDetector([[found]])
        profile = FaceSelectionProfile(
            min_face_edge_px=min(measured.face_width, measured.face_height) + 1,
            min_detection_confidence=min(1.0, measured.detection_confidence + 0.01),
            min_blur_variance=measured.blur_variance + 1,
        )
        summary = prepare_face_candidates(video, detector, profile).summary
        self.assertEqual(summary.quality_rejected, 1)
        self.assertEqual(summary.face_too_small, 1)
        self.assertEqual(summary.low_detector_confidence, 1)
        self.assertEqual(summary.low_sharpness, 1)

    def test_bad_geometry_and_template_fail_safely(self) -> None:
        frame = synthetic_frame()
        with self.assertRaises(FaceGeometryError) as raised:
            measure_face(frame, detection(x=40.0))
        self.assertEqual(str(raised.exception), "face_geometry_invalid")
        with self.assertRaises(FaceGeometryError):
            measure_face(frame, detection(x=16.5, width=48.0))
        with self.assertRaises(FaceGeometryError):
            align_face(frame, detection(), detection().landmarks, (0, 64))

    def test_detector_exception_is_sanitized(self) -> None:
        class BrokenDetector:
            def detect(self, pixels):
                raise RuntimeError("private media path")

        with self.assertRaises(FacePipelineError) as raised:
            prepare_face_candidates(
                sampled_video([0.0]), BrokenDetector(), FaceSelectionProfile()
            )
        self.assertEqual(str(raised.exception), "detector_unavailable")
        self.assertNotIn("private", str(raised.exception))

    def test_versioned_profile_loads(self) -> None:
        config = load_face_selection_config(CONFIG)
        self.assertEqual(config.profile_id, "face_selection_v0")
        self.assertEqual(config.selection.max_selected, 5)
        self.assertIsNone(config.selection.min_blur_variance)

    def test_invalid_profile_has_safe_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private.yaml"
            path.write_text("unexpected: value\n", encoding="utf-8")
            with self.assertRaises(ValueError) as raised:
                load_face_selection_config(path)
            self.assertEqual(str(raised.exception), "face_selection_config_invalid")
            self.assertNotIn(str(path), str(raised.exception))


if __name__ == "__main__":
    unittest.main()
