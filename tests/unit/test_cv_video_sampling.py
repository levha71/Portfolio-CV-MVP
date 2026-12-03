"""V0 video intake tests use synthetic tokens, never customer media."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from app.contours.identity.frame_sampler import (
    SamplingProfile, TemporalSamplingProfile, candidate_frame_indices,
    temporal_frame_indices,
)
from app.contours.identity.temporal_sampling_config import load_temporal_sampling_config
from app.contours.identity.video_decoder import (
    MediaDecodeError,
    VideoLimits,
    decode_sampled_video,
)


class FrameSamplerTests(unittest.TestCase):
    def test_candidates_cover_timeline_with_budget(self) -> None:
        indices = candidate_frame_indices(300, 30.0, SamplingProfile(0.5, 5))
        self.assertEqual(indices, (0, 60, 135, 210, 285))

    def test_general_sampler_does_not_materialize_unbounded_candidates(self) -> None:
        indices = candidate_frame_indices(
            1_000_000_000, 30.0, SamplingProfile(1 / 30, 16)
        )
        self.assertEqual(len(indices), 16)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 999_999_999)
        self.assertEqual(indices, tuple(sorted(set(indices))))

    def test_short_video_keeps_available_candidates(self) -> None:
        self.assertEqual(
            candidate_frame_indices(4, 10.0, SamplingProfile(0.5, 16)), (0,)
        )

    def test_hundred_candidates_cover_recording_without_duplicates(self) -> None:
        indices = candidate_frame_indices(3000, 30.0, SamplingProfile(0.5, 100))
        self.assertEqual(len(indices), 100)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 2985)
        self.assertEqual(len(set(indices)), 100)

    def test_temporal_central_window_preserves_cadence_after_general_downsampling(self) -> None:
        general = candidate_frame_indices(120, 10.0, SamplingProfile(0.5, 16))
        self.assertEqual(len(general), 16)
        self.assertGreater(max(b - a for a, b in zip(general, general[1:])), 7)
        temporal = temporal_frame_indices(120, 10.0, TemporalSamplingProfile(6, 0.5))
        self.assertEqual(temporal, (45, 50, 55, 60, 65, 70))
        self.assertEqual(
            temporal_frame_indices(20, 10.0, TemporalSamplingProfile(6, 0.5)),
            (0, 5, 10, 15),
        )
        loaded = load_temporal_sampling_config(
            Path(__file__).resolve().parents[2]
            / "configs/quality_profiles/temporal_sampling_v0.example.yaml"
        )
        self.assertEqual(loaded.sampling, TemporalSamplingProfile(6, 0.5))
        huge = temporal_frame_indices(
            1_000_000_000, 30.0, TemporalSamplingProfile(6, 0.5)
        )
        self.assertEqual(len(huge), 6)
        self.assertEqual(tuple(b - a for a, b in zip(huge, huge[1:])), (15,) * 5)
        for invalid in (0, 1, 33, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                TemporalSamplingProfile(frame_count=invalid)

    def test_invalid_metadata_and_profile_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            candidate_frame_indices(10, 0.0, SamplingProfile())
        with self.assertRaises(ValueError):
            SamplingProfile(interval_seconds=float("nan"))
        for invalid in (1, 101, 16.0, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                SamplingProfile(max_candidates=invalid)


class FakeCapture:
    def __init__(self, *, opened=True, fps=10.0, frame_count=20.0, width=640.0,
                 height=480.0, decoded_shape=None):
        self.opened = opened
        self.properties = {1: fps, 2: frame_count, 3: width, 4: height}
        self.position = 0
        self.released = False
        self.decoded_shape = decoded_shape

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return self.properties[prop]

    def set(self, prop, value):
        self.position = value
        return True

    def read(self):
        shape = self.decoded_shape or (
            int(self.properties[4]), int(self.properties[3]), 3
        )
        return True, types.SimpleNamespace(
            shape=shape, dtype="uint8", nbytes=shape[0] * shape[1] * shape[2],
            marker="synthetic-frame-" + str(self.position),
        )

    def release(self):
        self.released = True


class VideoDecoderTests(unittest.TestCase):
    def test_resource_limits_reject_bool_and_nonfinite_values(self) -> None:
        for values in (
            {"max_bytes": True}, {"max_frame_pixels": 1.5},
            {"max_duration_seconds": True},
            {"max_duration_seconds": float("nan")},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError) as raised:
                VideoLimits(**values)
            self.assertEqual(str(raised.exception), "video_limits_invalid")

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.video_path = Path(self.temp_dir.name) / "synthetic.mp4"
        self.video_path.write_bytes(b"synthetic test marker")

    def _decode_with(self, capture, profile=None):
        cv2 = types.SimpleNamespace(
            CAP_PROP_FPS=1,
            CAP_PROP_FRAME_COUNT=2,
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            CAP_PROP_POS_FRAMES=5,
            VideoCapture=lambda path: capture,
        )
        with patch.dict(sys.modules, {"cv2": cv2}):
            return decode_sampled_video(
                self.video_path, profile or SamplingProfile(0.5, 4)
            )

    def test_decodes_bounded_synthetic_frames_and_releases_capture(self) -> None:
        capture = FakeCapture()
        result = self._decode_with(capture)
        self.assertEqual([frame.index for frame in result.frames], [0, 5, 10, 15])
        self.assertEqual(result.metadata.duration_seconds, 2.0)
        self.assertTrue(capture.released)
        self.assertNotIn("synthetic-frame", repr(result))

    def test_temporal_decode_uses_central_frames_only(self) -> None:
        capture = FakeCapture(frame_count=120.0)
        video = self._decode_with(capture, TemporalSamplingProfile(6, 0.5))
        self.assertEqual([frame.index for frame in video.frames], [45, 50, 55, 60, 65, 70])
        self.assertEqual(
            [frame.timestamp_seconds for frame in video.frames],
            [4.5, 5.0, 5.5, 6.0, 6.5, 7.0],
        )
        self.assertTrue(capture.released)
        self.assertNotIn("synthetic-frame", repr(video))

    def test_temporal_decode_actual_steps_across_fps(self) -> None:
        for fps in (7.0, 15.0, 24.0):
            with self.subTest(fps=fps):
                capture = FakeCapture(fps=fps, frame_count=fps * 12)
                video = self._decode_with(capture, TemporalSamplingProfile(6, 0.5))
                self.assertEqual(len(video.frames), 6)
                gaps = tuple(
                    later.timestamp_seconds - earlier.timestamp_seconds
                    for earlier, later in zip(video.frames, video.frames[1:])
                )
                self.assertTrue(all(0.25 <= gap <= 0.75 for gap in gaps))
                self.assertTrue(capture.released)

    def test_unopened_video_fails_with_safe_error_and_releases(self) -> None:
        capture = FakeCapture(opened=False)
        with self.assertRaises(MediaDecodeError) as raised:
            self._decode_with(capture)
        self.assertEqual(str(raised.exception), "media_invalid")
        self.assertNotIn(str(self.video_path), str(raised.exception))
        self.assertTrue(capture.released)

    def test_misreported_decoded_frame_size_fails_before_accumulation(self) -> None:
        capture = FakeCapture(width=640.0, height=480.0,
                              decoded_shape=(2048, 2048, 3))
        with self.assertRaises(MediaDecodeError) as raised:
            self._decode_with(capture)
        self.assertEqual(str(raised.exception), "media_invalid")
        self.assertTrue(capture.released)
        self.assertNotIn(str(self.video_path), str(raised.exception))

    def test_invalid_fps_fails_closed(self) -> None:
        capture = FakeCapture(fps=0.0)
        with self.assertRaises(MediaDecodeError):
            self._decode_with(capture)
        self.assertTrue(capture.released)

    def test_file_size_limit_is_checked_before_opening(self) -> None:
        with self.assertRaises(MediaDecodeError):
            decode_sampled_video(
                self.video_path, SamplingProfile(), VideoLimits(max_bytes=1)
            )

    def test_nonlocal_video_paths_fail_before_opencv(self) -> None:
        for path in (Path("relative.mp4"), Path(r"\\example.invalid\share\video.mp4")):
            with self.subTest(kind="nonlocal"), self.assertRaises(MediaDecodeError) as raised:
                decode_sampled_video(path, SamplingProfile())
            self.assertEqual(str(raised.exception), "media_invalid")

    def test_video_symlink_is_rejected_before_opencv(self) -> None:
        link = Path(self.temp_dir.name) / "linked.mp4"
        try:
            link.symlink_to(self.video_path)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation is unavailable")
        with self.assertRaises(MediaDecodeError) as raised:
            decode_sampled_video(link, SamplingProfile())
        self.assertEqual(str(raised.exception), "media_invalid")

    def test_real_opencv_decodes_synthetic_video(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("optional CV dependencies are not installed")
        synthetic_path = Path(self.temp_dir.name) / "synthetic.avi"
        writer = cv2.VideoWriter(
            str(synthetic_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            10.0,
            (64, 48),
        )
        if not writer.isOpened():
            self.skipTest("local OpenCV build has no MJPG encoder")
        try:
            for shade in range(20):
                writer.write(np.full((48, 64, 3), shade, dtype=np.uint8))
        finally:
            writer.release()
        decoded = decode_sampled_video(
            synthetic_path, SamplingProfile(0.5, 4)
        )
        self.assertEqual([frame.index for frame in decoded.frames], [0, 5, 10, 15])
        self.assertTrue(all(frame.pixels.shape == (48, 64, 3) for frame in decoded.frames))
        self.assertNotIn("pixels", repr(decoded))


if __name__ == "__main__":
    unittest.main()
