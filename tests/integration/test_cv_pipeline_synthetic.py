"""Synthetic-only local CV pipeline integration; no real media or model weights."""

from __future__ import annotations

import hashlib
from dataclasses import replace
import importlib.util
import tempfile
import unittest
from pathlib import Path

from app.contours.identity.decision import VerificationStatus
from app.contours.identity.decision_config import load_routing_config
from app.contours.identity.face_geometry import FaceDetection, Point
from app.contours.identity.face_selection_config import load_face_selection_config
from app.contours.identity.matching_config import load_matching_config
from app.contours.identity.onnx_face_encoder import EncoderModelSpec, OnnxFaceEncoder
from app.contours.identity.onnx_pad import OnnxFramePad, PadModelSpec
from app.contours.identity.onnx_temporal_pad import OnnxTemporalPad
from app.contours.identity.onnx_temporal_pad_config import load_onnx_temporal_pad_config
from app.contours.identity.pad_config import load_pad_config
from app.contours.identity.pipeline import (
    ExperimentalPipelineConfig, run_experimental_pipeline, run_experimental_pipeline_timed,
    run_local_pipeline_scores,
)
from app.contours.identity.reference_image_decoder import ReferenceImageLimits
from app.contours.identity.reference_source import LocalMappedReferenceSource
from app.contours.identity.temporal_sampling_config import load_temporal_sampling_config
from app.contours.identity.sampling_config import load_sampling_config


ROOT = Path(__file__).resolve().parents[2]
LANDMARKS = (
    Point(20, 22), Point(44, 22), Point(32, 33), Point(23, 45), Point(41, 45)
)
FACE = FaceDetection(8, 8, 48, 48, 0.9, LANDMARKS)


class FakeDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, pixels):
        self.calls += 1
        return (FACE,)


class FakeEncoder:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def encode(self, aligned_face):
        self.calls += 1
        if self.fail:
            raise RuntimeError("private embedding")
        return (1.0, 0.0)


class FakePad:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail
        self.timestamps = ()

    def score(self, pad_input):
        self.calls += 1
        self.timestamps = tuple(frame.timestamp_seconds for frame in pad_input.video.frames)
        self.face_counts = tuple(len(faces) for faces in pad_input.detections_by_frame)
        if self.fail:
            raise RuntimeError("private frame")
        return 0.99


@unittest.skipUnless(
    importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
    "synthetic CV integration requires optional OpenCV and NumPy",
)
class SyntheticPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        import cv2
        import numpy as np

        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        grid = np.indices((64, 64)).sum(axis=0) % 2
        pixels = np.repeat((grid * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        ok, encoded = cv2.imencode(".png", pixels)
        self.assertTrue(ok)
        (self.root / "reference.png").write_bytes(encoded.tobytes())
        self.video_path = self.root / "synthetic.avi"
        writer = cv2.VideoWriter(
            str(self.video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64)
        )
        if not writer.isOpened():
            self.skipTest("local OpenCV build has no MJPG encoder")
        try:
            for _ in range(30):
                writer.write(pixels)
        finally:
            writer.release()
        self.source = LocalMappedReferenceSource(
            self.root, {"opaque-reference": "reference.png"}
        )
        sampling = load_sampling_config(
            ROOT / "configs/quality_profiles/frame_sampling_v0.example.yaml"
        )
        selection = load_face_selection_config(
            ROOT / "configs/quality_profiles/face_selection_v0.example.yaml"
        )
        matching = load_matching_config(ROOT / "configs/matching/median_v0.example.yaml")
        pad = load_pad_config(ROOT / "configs/pad/pad_v0.example.yaml")
        routing = load_routing_config(ROOT / "configs/routing/evidence_only_v0.example.yaml")
        self.config = ExperimentalPipelineConfig(
            sampling=sampling.sampling,
            video_limits=sampling.limits,
            reference_limits=ReferenceImageLimits(),
            face_selection=selection.selection,
            matching=matching.matching,
            pad=pad.pad,
            routing=routing.routing,
            routing_profile_id=routing.profile_id,
            routing_profile_version=routing.version,
            alignment_landmarks=LANDMARKS,
            aligned_size=(64, 64),
        )

    def run_pipeline(self, detector=None, encoder=None, pad=None, **changes):
        detector = detector or FakeDetector()
        encoder = encoder or FakeEncoder()
        pad = pad or FakePad()
        outcome = run_experimental_pipeline(
            reference_image_ref=changes.get("reference_image_ref", "opaque-reference"),
            video_path=changes.get("video_path", self.video_path),
            source=self.source,
            detector=detector,
            encoder=encoder,
            pad_adapter=pad,
            config=self.config,
        )
        return outcome, detector, encoder, pad

    def run_timed(self, **changes):
        ticks = iter(i / 1000 for i in range(1, 100))
        return run_experimental_pipeline_timed(
            reference_image_ref=changes.get("reference_image_ref", "opaque-reference"),
            video_path=changes.get("video_path", self.video_path),
            source=self.source,
            detector=changes.get("detector", FakeDetector()),
            encoder=changes.get("encoder", FakeEncoder()),
            pad_adapter=changes.get("pad", FakePad()),
            config=self.config,
            _clock=lambda: next(ticks),
        )

    def test_timed_full_flow_contains_only_fixed_stage_durations(self) -> None:
        result = self.run_timed()
        self.assertEqual(result.outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertEqual(
            tuple(name for name, _ in result.stages_ms),
            ("reference", "video_decode", "face_candidates", "pad", "matching", "routing"),
        )
        for _, duration in result.stages_ms:
            self.assertAlmostEqual(duration, 1.0)
        self.assertAlmostEqual(result.total_ms, 13.0)
        self.assertNotIn(str(self.root), repr(result))
        self.assertNotIn("opaque-reference", repr(result))

    def test_timed_separate_pad_sampling_records_new_stages(self) -> None:
        temporal = load_temporal_sampling_config(
            ROOT / "configs/quality_profiles/temporal_sampling_v0.example.yaml"
        )
        self.config = replace(self.config, pad_sampling=temporal.sampling)
        result = self.run_timed()
        self.assertEqual(result.outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertEqual(tuple(name for name, _ in result.stages_ms), (
            "reference", "video_decode", "face_candidates", "pad_video_decode",
            "pad_face_candidates", "pad", "matching", "routing",
        ))
        self.assertNotIn(str(self.root), repr(result))

    def test_timed_failure_records_only_reached_stages(self) -> None:
        missing = self.run_timed(reference_image_ref="unknown-reference")
        self.assertEqual(missing.outcome.reason_codes, ("reference_unavailable",))
        self.assertEqual(tuple(name for name, _ in missing.stages_ms), ("reference",))
        self.assertAlmostEqual(missing.total_ms, 3.0)

        failed = self.run_timed(encoder=FakeEncoder(fail=True))
        self.assertEqual(failed.outcome.reason_codes, ("encoder_unavailable",))
        self.assertEqual(
            tuple(name for name, _ in failed.stages_ms),
            ("reference", "video_decode", "face_candidates", "pad", "matching"),
        )
        self.assertNotIn("private embedding", repr(failed))

    def test_full_synthetic_flow_keeps_calibration_gates_closed(self) -> None:
        outcome, detector, encoder, pad = self.run_pipeline()
        self.assertEqual(outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertEqual(
            outcome.reason_codes, ("matching_uncalibrated", "pad_uncalibrated")
        )
        self.assertEqual(detector.calls, 7)
        self.assertEqual(encoder.calls, 6)
        self.assertEqual(pad.calls, 1)
        self.assertEqual(pad.timestamps, (0.0, 0.5, 1.0, 1.5, 2.0, 2.5))
        self.assertEqual(pad.face_counts, (1, 1, 1, 1, 1, 1))
        self.assertNotIn(str(self.root), repr(outcome))
        self.assertNotIn("0.99", repr(outcome))

    def test_operator_pad_uses_quality_eligible_frames_and_keeps_multi_face_gate(self) -> None:
        class FirstVideoFrameMissing(FakeDetector):
            def detect(self, pixels):
                self.calls += 1
                return () if self.calls == 2 else (FACE,)

        class FirstVideoFrameAmbiguous(FakeDetector):
            def detect(self, pixels):
                self.calls += 1
                return (FACE, FACE) if self.calls == 2 else (FACE,)

        self.config = replace(self.config, pad_use_quality_frames=True)
        _, _, _, pad = self.run_pipeline()
        self.assertEqual(pad.timestamps, (0.0, 0.5, 1.0, 1.5, 2.0, 2.5))
        self.assertEqual(pad.calls, 1)

        _, _, _, pad = self.run_pipeline(detector=FirstVideoFrameMissing())
        self.assertEqual(pad.calls, 1)
        self.assertEqual(pad.timestamps, (0.5, 1.0, 1.5, 2.0, 2.5))
        self.assertEqual(pad.face_counts, (1, 1, 1, 1, 1))

        outcome, _, _, pad = self.run_pipeline(detector=FirstVideoFrameAmbiguous())
        self.assertEqual(pad.calls, 0)
        self.assertIn("pad_input_invalid", outcome.reason_codes)

    def test_local_score_capture_keeps_scalar_evidence_and_missing_as_none(self) -> None:
        args = dict(
            reference_image_ref="opaque-reference", video_path=self.video_path,
            source=self.source, detector=FakeDetector(), encoder=FakeEncoder(),
            pad_adapter=FakePad(), config=self.config,
        )
        result = run_local_pipeline_scores(**args)
        self.assertEqual(result.outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertAlmostEqual(result.matching_score, 1.0)
        self.assertAlmostEqual(result.pad_score, 0.99)
        self.assertNotIn("0.99", repr(result))
        self.assertNotIn(str(self.root), repr(result))

        missing = run_local_pipeline_scores(**(args | {"reference_image_ref": "missing"}))
        self.assertIsNone(missing.matching_score)
        self.assertIsNone(missing.pad_score)
        failed_match = run_local_pipeline_scores(**(args | {"encoder": FakeEncoder(fail=True)}))
        self.assertIsNone(failed_match.matching_score)
        self.assertAlmostEqual(failed_match.pad_score, 0.99)
        failed_pad = run_local_pipeline_scores(**(args | {"pad_adapter": FakePad(fail=True)}))
        self.assertAlmostEqual(failed_pad.matching_score, 1.0)
        self.assertIsNone(failed_pad.pad_score)

    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
        "synthetic ONNX integration dependencies are optional",
    )
    def test_full_flow_with_local_synthetic_onnx_encoder(self) -> None:
        import onnx
        from onnx import TensorProto, helper

        graph = helper.make_graph(
            [
                helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
                helper.make_node("Flatten", ["pooled"], ["embedding"], axis=1),
            ],
            "synthetic-pipeline-encoder",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])],
            [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 3])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 10
        model_path = self.root / "synthetic-encoder.onnx"
        onnx.save(model, model_path)
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        encoder = OnnxFaceEncoder(EncoderModelSpec(
            model_path=model_path,
            expected_sha256=digest,
            license_review_ref="synthetic-test-only",
            input_size=(64, 64),
            output_dimensions=3,
            color_order="RGB",
            channel_mean=(0.0, 0.0, 0.0),
            pixel_scale=1 / 255,
            max_model_bytes=1_000_000,
        ))
        outcome, detector, _, pad = self.run_pipeline(encoder=encoder)
        self.assertEqual(outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertEqual(
            outcome.reason_codes, ("matching_uncalibrated", "pad_uncalibrated")
        )
        self.assertEqual(detector.calls, 7)
        self.assertEqual(pad.calls, 1)
        self.assertNotIn(str(model_path), repr(outcome))

    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
        "synthetic ONNX integration dependencies are optional",
    )
    def test_full_flow_with_local_synthetic_onnx_pad(self) -> None:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        values = np.asarray([[0.0, 2.0]], dtype=np.float32)
        graph = helper.make_graph(
            [helper.make_node("Constant", [], ["output"], value=numpy_helper.from_array(values))],
            "synthetic-pipeline-pad",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 10
        model_path = self.root / "synthetic-pad.onnx"
        onnx.save(model, model_path)
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        pad = OnnxFramePad(PadModelSpec(
            model_path=model_path,
            expected_sha256=digest,
            license_review_ref="synthetic-test-only",
            input_size=(8, 8),
            color_order="RGB",
            channel_mean=(0.0, 0.0, 0.0),
            pixel_scale=1 / 255,
            crop_scale=1.0,
            output_dimensions=2,
            bona_fide_index=1,
            output_kind="logits",
            max_model_bytes=1_000_000,
        ))
        outcome, detector, encoder, _ = self.run_pipeline(pad=pad)
        self.assertEqual(outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertEqual(
            outcome.reason_codes, ("matching_uncalibrated", "pad_uncalibrated")
        )
        self.assertEqual(detector.calls, 7)
        self.assertEqual(encoder.calls, 6)
        self.assertNotIn(str(model_path), repr(outcome))

    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
        "synthetic ONNX integration dependencies are optional",
    )
    def test_full_flow_with_local_synthetic_temporal_pad_window(self) -> None:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        values = np.asarray([[0.0, 2.0]], dtype=np.float32)
        for frame_count, expected_reasons in (
            (6, ("matching_uncalibrated", "pad_uncalibrated")),
            (5, ("matching_uncalibrated", "pad_uncalibrated")),
            (7, ("matching_uncalibrated", "pad_unavailable")),
        ):
            with self.subTest(frame_count=frame_count):
                graph = helper.make_graph(
                    [helper.make_node("Constant", [], ["output"],
                                      value=numpy_helper.from_array(values))],
                    "synthetic-pipeline-temporal-pad",
                    [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                                   [1, frame_count, 3, 80, 80])],
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
                )
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
                model.ir_version = 10
                model_path = self.root / f"synthetic-temporal-{frame_count}.onnx"
                onnx.save(model, model_path)
                digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
                loaded = load_onnx_temporal_pad_config(
                    ROOT / "configs/models/pad_temporal_onnx_v0.example.yaml",
                    model_path=model_path,
                    expected_sha256=digest,
                    license_review_ref="synthetic-test-only",
                )
                spec = replace(loaded.model, frame_count=frame_count)
                outcome, detector, encoder, _ = self.run_pipeline(
                    pad=OnnxTemporalPad(spec)
                )
                self.assertEqual(outcome.status, VerificationStatus.NOT_EVALUABLE)
                self.assertEqual(outcome.reason_codes, expected_reasons)
                self.assertEqual(detector.calls, 7)
                self.assertEqual(encoder.calls, 6)
                self.assertNotIn(str(model_path), repr(outcome))
                if frame_count == 6:
                    original_config = self.config
                    self.config = replace(
                        self.config,
                        sampling=replace(self.config.sampling, interval_seconds=0.2),
                    )
                    try:
                        dense_outcome, _, _, _ = self.run_pipeline(pad=OnnxTemporalPad(spec))
                    finally:
                        self.config = original_config
                    self.assertEqual(dense_outcome.status, VerificationStatus.NOT_EVALUABLE)
                    self.assertIn("pad_unavailable", dense_outcome.reason_codes)
                    self.assertNotIn(str(model_path), repr(dense_outcome))

    def test_long_synthetic_video_uses_separate_temporal_pad_window(self) -> None:
        import cv2
        import numpy as np
        from types import SimpleNamespace

        long_video = self.root / "synthetic-long.avi"
        grid = np.indices((64, 64)).sum(axis=0) % 2
        pixels = np.repeat((grid * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        writer = cv2.VideoWriter(
            str(long_video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64)
        )
        if not writer.isOpened():
            self.skipTest("local OpenCV build has no MJPG encoder")
        try:
            for _ in range(120):
                writer.write(pixels)
        finally:
            writer.release()

        model_path = self.root / "synthetic-temporal-marker.onnx"
        model_path.write_bytes(b"synthetic test marker")
        loaded = load_onnx_temporal_pad_config(
            ROOT / "configs/models/pad_temporal_onnx_v0.example.yaml",
            model_path=model_path,
            expected_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
            license_review_ref="synthetic-test-only",
        )

        class FakeTemporalSession:
            def __init__(self):
                self.feeds = []

            def get_inputs(self):
                return [SimpleNamespace(name="input", shape=[1, 6, 3, 80, 80],
                                        type="tensor(float)")]

            def get_outputs(self):
                return [SimpleNamespace(name="output", shape=[1, 2],
                                        type="tensor(float)")]

            def run(self, names, feed):
                self.feeds.append(feed)
                return [np.asarray([[0.0, 2.0]], dtype=np.float32)]

        session = FakeTemporalSession()
        adapter = OnnxTemporalPad(loaded.model, session=session)
        without_pad_sampling, _, _, _ = self.run_pipeline(
            pad=adapter, video_path=long_video
        )
        self.assertIn("pad_unavailable", without_pad_sampling.reason_codes)
        self.assertEqual(len(session.feeds), 0)

        class RecordingPad:
            def __init__(self, delegate):
                self.delegate = delegate
                self.indices = ()

            def score(self, pad_input):
                self.indices = tuple(frame.index for frame in pad_input.video.frames)
                return self.delegate.score(pad_input)

        temporal_config = load_temporal_sampling_config(
            ROOT / "configs/quality_profiles/temporal_sampling_v0.example.yaml"
        )
        base_config = self.config
        for incompatible in (
            replace(base_config, pad_sampling=replace(temporal_config.sampling, frame_count=5)),
            replace(base_config, pad_sampling=replace(temporal_config.sampling, interval_seconds=0.1)),
            replace(base_config, pad_sampling=temporal_config.sampling,
                    pad=replace(base_config.pad, min_frames=7)),
        ):
            with self.subTest(incompatible=incompatible.pad_sampling):
                self.config = incompatible
                refused, preflight_detector, preflight_encoder, _ = self.run_pipeline(
                    pad=adapter, video_path=self.root / "missing.avi",
                    reference_image_ref="unknown-reference",
                )
                self.assertEqual(refused.reason_codes, ("pad_config_incompatible",))
                self.assertEqual((preflight_detector.calls, preflight_encoder.calls), (0, 0))
                self.assertEqual(len(session.feeds), 0)
                self.assertNotIn(str(model_path), repr(refused))
        self.config = replace(base_config, pad_sampling=temporal_config.sampling)
        recording_pad = RecordingPad(adapter)
        outcome, detector, encoder, _ = self.run_pipeline(
            pad=recording_pad, video_path=long_video
        )
        self.assertEqual(outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertEqual(outcome.reason_codes,
                         ("matching_uncalibrated", "pad_uncalibrated"))
        self.assertEqual(recording_pad.indices, (45, 50, 55, 60, 65, 70))
        self.assertEqual(detector.calls, 23)
        self.assertEqual(encoder.calls, 6)
        self.assertEqual(len(session.feeds), 1)
        self.assertEqual(session.feeds[0]["input"].shape, (1, 6, 3, 80, 80))
        self.assertNotIn(str(long_video), repr(outcome))
        self.assertNotIn(str(model_path), repr(outcome))

        short_video = self.root / "synthetic-short.avi"
        short_writer = cv2.VideoWriter(
            str(short_video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64)
        )
        self.assertTrue(short_writer.isOpened())
        try:
            for _ in range(20):
                short_writer.write(pixels)
        finally:
            short_writer.release()
        short_outcome, _, _, _ = self.run_pipeline(
            pad=recording_pad, video_path=short_video
        )
        self.assertEqual(short_outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertIn("pad_insufficient_frames", short_outcome.reason_codes)
        self.assertEqual(len(session.feeds), 1)
        self.assertNotIn(str(short_video), repr(short_outcome))

    def test_pad_preflight_exception_is_fixed_and_media_is_not_read(self) -> None:
        temporal = load_temporal_sampling_config(
            ROOT / "configs/quality_profiles/temporal_sampling_v0.example.yaml"
        )
        self.config = replace(self.config, pad_sampling=temporal.sampling)

        class FailingPreflightPad:
            def validate_sampling_profile(self, profile):
                raise RuntimeError("private model path and frames")

            def score(self, pad_input):
                raise AssertionError("PAD inference must not run")

        outcome, detector, encoder, _ = self.run_pipeline(
            pad=FailingPreflightPad(),
            reference_image_ref="unknown-reference",
            video_path=self.root / "missing.avi",
        )
        self.assertEqual(outcome.reason_codes, ("pad_config_incompatible",))
        self.assertEqual((detector.calls, encoder.calls), (0, 0))
        self.assertNotIn("private", repr(outcome))
        self.assertNotIn(str(self.root), repr(outcome))

    def test_missing_reference_stops_before_video_or_models(self) -> None:
        outcome, detector, encoder, pad = self.run_pipeline(
            reference_image_ref="unknown-reference"
        )
        self.assertEqual(outcome.reason_codes, ("reference_unavailable",))
        self.assertEqual((detector.calls, encoder.calls, pad.calls), (0, 0, 0))

    def test_missing_video_stops_before_matching_and_pad(self) -> None:
        outcome, detector, encoder, pad = self.run_pipeline(
            video_path=self.root / "missing.avi"
        )
        self.assertEqual(outcome.reason_codes, ("media_invalid",))
        self.assertEqual((detector.calls, encoder.calls, pad.calls), (1, 0, 0))

    def test_no_video_faces_skips_encoder_and_reports_quality_shortfall(self) -> None:
        class VideoEmptyDetector(FakeDetector):
            def detect(self, pixels):
                self.calls += 1
                return (FACE,) if self.calls == 1 else ()

        outcome, detector, encoder, pad = self.run_pipeline(detector=VideoEmptyDetector())
        self.assertEqual(outcome.status, VerificationStatus.NOT_EVALUABLE)
        self.assertIn("insufficient_good_frames", outcome.reason_codes)
        self.assertIn("matching_unavailable", outcome.reason_codes)
        self.assertEqual(detector.calls, 7)
        self.assertEqual(encoder.calls, 0)
        self.assertEqual(pad.calls, 0)
        self.assertIn("pad_insufficient_frames", outcome.reason_codes)

    def test_encoder_and_pad_failures_have_only_safe_reasons(self) -> None:
        unavailable_pad, _, _, _ = self.run_pipeline(pad=FakePad(fail=True))
        self.assertEqual(unavailable_pad.status, VerificationStatus.NOT_EVALUABLE)
        self.assertIn("pad_unavailable", unavailable_pad.reason_codes)
        failed_encoder, _, _, _ = self.run_pipeline(encoder=FakeEncoder(fail=True))
        self.assertEqual(failed_encoder.reason_codes, ("encoder_unavailable",))
        self.assertNotIn("private", repr(failed_encoder))


if __name__ == "__main__":
    unittest.main()
