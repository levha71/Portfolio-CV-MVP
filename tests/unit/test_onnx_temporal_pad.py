"""Synthetic temporal PAD contract and ONNX runtime tests."""

from __future__ import annotations

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.contours.identity.face_geometry import FaceDetection, Point
from app.contours.identity.frame_sampler import TemporalSamplingProfile
from app.contours.identity.onnx_pad import OnnxPadError
from app.contours.identity.onnx_temporal_pad import OnnxTemporalPad, TemporalPadModelSpec
from app.contours.identity.onnx_temporal_pad_config import load_onnx_temporal_pad_config
from app.contours.identity.pad import PadInput, PadProfile, PadState, assess_pad
from app.contours.identity.video_decoder import SampledFrame, SampledVideo, VideoMetadata


CONFIG = Path(__file__).resolve().parents[2] / "configs/models/pad_temporal_onnx_v0.example.yaml"
FACE = FaceDetection(4, 4, 8, 8, 0.9,
    (Point(6, 7), Point(10, 7), Point(8, 8), Point(6, 10), Point(10, 10)))


class FakeSession:
    def __init__(self, value=None, shape=None):
        self.value = value if value is not None else [[0.0, 2.0]]
        self.shape = shape if shape is not None else [1, 5, 3, 8, 8]
        self.feeds = []

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=self.shape, type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="output", shape=[1, 2], type="tensor(float)")]

    def run(self, names, feed):
        import numpy as np
        self.feeds.append(feed)
        return [np.asarray(self.value, dtype=np.float32)]


def synthetic_input(times=None, faces=None, indices=None, fps=10.0):
    import numpy as np
    times = times if times is not None else [0, 0.1, 0.2, 0.3, 0.4]
    count = len(times)
    indices = indices if indices is not None else list(range(count))
    frames = tuple(SampledFrame(indices[i], times[i],
        np.full((16, 16, 3), (i + 1) * 10, dtype=np.uint8)) for i in range(count))
    frame_count = max(indices) + 1
    video = SampledVideo(VideoMetadata(frame_count, fps, 16, 16, frame_count / fps), frames)
    return PadInput(video, faces if faces is not None else ((FACE,),) * count)


class TemporalPadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "synthetic.onnx"
        self.path.write_bytes(b"synthetic model marker")
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def spec(self, **changes):
        values = dict(
            model_path=self.path, expected_sha256=self.digest,
            license_review_ref="synthetic-test-only", input_size=(8, 8),
            color_order="RGB", channel_mean=(0.0, 0.0, 0.0),
            pixel_scale=1 / 255, crop_scale=1.0, output_dimensions=2,
            bona_fide_index=1, output_kind="logits", max_model_bytes=1_000_000,
            frame_count=5, min_gap_seconds=0.05, max_gap_seconds=0.5,
        )
        values.update(changes)
        return TemporalPadModelSpec(**values)

    def test_local_config_and_integrity(self):
        config = load_onnx_temporal_pad_config(
            CONFIG, model_path=self.path, expected_sha256=self.digest,
            license_review_ref="synthetic-test-only")
        self.assertEqual(config.model.frame_count, 6)
        self.assertEqual(config.model.min_gap_seconds, 0.25)
        self.assertEqual(config.model.max_gap_seconds, 0.75)
        self.assertNotIn(str(self.path), repr(config))
        with self.assertRaises(OnnxPadError) as raised:
            OnnxTemporalPad(self.spec(expected_sha256="0" * 64), session=FakeSession())
        self.assertEqual(str(raised.exception), "model_integrity_failed")
        for changes in ({"frame_count": 1}, {"min_gap_seconds": 0},
                        {"min_gap_seconds": float("nan")},
                        {"min_gap_seconds": 0.6},
                        {"max_gap_seconds": 0},
                        {"max_gap_seconds": float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.spec(**changes)

    def test_static_sampling_preflight_rejects_model_mismatch(self):
        adapter = OnnxTemporalPad(self.spec(), session=FakeSession())
        self.assertTrue(adapter.validate_sampling_profile(TemporalSamplingProfile(5, 0.1)))
        for profile in (
            TemporalSamplingProfile(6, 0.1),
            TemporalSamplingProfile(5, 0.01),
            TemporalSamplingProfile(5, 0.8),
        ):
            with self.subTest(profile=profile):
                self.assertFalse(adapter.validate_sampling_profile(profile))

    def test_layout_rejected(self):
        with self.assertRaises(OnnxPadError) as raised:
            OnnxTemporalPad(self.spec(), session=FakeSession(shape=[1, 3, 5, 8, 8]))
        self.assertEqual(str(raised.exception), "model_layout_unsupported")

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("cv2"), "CV dependencies optional")
    def test_sequence_order_and_safe_failures(self):
        session = FakeSession()
        adapter = OnnxTemporalPad(self.spec(), session=session)
        evidence = assess_pad(synthetic_input(), adapter, PadProfile())
        self.assertEqual(evidence.state, PadState.UNCALIBRATED)
        self.assertFalse(evidence.is_validated_bona_fide)
        self.assertEqual(len(session.feeds), 1)
        blob = session.feeds[0]["input"]
        self.assertEqual(blob.shape, (1, 5, 3, 8, 8))
        self.assertEqual([round(float(blob[0, i, 0, 0, 0]) * 255) for i in range(5)],
                         [10, 20, 30, 40, 50])
        bad_inputs = (
            synthetic_input(times=[0, 0.1, 0.1, 0.3, 0.4]),
            synthetic_input(times=[0, 0.1, 0.9, 1.0, 1.1],
                            indices=[0, 1, 9, 10, 11]),
            synthetic_input(times=[0, 0.01, 0.02, 0.03, 0.04], fps=100.0),
            synthetic_input(times=[0, 0.1, 0.2, 0.3, 0.49]),
            synthetic_input(indices=[0, 1, 1, 3, 4]),
            synthetic_input(faces=((FACE,), (FACE,), (), (FACE,), (FACE,))),
        )
        for bad in bad_inputs:
            with self.subTest(bad=bad.video.frames[2].index), self.assertRaises(OnnxPadError) as raised:
                adapter.score(bad)
            self.assertEqual(str(raised.exception), "pad_input_invalid")
        self.assertEqual(len(session.feeds), 1)
        invalid = OnnxTemporalPad(self.spec(), session=FakeSession(value=[[float("nan"), 0]]))
        with self.assertRaises(OnnxPadError) as raised:
            invalid.score(synthetic_input())
        self.assertEqual(str(raised.exception), "pad_output_invalid")

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("cv2"), "CV dependencies optional")
    def test_fixed_central_window_and_whole_sequence_validation(self):
        session = FakeSession()
        adapter = OnnxTemporalPad(self.spec(), session=session)
        seven = synthetic_input(times=[i / 10 for i in range(7)])
        evidence = assess_pad(seven, adapter, PadProfile())
        self.assertEqual(evidence.state, PadState.UNCALIBRATED)
        blob = session.feeds[0]["input"]
        self.assertEqual(blob.shape, (1, 5, 3, 8, 8))
        self.assertEqual([round(float(blob[0, i, 0, 0, 0]) * 255) for i in range(5)],
                         [20, 30, 40, 50, 60])
        six = synthetic_input(times=[i / 10 for i in range(6)])
        adapter.score(six)
        blob = session.feeds[1]["input"]
        self.assertEqual([round(float(blob[0, i, 0, 0, 0]) * 255) for i in range(5)],
                         [10, 20, 30, 40, 50])
        short = synthetic_input(times=[i / 10 for i in range(4)])
        with self.assertRaises(OnnxPadError) as raised:
            adapter.score(short)
        self.assertEqual(str(raised.exception), "pad_input_invalid")
        invalid_outer = synthetic_input(
            times=[i / 10 for i in range(7)],
            faces=((),) + ((FACE,),) * 6,
        )
        with self.assertRaises(OnnxPadError) as raised:
            adapter.score(invalid_outer)
        self.assertEqual(str(raised.exception), "pad_input_invalid")
        for outside in (
            synthetic_input(times=[0, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
                            indices=[0, 7, 8, 9, 10, 11, 12]),
            synthetic_input(times=[i / 100 for i in range(7)], fps=100.0),
        ):
            with self.assertRaises(OnnxPadError) as raised:
                adapter.score(outside)
            self.assertEqual(str(raised.exception), "pad_input_invalid")
        self.assertEqual(len(session.feeds), 2)

    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime")
        and importlib.util.find_spec("numpy") and importlib.util.find_spec("cv2"),
        "synthetic ONNX integration dependencies optional",
    )
    def test_real_runtime_with_synthetic_graph(self):
        import onnx
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper
        values = np.asarray([[0.0, 2.0]], dtype=np.float32)
        graph = helper.make_graph(
            [helper.make_node("Constant", [], ["output"], value=numpy_helper.from_array(values))],
            "synthetic-temporal-pad",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 5, 3, 8, 8])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 10
        onnx.save(model, self.path)
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        evidence = assess_pad(synthetic_input(),
            OnnxTemporalPad(self.spec(expected_sha256=digest)), PadProfile())
        self.assertEqual(evidence.state, PadState.UNCALIBRATED)
        self.assertGreater(evidence.bona_fide_score, 0.8)


if __name__ == "__main__":
    unittest.main()

