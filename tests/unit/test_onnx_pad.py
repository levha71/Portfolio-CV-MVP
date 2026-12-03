"""ONNX PAD tests use synthetic face boxes, pixels and model graphs only."""

from __future__ import annotations

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.contours.identity.face_geometry import FaceDetection, Point
from app.contours.identity.onnx_pad import OnnxFramePad, OnnxPadError, PadModelSpec
from app.contours.identity.onnx_pad_config import load_onnx_pad_config
from app.contours.identity.pad import PadInput, PadProfile, PadState, assess_pad
from app.contours.identity.video_decoder import SampledFrame, SampledVideo, VideoMetadata


CONFIG = Path(__file__).resolve().parents[2] / "configs/models/pad_onnx_v0.example.yaml"
FACE = FaceDetection(
    4, 4, 8, 8, 0.9,
    (Point(6, 7), Point(10, 7), Point(8, 8), Point(6, 10), Point(10, 10)),
)


class FakeSession:
    def __init__(self, outputs=None):
        self.outputs = iter(outputs) if outputs is not None else None
        self.feeds = []

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[1, 3, 8, 8], type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="output", shape=[1, 2], type="tensor(float)")]

    def run(self, names, feed):
        import numpy as np

        self.feeds.append(feed)
        value = next(self.outputs) if self.outputs is not None else [[0.0, 2.0]]
        return [np.asarray(value, dtype=np.float32)]


def synthetic_input(count=5, face=FACE):
    import numpy as np

    pixels = np.full((16, 16, 3), (10, 20, 30), dtype=np.uint8)
    video = SampledVideo(
        VideoMetadata(count, 10.0, 16, 16, count / 10.0),
        tuple(SampledFrame(i, i / 10.0, pixels.copy()) for i in range(count)),
    )
    return PadInput(video, ((face,),) * count)


class OnnxPadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "synthetic-pad.onnx"
        self.path.write_bytes(b"synthetic pad model marker")
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def spec(self, **changes):
        values = {
            "model_path": self.path,
            "expected_sha256": self.digest,
            "license_review_ref": "synthetic-test-only",
            "input_size": (8, 8),
            "color_order": "RGB",
            "channel_mean": (0.0, 0.0, 0.0),
            "pixel_scale": 1 / 255,
            "crop_scale": 1.0,
            "output_dimensions": 2,
            "bona_fide_index": 1,
            "output_kind": "logits",
            "max_model_bytes": 1_000_000,
        }
        values.update(changes)
        return PadModelSpec(**values)

    def test_rejects_missing_changed_or_oversized_model(self) -> None:
        for changes, reason in (
            ({"expected_sha256": "0" * 64}, "model_integrity_failed"),
            ({"model_path": Path(self.directory.name) / "missing.onnx"}, "model_unavailable"),
            ({"max_model_bytes": 10}, "model_unavailable"),
        ):
            with self.subTest(reason=reason), self.assertRaises(OnnxPadError) as raised:
                OnnxFramePad(self.spec(**changes), session=FakeSession())
            self.assertEqual(str(raised.exception), reason)
            self.assertNotIn(str(self.path), str(raised.exception))
        for changes in (
            {"license_review_ref": ""}, {"bona_fide_index": 2},
            {"crop_scale": 0.5}, {"input_size": (0, 8)},
            {"crop_policy": "unknown"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.spec(**changes)

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("cv2"), "CV dependencies optional")
    def test_scores_face_crops_with_median_and_explicit_channel_order(self) -> None:
        import numpy as np

        session = FakeSession([
            [[0.0, 2.0]], [[0.0, 2.0]], [[2.0, 0.0]],
            [[0.0, 2.0]], [[0.0, 2.0]],
        ])
        adapter = OnnxFramePad(self.spec(), session=session)
        score = adapter.score(synthetic_input())
        self.assertAlmostEqual(score, 1 / (1 + np.exp(-2)), places=6)
        self.assertEqual(len(session.feeds), 5)
        blob = session.feeds[0]["input"]
        self.assertEqual(blob.shape, (1, 3, 8, 8))
        self.assertAlmostEqual(float(blob[0, 0, 0, 0]), 30 / 255)
        self.assertAlmostEqual(float(blob[0, 2, 0, 0]), 10 / 255)
        self.assertNotIn(str(self.path), repr(adapter))

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("cv2"), "CV dependencies optional")
    def test_minivision_crop_shifts_at_frame_edge_and_keeps_bgr_scale(self) -> None:
        import cv2
        import numpy as np

        pixels = np.arange(12 * 12 * 3, dtype=np.uint8).reshape(12, 12, 3)
        face = FaceDetection(0, 0, 4, 4, 0.9, FACE.landmarks)
        adapter = OnnxFramePad(self.spec(
            crop_policy="minivision_shift", crop_scale=2.7,
            color_order="BGR", pixel_scale=1.0,
        ), session=FakeSession())
        actual = adapter._blob(pixels, face)
        expected = cv2.resize(pixels[:11, :11], (8, 8)).astype(np.float32)
        expected = np.ascontiguousarray(expected.transpose(2, 0, 1)[None])
        np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("cv2"), "CV dependencies optional")
    def test_invalid_face_and_model_output_fail_safely(self) -> None:
        import numpy as np

        bad_face = FaceDetection(14, 4, 8, 8, 0.9, FACE.landmarks)
        adapter = OnnxFramePad(self.spec(), session=FakeSession())
        with self.assertRaises(OnnxPadError) as invalid_input:
            adapter.score(synthetic_input(face=bad_face))
        self.assertEqual(str(invalid_input.exception), "pad_input_invalid")
        for value in (
            [[float("nan"), 0.0]], [[0.0, 0.0, 0.0]],
        ):
            with self.subTest(value=value), self.assertRaises(OnnxPadError) as raised:
                OnnxFramePad(self.spec(), session=FakeSession([value])).score(synthetic_input())
            self.assertEqual(str(raised.exception), "pad_output_invalid")
        probability = OnnxFramePad(
            self.spec(output_kind="probabilities"), session=FakeSession([[[0.1, 0.9]]] * 5)
        )
        self.assertAlmostEqual(probability.score(synthetic_input()), 0.9, places=6)
        invalid_probability = OnnxFramePad(
            self.spec(output_kind="probabilities"), session=FakeSession([[[0.1, 0.1]]])
        )
        with self.assertRaises(OnnxPadError) as raised:
            invalid_probability.score(synthetic_input())
        self.assertEqual(str(raised.exception), "pad_output_invalid")

    def test_profile_is_local_and_layout_is_checked(self) -> None:
        class BadLayout(FakeSession):
            def get_outputs(self):
                return [SimpleNamespace(name="output", shape=[1, 3], type="tensor(float)")]

        with self.assertRaises(OnnxPadError) as raised:
            OnnxFramePad(self.spec(), session=BadLayout())
        self.assertEqual(str(raised.exception), "model_layout_unsupported")
        config = load_onnx_pad_config(
            CONFIG, model_path=self.path, expected_sha256=self.digest,
            license_review_ref="synthetic-test-only",
        )
        self.assertEqual(config.model.input_size, (80, 80))
        self.assertEqual(config.model.output_kind, "logits")
        self.assertNotIn(str(self.path), repr(config))
        self.assertNotIn(str(self.path), CONFIG.read_text(encoding="utf-8"))

    @unittest.skipUnless(
        importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime")
        and importlib.util.find_spec("numpy") and importlib.util.find_spec("cv2"),
        "synthetic ONNX integration dependencies optional",
    )
    def test_real_onnx_runtime_with_synthetic_constant_graph(self) -> None:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        import numpy as np

        values = np.asarray([[0.0, 2.0]], dtype=np.float32)
        graph = helper.make_graph(
            [helper.make_node("Constant", [], ["output"], value=numpy_helper.from_array(values))],
            "synthetic-pad",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 10
        onnx.save(model, self.path)
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        adapter = OnnxFramePad(self.spec(expected_sha256=digest))
        evidence = assess_pad(synthetic_input(), adapter, PadProfile())
        self.assertEqual(evidence.state, PadState.UNCALIBRATED)
        self.assertGreater(evidence.bona_fide_score, 0.8)
        self.assertFalse(evidence.is_validated_bona_fide)


if __name__ == "__main__":
    unittest.main()
