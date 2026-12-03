"""ONNX encoder tests use only synthetic pixels and synthetic model graphs."""

from __future__ import annotations

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.contours.identity.encoder_config import load_encoder_config
from app.contours.identity.onnx_face_encoder import (
    EncoderModelSpec,
    OnnxFaceEncoder,
    OnnxFaceEncoderError,
)
from app.contours.identity.similarity import cosine_similarity


CONFIG = Path(__file__).resolve().parents[2] / "configs/models/encoder_onnx_v0.example.yaml"


class FakeOrtSession:
    def __init__(self, output=None):
        self.output = output
        self.feed = None

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[1, 3, 8, 8], type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="embedding", shape=[1, 3], type="tensor(float)")]

    def run(self, names, feed):
        import numpy as np

        self.feed = feed
        if self.output is None:
            return [np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)]
        return [self.output]


class OnnxEncoderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "synthetic.onnx"
        self.path.write_bytes(b"synthetic model marker")
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def spec(self, **changes):
        values = {
            "model_path": self.path,
            "expected_sha256": self.digest,
            "license_review_ref": "synthetic-test-only",
            "input_size": (8, 8),
            "output_dimensions": 3,
            "color_order": "RGB",
            "channel_mean": (0.0, 0.0, 0.0),
            "pixel_scale": 1 / 255,
            "max_model_bytes": 1_000_000,
        }
        values.update(changes)
        return EncoderModelSpec(**values)

    def test_rejects_missing_or_changed_model_and_bad_provenance(self) -> None:
        with self.assertRaises(OnnxFaceEncoderError) as changed:
            OnnxFaceEncoder(self.spec(expected_sha256="0" * 64), session=FakeOrtSession())
        self.assertEqual(str(changed.exception), "model_integrity_failed")
        with self.assertRaises(OnnxFaceEncoderError) as missing:
            OnnxFaceEncoder(
                self.spec(model_path=Path(self.directory.name) / "missing.onnx"),
                session=FakeOrtSession(),
            )
        self.assertEqual(str(missing.exception), "model_unavailable")
        with self.assertRaises(OnnxFaceEncoderError) as oversized:
            OnnxFaceEncoder(self.spec(max_model_bytes=10), session=FakeOrtSession())
        self.assertEqual(str(oversized.exception), "model_unavailable")
        for changes in (
            {"license_review_ref": ""},
            {"expected_sha256": "not-a-hash"},
            {"input_size": (0, 8)},
            {"channel_mean": (0, 0)},
            {"output_dimensions": 0},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.spec(**changes)
        self.assertNotIn(str(self.path), str(changed.exception))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is optional")
    def test_preprocesses_bgr_explicitly_and_redacts_embedding_repr(self) -> None:
        import numpy as np

        session = FakeOrtSession()
        encoder = OnnxFaceEncoder(self.spec(), session=session)
        image = np.full((8, 8, 3), (10, 20, 30), dtype=np.uint8)
        vector = encoder.encode(image)
        self.assertEqual(session.feed["input"].shape, (1, 3, 8, 8))
        self.assertEqual(session.feed["input"].dtype, np.float32)
        self.assertAlmostEqual(float(session.feed["input"][0, 0, 0, 0]), 30 / 255)
        self.assertAlmostEqual(float(session.feed["input"][0, 2, 0, 0]), 10 / 255)
        self.assertEqual(len(vector), 3)
        self.assertEqual(cosine_similarity(vector, (1.0, 0.0, 0.0)), 1.0)
        self.assertEqual(repr(vector), "EmbeddingVector(dimensions=3)")
        self.assertNotIn(str(self.path), repr(encoder))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is optional")
    def test_invalid_input_output_and_backend_error_are_sanitized(self) -> None:
        import numpy as np

        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        encoder = OnnxFaceEncoder(self.spec(), session=FakeOrtSession())
        for bad in (np.zeros((7, 8, 3), dtype=np.uint8), frame.astype(np.float32)):
            with self.subTest(shape=bad.shape, dtype=str(bad.dtype)):
                with self.assertRaises(OnnxFaceEncoderError) as raised:
                    encoder.encode(bad)
                self.assertEqual(str(raised.exception), "encoder_input_invalid")
        for output in (
            np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
            np.asarray([[float("nan"), 0.0, 0.0]], dtype=np.float32),
            np.asarray([[1.0, 0.0]], dtype=np.float32),
        ):
            with self.subTest(shape=output.shape):
                with self.assertRaises(OnnxFaceEncoderError) as raised:
                    OnnxFaceEncoder(self.spec(), session=FakeOrtSession(output)).encode(frame)
                self.assertEqual(str(raised.exception), "encoder_output_invalid")

        class BrokenSession(FakeOrtSession):
            def run(self, names, feed):
                raise RuntimeError("private pixel or model path")

        with self.assertRaises(OnnxFaceEncoderError) as raised:
            OnnxFaceEncoder(self.spec(), session=BrokenSession()).encode(frame)
        self.assertEqual(str(raised.exception), "encoder_unavailable")
        self.assertNotIn("private", str(raised.exception))

    def test_unsupported_model_layout_and_versioned_config(self) -> None:
        class BadLayout(FakeOrtSession):
            def get_inputs(self):
                return [SimpleNamespace(name="input", shape=[1, 8, 8, 3], type="tensor(float)")]

        with self.assertRaises(OnnxFaceEncoderError) as raised:
            OnnxFaceEncoder(self.spec(), session=BadLayout())
        self.assertEqual(str(raised.exception), "model_layout_unsupported")
        config = load_encoder_config(
            CONFIG,
            model_path=self.path,
            expected_sha256=self.digest,
            license_review_ref="synthetic-test-only",
        )
        self.assertEqual(config.model.input_size, (112, 112))
        self.assertEqual(config.model.output_dimensions, 512)
        self.assertNotIn(str(self.path), repr(config))
        self.assertNotIn(str(self.path), CONFIG.read_text(encoding="utf-8"))

    @unittest.skipUnless(
        importlib.util.find_spec("onnx")
        and importlib.util.find_spec("onnxruntime")
        and importlib.util.find_spec("numpy"),
        "synthetic ONNX integration dependencies are optional",
    )
    def test_real_onnx_runtime_with_synthetic_pooling_graph(self) -> None:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper

        graph = helper.make_graph(
            [
                helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
                helper.make_node("Flatten", ["pooled"], ["embedding"], axis=1),
            ],
            "synthetic-encoder",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
            [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 3])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 10
        onnx.save(model, self.path)
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        encoder = OnnxFaceEncoder(self.spec(expected_sha256=digest))
        vector = encoder.encode(np.full((8, 8, 3), (10, 20, 30), dtype=np.uint8))
        self.assertAlmostEqual(vector[0], 30 / 255, places=6)
        self.assertAlmostEqual(vector[1], 20 / 255, places=6)
        self.assertAlmostEqual(vector[2], 10 / 255, places=6)


if __name__ == "__main__":
    unittest.main()
