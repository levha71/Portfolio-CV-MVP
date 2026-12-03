"""SCRFD ONNX adapter tests use synthetic tensors and dummy local model bytes."""

from __future__ import annotations

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.contours.identity.scrfd_config import load_scrfd_config
from app.contours.identity.scrfd_adapter import (
    ScrfdAdapterError,
    ScrfdFaceDetector,
    ScrfdModelSpec,
)


class FakeOrtSession:
    def __init__(self, input_size=(64, 64), detections=()):
        import numpy as np

        self.input_size = input_size
        self.last_feed = None
        self.outputs = []
        for stride in (8, 16, 32):
            count = (input_size[1] // stride) * (input_size[0] // stride) * 2
            self.outputs.append(np.zeros((count, 1), dtype=np.float32))
        for stride in (8, 16, 32):
            count = (input_size[1] // stride) * (input_size[0] // stride) * 2
            self.outputs.append(np.zeros((count, 4), dtype=np.float32))
        for stride in (8, 16, 32):
            count = (input_size[1] // stride) * (input_size[0] // stride) * 2
            self.outputs.append(np.zeros((count, 10), dtype=np.float32))
        offsets = [-0.5, -0.5, 0.5, -0.5, 0, 0, -0.4, 0.5, 0.4, 0.5]
        for x, y, anchor in detections:
            index = ((y // 8) * (input_size[0] // 8) + x // 8) * 2 + anchor
            self.outputs[0][index, 0] = 0.9
            self.outputs[3][index] = [1, 1, 1, 1]
            self.outputs[6][index] = offsets

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[1, 3, self.input_size[1], self.input_size[0]])]

    def get_outputs(self):
        return [SimpleNamespace(name=f"output_{i}") for i in range(9)]

    def run(self, names, feed):
        self.last_feed = feed
        return self.outputs


class ScrfdAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.model_path = Path(self.temp_dir.name) / "dummy.onnx"
        self.model_path.write_bytes(b"synthetic model marker, not real weights")
        self.digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()

    def spec(self, **changes):
        values = {
            "model_path": self.model_path,
            "expected_sha256": self.digest,
            "license_review_ref": "synthetic-test-only",
            "input_size": (64, 64),
            "detection_threshold": 0.5,
            "nms_threshold": 0.4,
            "max_pre_nms_candidates": 5000,
        }
        values.update(changes)
        return ScrfdModelSpec(**values)

    def test_loads_versioned_profile_without_model_location_in_git(self) -> None:
        profile = Path(__file__).resolve().parents[2] / "configs/models/scrfd_v0.example.yaml"
        loaded = load_scrfd_config(
            profile,
            model_path=self.model_path,
            expected_sha256=self.digest,
            license_review_ref="synthetic-test-only",
        )
        self.assertEqual((loaded.profile_id, loaded.version), ("scrfd_v0", "0.1.0"))
        self.assertEqual(loaded.model.input_size, (640, 640))
        self.assertEqual(loaded.model.detection_threshold, 0.5)
        self.assertNotIn(str(self.model_path), repr(loaded))
        self.assertNotIn(str(self.model_path), profile.read_text(encoding="utf-8"))

    def test_rejects_invalid_profile_without_exposing_path(self) -> None:
        bad_profile = Path(self.temp_dir.name) / "private-profile.yaml"
        bad_profile.write_text("profile_id: scrfd_v0\n", encoding="utf-8")
        with self.assertRaises(ValueError) as raised:
            load_scrfd_config(
                bad_profile,
                model_path=self.model_path,
                expected_sha256=self.digest,
                license_review_ref="synthetic-test-only",
            )
        self.assertEqual(str(raised.exception), "scrfd_config_invalid")
        self.assertNotIn(str(bad_profile), str(raised.exception))

    def test_rejects_missing_or_changed_local_model(self) -> None:
        with self.assertRaises(ScrfdAdapterError) as changed:
            ScrfdFaceDetector(
                self.spec(expected_sha256="0" * 64), session=FakeOrtSession()
            )
        self.assertEqual(str(changed.exception), "model_integrity_failed")
        with self.assertRaises(ScrfdAdapterError) as missing:
            ScrfdFaceDetector(
                self.spec(model_path=Path(self.temp_dir.name) / "missing.onnx"),
                session=FakeOrtSession(),
            )
        self.assertEqual(str(missing.exception), "model_unavailable")
        self.assertNotIn(str(self.model_path), str(changed.exception))

    def test_model_size_limit_blocks_hash_and_runtime_load(self) -> None:
        with self.assertRaises(ScrfdAdapterError) as raised:
            ScrfdFaceDetector(self.spec(max_model_bytes=1), session=FakeOrtSession())
        self.assertEqual(str(raised.exception), "model_unavailable")
        with self.assertRaises(ValueError):
            self.spec(max_model_bytes=True)

    def test_requires_explicit_license_review_reference_and_valid_config(self) -> None:
        for changes in (
            {"license_review_ref": ""},
            {"expected_sha256": "not-a-digest"},
            {"input_size": (63, 64)},
            {"input_size": (2080, 64)},
            {"detection_threshold": float("nan")},
            {"max_pre_nms_candidates": 100_001},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.spec(**changes)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is optional")
    def test_maps_all_faces_and_landmarks_with_nms(self) -> None:
        import numpy as np

        session = FakeOrtSession(detections=((16, 16, 0), (16, 16, 1), (48, 16, 0)))
        adapter = ScrfdFaceDetector(self.spec(), session=session)
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        faces = adapter.detect(frame)
        self.assertEqual(len(faces), 2)
        self.assertEqual((faces[0].x, faces[0].width), (8, 16))
        self.assertEqual(len(faces[1].landmarks), 5)
        self.assertEqual(session.last_feed["input"].shape, (1, 3, 64, 64))
        self.assertNotIn("dummy.onnx", repr(adapter))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is optional")
    def test_empty_detection_and_bad_output(self) -> None:
        import numpy as np

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        empty = ScrfdFaceDetector(self.spec(), session=FakeOrtSession())
        self.assertEqual(empty.detect(frame), ())
        broken_session = FakeOrtSession(detections=((16, 16, 0),))
        broken_session.outputs[6] = np.zeros((1, 10), dtype=np.float32)
        malformed = ScrfdFaceDetector(self.spec(), session=broken_session)
        with self.assertRaises(ScrfdAdapterError) as raised:
            malformed.detect(frame)
        self.assertEqual(str(raised.exception), "detector_output_invalid")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is optional")
    def test_invalid_frame_and_session_error_are_sanitized(self) -> None:
        import numpy as np

        class BrokenSession(FakeOrtSession):
            def run(self, names, feed):
                raise RuntimeError("private frame data")

        adapter = ScrfdFaceDetector(self.spec(), session=BrokenSession())
        for frame in (
            np.zeros((64, 64), dtype=np.uint8),
            np.zeros((64, 64, 3), dtype=np.float32),
            np.zeros((64, 64, 3), dtype=np.uint8),
        ):
            with self.assertRaises(ScrfdAdapterError) as raised:
                adapter.detect(frame)
            self.assertEqual(str(raised.exception), "detector_output_invalid")
            self.assertNotIn("private", str(raised.exception))

    def test_rejects_unsupported_layout(self) -> None:
        class UnsupportedSession(FakeOrtSession):
            def get_outputs(self):
                return super().get_outputs()[:6]

        with self.assertRaises(ScrfdAdapterError) as raised:
            ScrfdFaceDetector(self.spec(), session=UnsupportedSession())
        self.assertEqual(str(raised.exception), "model_layout_unsupported")

    @unittest.skipUnless(
        importlib.util.find_spec("onnx")
        and importlib.util.find_spec("onnxruntime")
        and importlib.util.find_spec("numpy"),
        "synthetic ONNX integration dependencies are optional",
    )
    def test_real_onnx_runtime_with_synthetic_constant_graph(self) -> None:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        arrays = FakeOrtSession(detections=((16, 16, 0),)).outputs
        outputs = [
            helper.make_tensor_value_info(
                f"output_{index}", TensorProto.FLOAT, array.shape
            )
            for index, array in enumerate(arrays)
        ]
        nodes = [
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=[f"output_{index}"],
                value=numpy_helper.from_array(array),
            )
            for index, array in enumerate(arrays)
        ]
        graph = helper.make_graph(
            nodes,
            "synthetic-scrfd-layout",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])],
            outputs,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 10
        onnx.save(model, self.model_path)
        digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        adapter = ScrfdFaceDetector(self.spec(expected_sha256=digest))
        faces = adapter.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertEqual(len(faces), 1)
        self.assertEqual((faces[0].x, faces[0].y), (8, 8))


if __name__ == "__main__":
    unittest.main()
