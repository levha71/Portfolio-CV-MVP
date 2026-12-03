"""Opaque reference source tests use only temporary synthetic images."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.contours.identity.face_candidates import FaceSelectionProfile
from app.contours.identity.face_geometry import FaceDetection, Point
from app.contours.identity.reference_face import prepare_reference_from_source
from app.contours.identity.reference_source import (
    LocalMappedReferenceSource,
    ReferenceSourceError,
)


class ReferenceSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "references"
        self.root.mkdir()

    def test_ref_is_opaque_and_mapping_cannot_escape_root(self) -> None:
        source = LocalMappedReferenceSource(
            self.root,
            {"person-1": "missing.png", "escape": "../outside.png"},
        )
        for ref in ("missing", "../../outside.png", "escape", "person-1"):
            with self.subTest(ref=ref), self.assertRaises(ReferenceSourceError) as raised:
                source.load(ref)
            self.assertEqual(str(raised.exception), "reference_unavailable")
            self.assertNotIn(str(self.root), str(raised.exception))
        self.assertNotIn(str(self.root), repr(source))

    def test_absolute_mapped_path_is_rejected(self) -> None:
        source = LocalMappedReferenceSource(self.root, {"person-1": str(self.root / "x.png")})
        with self.assertRaises(ReferenceSourceError):
            source.load("person-1")

    def test_junction_root_is_rejected_without_path_in_error(self) -> None:
        with patch.object(Path, "is_junction", autospec=True,
                          side_effect=lambda path: path == self.root):
            with self.assertRaises(ReferenceSourceError) as raised:
                LocalMappedReferenceSource(self.root, {})
        self.assertEqual(str(raised.exception), "reference_unavailable")
        self.assertNotIn(str(self.root), str(raised.exception))

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
        "OpenCV is optional",
    )
    def test_synthetic_reference_flows_through_source_and_quality(self) -> None:
        import cv2
        import numpy as np

        grid = np.indices((64, 64)).sum(axis=0) % 2
        pixels = np.repeat((grid * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        ok, encoded = cv2.imencode(".png", pixels)
        self.assertTrue(ok)
        (self.root / "ref.png").write_bytes(encoded.tobytes())
        source = LocalMappedReferenceSource(self.root, {"opaque-reference-1": "ref.png"})
        face = FaceDetection(
            8, 8, 48, 48, 0.9,
            (Point(20, 22), Point(44, 22), Point(32, 33),
             Point(23, 45), Point(41, 45)),
        )

        class Detector:
            def detect(self, frame):
                return (face,)

        result = prepare_reference_from_source(
            "opaque-reference-1", source, Detector(), FaceSelectionProfile()
        )
        self.assertGreater(result.metrics.blur_variance, 0)
        self.assertEqual(result.pixels.shape, (64, 64, 3))
        self.assertNotIn("opaque-reference-1", repr(result))

    def test_unexpected_source_error_is_sanitized(self) -> None:
        class BrokenSource:
            def load(self, ref, limits=None):
                raise RuntimeError("private-path-and-reference")

        with self.assertRaises(ReferenceSourceError) as raised:
            prepare_reference_from_source(
                "opaque", BrokenSource(), object(), FaceSelectionProfile()
            )
        self.assertEqual(str(raised.exception), "reference_unavailable")
        self.assertNotIn("private", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
