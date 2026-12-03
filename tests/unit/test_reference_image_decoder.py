"""Synthetic JPEG/PNG intake tests; no customer data is read."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from app.contours.identity.face_candidates import FaceSelectionProfile
from app.contours.identity.face_geometry import FaceDetection, Point
from app.contours.identity.reference_face import prepare_reference_from_local_path
from app.contours.identity.reference_image_decoder import (
    ReferenceImageDecodeError,
    ReferenceImageLimits,
    decode_reference_image,
)


class ReferenceImageDecoderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "synthetic.png"

    def test_missing_and_unsupported_file_fail_with_fixed_codes(self) -> None:
        with self.assertRaises(ReferenceImageDecodeError) as missing:
            decode_reference_image(self.path)
        self.assertEqual(str(missing.exception), "reference_unavailable")
        with self.assertRaises(ReferenceImageDecodeError) as relative:
            decode_reference_image(Path("relative.png"))
        self.assertEqual(str(relative.exception), "reference_unavailable")
        self.path.write_bytes(b"synthetic private content")
        with self.assertRaises(ReferenceImageDecodeError) as unsupported:
            decode_reference_image(self.path)
        self.assertEqual(str(unsupported.exception), "reference_image_invalid")
        self.assertNotIn(str(self.path), str(unsupported.exception))
        self.assertNotIn("private", str(unsupported.exception))

    def test_limits_reject_oversized_bytes_and_header_before_decode(self) -> None:
        self.path.write_bytes(b"x" * 20)
        with self.assertRaises(ReferenceImageDecodeError):
            decode_reference_image(self.path, ReferenceImageLimits(max_bytes=10))
        png_header = (
            b"\x89PNG\r\n\x1a\n"
            + (13).to_bytes(4, "big") + b"IHDR"
            + (100_000).to_bytes(4, "big") + (100_000).to_bytes(4, "big")
            + b"\x08\x02\x00\x00\x00" + b"\x00" * 4
        )
        self.path.write_bytes(png_header)
        with self.assertRaises(ReferenceImageDecodeError):
            decode_reference_image(self.path)
        with self.assertRaises(ValueError):
            ReferenceImageLimits(max_pixels=True)

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
        "OpenCV is optional",
    )
    def test_decodes_synthetic_png_and_jpeg_and_limits_dimensions(self) -> None:
        import cv2
        import numpy as np

        image = np.full((48, 64, 3), (10, 20, 30), dtype=np.uint8)
        for suffix in (".png", ".jpg"):
            with self.subTest(suffix=suffix):
                path = self.path.with_suffix(suffix)
                ok, encoded = cv2.imencode(suffix, image)
                self.assertTrue(ok)
                path.write_bytes(encoded.tobytes())
                result = decode_reference_image(path)
                self.assertEqual((result.width, result.height), (64, 48))
                self.assertEqual(result.pixels.shape, (48, 64, 3))
                self.assertNotIn("pixels", repr(result))
                with self.assertRaises(ReferenceImageDecodeError):
                    decode_reference_image(path, ReferenceImageLimits(max_pixels=1000))

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
        "OpenCV is optional",
    )
    def test_local_image_flows_into_reference_assessment(self) -> None:
        import cv2
        import numpy as np

        grid = np.indices((64, 64)).sum(axis=0) % 2
        pixels = np.repeat((grid * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        ok, encoded = cv2.imencode(".png", pixels)
        self.assertTrue(ok)
        self.path.write_bytes(encoded.tobytes())
        face = FaceDetection(
            8, 8, 48, 48, 0.9,
            (Point(20, 22), Point(44, 22), Point(32, 33),
             Point(23, 45), Point(41, 45)),
        )

        class Detector:
            def detect(self, frame):
                self.last_shape = frame.shape
                return (face,)

        detector = Detector()
        result = prepare_reference_from_local_path(
            self.path, detector, FaceSelectionProfile()
        )
        self.assertEqual(detector.last_shape, (64, 64, 3))
        self.assertGreater(result.metrics.blur_variance, 0)
        self.assertNotIn(str(self.path), repr(result))

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
        "OpenCV is optional",
    )
    def test_corrupt_png_is_rejected_without_leaking_path(self) -> None:
        import cv2
        import numpy as np

        ok, encoded = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertTrue(ok)
        self.path.write_bytes(encoded.tobytes()[:33])
        with self.assertRaises(ReferenceImageDecodeError) as raised:
            decode_reference_image(self.path)
        self.assertEqual(str(raised.exception), "reference_image_invalid")
        self.assertNotIn(str(self.path), str(raised.exception))


if __name__ == "__main__":
    unittest.main()
