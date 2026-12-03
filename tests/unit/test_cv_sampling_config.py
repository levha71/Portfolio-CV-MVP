"""Versioned V0 profile contract tests with local, non-biometric inputs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.contours.identity.sampling_config import load_sampling_config


CONFIG = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "quality_profiles"
    / "frame_sampling_v0.example.yaml"
)


class SamplingConfigTests(unittest.TestCase):
    def test_example_profile_loads_and_validates(self) -> None:
        config = load_sampling_config(CONFIG)
        self.assertEqual(config.profile_id, "frame_sampling_v0")
        self.assertEqual(config.version, "0.1.0")
        self.assertEqual(config.sampling.max_candidates, 16)
        self.assertEqual(config.limits.max_frame_pixels, 2_073_600)

    def test_invalid_profile_fails_without_exposing_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private-profile.yaml"
            path.write_text("unexpected: value\n", encoding="utf-8")
            with self.assertRaises(ValueError) as raised:
                load_sampling_config(path)
            self.assertEqual(str(raised.exception), "sampling_config_invalid")
            self.assertNotIn(str(path), str(raised.exception))


if __name__ == "__main__":
    unittest.main()
