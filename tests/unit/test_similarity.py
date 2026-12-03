"""Threshold-free matching tests use synthetic vectors, never biometric data."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from app.contours.identity.matching_config import load_matching_config
from app.contours.identity.similarity import (
    MatchingError,
    MatchingProfile,
    compare_aligned_faces,
    cosine_similarity,
)


CONFIG = Path(__file__).resolve().parents[2] / "configs/matching/median_v0.example.yaml"


class SyntheticEncoder:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def encode(self, aligned_face):
        self.calls.append(aligned_face)
        return next(self.outputs)


class SimilarityTests(unittest.TestCase):
    def test_cosine_similarity_validates_geometry_of_vectors(self) -> None:
        self.assertAlmostEqual(cosine_similarity((1.0, 0.0), (1.0, 0.0)), 1.0)
        self.assertAlmostEqual(cosine_similarity((1.0, 0.0), (0.0, 1.0)), 0.0)
        self.assertAlmostEqual(cosine_similarity((1.0, 0.0), (-1.0, 0.0)), -1.0)
        for reference, frame in (
            ((0.0, 0.0), (1.0, 0.0)),
            ((1.0,), (1.0, 0.0)),
            ((float("nan"), 0.0), (1.0, 0.0)),
            ((float("inf"), 0.0), (1.0, 0.0)),
            ((True, 0.0), (1.0, 0.0)),
        ):
            with self.subTest(reference=reference), self.assertRaises(MatchingError) as raised:
                cosine_similarity(reference, frame)
            self.assertEqual(str(raised.exception), "embedding_invalid")

    def test_same_encoder_scores_multiple_frames_and_median_resists_outlier(self) -> None:
        encoder = SyntheticEncoder([
            (1.0, 0.0),
            (1.0, 0.0),
            (0.8, 0.6),
            (-1.0, 0.0),
            (1.0, 0.0),
            (1.0, 0.0),
        ])
        evidence = compare_aligned_faces(
            "reference", ["frame-1", "frame-2", "frame-3", "frame-4", "frame-5"],
            encoder, MatchingProfile(),
        )
        self.assertEqual(encoder.calls, [
            "reference", "frame-1", "frame-2", "frame-3", "frame-4", "frame-5"
        ])
        self.assertEqual(evidence.frame_count, 5)
        self.assertEqual(evidence.method, "median")
        self.assertAlmostEqual(evidence.aggregate_score, 1.0)
        self.assertEqual(len(evidence.frame_scores), 5)
        self.assertNotIn("frame_scores", repr(evidence))
        self.assertNotIn("1.0", repr(evidence))

    def test_insufficient_frames_and_encoder_errors_fail_safely(self) -> None:
        encoder = SyntheticEncoder([(1.0, 0.0)])
        with self.assertRaises(MatchingError) as insufficient:
            compare_aligned_faces("reference", [], encoder, MatchingProfile())
        self.assertEqual(str(insufficient.exception), "insufficient_frames")
        self.assertEqual(encoder.calls, [])

        class BrokenEncoder:
            def encode(self, aligned_face):
                raise RuntimeError("private embedding and media")

        with self.assertRaises(MatchingError) as failed:
            compare_aligned_faces(
                "reference", ["frame"], BrokenEncoder(),
                MatchingProfile(min_frames=1, max_frames=1),
            )
        self.assertEqual(str(failed.exception), "encoder_unavailable")
        self.assertNotIn("private", str(failed.exception))

    def test_matching_resource_budget_is_bounded(self) -> None:
        with self.assertRaises(MatchingError) as too_many:
            MatchingProfile(max_frames=33)
        self.assertEqual(str(too_many.exception), "matching_config_invalid")
        with self.assertRaises(MatchingError):
            cosine_similarity((1.0,), (1.0,), max_dimensions=100_000)

    def test_versioned_config_requires_unset_threshold(self) -> None:
        config = load_matching_config(CONFIG)
        self.assertEqual(config.matching.method, "median")
        self.assertEqual(config.matching.min_frames, 5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private.yaml"
            path.write_text(
                CONFIG.read_text(encoding="utf-8").replace("threshold: null", "threshold: 0.7"),
                encoding="utf-8",
            )
            with self.assertRaises(MatchingError) as raised:
                load_matching_config(path)
            self.assertEqual(str(raised.exception), "matching_config_invalid")
            self.assertNotIn(str(path), str(raised.exception))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is optional")
    def test_numpy_float32_embeddings_are_accepted(self) -> None:
        import numpy as np

        a = np.asarray([1, 0], dtype=np.float32)
        b = np.asarray([0, 1], dtype=np.float32)
        self.assertEqual(cosine_similarity(a, b), 0.0)


if __name__ == "__main__":
    unittest.main()
