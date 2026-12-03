"""Validated local MVP settings with no raw biometric data."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from math import isfinite
import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

import yaml


@dataclass(frozen=True)
class DraftDecisionThresholds:
    profile_id: str
    version: str
    matching_reject_below: float | None = None
    matching_accept_at_or_above: float | None = None
    pad_bona_fide_at_or_above: float | None = None
    min_blur_variance: float = 40.0
    min_face_edge_px: int = 80
    min_detection_confidence: float = 0.6
    frames_for_analysis: int = 5
    candidate_frames: int = 16

    def __post_init__(self) -> None:
        if not self.profile_id or not self.version:
            raise ValueError("decision_thresholds_invalid")
        for value, low, high in (
            (self.matching_reject_below, -1, 1),
            (self.matching_accept_at_or_above, -1, 1),
            (self.pad_bona_fide_at_or_above, 0, 1),
        ):
            if value is not None and (type(value) not in (int, float)
                                      or not isfinite(value) or not low <= value <= high):
                raise ValueError("decision_thresholds_invalid")
        if (self.matching_reject_below is not None
                and self.matching_accept_at_or_above is not None
                and self.matching_reject_below >= self.matching_accept_at_or_above):
            raise ValueError("decision_thresholds_invalid")
        if (type(self.min_blur_variance) not in (int, float)
                or not isfinite(self.min_blur_variance)
                or not 0 <= self.min_blur_variance <= 5000
                or type(self.min_face_edge_px) is not int
                or not 16 <= self.min_face_edge_px <= 512
                or type(self.min_detection_confidence) not in (int, float)
                or not isfinite(self.min_detection_confidence)
                or not 0 <= self.min_detection_confidence <= 1
                or type(self.frames_for_analysis) is not int
                or not 5 <= self.frames_for_analysis <= 8
                or type(self.candidate_frames) is not int
                or not self.frames_for_analysis <= self.candidate_frames <= 100):
            raise ValueError("decision_thresholds_invalid")


def load_draft_thresholds(path: Path) -> DraftDecisionThresholds:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        required = {"profile_id", "version", "status", "matching_reject_below",
                    "matching_accept_at_or_above", "pad_bona_fide_at_or_above",
                    "min_blur_variance", "min_face_edge_px", "min_detection_confidence",
                    "frames_for_analysis", "candidate_frames"}
        if not isinstance(data, dict) or set(data) != required or data["status"] != "draft":
            raise ValueError
        return DraftDecisionThresholds(**{key: value for key, value in data.items()
                                          if key != "status"})
    except (OSError, yaml.YAMLError, TypeError, ValueError):
        raise ValueError("decision_thresholds_invalid") from None


class DraftThresholdRegistry:
    """Revisioned settings; optional local JSON persistence for one worker."""

    def __init__(self, initial: DraftDecisionThresholds,
                 storage_path: Path | None = None) -> None:
        self._value = initial
        self._default = initial
        self._revision = 0
        self._storage_path = storage_path
        self._lock = Lock()
        if storage_path is not None and storage_path.exists():
            try:
                data = json.loads(storage_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or set(data) != {"revision", "value"}:
                    raise ValueError
                revision = data["revision"]
                if type(revision) is not int or revision < 0:
                    raise ValueError
                value = DraftDecisionThresholds(**data["value"])
                if value.profile_id != initial.profile_id:
                    raise ValueError
                self._value, self._revision = value, revision
            except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
                raise ValueError("decision_thresholds_local_invalid") from None
            # Upgrade only exact former defaults; keep any operator override.
            former_defaults = (
                replace(initial, version="0.3.0", pad_bona_fide_at_or_above=0.4,
                        min_face_edge_px=80),
                replace(initial, version="0.4.0", min_face_edge_px=80),
            ) if initial.version == "0.5.0" else ()
            if value in former_defaults:
                self.replace(revision, initial)

    def read(self) -> tuple[int, DraftDecisionThresholds]:
        with self._lock:
            return self._revision, self._value

    def is_default(self) -> bool:
        with self._lock:
            return self._value == self._default

    def defaults(self) -> DraftDecisionThresholds:
        return self._default

    def restore_defaults(self, expected_revision: int) -> int:
        return self.replace(expected_revision, self._default)

    def replace(self, expected_revision: int, value: DraftDecisionThresholds) -> int:
        with self._lock:
            if expected_revision != self._revision:
                raise ValueError("decision_thresholds_revision_conflict")
            if value.profile_id != self._value.profile_id:
                raise ValueError("decision_thresholds_profile_mismatch")
            if self._storage_path is not None:
                path = self._storage_path
                temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    payload = {"revision": self._revision + 1,
                               "value": {key: getattr(value, key) for key in (
                                   "profile_id", "version", "matching_reject_below",
                                   "matching_accept_at_or_above", "pad_bona_fide_at_or_above",
                                   "min_blur_variance", "min_face_edge_px",
                                   "min_detection_confidence", "frames_for_analysis",
                                   "candidate_frames")}}
                    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    os.replace(temporary, path)
                except OSError:
                    temporary.unlink(missing_ok=True)
                    raise ValueError("decision_thresholds_persist_failed") from None
            self._value = value
            self._revision += 1
            return self._revision
