"""Validate offline benchmark manifests before any threshold calibration.

Keys and digests are opaque lowercase SHA-256 strings. This module does not
read media, persist identifiers, select thresholds, or authorize real-data use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from itertools import chain
from typing import Iterable

from app.contours.identity.benchmark_metrics import (
    MAX_TRIALS,
    MatchLabel,
    MatchTrial,
    PadLabel,
    PadTrial,
)


class ManifestError(ValueError):
    """Fixed diagnostic without trial IDs or subject keys."""

    def __init__(self) -> None:
        super().__init__("benchmark_manifest_invalid")


class Split(StrEnum):
    CALIBRATION = "calibration"
    TEST = "test"


class LabelOrigin(StrEnum):
    SYNTHETIC = "synthetic"
    ADJUDICATED = "adjudicated"


class AttackType(StrEnum):
    PRINT = "print"
    SCREEN = "screen"
    REPLAY = "replay"
    GENERATED = "generated"
    OTHER = "other"
    UNKNOWN = "unknown"


@dataclass(frozen=True, repr=False)
class LabelProvenance:
    dataset_revision_sha256: str = field(repr=False)
    label_evidence_sha256: str = field(repr=False)
    origin: LabelOrigin


@dataclass(frozen=True)
class ScoreProvenance:
    """Opaque digests of the local model bundle and complete scoring contract."""

    model_bundle_sha256: str = field(repr=False)
    score_contract_sha256: str = field(repr=False)


@dataclass(frozen=True, repr=False)
class MatchManifestRow:
    trial_key: str = field(repr=False)
    split: Split
    reference_subject_key: str = field(repr=False)
    probe_subject_key: str = field(repr=False)
    trial: MatchTrial = field(repr=False)
    provenance: LabelProvenance = field(repr=False)
    score_provenance: ScoreProvenance = field(repr=False, kw_only=True)


@dataclass(frozen=True, repr=False)
class PadManifestRow:
    trial_key: str = field(repr=False)
    split: Split
    subject_key: str = field(repr=False)
    trial: PadTrial = field(repr=False)
    provenance: LabelProvenance = field(repr=False)
    attack_type: AttackType | None
    score_provenance: ScoreProvenance = field(repr=False, kw_only=True)


@dataclass(frozen=True)
class ManifestAudit:
    calibration_matching: int
    test_matching: int
    calibration_pad: int
    test_pad: int
    subject_count: int
    label_origin: LabelOrigin
    matching_score_provenance: ScoreProvenance | None = field(repr=False)
    pad_score_provenance: ScoreProvenance | None = field(repr=False)


def _digest(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _provenance(value: object, expected_origin: LabelOrigin | None) -> LabelOrigin:
    if (
        type(value) is not LabelProvenance
        or type(value.origin) is not LabelOrigin
        or not _digest(value.dataset_revision_sha256)
        or not _digest(value.label_evidence_sha256)
        or (expected_origin is not None and value.origin is not expected_origin)
    ):
        raise ManifestError
    return value.origin


def audit_benchmark_manifest(
    matching: Iterable[MatchManifestRow],
    pad: Iterable[PadManifestRow],
    *,
    require_both_splits: bool = True,
    expected_matching_score_provenance: ScoreProvenance | None = None,
    expected_pad_score_provenance: ScoreProvenance | None = None,
) -> ManifestAudit:
    """Reject duplicate trials, invalid labels and subject leakage across splits.

    Subject disjointness spans matching and PAD rows. A caller must generate
    salted opaque subject keys consistently across both modalities.
    """
    if type(require_both_splits) is not bool:
        raise ManifestError
    if any(value is not None and type(value) is not ScoreProvenance for value in (
        expected_matching_score_provenance, expected_pad_score_provenance,
    )):
        raise ManifestError
    counts = {Split.CALIBRATION: [0, 0], Split.TEST: [0, 0]}
    subjects: dict[str, Split] = {}
    trial_keys: set[str] = set()
    origin: LabelOrigin | None = None
    revision: str | None = None
    score_provenance: list[ScoreProvenance | None] = [None, None]
    total = 0
    try:
        for kind, row in chain(((0, row) for row in matching), ((1, row) for row in pad)):
            total += 1
            if total > MAX_TRIALS or type(row.split) is not Split or not _digest(row.trial_key):
                raise ManifestError
            if row.trial_key in trial_keys:
                raise ManifestError
            trial_keys.add(row.trial_key)
            if kind == 0:
                if (
                    type(row) is not MatchManifestRow
                    or type(row.trial) is not MatchTrial
                    or type(row.trial.label) is not MatchLabel
                    or not _digest(row.reference_subject_key)
                    or not _digest(row.probe_subject_key)
                    or (row.trial.label is MatchLabel.GENUINE)
                    != (row.reference_subject_key == row.probe_subject_key)
                ):
                    raise ManifestError
                row_subjects = (row.reference_subject_key, row.probe_subject_key)
            else:
                if (
                    type(row) is not PadManifestRow
                    or type(row.trial) is not PadTrial
                    or type(row.trial.label) is not PadLabel
                    or not _digest(row.subject_key)
                    or (
                        (row.trial.label is PadLabel.ATTACK)
                        != (type(row.attack_type) is AttackType)
                    )
                ):
                    raise ManifestError
                row_subjects = (row.subject_key,)
            origin = _provenance(row.provenance, origin)
            score = row.score_provenance
            if (
                type(score) is not ScoreProvenance
                or not _digest(score.model_bundle_sha256)
                or not _digest(score.score_contract_sha256)
            ):
                raise ManifestError
            if score_provenance[kind] is None:
                score_provenance[kind] = score
            elif score != score_provenance[kind]:
                raise ManifestError
            if revision is None:
                revision = row.provenance.dataset_revision_sha256
            elif revision != row.provenance.dataset_revision_sha256:
                raise ManifestError
            for key in row_subjects:
                previous = subjects.setdefault(key, row.split)
                if previous is not row.split:
                    raise ManifestError
            counts[row.split][kind] += 1
    except Exception:
        raise ManifestError from None
    if origin is None or (require_both_splits and any(sum(v) == 0 for v in counts.values())):
        raise ManifestError
    if (
        (expected_matching_score_provenance is not None
         and score_provenance[0] != expected_matching_score_provenance)
        or (expected_pad_score_provenance is not None
            and score_provenance[1] != expected_pad_score_provenance)
    ):
        raise ManifestError
    return ManifestAudit(
        calibration_matching=counts[Split.CALIBRATION][0],
        test_matching=counts[Split.TEST][0],
        calibration_pad=counts[Split.CALIBRATION][1],
        test_pad=counts[Split.TEST][1],
        subject_count=len(subjects),
        label_origin=origin,
        matching_score_provenance=score_provenance[0],
        pad_score_provenance=score_provenance[1],
    )
