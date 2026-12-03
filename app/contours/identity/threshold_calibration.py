"""Offline empirical operating points on audited subject-disjoint splits.

This is research arithmetic, not a production threshold approval. Explicit
error targets are supplied by the caller; test scores never select a cutoff.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from itertools import islice
from math import isfinite, nextafter
from numbers import Real
from typing import Iterable

from app.contours.identity.benchmark_metrics import (
    MAX_TRIALS,
    CountRate,
    MatchLabel,
    MatchingMetrics,
    PadLabel,
    PadMetrics,
    evaluate_matching,
    evaluate_pad,
)
from app.contours.identity.benchmark_protocol import (
    AttackType,
    ManifestAudit,
    MatchManifestRow,
    PadManifestRow,
    ScoreProvenance,
    Split,
    audit_benchmark_manifest,
)


class CalibrationError(ValueError):
    """Fixed diagnostic without scores, paths or subject keys."""

    def __init__(self, reason_code: str) -> None:
        if reason_code not in {"calibration_input_invalid", "calibration_target_unattainable"}:
            raise ValueError("calibration_reason_invalid")
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True, repr=False)
class MatchingCalibration:
    threshold: float = field(repr=False)
    max_fmr: float
    calibration: MatchingMetrics
    test: MatchingMetrics


@dataclass(frozen=True)
class PadAttackSlice:
    attack_type: AttackType
    apcer: CountRate
    failure_to_evaluate: CountRate


@dataclass(frozen=True, repr=False)
class PadCalibration:
    threshold: float = field(repr=False)
    max_apcer: float
    calibration: PadMetrics
    test: PadMetrics
    attack_calibration: tuple[PadAttackSlice, ...]
    attack_test: tuple[PadAttackSlice, ...]


@dataclass(frozen=True, repr=False)
class BenchmarkCalibration:
    audit: ManifestAudit
    matching: MatchingCalibration | None = field(repr=False)
    pad: PadCalibration | None = field(repr=False)


def validate_calibration_target(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise CalibrationError("calibration_input_invalid")
    try:
        result = float(value)
    except Exception:
        raise CalibrationError("calibration_input_invalid") from None
    if not isfinite(result) or not 0 <= result <= 1:
        raise CalibrationError("calibration_input_invalid")
    return result


def _bounded(rows: Iterable, remaining: int) -> tuple:
    try:
        result = tuple(islice(rows, remaining + 1))
    except Exception:
        raise CalibrationError("calibration_input_invalid") from None
    if len(result) > remaining:
        raise CalibrationError("calibration_input_invalid")
    return result


def _lowest_feasible_cutoff(
    negative_scores: list[float], target: float, low: float, high: float
) -> float:
    """Lowest representable cutoff satisfying an empirical negative error cap."""
    if not negative_scores:
        raise CalibrationError("calibration_input_invalid")
    scores = sorted(negative_scores)
    candidates = [low]
    candidates.extend(nextafter(score, float("inf")) for score in sorted(set(scores)))
    for cutoff in candidates:
        if cutoff <= high:
            accepted = len(scores) - bisect_left(scores, cutoff)
            if accepted / len(scores) <= target:
                return cutoff
    raise CalibrationError("calibration_target_unattainable")


def _attack_slices(rows: list[PadManifestRow], cutoff: float) -> tuple[PadAttackSlice, ...]:
    result = []
    for attack_type in AttackType:
        attacks = [
            row.trial for row in rows
            if row.trial.label is PadLabel.ATTACK and row.attack_type is attack_type
        ]
        missing = sum(trial.score is None for trial in attacks)
        accepted = sum(
            trial.score is not None and trial.score >= cutoff for trial in attacks
        )
        result.append(
            PadAttackSlice(
                attack_type,
                CountRate(accepted, len(attacks) - missing),
                CountRate(missing, len(attacks)),
            )
        )
    return tuple(result)


def calibrate_and_test(
    matching: Iterable[MatchManifestRow],
    pad: Iterable[PadManifestRow],
    *,
    max_fmr: float | None = None,
    max_apcer: float | None = None,
    expected_matching_score_provenance: ScoreProvenance | None = None,
    expected_pad_score_provenance: ScoreProvenance | None = None,
) -> BenchmarkCalibration:
    """Choose cutoffs on calibration rows and evaluate once on held-out rows.

    This reports empirical error fractions only. It does not estimate
    uncertainty, select a target, or change routing/model configurations.
    """
    match_rows = _bounded(matching, MAX_TRIALS)
    pad_rows = _bounded(pad, MAX_TRIALS - len(match_rows))
    audit = audit_benchmark_manifest(
        match_rows, pad_rows,
        expected_matching_score_provenance=expected_matching_score_provenance,
        expected_pad_score_provenance=expected_pad_score_provenance,
    )
    if (bool(match_rows) != (max_fmr is not None)) or (bool(pad_rows) != (max_apcer is not None)):
        raise CalibrationError("calibration_input_invalid")

    match_result = None
    if match_rows:
        target = validate_calibration_target(max_fmr)
        cal = [row.trial for row in match_rows if row.split is Split.CALIBRATION]
        test = [row.trial for row in match_rows if row.split is Split.TEST]
        if not cal or not test:
            raise CalibrationError("calibration_input_invalid")
        # Validate all scalar inputs before sorting or choosing a cutoff.
        evaluate_matching(cal, -1.0)
        evaluate_matching(test, -1.0)
        if not any(t.label is MatchLabel.GENUINE and t.score is not None for t in cal):
            raise CalibrationError("calibration_input_invalid")
        negatives = [float(t.score) for t in cal if t.label is MatchLabel.IMPOSTOR and t.score is not None]
        cutoff = _lowest_feasible_cutoff(negatives, target, -1.0, 1.0)
        match_result = MatchingCalibration(
            cutoff, target, evaluate_matching(cal, cutoff), evaluate_matching(test, cutoff)
        )

    pad_result = None
    if pad_rows:
        target = validate_calibration_target(max_apcer)
        cal_rows = [row for row in pad_rows if row.split is Split.CALIBRATION]
        test_rows = [row for row in pad_rows if row.split is Split.TEST]
        cal = [row.trial for row in cal_rows]
        test = [row.trial for row in test_rows]
        if not cal or not test:
            raise CalibrationError("calibration_input_invalid")
        evaluate_pad(cal, 0.0)
        evaluate_pad(test, 0.0)
        if not any(t.label is PadLabel.BONA_FIDE and t.score is not None for t in cal):
            raise CalibrationError("calibration_input_invalid")
        negatives = [float(t.score) for t in cal if t.label is PadLabel.ATTACK and t.score is not None]
        cutoff = _lowest_feasible_cutoff(negatives, target, 0.0, 1.0)
        pad_result = PadCalibration(
            cutoff, target, evaluate_pad(cal, cutoff), evaluate_pad(test, cutoff),
            _attack_slices(cal_rows, cutoff), _attack_slices(test_rows, cutoff),
        )
    return BenchmarkCalibration(audit, match_result, pad_result)
