"""Offline arithmetic for labelled 1:1 and PAD trials; no model decisions.

Only scalar scores and class labels enter this module. A missing score means
failure to evaluate, not a rejection or a zero score. Production thresholds
must be selected on a separate calibration split.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from numbers import Real
from typing import Iterable


MAX_TRIALS = 1_000_000


class BenchmarkInputError(ValueError):
    """Fixed diagnostic that cannot contain trial values or local paths."""

    def __init__(self) -> None:
        super().__init__("benchmark_input_invalid")


class MatchLabel(StrEnum):
    GENUINE = "genuine"
    IMPOSTOR = "impostor"


class PadLabel(StrEnum):
    BONA_FIDE = "bona_fide"
    ATTACK = "attack"


@dataclass(frozen=True, repr=False)
class MatchTrial:
    label: MatchLabel
    score: float | None


@dataclass(frozen=True, repr=False)
class PadTrial:
    label: PadLabel
    score: float | None


@dataclass(frozen=True)
class CountRate:
    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


@dataclass(frozen=True)
class MatchingMetrics:
    """FMR/FNMR denominators include only trials with evaluable scores."""

    fmr: CountRate
    fnmr: CountRate
    fte: CountRate


@dataclass(frozen=True)
class PadMetrics:
    """APCER/BPCER denominators include only trials with evaluable scores."""

    apcer: CountRate
    bpcer: CountRate
    fte: CountRate

    @property
    def acer(self) -> float | None:
        if self.apcer.value is None or self.bpcer.value is None:
            return None
        return (self.apcer.value + self.bpcer.value) / 2


def _scalar(value: object, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise BenchmarkInputError
    try:
        score = float(value)
    except Exception:
        raise BenchmarkInputError from None
    if not isfinite(score) or not low <= score <= high:
        raise BenchmarkInputError
    return score


def evaluate_matching(trials: Iterable[MatchTrial], threshold: float) -> MatchingMetrics:
    """Accept scores >= threshold; never select the threshold from these trials."""
    cutoff = _scalar(threshold, -1.0, 1.0)
    total = missing = genuine = impostor = false_match = false_nonmatch = 0
    try:
        for trial in trials:
            total += 1
            if total > MAX_TRIALS or type(trial) is not MatchTrial or type(trial.label) is not MatchLabel:
                raise BenchmarkInputError
            if trial.score is None:
                missing += 1
                continue
            score = _scalar(trial.score, -1.0, 1.0)
            if trial.label is MatchLabel.GENUINE:
                genuine += 1
                false_nonmatch += score < cutoff
            else:
                impostor += 1
                false_match += score >= cutoff
    except Exception:
        raise BenchmarkInputError from None
    return MatchingMetrics(
        fmr=CountRate(false_match, impostor),
        fnmr=CountRate(false_nonmatch, genuine),
        fte=CountRate(missing, total),
    )


def evaluate_pad(trials: Iterable[PadTrial], threshold: float) -> PadMetrics:
    """Treat scores >= threshold as bona fide for offline error counting."""
    cutoff = _scalar(threshold, 0.0, 1.0)
    total = missing = bona_fide = attack = accepted_attack = rejected_bona_fide = 0
    try:
        for trial in trials:
            total += 1
            if total > MAX_TRIALS or type(trial) is not PadTrial or type(trial.label) is not PadLabel:
                raise BenchmarkInputError
            if trial.score is None:
                missing += 1
                continue
            score = _scalar(trial.score, 0.0, 1.0)
            if trial.label is PadLabel.BONA_FIDE:
                bona_fide += 1
                rejected_bona_fide += score < cutoff
            else:
                attack += 1
                accepted_attack += score >= cutoff
    except Exception:
        raise BenchmarkInputError from None
    return PadMetrics(
        apcer=CountRate(accepted_attack, attack),
        bpcer=CountRate(rejected_bona_fide, bona_fide),
        fte=CountRate(missing, total),
    )
