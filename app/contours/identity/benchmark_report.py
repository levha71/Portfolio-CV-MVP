"""Aggregate-only research report with illustrative Wilson binomial intervals.

The interval assumes independent Bernoulli trials. Repeated comparisons from
the same subject can violate that assumption; no operational claim follows.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist

from app.contours.identity.benchmark_metrics import CountRate, MatchingMetrics, PadMetrics
from app.contours.identity.benchmark_protocol import AttackType, ManifestAudit
from app.contours.identity.threshold_calibration import BenchmarkCalibration, PadAttackSlice


CONFIDENCE_LEVEL = 0.95
_Z_95 = NormalDist().inv_cdf((1 + CONFIDENCE_LEVEL) / 2)


class ReportError(ValueError):
    """Fixed error without source values or paths."""

    def __init__(self) -> None:
        super().__init__("benchmark_report_invalid")


@dataclass(frozen=True)
class RateReport:
    numerator: int
    denominator: int
    value: float | None
    lower_95: float | None
    upper_95: float | None
    interval_method: str = "wilson_binomial_independent_trials"


@dataclass(frozen=True)
class MatchingSplitReport:
    fmr: RateReport
    fnmr: RateReport
    tar: RateReport
    failure_to_evaluate: RateReport


@dataclass(frozen=True)
class PadAttackSliceReport:
    attack_type: AttackType
    apcer: RateReport
    failure_to_evaluate: RateReport


@dataclass(frozen=True)
class PadSplitReport:
    apcer: RateReport
    bpcer: RateReport
    failure_to_evaluate: RateReport
    acer: float | None
    attack_slices: tuple[PadAttackSliceReport, ...]


@dataclass(frozen=True)
class BenchmarkReport:
    audit: ManifestAudit
    matching_target_fmr: float | None
    matching_calibration: MatchingSplitReport | None
    matching_test: MatchingSplitReport | None
    pad_calibration: PadSplitReport | None
    pad_test: PadSplitReport | None
    confidence_level: float = CONFIDENCE_LEVEL
    interpretation: str = "illustrative_binomial_only"


def summarize_rate(rate: CountRate) -> RateReport:
    """Return count and Wilson 95% interval; undefined when denominator is 0."""
    if (
        type(rate) is not CountRate
        or type(rate.numerator) is not int
        or type(rate.denominator) is not int
        or rate.denominator < 0
        or not 0 <= rate.numerator <= rate.denominator
    ):
        raise ReportError
    k, n = rate.numerator, rate.denominator
    if n == 0:
        return RateReport(k, n, None, None, None)
    p = k / n
    z2 = _Z_95 * _Z_95
    denominator = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denominator
    half_width = _Z_95 * sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    return RateReport(
        k, n, p, max(0.0, center - half_width), min(1.0, center + half_width)
    )


def _matching(metrics: MatchingMetrics) -> MatchingSplitReport:
    fnmr = summarize_rate(metrics.fnmr)
    tar = summarize_rate(CountRate(fnmr.denominator - fnmr.numerator, fnmr.denominator))
    return MatchingSplitReport(
        summarize_rate(metrics.fmr),
        fnmr,
        tar,
        summarize_rate(metrics.fte),
    )


def _pad(metrics: PadMetrics, slices: tuple[PadAttackSlice, ...]) -> PadSplitReport:
    return PadSplitReport(
        summarize_rate(metrics.apcer),
        summarize_rate(metrics.bpcer),
        summarize_rate(metrics.fte),
        metrics.acer,
        tuple(
            PadAttackSliceReport(
                item.attack_type,
                summarize_rate(item.apcer),
                summarize_rate(item.failure_to_evaluate),
            )
            for item in slices
        ),
    )


def summarize_benchmark(result: BenchmarkCalibration) -> BenchmarkReport:
    """Summarize calibrated aggregate counts without scores or identities."""
    if type(result) is not BenchmarkCalibration:
        raise ReportError
    return BenchmarkReport(
        audit=result.audit,
        matching_target_fmr=result.matching.max_fmr if result.matching else None,
        matching_calibration=_matching(result.matching.calibration) if result.matching else None,
        matching_test=_matching(result.matching.test) if result.matching else None,
        pad_calibration=_pad(result.pad.calibration, result.pad.attack_calibration) if result.pad else None,
        pad_test=_pad(result.pad.test, result.pad.attack_test) if result.pad else None,
    )
