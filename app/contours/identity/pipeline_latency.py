"""Aggregate numeric timings from local experimental pipeline runs."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Iterable

from app.contours.identity.benchmark_metrics import MAX_TRIALS
from app.contours.identity.pipeline import TimedPipelineResult


STAGES = ("reference", "video_decode", "face_candidates", "pad", "matching", "routing")
PAD_STAGES = (
    "reference", "video_decode", "face_candidates", "pad_video_decode",
    "pad_face_candidates", "pad", "matching", "routing",
)
ALL_STAGES = PAD_STAGES


class LatencyReportError(ValueError):
    def __init__(self) -> None:
        super().__init__("latency_report_invalid")


@dataclass(frozen=True)
class LatencyPercentiles:
    count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float


@dataclass(frozen=True)
class LatencySummary:
    attempts: int
    full_stage_runs: int
    early_exit_runs: int
    unmeasured_totals: int
    full_total_ms: LatencyPercentiles | None
    early_exit_total_ms: LatencyPercentiles | None
    stages_ms: tuple[tuple[str, LatencyPercentiles], ...]
    full_single_decode_ms: LatencyPercentiles | None
    full_dual_decode_ms: LatencyPercentiles | None


def _number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, Real)
        and isfinite(value)
        and value >= 0
    )


def _percentile(sorted_values: list[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def _summary(values: list[float]) -> LatencyPercentiles | None:
    if not values:
        return None
    values.sort()
    return LatencyPercentiles(
        len(values),
        _percentile(values, 0.5),
        _percentile(values, 0.95),
        _percentile(values, 0.99),
    )


def summarize_pipeline_latencies(results: Iterable[TimedPipelineResult]) -> LatencySummary:
    """Report stage and total distributions without media, paths or identifiers."""
    attempts = full_runs = early_runs = unmeasured = 0
    full_totals: list[float] = []
    single_decode_totals: list[float] = []
    dual_decode_totals: list[float] = []
    early_totals: list[float] = []
    stages = {name: [] for name in ALL_STAGES}
    try:
        for result in results:
            attempts += 1
            if attempts > MAX_TRIALS or type(result) is not TimedPipelineResult:
                raise LatencyReportError
            names = tuple(name for name, _ in result.stages_ms)
            indices = tuple(ALL_STAGES.index(name) for name in names)
            if indices != tuple(sorted(set(indices))):
                raise LatencyReportError
            for name, duration in result.stages_ms:
                if not _number(duration):
                    raise LatencyReportError
                stages[name].append(float(duration))
            full = names in (STAGES, PAD_STAGES)
            full_runs += int(full)
            early_runs += int(not full)
            if result.total_ms is None:
                unmeasured += 1
            elif _number(result.total_ms):
                value = float(result.total_ms)
                (full_totals if full else early_totals).append(value)
                if names == STAGES:
                    single_decode_totals.append(value)
                elif names == PAD_STAGES:
                    dual_decode_totals.append(value)
            else:
                raise LatencyReportError
    except Exception:
        raise LatencyReportError from None
    return LatencySummary(
        attempts, full_runs, early_runs, unmeasured,
        _summary(full_totals), _summary(early_totals),
        tuple((name, summary) for name in ALL_STAGES
              if (summary := _summary(stages[name])) is not None),
        _summary(single_decode_totals),
        _summary(dual_decode_totals),
    )
