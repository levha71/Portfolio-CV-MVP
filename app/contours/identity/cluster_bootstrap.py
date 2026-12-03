"""Diagnostic bootstrap over subject-connected components in the test split.

An impostor comparison connects its two subjects. All rows sharing subjects
are resampled as one component, across matching and PAD. This conservative
dependency model may produce one giant component and no interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from random import Random
from typing import Iterable

from app.contours.identity.benchmark_metrics import MAX_TRIALS, MatchLabel, PadLabel
from app.contours.identity.benchmark_protocol import MatchManifestRow, PadManifestRow, Split
from app.contours.identity.benchmark_report import BenchmarkReport, summarize_benchmark
from app.contours.identity.threshold_calibration import calibrate_and_test


MIN_COMPONENTS = 10
MIN_REPLICATIONS = 200
MAX_REPLICATIONS = 10_000
_METRICS = ("fmr", "fnmr", "matching_fte", "apcer", "bpcer", "pad_fte")


class ClusterReportError(ValueError):
    def __init__(self) -> None:
        super().__init__("cluster_report_invalid")


@dataclass(frozen=True)
class ClusterInterval:
    lower_95: float | None
    upper_95: float | None
    component_count: int
    valid_replicates: int
    status: str
    method: str = "subject_component_percentile_bootstrap"


@dataclass(frozen=True)
class ClusterBenchmarkReport:
    aggregate: BenchmarkReport
    test_intervals: dict[str, ClusterInterval]
    replications: int
    interpretation: str = "exploratory_dependency_aware_only"


def _bounded(rows: Iterable, limit: int) -> tuple:
    try:
        result = tuple(islice(rows, limit + 1))
    except Exception:
        raise ClusterReportError from None
    if len(result) > limit:
        raise ClusterReportError
    return result


def _quantile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def _interval(pairs: list[tuple[int, int]], replications: int, rng: Random) -> ClusterInterval:
    eligible = [(errors, total) for errors, total in pairs if total]
    count = len(eligible)
    if count < MIN_COMPONENTS:
        return ClusterInterval(None, None, count, 0, "too_few_components")
    if sum(errors for errors, _ in eligible) in (0, sum(total for _, total in eligible)):
        return ClusterInterval(None, None, count, 0, "no_outcome_variation")
    estimates = []
    for _ in range(replications):
        errors = total = 0
        for _ in range(count):
            sampled_errors, sampled_total = eligible[rng.randrange(count)]
            errors += sampled_errors
            total += sampled_total
        estimates.append(errors / total)
    estimates.sort()
    return ClusterInterval(
        _quantile(estimates, 0.025), _quantile(estimates, 0.975),
        count, replications, "available"
    )


def cluster_bootstrap_test_report(
    matching: Iterable[MatchManifestRow],
    pad: Iterable[PadManifestRow],
    *,
    max_fmr: float | None = None,
    max_apcer: float | None = None,
    replications: int = 1000,
    seed: int = 0,
) -> ClusterBenchmarkReport:
    """Validate, calibrate and report exploratory test-split intervals locally."""
    if (
        type(replications) is not int
        or not MIN_REPLICATIONS <= replications <= MAX_REPLICATIONS
        or type(seed) is not int
        or not 0 <= seed <= 2**32 - 1
    ):
        raise ClusterReportError
    match_rows = _bounded(matching, MAX_TRIALS)
    pad_rows = _bounded(pad, MAX_TRIALS - len(match_rows))
    calibrated = calibrate_and_test(match_rows, pad_rows, max_fmr=max_fmr, max_apcer=max_apcer)

    parent: dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        root = key
        while parent[root] != root:
            root = parent[root]
        while parent[key] != key:
            next_key = parent[key]
            parent[key] = root
            key = next_key
        return root

    def union(a: str, b: str) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    test_matching = [row for row in match_rows if row.split is Split.TEST]
    test_pad = [row for row in pad_rows if row.split is Split.TEST]
    for row in test_matching:
        union(row.reference_subject_key, row.probe_subject_key)
    for row in test_pad:
        find(row.subject_key)

    # Each component stores error and denominator counts for every metric.
    components: dict[str, dict[str, list[int]]] = {}

    def increment(root: str, name: str, error: bool, eligible: bool = True) -> None:
        entry = components.setdefault(root, {metric: [0, 0] for metric in _METRICS})[name]
        if eligible:
            entry[0] += int(error)
            entry[1] += 1

    for row in test_matching:
        root = find(row.reference_subject_key)
        trial = row.trial
        increment(root, "matching_fte", trial.score is None)
        if trial.score is not None:
            if trial.label is MatchLabel.IMPOSTOR:
                increment(root, "fmr", trial.score >= calibrated.matching.threshold)
            else:
                increment(root, "fnmr", trial.score < calibrated.matching.threshold)
    for row in test_pad:
        root = find(row.subject_key)
        trial = row.trial
        increment(root, "pad_fte", trial.score is None)
        if trial.score is not None:
            if trial.label is PadLabel.ATTACK:
                increment(root, "apcer", trial.score >= calibrated.pad.threshold)
            else:
                increment(root, "bpcer", trial.score < calibrated.pad.threshold)

    rng = Random(seed)
    names = _METRICS if match_rows and pad_rows else _METRICS[:3] if match_rows else _METRICS[3:]
    intervals = {
        name: _interval(
            [tuple(components[root][name]) for root in sorted(components)],
            replications, rng,
        )
        for name in names
    }
    if match_rows:
        fnmr = intervals["fnmr"]
        intervals["tar"] = ClusterInterval(
            None if fnmr.upper_95 is None else 1 - fnmr.upper_95,
            None if fnmr.lower_95 is None else 1 - fnmr.lower_95,
            fnmr.component_count,
            fnmr.valid_replicates,
            fnmr.status,
        )
    return ClusterBenchmarkReport(summarize_benchmark(calibrated), intervals, replications)
