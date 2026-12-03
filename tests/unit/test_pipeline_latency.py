import pytest

from app.contours.identity.decision import DecisionOutcome, VerificationStatus
from app.contours.identity.pipeline import TimedPipelineResult
from app.contours.identity.pipeline_latency import (
    STAGES, PAD_STAGES,
    LatencyReportError,
    summarize_pipeline_latencies,
)


OUTCOME = DecisionOutcome(VerificationStatus.NOT_EVALUABLE, ("matching_uncalibrated",), "v0", "0.1")


def run(total: float | None, stages: tuple[str, ...] = STAGES) -> TimedPipelineResult:
    return TimedPipelineResult(OUTCOME, tuple((name, float(i + 1)) for i, name in enumerate(stages)), total)


def test_separates_full_runs_from_early_exits_and_counts_stages() -> None:
    summary = summarize_pipeline_latencies(iter([
        run(10.0),
        run(30.0),
        run(2.0, ("reference",)),
    ]))
    assert (summary.attempts, summary.full_stage_runs, summary.early_exit_runs) == (3, 2, 1)
    assert summary.full_total_ms.count == 2
    assert summary.full_total_ms.p50_ms == 20.0
    assert summary.full_total_ms.p95_ms == 29.0
    assert summary.full_total_ms.p99_ms == 29.8
    assert summary.full_single_decode_ms.count == 2
    assert summary.full_dual_decode_ms is None
    assert summary.early_exit_total_ms.count == 1
    assert summary.early_exit_total_ms.p50_ms == 2.0
    stage_counts = {name: metric.count for name, metric in summary.stages_ms}
    assert stage_counts["reference"] == 3
    assert stage_counts["matching"] == 2


def test_separate_pad_sampling_stages_are_full_and_numeric_only() -> None:
    summary = summarize_pipeline_latencies([run(12.0, PAD_STAGES)])
    assert (summary.attempts, summary.full_stage_runs, summary.early_exit_runs) == (1, 1, 0)
    assert summary.full_total_ms.p50_ms == 12.0
    assert summary.full_single_decode_ms is None
    assert summary.full_dual_decode_ms.p50_ms == 12.0
    assert {name for name, _ in summary.stages_ms} == set(PAD_STAGES)


def test_full_modes_keep_separate_total_distributions() -> None:
    summary = summarize_pipeline_latencies([
        run(10.0, STAGES), run(20.0, PAD_STAGES),
        run(30.0, STAGES), run(40.0, PAD_STAGES),
    ])
    assert summary.full_stage_runs == 4
    assert summary.full_single_decode_ms.count == 2
    assert summary.full_single_decode_ms.p50_ms == 20.0
    assert summary.full_dual_decode_ms.count == 2
    assert summary.full_dual_decode_ms.p50_ms == 30.0


def test_missing_total_is_not_reported_as_zero() -> None:
    summary = summarize_pipeline_latencies([run(None)])
    assert summary.unmeasured_totals == 1
    assert summary.full_total_ms is None
    assert summary.full_single_decode_ms is None
    assert summary.full_dual_decode_ms is None
    assert summary.stages_ms[0][1].count == 1


@pytest.mark.parametrize("changed", [
    TimedPipelineResult(OUTCOME, (("private/path", 1.0),), 2.0),
    TimedPipelineResult(OUTCOME, (("reference", -1.0),), 2.0),
    TimedPipelineResult(OUTCOME, (("pad", 1.0), ("reference", 1.0)), 2.0),
    TimedPipelineResult(OUTCOME, (("reference", 1.0), ("reference", 1.0)), 2.0),
    run(float("nan")),
    run(True),
])
def test_invalid_or_leaky_timings_have_fixed_error(changed: TimedPipelineResult) -> None:
    with pytest.raises(LatencyReportError, match="^latency_report_invalid$") as exc:
        summarize_pipeline_latencies([changed])
    assert "private/path" not in str(exc.value)


def test_empty_input_has_undefined_percentiles() -> None:
    summary = summarize_pipeline_latencies([])
    assert summary.attempts == 0
    assert summary.full_total_ms is None
    assert summary.early_exit_total_ms is None
    assert summary.stages_ms == ()
