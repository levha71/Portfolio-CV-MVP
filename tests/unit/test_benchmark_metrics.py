import math

import pytest

from app.contours.identity.benchmark_metrics import (
    BenchmarkInputError,
    MatchLabel,
    MatchTrial,
    PadLabel,
    PadTrial,
    evaluate_matching,
    evaluate_pad,
)


def test_matching_counts_errors_and_missing_scores_separately() -> None:
    trials = (
        MatchTrial(MatchLabel.GENUINE, 0.8),
        MatchTrial(MatchLabel.GENUINE, 0.49),
        MatchTrial(MatchLabel.IMPOSTOR, 0.5),
        MatchTrial(MatchLabel.IMPOSTOR, 0.1),
        MatchTrial(MatchLabel.GENUINE, None),
    )
    metrics = evaluate_matching(iter(trials), 0.5)
    assert (metrics.fmr.numerator, metrics.fmr.denominator, metrics.fmr.value) == (1, 2, 0.5)
    assert (metrics.fnmr.numerator, metrics.fnmr.denominator, metrics.fnmr.value) == (1, 2, 0.5)
    assert (metrics.fte.numerator, metrics.fte.denominator, metrics.fte.value) == (1, 5, 0.2)
    assert "0.8" not in repr(trials[0])


def test_pad_counts_attack_and_bona_fide_errors() -> None:
    trials = (
        PadTrial(PadLabel.ATTACK, 0.6),
        PadTrial(PadLabel.ATTACK, 0.2),
        PadTrial(PadLabel.BONA_FIDE, 0.5),
        PadTrial(PadLabel.BONA_FIDE, 0.4),
        PadTrial(PadLabel.ATTACK, None),
    )
    metrics = evaluate_pad(iter(trials), 0.5)
    assert (metrics.apcer.numerator, metrics.apcer.denominator, metrics.apcer.value) == (1, 2, 0.5)
    assert (metrics.bpcer.numerator, metrics.bpcer.denominator, metrics.bpcer.value) == (1, 2, 0.5)
    assert (metrics.fte.numerator, metrics.fte.denominator, metrics.fte.value) == (1, 5, 0.2)
    assert metrics.acer == 0.5
    assert "0.6" not in repr(trials[0])


def test_undefined_rates_are_not_reported_as_zero() -> None:
    matching = evaluate_matching([MatchTrial(MatchLabel.GENUINE, None)], 0.5)
    assert matching.fmr.value is None
    assert matching.fnmr.value is None
    assert matching.fte.value == 1.0
    pad = evaluate_pad([PadTrial(PadLabel.ATTACK, 0.1)], 0.5)
    assert pad.apcer.value == 0.0
    assert pad.bpcer.value is None
    assert pad.acer is None


@pytest.mark.parametrize(
    "trial,threshold",
    [
        (MatchTrial(MatchLabel.GENUINE, math.nan), 0.5),
        (MatchTrial(MatchLabel.IMPOSTOR, 1.1), 0.5),
        (MatchTrial(MatchLabel.IMPOSTOR, True), 0.5),
        (MatchTrial("genuine", 0.5), 0.5),
        (MatchTrial(MatchLabel.GENUINE, 0.5), math.inf),
    ],
)
def test_invalid_matching_inputs_have_fixed_error(trial: MatchTrial, threshold: float) -> None:
    with pytest.raises(BenchmarkInputError, match="^benchmark_input_invalid$"):
        evaluate_matching([trial], threshold)


@pytest.mark.parametrize(
    "trial,threshold",
    [
        (PadTrial(PadLabel.ATTACK, math.nan), 0.5),
        (PadTrial(PadLabel.ATTACK, -0.1), 0.5),
        (PadTrial(PadLabel.BONA_FIDE, False), 0.5),
        (PadTrial("attack", 0.5), 0.5),
        (PadTrial(PadLabel.BONA_FIDE, 0.5), 1.1),
    ],
)
def test_invalid_pad_inputs_have_fixed_error(trial: PadTrial, threshold: float) -> None:
    with pytest.raises(BenchmarkInputError, match="^benchmark_input_invalid$"):
        evaluate_pad([trial], threshold)


def test_source_error_cannot_leak_trial_data() -> None:
    def broken_trials():
        raise RuntimeError("sensitive local path")
        yield MatchTrial(MatchLabel.GENUINE, 0.7)

    with pytest.raises(BenchmarkInputError, match="^benchmark_input_invalid$") as exc:
        evaluate_matching(broken_trials(), 0.5)
    assert "sensitive" not in str(exc.value)
