from dataclasses import asdict
import json

import pytest

from app.contours.identity.benchmark_metrics import CountRate, MatchLabel, MatchTrial, PadLabel, PadTrial
from app.contours.identity.benchmark_protocol import (
    AttackType,
    LabelOrigin,
    LabelProvenance,
    MatchManifestRow,
    PadManifestRow,
    ScoreProvenance,
    Split,
)
from app.contours.identity.benchmark_report import (
    ReportError,
    summarize_benchmark,
    summarize_rate,
)
from app.contours.identity.threshold_calibration import calibrate_and_test


def test_zero_observed_errors_keeps_positive_upper_bound() -> None:
    result = summarize_rate(CountRate(0, 100))
    assert result.numerator == 0
    assert result.denominator == 100
    assert result.value == 0.0
    assert result.lower_95 == 0.0
    assert result.upper_95 == pytest.approx(0.0369935, rel=1e-5)


def test_all_errors_and_undefined_denominator() -> None:
    all_errors = summarize_rate(CountRate(1, 1))
    assert all_errors.lower_95 == pytest.approx(0.206549, rel=1e-5)
    assert all_errors.upper_95 == 1.0
    undefined = summarize_rate(CountRate(0, 0))
    assert (undefined.value, undefined.lower_95, undefined.upper_95) == (None, None, None)


@pytest.mark.parametrize("rate", [CountRate(-1, 2), CountRate(3, 2), CountRate(0, -1), CountRate(True, 1)])
def test_invalid_counts_rejected(rate: CountRate) -> None:
    with pytest.raises(ReportError, match="^benchmark_report_invalid$"):
        summarize_rate(rate)


def test_aggregate_report_contains_counts_but_not_scores_or_subject_keys() -> None:
    def key(n: int) -> str:
        return f"{n:064x}"

    provenance = LabelProvenance(key(100), key(101), LabelOrigin.SYNTHETIC)
    score_provenance = ScoreProvenance(key(102), key(103))
    rows = [
        MatchManifestRow(key(1), Split.CALIBRATION, key(20), key(20),
                         MatchTrial(MatchLabel.GENUINE, 0.91), provenance,
                         score_provenance=score_provenance),
        MatchManifestRow(key(2), Split.CALIBRATION, key(20), key(21),
                         MatchTrial(MatchLabel.IMPOSTOR, 0.11), provenance,
                         score_provenance=score_provenance),
        MatchManifestRow(key(3), Split.TEST, key(30), key(30),
                         MatchTrial(MatchLabel.GENUINE, None), provenance,
                         score_provenance=score_provenance),
        MatchManifestRow(key(4), Split.TEST, key(30), key(31),
                         MatchTrial(MatchLabel.IMPOSTOR, 0.92), provenance,
                         score_provenance=score_provenance),
    ]
    calibrated = calibrate_and_test(rows, [], max_fmr=0.0)
    report = summarize_benchmark(calibrated)
    assert report.matching_target_fmr == 0.0
    assert report.matching_calibration.tar.value == 1.0
    assert report.matching_calibration.fmr.numerator == 0
    assert report.matching_calibration.fmr.denominator == 1
    assert report.matching_test.fmr.numerator == 1
    assert report.matching_test.fmr.denominator == 1
    assert report.matching_test.fnmr.denominator == 0
    assert report.matching_test.fnmr.value is None
    assert report.matching_test.tar.value is None
    assert report.matching_test.failure_to_evaluate.numerator == 1
    assert report.pad_test is None
    payload = json.dumps(asdict(report))
    assert "0.91" not in payload
    assert key(20) not in payload
    assert "threshold" not in payload
    assert report.audit.matching_score_provenance == score_provenance
    assert report.audit.pad_score_provenance is None
    assert report.interpretation == "illustrative_binomial_only"


def test_test_tar_is_reported_at_calibrated_fmr_target_not_as_test_far() -> None:
    def key(n: int) -> str:
        return f"{n:064x}"

    provenance = LabelProvenance(key(100), key(101), LabelOrigin.SYNTHETIC)
    score_provenance = ScoreProvenance(key(102), key(103))
    rows = [
        MatchManifestRow(key(1), Split.CALIBRATION, key(20), key(20),
                         MatchTrial(MatchLabel.GENUINE, 0.9), provenance,
                         score_provenance=score_provenance),
        MatchManifestRow(key(2), Split.CALIBRATION, key(20), key(21),
                         MatchTrial(MatchLabel.IMPOSTOR, 0.2), provenance,
                         score_provenance=score_provenance),
        MatchManifestRow(key(3), Split.TEST, key(30), key(30),
                         MatchTrial(MatchLabel.GENUINE, 0.1), provenance,
                         score_provenance=score_provenance),
        MatchManifestRow(key(4), Split.TEST, key(30), key(31),
                         MatchTrial(MatchLabel.IMPOSTOR, 0.9), provenance,
                         score_provenance=score_provenance),
        MatchManifestRow(key(5), Split.TEST, key(31), key(31),
                         MatchTrial(MatchLabel.GENUINE, None), provenance,
                         score_provenance=score_provenance),
    ]
    report = summarize_benchmark(calibrate_and_test(rows, [], max_fmr=0.0))
    assert report.matching_target_fmr == 0.0
    assert (report.matching_calibration.fmr.value, report.matching_calibration.tar.value) == (0.0, 1.0)
    assert (report.matching_test.fmr.value, report.matching_test.tar.value) == (1.0, 0.0)
    assert (report.matching_test.tar.numerator, report.matching_test.tar.denominator) == (0, 1)
    assert (report.matching_test.failure_to_evaluate.numerator, report.matching_test.failure_to_evaluate.denominator) == (1, 3)


def test_pad_report_marks_unobserved_attack_type_as_undefined() -> None:
    def key(n: int) -> str:
        return f"{n:064x}"

    provenance = LabelProvenance(key(100), key(101), LabelOrigin.SYNTHETIC)
    score_provenance = ScoreProvenance(key(102), key(103))
    rows = [
        PadManifestRow(key(1), Split.CALIBRATION, key(20),
                       PadTrial(PadLabel.BONA_FIDE, 0.9), provenance, None,
                       score_provenance=score_provenance),
        PadManifestRow(key(2), Split.CALIBRATION, key(21),
                       PadTrial(PadLabel.ATTACK, 0.2), provenance, AttackType.PRINT,
                       score_provenance=score_provenance),
        PadManifestRow(key(3), Split.TEST, key(30),
                       PadTrial(PadLabel.BONA_FIDE, 0.8), provenance, None,
                       score_provenance=score_provenance),
        PadManifestRow(key(4), Split.TEST, key(31),
                       PadTrial(PadLabel.ATTACK, None), provenance, AttackType.UNKNOWN,
                       score_provenance=score_provenance),
    ]
    report = summarize_benchmark(calibrate_and_test([], rows, max_apcer=0.0))
    assert report.matching_target_fmr is None
    assert report.pad_test is not None
    slices = {item.attack_type: item for item in report.pad_test.attack_slices}
    assert slices[AttackType.UNKNOWN].failure_to_evaluate.value == 1.0
    assert slices[AttackType.UNKNOWN].apcer.value is None
    assert slices[AttackType.REPLAY].apcer.denominator == 0
    assert slices[AttackType.REPLAY].apcer.value is None
    assert report.pad_test.apcer.value is None
