from dataclasses import replace
from math import nextafter

import pytest

from app.contours.identity.benchmark_metrics import MatchLabel, MatchTrial, PadLabel, PadTrial
from app.contours.identity.benchmark_protocol import (
    AttackType,
    LabelOrigin,
    LabelProvenance,
    ManifestError,
    MatchManifestRow,
    PadManifestRow,
    ScoreProvenance,
    Split,
)
from app.contours.identity.threshold_calibration import CalibrationError, calibrate_and_test


def key(n: int) -> str:
    return f"{n:064x}"


PROVENANCE = LabelProvenance(key(100), key(101), LabelOrigin.SYNTHETIC)
SCORE_PROVENANCE = ScoreProvenance(key(102), key(103))


def match(n: int, split: Split, ref: int, probe: int, score: float | None) -> MatchManifestRow:
    label = MatchLabel.GENUINE if ref == probe else MatchLabel.IMPOSTOR
    return MatchManifestRow(key(n), split, key(ref), key(probe), MatchTrial(label, score),
                            PROVENANCE, score_provenance=SCORE_PROVENANCE)


def pad(n: int, split: Split, subject: int, label: PadLabel, score: float | None) -> PadManifestRow:
    return PadManifestRow(
        key(n), split, key(subject), PadTrial(label, score), PROVENANCE,
        AttackType.REPLAY if label is PadLabel.ATTACK else None,
        score_provenance=SCORE_PROVENANCE,
    )


def fixtures() -> tuple[list[MatchManifestRow], list[PadManifestRow]]:
    matching = [
        match(1, Split.CALIBRATION, 20, 20, 0.8),
        match(2, Split.CALIBRATION, 20, 21, 0.2),
        match(3, Split.CALIBRATION, 21, 20, 0.6),
        match(4, Split.CALIBRATION, 21, 21, None),
        match(5, Split.TEST, 30, 30, 0.9),
        match(6, Split.TEST, 30, 31, 0.5),
        match(7, Split.TEST, 31, 31, None),
    ]
    pad_rows = [
        pad(8, Split.CALIBRATION, 20, PadLabel.BONA_FIDE, 0.9),
        pad(9, Split.CALIBRATION, 21, PadLabel.ATTACK, 0.4),
        pad(10, Split.CALIBRATION, 20, PadLabel.ATTACK, 0.7),
        pad(11, Split.TEST, 30, PadLabel.BONA_FIDE, 0.8),
        pad(12, Split.TEST, 31, PadLabel.ATTACK, 0.6),
        pad(13, Split.TEST, 30, PadLabel.ATTACK, None),
    ]
    return matching, pad_rows


def test_selects_on_calibration_and_reports_held_out_errors() -> None:
    matching, pad_rows = fixtures()
    result = calibrate_and_test(iter(matching), iter(pad_rows), max_fmr=0.5, max_apcer=0.5)
    assert result.matching is not None and result.pad is not None
    assert result.matching.threshold == nextafter(0.2, float("inf"))
    assert result.matching.calibration.fmr.value == 0.5
    assert result.matching.calibration.fnmr.value == 0.0
    assert result.matching.test.fmr.value == 1.0
    assert result.matching.test.fte.value == 1 / 3
    assert result.pad.threshold == nextafter(0.4, float("inf"))
    assert result.pad.calibration.apcer.value == 0.5
    assert result.pad.test.apcer.value == 1.0
    assert result.pad.test.fte.value == 1 / 3
    assert "0.2" not in repr(result)


def test_calibration_rejects_rows_from_other_prepared_contract() -> None:
    matching, pad_rows = fixtures()
    with pytest.raises(ManifestError, match="^benchmark_manifest_invalid$"):
        calibrate_and_test(
            matching, pad_rows, max_fmr=0.5, max_apcer=0.5,
            expected_matching_score_provenance=ScoreProvenance(key(888), key(889)),
            expected_pad_score_provenance=SCORE_PROVENANCE,
        )


def test_test_scores_do_not_change_selected_cutoff() -> None:
    matching, pad_rows = fixtures()
    first = calibrate_and_test(matching, pad_rows, max_fmr=0.5, max_apcer=0.5)
    matching[5] = replace(matching[5], trial=MatchTrial(MatchLabel.IMPOSTOR, 0.99))
    pad_rows[4] = replace(pad_rows[4], trial=PadTrial(PadLabel.ATTACK, 0.99))
    second = calibrate_and_test(matching, pad_rows, max_fmr=0.5, max_apcer=0.5)
    assert first.matching.threshold == second.matching.threshold
    assert first.pad.threshold == second.pad.threshold


def test_subject_leak_is_rejected_before_calibration() -> None:
    matching, pad_rows = fixtures()
    pad_rows[3] = replace(pad_rows[3], subject_key=key(20))
    with pytest.raises(ManifestError, match="^benchmark_manifest_invalid$"):
        calibrate_and_test(matching, pad_rows, max_fmr=0.5, max_apcer=0.5)


def test_unattainable_zero_error_target_at_maximum_score() -> None:
    matching, _ = fixtures()
    matching[1] = replace(matching[1], trial=MatchTrial(MatchLabel.IMPOSTOR, 1.0))
    with pytest.raises(CalibrationError, match="^calibration_target_unattainable$"):
        calibrate_and_test(matching, [], max_fmr=0.0)


@pytest.mark.parametrize("target", [-0.1, 1.1, True, float("nan")])
def test_invalid_target_rejected(target: float) -> None:
    matching, _ = fixtures()
    with pytest.raises(CalibrationError, match="^calibration_input_invalid$"):
        calibrate_and_test(matching, [], max_fmr=target)


def test_missing_calibration_class_is_not_assumed_zero_error() -> None:
    matching, _ = fixtures()
    matching[1] = replace(matching[1], trial=MatchTrial(MatchLabel.IMPOSTOR, None))
    matching[2] = replace(matching[2], trial=MatchTrial(MatchLabel.IMPOSTOR, None))
    with pytest.raises(CalibrationError, match="^calibration_input_invalid$"):
        calibrate_and_test(matching, [], max_fmr=0.0)


def test_tied_negative_scores_cannot_be_partially_accepted() -> None:
    matching, _ = fixtures()
    matching[2] = replace(matching[2], trial=MatchTrial(MatchLabel.IMPOSTOR, 0.2))
    result = calibrate_and_test(matching, [], max_fmr=0.5)
    assert result.matching.threshold == nextafter(0.2, float("inf"))
    assert result.matching.calibration.fmr.value == 0.0


def test_no_implicit_target_for_present_modality() -> None:
    matching, pad_rows = fixtures()
    with pytest.raises(CalibrationError, match="^calibration_input_invalid$"):
        calibrate_and_test(matching, pad_rows, max_fmr=0.0)


def test_bad_score_rejected_before_cutoff_selection() -> None:
    matching, _ = fixtures()
    matching[0] = replace(matching[0], trial=MatchTrial(MatchLabel.GENUINE, float("nan")))
    with pytest.raises(ValueError, match="^benchmark_input_invalid$"):
        calibrate_and_test(matching, [], max_fmr=0.0)



def test_pad_attack_slices_keep_unknown_and_missing_separate() -> None:
    matching, pad_rows = fixtures()
    pad_rows.extend([
        replace(
            pad(14, Split.TEST, 30, PadLabel.ATTACK, 0.8),
            attack_type=AttackType.SCREEN,
        ),
        replace(
            pad(15, Split.TEST, 31, PadLabel.ATTACK, 0.1),
            attack_type=AttackType.PRINT,
        ),
        replace(
            pad(16, Split.TEST, 30, PadLabel.ATTACK, 0.7),
            attack_type=AttackType.UNKNOWN,
        ),
    ])
    result = calibrate_and_test(matching, pad_rows, max_fmr=0.5, max_apcer=0.5)
    assert result.pad is not None
    slices = {item.attack_type: item for item in result.pad.attack_test}
    assert (slices[AttackType.REPLAY].apcer.numerator, slices[AttackType.REPLAY].apcer.denominator) == (1, 1)
    assert (slices[AttackType.REPLAY].failure_to_evaluate.numerator, slices[AttackType.REPLAY].failure_to_evaluate.denominator) == (1, 2)
    assert slices[AttackType.SCREEN].apcer.value == 1.0
    assert slices[AttackType.PRINT].apcer.value == 0.0
    assert slices[AttackType.UNKNOWN].apcer.value == 1.0
    assert slices[AttackType.GENERATED].apcer.value is None
    assert sum(item.apcer.numerator for item in slices.values()) == result.pad.test.apcer.numerator
    assert sum(item.apcer.denominator for item in slices.values()) == result.pad.test.apcer.denominator
