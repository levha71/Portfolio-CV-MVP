from dataclasses import asdict, replace
import json

import pytest

from app.contours.identity.benchmark_metrics import MatchLabel, MatchTrial, PadLabel, PadTrial
from app.contours.identity.benchmark_protocol import (
    AttackType,
    LabelOrigin,
    LabelProvenance,
    MatchManifestRow,
    PadManifestRow,
    ScoreProvenance,
    Split,
)
from app.contours.identity.cluster_bootstrap import (
    ClusterReportError,
    cluster_bootstrap_test_report,
)


def key(n: int) -> str:
    return f"{n:064x}"


PROVENANCE = LabelProvenance(key(9000), key(9001), LabelOrigin.SYNTHETIC)
SCORE_PROVENANCE = ScoreProvenance(key(9002), key(9003))


def match(n: int, split: Split, a: int, b: int, score: float | None) -> MatchManifestRow:
    label = MatchLabel.GENUINE if a == b else MatchLabel.IMPOSTOR
    return MatchManifestRow(key(n), split, key(a), key(b), MatchTrial(label, score),
                            PROVENANCE, score_provenance=SCORE_PROVENANCE)


def pad(n: int, split: Split, subject: int, label: PadLabel, score: float | None) -> PadManifestRow:
    return PadManifestRow(
        key(n), split, key(subject), PadTrial(label, score), PROVENANCE,
        AttackType.REPLAY if label is PadLabel.ATTACK else None,
        score_provenance=SCORE_PROVENANCE,
    )


def synthetic_rows(component_count: int = 12) -> tuple[list[MatchManifestRow], list[PadManifestRow]]:
    matching = [
        match(1, Split.CALIBRATION, 10, 10, 0.9),
        match(2, Split.CALIBRATION, 10, 11, 0.2),
    ]
    pad_rows = [
        pad(3, Split.CALIBRATION, 10, PadLabel.BONA_FIDE, 0.9),
        pad(4, Split.CALIBRATION, 11, PadLabel.ATTACK, 0.2),
    ]
    for i in range(component_count):
        a, b = 100 + 2 * i, 101 + 2 * i
        matching.extend([
            match(1000 + 3 * i, Split.TEST, a, a, 0.1 if i % 2 else 0.9),
            match(1001 + 3 * i, Split.TEST, a, b, 0.9 if i % 2 else 0.1),
            match(1002 + 3 * i, Split.TEST, b, b, None if i % 3 == 0 else 0.9),
        ])
        pad_rows.extend([
            pad(2000 + 2 * i, Split.TEST, a, PadLabel.ATTACK, 0.9 if i % 2 else 0.1),
            pad(2001 + 2 * i, Split.TEST, b, PadLabel.BONA_FIDE, 0.1 if i % 2 else 0.9),
        ])
    return matching, pad_rows


def test_bootstrap_is_deterministic_and_uses_subject_components() -> None:
    matching, pad_rows = synthetic_rows()
    first = cluster_bootstrap_test_report(
        matching, pad_rows, max_fmr=0.0, max_apcer=0.0, replications=200, seed=42
    )
    second = cluster_bootstrap_test_report(
        matching, pad_rows, max_fmr=0.0, max_apcer=0.0, replications=200, seed=42
    )
    assert first.test_intervals == second.test_intervals
    reversed_rows = cluster_bootstrap_test_report(
        reversed(matching), reversed(pad_rows),
        max_fmr=0.0, max_apcer=0.0, replications=200, seed=42,
    )
    assert first.test_intervals == reversed_rows.test_intervals
    assert first.test_intervals["fmr"].status == "available"
    assert first.test_intervals["fmr"].component_count == 12
    assert first.test_intervals["fmr"].valid_replicates == 200
    assert first.test_intervals["fmr"].lower_95 < 0.5 < first.test_intervals["fmr"].upper_95
    assert first.test_intervals["tar"].status == first.test_intervals["fnmr"].status
    assert first.test_intervals["tar"].lower_95 == pytest.approx(
        1 - first.test_intervals["fnmr"].upper_95
    )
    assert first.test_intervals["tar"].upper_95 == pytest.approx(
        1 - first.test_intervals["fnmr"].lower_95
    )
    assert first.test_intervals["apcer"].status == "available"
    assert first.test_intervals["matching_fte"].status == "available"
    assert first.test_intervals["pad_fte"].status == "no_outcome_variation"
    payload = json.dumps(asdict(first))
    assert key(100) not in payload
    assert "trial_key" not in payload


def test_too_few_and_connected_subjects_have_no_interval() -> None:
    matching, pad_rows = synthetic_rows(2)
    small = cluster_bootstrap_test_report(
        matching, pad_rows, max_fmr=0.0, max_apcer=0.0, replications=200
    )
    assert small.test_intervals["fmr"].status == "too_few_components"
    assert small.test_intervals["fmr"].lower_95 is None

    matching, pad_rows = synthetic_rows()
    for i in range(11):
        a = 101 + 2 * i
        b = 100 + 2 * (i + 1)
        matching.append(match(3000 + i, Split.TEST, a, b, 0.1))
    connected = cluster_bootstrap_test_report(
        matching, pad_rows, max_fmr=0.0, max_apcer=0.0, replications=200
    )
    assert connected.test_intervals["fmr"].component_count == 1
    assert connected.test_intervals["fmr"].status == "too_few_components"


def test_all_zero_errors_does_not_claim_zero_uncertainty() -> None:
    matching, pad_rows = synthetic_rows()
    matching = [
        replace(row, trial=MatchTrial(row.trial.label, 0.1))
        if row.split is Split.TEST and row.trial.label is MatchLabel.IMPOSTOR else row
        for row in matching
    ]
    result = cluster_bootstrap_test_report(
        matching, pad_rows, max_fmr=0.0, max_apcer=0.0, replications=200
    )
    assert result.aggregate.matching_test.fmr.value == 0.0
    assert result.test_intervals["fmr"].status == "no_outcome_variation"
    assert result.test_intervals["fmr"].upper_95 is None


@pytest.mark.parametrize("replications,seed", [(10, 0), (10001, 0), (200, -1), (200, True)])
def test_invalid_bootstrap_settings_rejected(replications: int, seed: int) -> None:
    matching, pad_rows = synthetic_rows(2)
    with pytest.raises(ClusterReportError, match="^cluster_report_invalid$"):
        cluster_bootstrap_test_report(
            matching, pad_rows, max_fmr=0.0, max_apcer=0.0,
            replications=replications, seed=seed,
        )

