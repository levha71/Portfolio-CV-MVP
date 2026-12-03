"""Aggregate export safety independent of optional CV/ONNX packages."""

from dataclasses import replace
import json

import pytest

from app.contours.identity.benchmark_export import ExportError, render_aggregate_report_json
from app.contours.identity.benchmark_metrics import MatchLabel, MatchTrial
from app.contours.identity.benchmark_protocol import (
    LabelOrigin, LabelProvenance, MatchManifestRow, ScoreProvenance, Split,
)
from app.contours.identity.benchmark_report import summarize_benchmark
from app.contours.identity.threshold_calibration import calibrate_and_test


def _key(number: int) -> str:
    return f"{number:064x}"


def test_export_allowlist_rejects_trial_data_in_nested_report() -> None:
    label = LabelProvenance(_key(90), _key(91), LabelOrigin.SYNTHETIC)
    score = ScoreProvenance(_key(92), _key(93))
    rows = [
        MatchManifestRow(_key(1), Split.CALIBRATION, _key(10), _key(10),
                         MatchTrial(MatchLabel.GENUINE, 0.91), label,
                         score_provenance=score),
        MatchManifestRow(_key(2), Split.CALIBRATION, _key(10), _key(11),
                         MatchTrial(MatchLabel.IMPOSTOR, 0.12), label,
                         score_provenance=score),
        MatchManifestRow(_key(3), Split.TEST, _key(20), _key(20),
                         MatchTrial(MatchLabel.GENUINE, 0.89), label,
                         score_provenance=score),
        MatchManifestRow(_key(4), Split.TEST, _key(20), _key(21),
                         MatchTrial(MatchLabel.IMPOSTOR, None), label,
                         score_provenance=score),
    ]
    report = summarize_benchmark(calibrate_and_test(rows, [], max_fmr=0.0))
    encoded = render_aggregate_report_json(report)
    payload = json.loads(encoded)
    assert payload["schema_version"] == "ukz17_aggregate_v1"
    assert payload["matching_test"]["failure_to_evaluate"]["numerator"] == 1
    assert _key(10).encode() not in encoded
    assert b"0.91" not in encoded
    assert b"trial_key" not in encoded
    assert encoded == render_aggregate_report_json(report)

    contaminated_rate = replace(report.matching_test.fmr, numerator="private-path")
    contaminated_split = replace(report.matching_test, fmr=contaminated_rate)
    with pytest.raises(ExportError, match="^benchmark_export_invalid$"):
        render_aggregate_report_json(replace(report, matching_test=contaminated_split))
