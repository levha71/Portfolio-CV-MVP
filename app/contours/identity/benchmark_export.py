"""Explicit aggregate-only JSON export to a caller-approved local directory."""

from __future__ import annotations

import json
import os
from math import isfinite
from pathlib import Path

from app.contours.identity.benchmark_protocol import (
    AttackType, LabelOrigin, ManifestAudit, ScoreProvenance,
)
from app.contours.identity.benchmark_report import (
    BenchmarkReport, MatchingSplitReport, PadAttackSliceReport,
    PadSplitReport, RateReport,
)


SCHEMA_VERSION = "ukz17_aggregate_v1"


class ExportError(ValueError):
    """Fixed diagnostic without local paths, trial keys, or scores."""

    def __init__(self) -> None:
        super().__init__("benchmark_export_invalid")


def _digest(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _fraction(value: object, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    if type(value) is not float or not isfinite(value) or not 0 <= value <= 1:
        raise ExportError
    return value


def _score_provenance(value: ScoreProvenance | None) -> dict | None:
    if value is None:
        return None
    if (type(value) is not ScoreProvenance
            or not _digest(value.model_bundle_sha256)
            or not _digest(value.score_contract_sha256)):
        raise ExportError
    return {
        "model_bundle_sha256": value.model_bundle_sha256,
        "score_contract_sha256": value.score_contract_sha256,
    }


def _rate(value: RateReport) -> dict:
    if (type(value) is not RateReport
            or type(value.numerator) is not int
            or type(value.denominator) is not int
            or not 0 <= value.numerator <= value.denominator
            or value.interval_method != "wilson_binomial_independent_trials"):
        raise ExportError
    fraction = _fraction(value.value, optional=True)
    lower = _fraction(value.lower_95, optional=True)
    upper = _fraction(value.upper_95, optional=True)
    if value.denominator == 0:
        if any(item is not None for item in (fraction, lower, upper)):
            raise ExportError
    elif (fraction is None or lower is None or upper is None
          or not lower <= fraction <= upper
          or abs(fraction - value.numerator / value.denominator) > 1e-12):
        raise ExportError
    return {
        "numerator": value.numerator, "denominator": value.denominator,
        "value": fraction, "lower_95": lower, "upper_95": upper,
        "interval_method": value.interval_method,
    }


def _matching(value: MatchingSplitReport | None) -> dict | None:
    if value is None:
        return None
    if type(value) is not MatchingSplitReport:
        raise ExportError
    return {
        "fmr": _rate(value.fmr), "fnmr": _rate(value.fnmr),
        "tar": _rate(value.tar),
        "failure_to_evaluate": _rate(value.failure_to_evaluate),
    }


def _pad(value: PadSplitReport | None) -> dict | None:
    if value is None:
        return None
    if type(value) is not PadSplitReport or type(value.attack_slices) is not tuple:
        raise ExportError
    slices = []
    seen = set()
    for item in value.attack_slices:
        if (type(item) is not PadAttackSliceReport
                or type(item.attack_type) is not AttackType
                or item.attack_type in seen):
            raise ExportError
        seen.add(item.attack_type)
        slices.append({
            "attack_type": item.attack_type.value,
            "apcer": _rate(item.apcer),
            "failure_to_evaluate": _rate(item.failure_to_evaluate),
        })
    if seen != set(AttackType):
        raise ExportError
    return {
        "apcer": _rate(value.apcer), "bpcer": _rate(value.bpcer),
        "failure_to_evaluate": _rate(value.failure_to_evaluate),
        "acer": _fraction(value.acer, optional=True),
        "attack_slices": slices,
    }


def render_aggregate_report_json(report: BenchmarkReport) -> bytes:
    """Render a stable allowlisted schema; never serialize arbitrary objects."""
    if type(report) is not BenchmarkReport or type(report.audit) is not ManifestAudit:
        raise ExportError
    audit = report.audit
    counts = (
        audit.calibration_matching, audit.test_matching,
        audit.calibration_pad, audit.test_pad, audit.subject_count,
    )
    if (any(type(count) is not int or count < 0 for count in counts)
            or type(audit.label_origin) is not LabelOrigin
            or report.confidence_level != 0.95
            or report.interpretation != "illustrative_binomial_only"):
        raise ExportError
    has_matching = audit.calibration_matching > 0 and audit.test_matching > 0
    has_pad = audit.calibration_pad > 0 and audit.test_pad > 0
    matching_fields = (
        report.matching_calibration, report.matching_test,
        report.matching_target_fmr, audit.matching_score_provenance,
    )
    pad_fields = (
        report.pad_calibration, report.pad_test, audit.pad_score_provenance,
    )
    if (audit.subject_count == 0 or not (has_matching or has_pad)
            or (has_matching and any(item is None for item in matching_fields))
            or (not has_matching and (audit.calibration_matching or audit.test_matching
                                      or any(item is not None for item in matching_fields)))
            or (has_pad and any(item is None for item in pad_fields))
            or (not has_pad and (audit.calibration_pad or audit.test_pad
                                 or any(item is not None for item in pad_fields)))):
        raise ExportError
    payload = {
        "schema_version": SCHEMA_VERSION,
        "audit": {
            "calibration_matching": audit.calibration_matching,
            "test_matching": audit.test_matching,
            "calibration_pad": audit.calibration_pad,
            "test_pad": audit.test_pad,
            "subject_count": audit.subject_count,
            "label_origin": audit.label_origin.value,
            "matching_score_provenance": _score_provenance(audit.matching_score_provenance),
            "pad_score_provenance": _score_provenance(audit.pad_score_provenance),
        },
        "matching_target_fmr": _fraction(report.matching_target_fmr, optional=True),
        "matching_calibration": _matching(report.matching_calibration),
        "matching_test": _matching(report.matching_test),
        "pad_calibration": _pad(report.pad_calibration),
        "pad_test": _pad(report.pad_test),
        "confidence_level": report.confidence_level,
        "interpretation": report.interpretation,
    }
    try:
        return (json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           indent=2, allow_nan=False) + "\n").encode("utf-8")
    except Exception:
        raise ExportError from None


def validate_aggregate_destination(destination: Path, *, allowed_root: Path) -> None:
    """Check the intended local output before any benchmark media is read."""
    try:
        if not isinstance(destination, Path) or not isinstance(allowed_root, Path):
            raise ExportError
        root = allowed_root.resolve(strict=True)
        parent = destination.parent.resolve(strict=True)
        if (not root.is_dir() or not parent.is_relative_to(root)
                or destination.suffix.lower() != ".json"
                or os.path.lexists(destination)):
            raise ExportError
    except Exception:
        raise ExportError from None


def write_aggregate_report_json(
    report: BenchmarkReport, destination: Path, *, allowed_root: Path,
) -> None:
    """Create one local JSON file under an existing root, without overwrite."""
    validate_aggregate_destination(destination, allowed_root=allowed_root)
    content = render_aggregate_report_json(report)
    created = False
    try:
        with destination.open("xb") as output:
            created = True
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
    except Exception:
        if created:
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                pass
        raise ExportError from None
