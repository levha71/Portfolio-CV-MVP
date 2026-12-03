from dataclasses import replace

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
    audit_benchmark_manifest,
)


def digest(char: str) -> str:
    return char * 64


PROVENANCE = LabelProvenance(digest("a"), digest("b"), LabelOrigin.SYNTHETIC)
SCORE_PROVENANCE = ScoreProvenance(digest("a"), digest("b"))


def rows() -> tuple[list[MatchManifestRow], list[PadManifestRow]]:
    matching = [
        MatchManifestRow(digest("1"), Split.CALIBRATION, digest("c"), digest("c"),
                         MatchTrial(MatchLabel.GENUINE, 0.8), PROVENANCE,
                         score_provenance=SCORE_PROVENANCE),
        MatchManifestRow(digest("2"), Split.CALIBRATION, digest("c"), digest("d"),
                         MatchTrial(MatchLabel.IMPOSTOR, 0.2), PROVENANCE,
                         score_provenance=SCORE_PROVENANCE),
        MatchManifestRow(digest("3"), Split.TEST, digest("e"), digest("f"),
                         MatchTrial(MatchLabel.IMPOSTOR, None), PROVENANCE,
                         score_provenance=SCORE_PROVENANCE),
    ]
    pad = [
        PadManifestRow(digest("4"), Split.TEST, digest("e"),
                       PadTrial(PadLabel.ATTACK, 0.3), PROVENANCE, AttackType.REPLAY,
                       score_provenance=SCORE_PROVENANCE),
    ]
    return matching, pad


def test_audit_counts_without_exposing_subject_keys() -> None:
    matching, pad = rows()
    audit = audit_benchmark_manifest(iter(matching), iter(pad))
    assert (audit.calibration_matching, audit.test_matching,
            audit.calibration_pad, audit.test_pad) == (2, 1, 0, 1)
    assert audit.subject_count == 4
    assert audit.label_origin is LabelOrigin.SYNTHETIC
    assert audit.matching_score_provenance == SCORE_PROVENANCE
    assert audit.pad_score_provenance == SCORE_PROVENANCE
    assert digest("c") not in repr(audit)
    assert digest("c") not in repr(matching[0])


@pytest.mark.parametrize("mutation", [
    "subject_leak", "duplicate_trial", "wrong_match_label", "bad_subject_key",
    "mixed_origin", "mixed_revision", "missing_split", "attack_type_missing", "bona_fide_with_attack_type",
    "mixed_matching_model", "mixed_matching_contract", "bad_pad_score_provenance",
])
def test_rejects_invalid_or_leaky_manifest(mutation: str) -> None:
    matching, pad = rows()
    if mutation == "subject_leak":
        pad[0] = replace(pad[0], subject_key=digest("c"))
    elif mutation == "duplicate_trial":
        pad[0] = replace(pad[0], trial_key=matching[0].trial_key)
    elif mutation == "wrong_match_label":
        matching[0] = replace(matching[0], trial=MatchTrial(MatchLabel.IMPOSTOR, 0.8))
    elif mutation == "bad_subject_key":
        pad[0] = replace(pad[0], subject_key="local/path")
    elif mutation == "mixed_origin":
        pad[0] = replace(pad[0], provenance=replace(PROVENANCE, origin=LabelOrigin.ADJUDICATED))
    elif mutation == "mixed_revision":
        pad[0] = replace(pad[0], provenance=replace(PROVENANCE, dataset_revision_sha256=digest("b")))
    elif mutation == "mixed_matching_model":
        matching[1] = replace(matching[1], score_provenance=replace(SCORE_PROVENANCE, model_bundle_sha256=digest("c")))
    elif mutation == "mixed_matching_contract":
        matching[1] = replace(matching[1], score_provenance=replace(SCORE_PROVENANCE, score_contract_sha256=digest("c")))
    elif mutation == "bad_pad_score_provenance":
        pad[0] = replace(pad[0], score_provenance=replace(SCORE_PROVENANCE, model_bundle_sha256="local/path"))
    elif mutation == "attack_type_missing":
        pad[0] = replace(pad[0], attack_type=None)
    elif mutation == "bona_fide_with_attack_type":
        pad[0] = replace(pad[0], trial=PadTrial(PadLabel.BONA_FIDE, 0.3))
    else:
        matching = [replace(row, split=Split.CALIBRATION) for row in matching]
        pad = [replace(row, split=Split.CALIBRATION) for row in pad]
    with pytest.raises(ManifestError, match="^benchmark_manifest_invalid$"):
        audit_benchmark_manifest(matching, pad)


def test_source_exception_is_sanitized() -> None:
    def broken_rows():
        raise RuntimeError("person name and local path")
        yield from ()

    with pytest.raises(ManifestError, match="^benchmark_manifest_invalid$") as exc:
        audit_benchmark_manifest(broken_rows(), [])
    assert "person name" not in str(exc.value)


def test_matching_and_pad_may_use_distinct_score_contracts() -> None:
    matching, pad = rows()
    separate_pad = ScoreProvenance(digest("d"), digest("e"))
    pad[0] = replace(pad[0], score_provenance=separate_pad)
    audit = audit_benchmark_manifest(matching, pad)
    assert audit.matching_score_provenance == SCORE_PROVENANCE
    assert audit.pad_score_provenance == separate_pad


def test_missing_score_provenance_is_rejected() -> None:
    matching, pad = rows()
    matching[0] = replace(matching[0], score_provenance=None)
    with pytest.raises(ManifestError, match="^benchmark_manifest_invalid$"):
        audit_benchmark_manifest(matching, pad)


def test_mixed_pad_score_contract_is_rejected_across_splits() -> None:
    matching, pad = rows()
    pad.append(PadManifestRow(
        digest("5"), Split.CALIBRATION, digest("c"),
        PadTrial(PadLabel.BONA_FIDE, 0.7), PROVENANCE, None,
        score_provenance=replace(SCORE_PROVENANCE, score_contract_sha256=digest("f")),
    ))
    with pytest.raises(ManifestError, match="^benchmark_manifest_invalid$"):
        audit_benchmark_manifest(matching, pad)


def test_audit_can_bind_rows_to_prepared_local_score_contracts() -> None:
    matching, pad = rows()
    expected_pad = ScoreProvenance(digest("d"), digest("e"))
    pad[0] = replace(pad[0], score_provenance=expected_pad)
    audit_benchmark_manifest(
        matching, pad, expected_matching_score_provenance=SCORE_PROVENANCE,
        expected_pad_score_provenance=expected_pad,
    )
    with pytest.raises(ManifestError, match="^benchmark_manifest_invalid$"):
        audit_benchmark_manifest(
            matching, pad, expected_matching_score_provenance=expected_pad,
        )
    with pytest.raises(ManifestError, match="^benchmark_manifest_invalid$"):
        audit_benchmark_manifest(
            matching, pad, expected_pad_score_provenance="local/path",
        )
