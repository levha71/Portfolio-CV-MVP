"""Numeric local settings persist; stale and invalid writes fail closed."""

from dataclasses import replace

import pytest

from app.contours.identity.decision_thresholds import (
    DraftDecisionThresholds, DraftThresholdRegistry,
)


def test_local_settings_survive_restart_and_reject_stale_revision(tmp_path) -> None:
    initial = DraftDecisionThresholds("pilot", "0.2.0", 0.27, 0.32, None)
    path = tmp_path / "decision_settings.json"
    registry = DraftThresholdRegistry(initial, path)
    modified = DraftDecisionThresholds("pilot", "0.2.1", 0.22, 0.35, None)
    assert registry.replace(0, modified) == 1
    assert DraftThresholdRegistry(initial, path).read() == (1, modified)
    with pytest.raises(ValueError, match="decision_thresholds_revision_conflict"):
        registry.replace(0, modified)
    assert registry.replace(1, DraftDecisionThresholds("pilot", "0.2.1", 0.22, 0.35, 0.5)) == 2
    assert registry.is_default() is False
    assert registry.restore_defaults(2) == 3
    assert registry.is_default() is True
    assert DraftThresholdRegistry(initial, path).read() == (3, initial)


def test_previous_restored_default_upgrades_without_overwriting_custom_pad(tmp_path) -> None:
    current = DraftDecisionThresholds("ukz17", "0.5.0", 0.27, 0.32, 0.1,
                                      min_face_edge_px=64)
    previous = replace(current, version="0.3.0", pad_bona_fide_at_or_above=0.4,
                       min_face_edge_px=80)
    path = tmp_path / "decision_settings.json"
    old_registry = DraftThresholdRegistry(previous, path)
    old_registry.replace(0, previous)
    upgraded = DraftThresholdRegistry(current, path)
    assert upgraded.read() == (2, current)
    assert upgraded.is_default() is True
    assert DraftThresholdRegistry(current, path).read() == (2, current)

    custom = replace(previous, matching_reject_below=0.25)
    upgraded.replace(2, custom)
    preserved = DraftThresholdRegistry(current, path)
    assert preserved.read() == (3, custom)
    assert preserved.is_default() is False
    assert preserved.restore_defaults(3) == 4
    assert preserved.read() == (4, current)


def test_previous_quality_default_upgrades_but_custom_edge_is_preserved(tmp_path) -> None:
    current = DraftDecisionThresholds("ukz17", "0.5.0", 0.27, 0.32, 0.1,
                                      min_face_edge_px=64)
    previous = replace(current, version="0.4.0", min_face_edge_px=80)
    path = tmp_path / "decision_settings.json"
    DraftThresholdRegistry(previous, path).replace(0, previous)
    upgraded = DraftThresholdRegistry(current, path)
    assert upgraded.read() == (2, current)
    custom = replace(previous, min_face_edge_px=72)
    upgraded.replace(2, custom)
    preserved = DraftThresholdRegistry(current, path)
    assert preserved.read() == (3, custom)
    assert not preserved.is_default()
