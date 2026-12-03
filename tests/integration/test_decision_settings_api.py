"""Synthetic-only FastAPI/Swagger check for draft threshold settings."""

from fastapi.testclient import TestClient

from app.api.routes import decision_settings
from app.contours.identity.decision_thresholds import (
    DraftThresholdRegistry, load_draft_thresholds,
)
from app.main import app


def test_settings_api_is_local_only_and_documented() -> None:
    client = TestClient(app)
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/api/v1/decision-settings" in schema["paths"]
    assert set(schema["paths"]["/api/v1/decision-settings"]) == {"get", "put"}
    assert "/api/v1/decision-settings/restore-defaults" in schema["paths"]
    assert client.get("/api/v1/decision-settings").status_code == 403
    assert client.put("/api/v1/decision-settings", json={
        "profile_id": "ukz17_decision_thresholds", "version": "0.2.0",
        "matching_reject_below": None, "matching_accept_at_or_above": None,
        "pad_bona_fide_at_or_above": None, "expected_revision": 0,
    }).status_code == 403


def test_authorized_draft_update_and_restore(monkeypatch) -> None:
    initial = load_draft_thresholds(decision_settings._DEFAULT)
    monkeypatch.setattr(decision_settings, "registry", DraftThresholdRegistry(initial))
    try:
        client = TestClient(app, base_url="http://127.0.0.1:8000",
                            client=("127.0.0.1", 50000))
        before = client.get("/api/v1/decision-settings")
        assert before.status_code == 200
        assert before.json()["revision"] == 0
        assert before.json()["effective"] is True
        assert before.json()["matching_reject_below"] == 0.27
        assert before.json()["matching_accept_at_or_above"] == 0.32
        assert before.json()["pad_bona_fide_at_or_above"] == 0.1
        assert before.json()["is_default"] is True
        assert client.put("/api/v1/decision-settings", json={
            "profile_id": initial.profile_id, "version": initial.version,
            "matching_reject_below": 0.1, "matching_accept_at_or_above": 0.5,
            "pad_bona_fide_at_or_above": None, "expected_revision": 0,
        }, headers={"Origin": "https://example.com"}).status_code == 403
        payload = {**{key: before.json()[key] for key in (
            "profile_id", "version", "matching_reject_below",
            "matching_accept_at_or_above", "pad_bona_fide_at_or_above",
            "min_blur_variance", "min_face_edge_px", "min_detection_confidence",
            "frames_for_analysis", "candidate_frames")},
            "matching_reject_below": 0.1, "matching_accept_at_or_above": 0.5,
            "pad_bona_fide_at_or_above": 0.5, "min_blur_variance": 50.0,
            "frames_for_analysis": 6, "candidate_frames": 100,
            "expected_revision": 0}
        updated = client.put("/api/v1/decision-settings", json=payload)
        assert updated.status_code == 200
        assert updated.json()["revision"] == 1
        assert updated.json()["effective"] is True
        assert updated.json()["is_default"] is False
        assert updated.json()["candidate_frames"] == 100
        assert client.put("/api/v1/decision-settings", json=payload).status_code == 409
        invalid = dict(payload, expected_revision=1, matching_reject_below=0.8)
        assert client.put("/api/v1/decision-settings", json=invalid).status_code == 422
        assert client.put("/api/v1/decision-settings", json=dict(
            payload, expected_revision=1, candidate_frames=101,
        )).status_code == 422
        assert client.get("/api/v1/decision-settings").json()["revision"] == 1
        assert client.get("/api/v1/verification/config").json()["matching_accept_at_or_above"] == 0.5
        assert client.get("/api/v1/verification/config").json()["frames_for_analysis"] == 6
        assert client.get("/api/v1/verification/config").json()["candidate_frames"] == 100
        restored = client.post("/api/v1/decision-settings/restore-defaults",
                               json={"expected_revision": 1})
        assert restored.status_code == 200
        assert restored.json()["is_default"] is True
        assert restored.json()["pad_bona_fide_at_or_above"] == 0.1
    finally:
        app.dependency_overrides.clear()
