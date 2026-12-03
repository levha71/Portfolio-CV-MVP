"""Binary local upload contract with synthetic bytes and disposable files."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.api.routes.verification import get_local_service
from app.api.verification_service import LocalVerificationService
from app.contours.identity.decision import DecisionOutcome, VerificationStatus
from app.contours.identity.decision_thresholds import DraftDecisionThresholds
from app.contours.identity.face_candidates import FaceCandidateSummary
from app.contours.identity.pipeline import LocalPipelineScores
from app.main import app

PHOTO = b"\xff\xd8\xffsynthetic-photo"
VIDEO = b"\x00\x00\x00\x18ftypisomsynthetic-video"


class FakeService:
    paths: list[Path]

    def __init__(self) -> None:
        self.paths = []

    def inspect_reference(self, photo_path: Path,
                          settings: DraftDecisionThresholds | None = None) -> dict:
        self.paths.append(photo_path)
        assert photo_path.read_bytes() == PHOTO
        return {"state": "face_found", "reason_code": None, "quality_calibrated": False}

    def check(self, photo_path: Path, video_path: Path,
              thresholds: DraftDecisionThresholds | None = None) -> dict:
        self.paths.extend((photo_path, video_path))
        assert photo_path.read_bytes() == PHOTO
        assert video_path.read_bytes() == VIDEO
        return {
            "status": "not_evaluable", "reason_codes": ["matching_uncalibrated"],
            "matching_score": 0.42, "matching_calibrated": False,
            "matching_pilot_active": thresholds is not None,
            "matching_band": "high",
            "pad_state": "uncalibrated", "pad_calibrated": False,
            "selected_frame_count": 1, "selected_frames": [{
                "index": 2, "timestamp_seconds": 1.5,
                "image_data_url": "data:image/jpeg;base64,/9j/",
            }],
        }


def test_operator_uploads_and_cleanup() -> None:
    fake = FakeService()
    app.dependency_overrides[get_local_service] = lambda: fake
    try:
        with TestClient(app) as client:
            reference = client.post(
                "/api/v1/verification/reference-check", content=PHOTO,
                headers={"Content-Type": "application/octet-stream"},
            )
            assert reference.status_code == 200
            assert reference.json()["state"] == "face_found"
            assert reference.headers["cache-control"] == "no-store, private"
            result = client.post(
                "/api/v1/verification/check", content=PHOTO + VIDEO,
                headers={"Content-Type": "application/octet-stream",
                         "X-Photo-Bytes": str(len(PHOTO)), "X-Video-Bytes": str(len(VIDEO))},
            )
            assert result.status_code == 200
            assert result.json()["selected_frames"][0]["index"] == 2
        assert all(not path.exists() for path in fake.paths)
    finally:
        app.dependency_overrides.clear()


def test_operator_upload_rejects_malformed_and_oversized() -> None:
    fake = FakeService()
    app.dependency_overrides[get_local_service] = lambda: fake
    try:
        with TestClient(app) as client:
            base = {"Content-Type": "application/octet-stream",
                    "X-Photo-Bytes": str(len(PHOTO)), "X-Video-Bytes": str(len(VIDEO))}
            assert client.post("/api/v1/verification/check", content=PHOTO, headers=base).status_code == 422
            assert client.post("/api/v1/verification/check", content=PHOTO + VIDEO + b"x", headers=base).status_code == 422
            assert client.post("/api/v1/verification/check", content=b"bad" + VIDEO,
                               headers={**base, "X-Photo-Bytes": "3"}).status_code == 415
            assert client.post("/api/v1/verification/check", content=b"",
                               headers={**base, "X-Photo-Bytes": "10000001"}).status_code == 413
            assert client.post("/api/v1/verification/reference-check", content=b"bad",
                               headers={"Content-Type": "application/octet-stream"}).status_code == 415
        assert fake.paths == []
    finally:
        app.dependency_overrides.clear()


def test_operator_config_and_openapi() -> None:
    with TestClient(app) as client:
        config = client.get("/api/v1/verification/config")
        assert config.status_code == 200
        assert config.json()["thresholds_effective"] is True
        assert config.json()["matching_pilot_effective"] is True
        assert config.json()["matching_accept_at_or_above"] == 0.32
        assert config.json()["min_face_edge_px"] == 64
        assert client.get("/docs").status_code == 200
        schema = client.get("/openapi.json").json()
        check = schema["paths"]["/api/v1/verification/check"]["post"]
        assert "application/octet-stream" in check["requestBody"]["content"]
        assert "face_too_small_count" in schema["components"]["schemas"]["CheckResponse"]["properties"]


def test_operator_api_applies_mvp_bands_and_pad_gate(monkeypatch) -> None:
    evidence = DecisionOutcome(
        VerificationStatus.NOT_EVALUABLE,
        ("matching_uncalibrated", "pad_uncalibrated"), "evidence_only_v0", "0.1.0",
    )
    technical = DecisionOutcome(
        VerificationStatus.NOT_EVALUABLE,
        ("insufficient_good_frames", "matching_unavailable", "pad_unavailable"),
        "evidence_only_v0", "0.1.0",
    )
    state = {"score": 0.1, "pad": 0.5, "outcome": evidence, "summary": None}

    def fake_pipeline(**_kwargs):
        return LocalPipelineScores(state["outcome"], state["score"], state["pad"],
                                   (), state["summary"])

    monkeypatch.setattr("app.api.verification_service.run_local_pipeline_scores", fake_pipeline)
    service = LocalVerificationService(None, None, None, None)  # type: ignore[arg-type]
    app.dependency_overrides[get_local_service] = lambda: service
    try:
        with TestClient(app) as client:
            headers = {"Content-Type": "application/octet-stream",
                       "X-Photo-Bytes": str(len(PHOTO)), "X-Video-Bytes": str(len(VIDEO))}
            for score, expected in ((0.1, "not_verified"),
                                    (0.3, "manual_review"),
                                    (0.8, "verified")):
                state["score"] = score
                response = client.post("/api/v1/verification/check",
                                       content=PHOTO + VIDEO, headers=headers)
                assert response.status_code == 200
                assert response.json()["status"] == expected
                assert response.json()["matching_pilot_active"] is True
                assert response.json()["matching_band"] == (
                    "low" if score < 0.27 else "borderline" if score < 0.32 else "high")
                assert "pad_passed_mvp" in response.json()["reason_codes"]
            state["pad"] = 0.05
            response = client.post("/api/v1/verification/check", content=PHOTO + VIDEO, headers=headers)
            assert response.json()["status"] == "manual_review"
            assert response.json()["pad_state"] == "possible_spoof"
            state["pad"] = 0.5
            state["outcome"] = technical
            response = client.post("/api/v1/verification/check",
                                   content=PHOTO + VIDEO, headers=headers)
            assert response.json()["status"] == "not_evaluable"
            assert response.json()["matching_band"] is None
            state["outcome"] = DecisionOutcome(
                VerificationStatus.NOT_EVALUABLE,
                ("matching_uncalibrated", "pad_unavailable"),
                "evidence_only_v0", "0.1.0",
            )
            response = client.post("/api/v1/verification/check",
                                   content=PHOTO + VIDEO, headers=headers)
            assert response.json()["status"] == "not_evaluable"
            assert response.json()["matching_band"] == "high"
            state["score"] = 0.039
            state["pad"] = None
            state["summary"] = FaceCandidateSummary(
                16, 5, 1, 2, 2, 6, 5,
                first_multiple_faces_timestamp_seconds=53.3,
            )
            state["outcome"] = DecisionOutcome(
                VerificationStatus.NOT_EVALUABLE,
                ("matching_uncalibrated", "pad_input_invalid"),
                "evidence_only_v0", "0.1.0",
            )
            response = client.post("/api/v1/verification/check",
                                   content=PHOTO + VIDEO, headers=headers)
            result = response.json()
            assert result["status"] == "not_evaluable"
            assert result["matching_band"] == "low"
            assert result["reason_codes"] == ["match_below_pilot_reject", "pad_multiple_faces"]
            assert result["pad_state"] == "ambiguous_faces"
            assert result["quality_state"] == "sufficient"
            assert result["multiple_faces_frame_count"] == 1
            assert result["first_multiple_faces_timestamp_seconds"] == 53.3
    finally:
        app.dependency_overrides.clear()
