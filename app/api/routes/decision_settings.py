"""Local-only MVP decision and quality settings."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from urllib.parse import urlsplit

from app.contours.identity.decision_thresholds import (
    DraftDecisionThresholds, DraftThresholdRegistry, load_draft_thresholds,
)
from pathlib import Path

router = APIRouter(prefix="/api/v1/decision-settings", tags=["governance"])
_DEFAULT = Path(__file__).resolve().parents[3] / "configs/decision/thresholds_draft_v0.example.yaml"
_LOCAL = Path(__file__).resolve().parents[3] / "data/local/decision_settings.json"
registry = DraftThresholdRegistry(load_draft_thresholds(_DEFAULT), _LOCAL)


def require_local_operator(request: Request) -> None:
    """Keep unauthenticated MVP edits on this machine and local browser origins."""
    loopback = {"127.0.0.1", "::1", "localhost"}
    if (request.client is None or request.client.host not in loopback
            or request.url.hostname not in loopback):
        raise HTTPException(status_code=403, detail="local_settings_only")
    origin = request.headers.get("origin")
    if origin:
        try:
            parsed = urlsplit(origin)
            allowed = (parsed.scheme in {"http", "https"}
                       and parsed.hostname in loopback
                       and not parsed.username and not parsed.password
                       and parsed.path in {"", "/"})
        except ValueError:
            allowed = False
        if not allowed:
            raise HTTPException(status_code=403, detail="local_settings_only")


Score = Annotated[float, Field(strict=True, ge=-1, le=1)]
PadScore = Annotated[float, Field(strict=True, ge=0, le=1)]


class DecisionSettingsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    matching_reject_below: Score | None
    matching_accept_at_or_above: Score | None
    pad_bona_fide_at_or_above: PadScore | None
    min_blur_variance: float = Field(strict=True, ge=0, le=5000)
    min_face_edge_px: int = Field(strict=True, ge=16, le=512)
    min_detection_confidence: float = Field(strict=True, ge=0, le=1)
    frames_for_analysis: int = Field(strict=True, ge=5, le=8)
    candidate_frames: int = Field(strict=True, ge=5, le=100)

    @model_validator(mode="after")
    def valid_band(self) -> "DecisionSettingsBody":
        if (self.matching_reject_below is not None
                and self.matching_accept_at_or_above is not None
                and self.matching_reject_below >= self.matching_accept_at_or_above):
            raise ValueError("decision_thresholds_invalid")
        if self.candidate_frames < self.frames_for_analysis:
            raise ValueError("decision_thresholds_invalid")
        return self


class DecisionSettingsUpdate(DecisionSettingsBody):
    expected_revision: int = Field(strict=True, ge=0)


class DecisionSettingsView(DecisionSettingsBody):
    revision: int
    status: str = "draft"
    effective: bool = True
    is_default: bool
    default_values: dict[str, float | int | None]


def _view(revision: int, value: DraftDecisionThresholds) -> DecisionSettingsView:
    defaults = registry.defaults()
    fields = ("matching_reject_below", "matching_accept_at_or_above",
              "pad_bona_fide_at_or_above", "min_blur_variance", "min_face_edge_px",
              "min_detection_confidence", "frames_for_analysis", "candidate_frames")
    return DecisionSettingsView(revision=revision, profile_id=value.profile_id,
                                version=value.version,
                                **{key: getattr(value, key) for key in fields},
                                is_default=value == defaults,
                                default_values={key: getattr(defaults, key) for key in fields})


@router.get("", response_model=DecisionSettingsView)
def get_decision_settings(response: Response,
                          _: None = Depends(require_local_operator)) -> DecisionSettingsView:
    response.headers["Cache-Control"] = "no-store, private"
    return _view(*registry.read())


@router.put("", response_model=DecisionSettingsView)
def update_decision_settings(body: DecisionSettingsUpdate, response: Response,
                             _: None = Depends(require_local_operator)) -> DecisionSettingsView:
    response.headers["Cache-Control"] = "no-store, private"
    value = DraftDecisionThresholds(**body.model_dump(exclude={"expected_revision"}))
    try:
        revision = registry.replace(body.expected_revision, value)
    except ValueError as error:
        if str(error) == "decision_thresholds_persist_failed":
            raise HTTPException(status_code=503, detail=str(error)) from None
        raise HTTPException(status_code=409, detail=str(error)) from None
    return _view(revision, value)


class RestoreBody(BaseModel):
    expected_revision: int = Field(strict=True, ge=0)


@router.post("/restore-defaults", response_model=DecisionSettingsView)
def restore_decision_settings(body: RestoreBody, response: Response,
                              _: None = Depends(require_local_operator)) -> DecisionSettingsView:
    response.headers["Cache-Control"] = "no-store, private"
    try:
        revision = registry.restore_defaults(body.expected_revision)
    except ValueError as error:
        status = 503 if str(error) == "decision_thresholds_persist_failed" else 409
        raise HTTPException(status_code=status, detail=str(error)) from None
    return _view(revision, registry.read()[1])
