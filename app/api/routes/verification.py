"""Local operator evidence API; session persistence remains a later package."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.api.verification_service import LocalVerificationService, build_local_service
from app.api.routes import decision_settings
from app.common.errors import not_implemented
from app.contours.identity.face_selection_config import load_face_selection_config
from app.contours.identity.sampling_config import load_sampling_config

router = APIRouter(prefix="/api/v1/verification", tags=["verification"])
_ROOT = Path(__file__).resolve().parents[3]
_PHOTO_MAX = 10_000_000
_VIDEO_MAX = 100_000_000


class FramePreview(BaseModel):
    index: int
    timestamp_seconds: float
    image_data_url: str = Field(repr=False)


class CheckResponse(BaseModel):
    status: str
    reason_codes: list[str]
    matching_score: float | None
    matching_calibrated: bool
    matching_pilot_active: bool
    matching_band: Literal["low", "borderline", "high"] | None
    pad_state: str
    pad_calibrated: bool
    pad_pilot_active: bool = False
    quality_state: Literal["sufficient", "insufficient"] = "insufficient"
    analyzed_frame_count: int = 0
    eligible_frame_count: int = 0
    quality_rejected_count: int = 0
    no_face_frame_count: int = 0
    multiple_faces_frame_count: int = 0
    first_multiple_faces_timestamp_seconds: float | None = None
    invalid_geometry_frame_count: int = 0
    face_too_small_count: int = 0
    low_detector_confidence_count: int = 0
    low_sharpness_count: int = 0
    selected_frame_count: int
    selected_frames: list[FramePreview]


class ReferenceCheckResponse(BaseModel):
    state: str
    reason_code: str | None
    quality_calibrated: bool


@lru_cache(maxsize=1)
def _cached_service(model_dir: str) -> LocalVerificationService:
    return build_local_service(Path(model_dir))


def get_local_service() -> LocalVerificationService:
    model_dir = os.environ.get("UKZ17_MODEL_DIR")
    if not model_dir:
        raise HTTPException(status_code=503, detail="local_models_unconfigured")
    try:
        return _cached_service(model_dir)
    except Exception:
        raise HTTPException(status_code=503, detail="local_models_unavailable") from None


def _no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store, private"
    response.headers["Pragma"] = "no-cache"


def _check_signature(path: Path, kind: str) -> None:
    try:
        with path.open("rb") as stream:
            header = stream.read(12)
    except OSError:
        raise HTTPException(status_code=422, detail="media_invalid") from None
    if kind == "photo":
        valid = header.startswith(b"\xff\xd8\xff") or header.startswith(b"\x89PNG\r\n\x1a\n")
    else:
        valid = len(header) >= 8 and header[4:8] == b"ftyp"
    if not valid:
        raise HTTPException(status_code=415, detail="media_type_unsupported")


def _require_binary(request: Request) -> None:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
        raise HTTPException(status_code=415, detail="media_type_unsupported")


async def _save_single(request: Request, path: Path, max_bytes: int) -> None:
    _require_binary(request)
    count = 0
    try:
        with path.open("xb") as target:
            async for chunk in request.stream():
                count += len(chunk)
                if count > max_bytes:
                    raise HTTPException(status_code=413, detail="media_too_large")
                target.write(chunk)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=422, detail="media_invalid") from None
    if count == 0:
        raise HTTPException(status_code=422, detail="media_invalid")


async def _save_pair(
    request: Request, photo_path: Path, video_path: Path,
    photo_bytes: int, video_bytes: int,
) -> None:
    _require_binary(request)
    if photo_bytes < 1 or video_bytes < 1:
        raise HTTPException(status_code=422, detail="media_invalid")
    if photo_bytes > _PHOTO_MAX or video_bytes > _VIDEO_MAX:
        raise HTTPException(status_code=413, detail="media_too_large")
    expected = photo_bytes + video_bytes
    received = 0
    try:
        with photo_path.open("xb") as photo, video_path.open("xb") as video:
            async for chunk in request.stream():
                if received + len(chunk) > expected:
                    raise HTTPException(status_code=422, detail="media_length_mismatch")
                take_photo = min(len(chunk), max(0, photo_bytes - received))
                if take_photo:
                    photo.write(chunk[:take_photo])
                if take_photo < len(chunk):
                    video.write(chunk[take_photo:])
                received += len(chunk)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=422, detail="media_invalid") from None
    if received != expected:
        raise HTTPException(status_code=422, detail="media_length_mismatch")
    _check_signature(photo_path, "photo")
    _check_signature(video_path, "video")


_BINARY_BODY = {"requestBody": {"required": True, "content": {
    "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
}}}


@router.get("/config")
def verification_config(response: Response) -> dict:
    """Read-only operator resource settings; protected drafts stay private."""
    _no_store(response)
    sampling = load_sampling_config(
        _ROOT / "configs/quality_profiles/frame_sampling_v0.example.yaml"
    )
    revision, thresholds = decision_settings.registry.read()
    return {
        "model_directory_set": bool(os.environ.get("UKZ17_MODEL_DIR")),
        "photo_max_bytes": _PHOTO_MAX,
        "video_max_bytes": _VIDEO_MAX,
        "video_max_duration_seconds": 240,
        "video_max_frame_pixels": sampling.limits.max_frame_pixels,
        "frames_for_analysis": thresholds.frames_for_analysis,
        "candidate_frames": thresholds.candidate_frames,
        "min_blur_variance": thresholds.min_blur_variance,
        "min_face_edge_px": thresholds.min_face_edge_px,
        "min_detection_confidence": thresholds.min_detection_confidence,
        "matching_accept_at_or_above": thresholds.matching_accept_at_or_above,
        "matching_reject_below": thresholds.matching_reject_below,
        "pad_bona_fide_at_or_above": thresholds.pad_bona_fide_at_or_above,
        "thresholds_revision": revision,
        "thresholds_effective": True,
        "matching_pilot_effective": (thresholds.matching_reject_below is not None
                                     and thresholds.matching_accept_at_or_above is not None),
    }


@router.post("/reference-check", response_model=ReferenceCheckResponse,
             openapi_extra=_BINARY_BODY)
async def reference_check(
    request: Request,
    response: Response,
    service: LocalVerificationService = Depends(get_local_service),
) -> dict:
    _no_store(response)
    with TemporaryDirectory(prefix="ukz17-reference-") as directory:
        path = Path(directory) / "reference.jpg"
        await _save_single(request, path, _PHOTO_MAX)
        _check_signature(path, "photo")
        return await run_in_threadpool(service.inspect_reference, path,
                                       decision_settings.registry.read()[1])


@router.post("/check", response_model=CheckResponse,
             openapi_extra=_BINARY_BODY)
async def check_uploaded_pair(
    request: Request,
    response: Response,
    photo_bytes: int = Header(..., alias="X-Photo-Bytes"),
    video_bytes: int = Header(..., alias="X-Video-Bytes"),
    service: LocalVerificationService = Depends(get_local_service),
) -> dict:
    _no_store(response)
    with TemporaryDirectory(prefix="ukz17-check-") as directory:
        root = Path(directory)
        photo_path = root / "reference.jpg"
        video_path = root / "probe.mp4"
        await _save_pair(request, photo_path, video_path, photo_bytes, video_bytes)
        thresholds = decision_settings.registry.read()[1]
        return await run_in_threadpool(service.check, photo_path, video_path, thresholds)


@router.post("/sessions")
def create_session() -> dict:
    raise not_implemented(
        "not_implemented", "Session creation lands in work packages P3/P6"
    )


@router.post("/sessions/{session_id}/complete")
def complete_session(session_id: UUID) -> dict:
    # Приём видеопотока: обработка в памяти/ephemeral buffer, raw media
    # в обычное хранилище и логи не попадает (ТЗ раздел 3.2).
    raise not_implemented(
        "not_implemented", "Video completion lands in work packages P3/P4"
    )


@router.get("/sessions/{session_id}")
def get_session(session_id: UUID) -> dict:
    raise not_implemented(
        "not_implemented", "Session status lands in work package P6"
    )
