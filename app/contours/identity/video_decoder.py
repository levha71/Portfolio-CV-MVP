"""Local-only OpenCV video intake; never logs paths, frames or decoded pixels."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from app.contours.identity.frame_sampler import (
    SamplingProfile, TemporalSamplingProfile, candidate_frame_indices,
    temporal_frame_indices,
)
from app.contours.identity.local_file import LocalFileError, resolve_local_file


class MediaDecodeError(Exception):
    """Safe, path-free error for media that cannot be evaluated."""

    def __init__(self) -> None:
        super().__init__("media_invalid")
        self.reason_code = "media_invalid"


@dataclass(frozen=True)
class VideoLimits:
    """Resource limits for local decoding; not biometric quality thresholds."""

    max_bytes: int = 100_000_000
    max_frame_pixels: int = 2_073_600
    max_duration_seconds: float = 60.0

    def __post_init__(self) -> None:
        if (
            type(self.max_bytes) is not int or self.max_bytes < 1
            or type(self.max_frame_pixels) is not int or self.max_frame_pixels < 1
            or isinstance(self.max_duration_seconds, bool)
            or not isinstance(self.max_duration_seconds, (int, float))
            or not isfinite(self.max_duration_seconds)
            or self.max_duration_seconds <= 0
        ):
            raise ValueError("video_limits_invalid")


@dataclass(frozen=True)
class VideoMetadata:
    frame_count: int
    fps: float
    width: int
    height: int
    duration_seconds: float


@dataclass(repr=False)
class SampledFrame:
    index: int
    timestamp_seconds: float
    pixels: Any = field(repr=False)


@dataclass(repr=False)
class SampledVideo:
    metadata: VideoMetadata
    frames: tuple[SampledFrame, ...] = field(repr=False)


def decode_sampled_video(
    path: Path,
    profile: SamplingProfile | TemporalSamplingProfile,
    limits: VideoLimits | None = None,
) -> SampledVideo:
    """Decode bounded candidate frames from a local file into ephemeral memory.

    The caller owns the returned frames and must discard them after processing.
    This function never uploads, persists, or logs biometric content.
    """
    limits = limits or VideoLimits()
    try:
        local_path = resolve_local_file(Path(path))
        if not 0 < local_path.stat().st_size <= limits.max_bytes:
            raise MediaDecodeError()
        import cv2  # Optional CV extra; imported only by the local video path.
    except ImportError:
        raise RuntimeError("opencv_unavailable") from None
    except (LocalFileError, OSError, TypeError, ValueError):
        raise MediaDecodeError() from None

    capture = None
    try:
        capture = cv2.VideoCapture(str(local_path))
        if not capture.isOpened():
            raise MediaDecodeError()

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        raw_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not all(isfinite(v) and v > 0 for v in (fps, raw_count, raw_width, raw_height)):
            raise MediaDecodeError()
        frame_count, width, height = int(raw_count), int(raw_width), int(raw_height)
        if frame_count <= 0 or width <= 0 or height <= 0:
            raise MediaDecodeError()
        duration = frame_count / fps
        if width * height > limits.max_frame_pixels or duration > limits.max_duration_seconds:
            raise MediaDecodeError()

        metadata = VideoMetadata(frame_count, fps, width, height, duration)
        indices = (
            temporal_frame_indices(frame_count, fps, profile)
            if isinstance(profile, TemporalSamplingProfile)
            else candidate_frame_indices(frame_count, fps, profile)
        )
        frames = []
        for index in indices:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise MediaDecodeError()
            ok, pixels = capture.read()
            if not ok or pixels is None:
                raise MediaDecodeError()
            if (
                getattr(pixels, "shape", None) != (height, width, 3)
                or getattr(pixels, "dtype", None) != "uint8"
                or type(getattr(pixels, "nbytes", None)) is not int
                or pixels.nbytes != height * width * 3
            ):
                raise MediaDecodeError()
            frames.append(SampledFrame(index, index / fps, pixels))
        return SampledVideo(metadata, tuple(frames))
    except MediaDecodeError:
        raise
    except Exception:
        # OpenCV errors may contain a local path; keep the public error fixed.
        raise MediaDecodeError() from None
    finally:
        if capture is not None:
            capture.release()
