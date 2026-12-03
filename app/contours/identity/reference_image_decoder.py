"""Bounded, local-only JPEG/PNG intake for a reference image."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.contours.identity.local_file import LocalFileError, resolve_local_file


class ReferenceImageDecodeError(Exception):
    """Fixed reason code without path or image content."""

    def __init__(self, reason_code: str = "reference_image_invalid") -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True)
class ReferenceImageLimits:
    max_bytes: int = 10_000_000
    max_pixels: int = 2_073_600
    max_edge_pixels: int = 4096

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value < 1
            for value in (self.max_bytes, self.max_pixels, self.max_edge_pixels)
        ):
            raise ValueError("reference_image_limits_invalid")


@dataclass(repr=False)
class DecodedReferenceImage:
    width: int
    height: int
    pixels: Any = field(repr=False)


def _image_dimensions(data: bytes) -> tuple[int, int]:
    """Inspect dimensions before asking the decoder to allocate pixel memory."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(data) < 33 or data[12:16] != b"IHDR" or int.from_bytes(data[8:12], "big") != 13:
            raise ReferenceImageDecodeError()
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if not data.startswith(b"\xff\xd8"):
        raise ReferenceImageDecodeError()
    position = 2
    while position < len(data):
        if data[position] != 0xFF:
            raise ReferenceImageDecodeError()
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position >= len(data):
            break
        marker = data[position]
        position += 1
        if marker in (0xD8, 0xD9, 0xDA):
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue
        if position + 2 > len(data):
            break
        length = int.from_bytes(data[position:position + 2], "big")
        if length < 2 or position + length > len(data):
            break
        if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
            if length < 7:
                break
            return (
                int.from_bytes(data[position + 5:position + 7], "big"),
                int.from_bytes(data[position + 3:position + 5], "big"),
            )
        position += length
    raise ReferenceImageDecodeError()


def decode_reference_image(
    path: Path, limits: ReferenceImageLimits | None = None
) -> DecodedReferenceImage:
    """Read one bounded local image into ephemeral BGR pixels; never persist or log it."""
    limits = limits or ReferenceImageLimits()
    try:
        local_path = resolve_local_file(Path(path))
        size = local_path.stat().st_size
        if size < 1 or size > limits.max_bytes:
            raise ReferenceImageDecodeError()
        with local_path.open("rb") as stream:
            data = stream.read(limits.max_bytes + 1)
        if len(data) != size or len(data) > limits.max_bytes:
            raise ReferenceImageDecodeError()
    except ReferenceImageDecodeError:
        raise
    except (LocalFileError, OSError, TypeError, ValueError):
        raise ReferenceImageDecodeError("reference_unavailable") from None

    width, height = _image_dimensions(data)
    if (
        width < 1 or height < 1
        or width > limits.max_edge_pixels or height > limits.max_edge_pixels
        or width * height > limits.max_pixels
    ):
        raise ReferenceImageDecodeError()
    try:
        import cv2
        import numpy as np
    except ImportError:
        raise RuntimeError("opencv_unavailable") from None
    try:
        pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError
        decoded_height, decoded_width = pixels.shape[:2]
        if (
            decoded_width < 1 or decoded_height < 1
            or decoded_width > limits.max_edge_pixels
            or decoded_height > limits.max_edge_pixels
            or decoded_width * decoded_height > limits.max_pixels
        ):
            raise ValueError
        return DecodedReferenceImage(decoded_width, decoded_height, pixels)
    except Exception:
        raise ReferenceImageDecodeError() from None
