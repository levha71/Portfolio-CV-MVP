"""Local frame-crop ONNX PAD scorer; temporal replay detection is not implemented."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import ceil, floor, isfinite
from numbers import Real
from pathlib import Path
from re import fullmatch
from typing import Any

from app.contours.identity.pad import PadInput
from app.contours.identity.local_file import LocalFileError, resolve_local_file


class OnnxPadError(Exception):
    """Fixed reason code without model paths, pixels, boxes or raw outputs."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True, repr=False)
class PadModelSpec:
    model_path: Path
    expected_sha256: str
    license_review_ref: str
    input_size: tuple[int, int]
    color_order: str
    channel_mean: tuple[float, float, float]
    pixel_scale: float
    crop_scale: float
    output_dimensions: int
    bona_fide_index: int
    output_kind: str
    max_model_bytes: int
    crop_policy: str = field(default="center_clip", kw_only=True)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.model_path, Path)
            or not isinstance(self.expected_sha256, str)
            or not fullmatch(r"[0-9a-fA-F]{64}", self.expected_sha256)
            or not isinstance(self.license_review_ref, str)
            or not self.license_review_ref.strip()
            or self.color_order not in ("RGB", "BGR")
            or self.output_kind not in ("logits", "probabilities")
            or self.crop_policy not in ("center_clip", "minivision_shift")
        ):
            raise ValueError("onnx_pad_config_invalid")
        if (
            not isinstance(self.input_size, tuple)
            or len(self.input_size) != 2
            or any(type(value) is not int or not 1 <= value <= 512 for value in self.input_size)
            or type(self.output_dimensions) is not int
            or not 2 <= self.output_dimensions <= 16
            or type(self.bona_fide_index) is not int
            or not 0 <= self.bona_fide_index < self.output_dimensions
            or type(self.max_model_bytes) is not int
            or not 1 <= self.max_model_bytes <= 1_000_000_000
        ):
            raise ValueError("onnx_pad_config_invalid")
        if (
            not isinstance(self.channel_mean, tuple)
            or len(self.channel_mean) != 3
            or any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x)
                   for x in self.channel_mean)
            or isinstance(self.pixel_scale, bool)
            or not isinstance(self.pixel_scale, Real)
            or not isfinite(self.pixel_scale)
            or self.pixel_scale <= 0
            or isinstance(self.crop_scale, bool)
            or not isinstance(self.crop_scale, Real)
            or not isfinite(self.crop_scale)
            or not 1 <= self.crop_scale <= 3
        ):
            raise ValueError("onnx_pad_config_invalid")


def _verified_model(spec: PadModelSpec) -> Path:
    try:
        path = spec.model_path
        if (
            path.suffix.lower() != ".onnx"
        ):
            raise OnnxPadError("model_unavailable")
        path = resolve_local_file(path)
        size = path.stat().st_size
        if size < 1 or size > spec.max_model_bytes:
            raise OnnxPadError("model_unavailable")
        digest = sha256()
        bytes_read = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                bytes_read += len(chunk)
                if bytes_read > spec.max_model_bytes:
                    raise OnnxPadError("model_unavailable")
                digest.update(chunk)
        if bytes_read != size:
            raise OnnxPadError("model_unavailable")
        if digest.hexdigest().lower() != spec.expected_sha256.lower():
            raise OnnxPadError("model_integrity_failed")
        return path
    except OnnxPadError:
        raise
    except (LocalFileError, OSError):
        raise OnnxPadError("model_unavailable") from None


class OnnxFramePad:
    """Median of local face-crop scores; no temporal/replay or PAD pass claim."""

    def __init__(self, spec: PadModelSpec, *, session: Any = None) -> None:
        injected_session = session is not None
        model_path = _verified_model(spec)
        if session is None:
            try:
                import onnxruntime
            except ImportError:
                raise OnnxPadError("pad_dependency_unavailable") from None
            try:
                session = onnxruntime.InferenceSession(
                    str(model_path), providers=["CPUExecutionProvider"]
                )
            except Exception:
                raise OnnxPadError("pad_unavailable") from None
        try:
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError
            input_info, output_info = inputs[0], outputs[0]
            width, height = spec.input_size
            if (
                input_info.shape != [1, 3, height, width]
                or len(output_info.shape) != 2
                or isinstance(output_info.shape[0], int) and output_info.shape[0] != 1
                or isinstance(output_info.shape[1], int)
                and output_info.shape[1] != spec.output_dimensions
                or input_info.type != "tensor(float)"
                or output_info.type != "tensor(float)"
            ):
                raise ValueError
            self._input_name = input_info.name
            self._output_name = output_info.name
            self._session = session
            self._spec = spec
            self._uses_injected_session = injected_session
        except Exception:
            raise OnnxPadError("model_layout_unsupported") from None

    @property
    def model_spec(self) -> PadModelSpec:
        """The verified local model specification used at initialization."""
        return self._spec

    @property
    def uses_injected_session(self) -> bool:
        return self._uses_injected_session

    def _blob(self, pixels: Any, face: Any) -> Any:
        try:
            import cv2
            import numpy as np

            if (
                not isinstance(pixels, np.ndarray)
                or pixels.dtype != np.uint8
                or pixels.ndim != 3
                or pixels.shape[2] != 3
            ):
                raise ValueError
            height, width = pixels.shape[:2]
            coords = (face.x, face.y, face.width, face.height)
            if (
                not all(isinstance(x, Real) and isfinite(x) for x in coords)
                or face.width <= 0 or face.height <= 0
                or face.x < 0 or face.y < 0
                or face.x + face.width > width
                or face.y + face.height > height
            ):
                raise ValueError
            center_x = face.x + face.width / 2
            center_y = face.y + face.height / 2
            if self._spec.crop_policy == "minivision_shift":
                # Match Minivision's _get_new_box: shrink to image bounds,
                # shift the whole crop at an edge, then include both endpoints.
                scale = min(
                    self._spec.crop_scale,
                    (height - 1) / face.height,
                    (width - 1) / face.width,
                )
                half_width = face.width * scale / 2
                half_height = face.height * scale / 2
                left_f, right_f = center_x - half_width, center_x + half_width
                top_f, bottom_f = center_y - half_height, center_y + half_height
                if left_f < 0:
                    right_f -= left_f
                    left_f = 0
                if top_f < 0:
                    bottom_f -= top_f
                    top_f = 0
                if right_f > width - 1:
                    left_f -= right_f - width + 1
                    right_f = width - 1
                if bottom_f > height - 1:
                    top_f -= bottom_f - height + 1
                    bottom_f = height - 1
                left, top = int(left_f), int(top_f)
                right, bottom = int(right_f) + 1, int(bottom_f) + 1
            else:
                half_width = face.width * self._spec.crop_scale / 2
                half_height = face.height * self._spec.crop_scale / 2
                left = max(0, floor(center_x - half_width))
                top = max(0, floor(center_y - half_height))
                right = min(width, ceil(center_x + half_width))
                bottom = min(height, ceil(center_y + half_height))
            if right <= left or bottom <= top:
                raise ValueError
            crop = cv2.resize(
                pixels[top:bottom, left:right], self._spec.input_size
            )
            image = crop[:, :, ::-1] if self._spec.color_order == "RGB" else crop
            values = (image.astype(np.float32) - np.asarray(
                self._spec.channel_mean, dtype=np.float32
            )) * self._spec.pixel_scale
            return np.ascontiguousarray(values.transpose(2, 0, 1)[None, :, :, :])
        except Exception:
            raise OnnxPadError("pad_input_invalid") from None

    def _score_one(self, blob: Any) -> float:
        try:
            outputs = self._session.run([self._output_name], {self._input_name: blob})
        except Exception:
            raise OnnxPadError("pad_unavailable") from None
        try:
            import numpy as np

            if len(outputs) != 1:
                raise ValueError
            values = np.asarray(outputs[0])
            if (
                values.shape != (1, self._spec.output_dimensions)
                or not np.issubdtype(values.dtype, np.floating)
                or not np.isfinite(values).all()
            ):
                raise ValueError
            row = values[0].astype(np.float64)
            if self._spec.output_kind == "logits":
                shifted = row - row.max()
                probabilities = np.exp(shifted)
                probabilities /= probabilities.sum()
            else:
                if (row < 0).any() or (row > 1).any() or abs(row.sum() - 1) > 0.01:
                    raise ValueError
                probabilities = row
            score = float(probabilities[self._spec.bona_fide_index])
            if not isfinite(score) or not 0 <= score <= 1:
                raise ValueError
            return score
        except Exception:
            raise OnnxPadError("pad_output_invalid") from None

    def score(self, pad_input: PadInput) -> float:
        """Score single-face sampled frames; median is uncalibrated evidence."""
        try:
            frames = pad_input.video.frames
            detections = pad_input.detections_by_frame
            if not 1 <= len(frames) <= 32 or len(detections) != len(frames):
                raise ValueError
            if any(len(faces) > 1 for faces in detections):
                raise ValueError
        except Exception:
            raise OnnxPadError("pad_input_invalid") from None
        scores = []
        for frame, faces in zip(frames, detections):
            if len(faces) == 1:
                scores.append(self._score_one(self._blob(frame.pixels, faces[0])))
        if not scores:
            raise OnnxPadError("pad_input_invalid")
        scores.sort()
        middle = len(scores) // 2
        return scores[middle] if len(scores) % 2 else (scores[middle - 1] + scores[middle]) / 2
