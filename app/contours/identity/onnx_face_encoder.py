"""Local ONNX Face Encoder adapter with explicit model-specific preprocessing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from numbers import Real
from pathlib import Path
from re import fullmatch
from typing import Any

from app.contours.identity.local_file import LocalFileError, resolve_local_file


class OnnxFaceEncoderError(Exception):
    """Fixed reason code without weights, paths, pixels, or embedding values."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True, repr=False)
class EncoderModelSpec:
    model_path: Path
    expected_sha256: str
    license_review_ref: str
    input_size: tuple[int, int]
    output_dimensions: int
    color_order: str
    channel_mean: tuple[float, float, float]
    pixel_scale: float
    max_model_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, Path):
            raise ValueError("encoder_config_invalid")
        if (
            not isinstance(self.expected_sha256, str)
            or not fullmatch(r"[0-9a-fA-F]{64}", self.expected_sha256)
            or not isinstance(self.license_review_ref, str)
            or not self.license_review_ref.strip()
            or self.color_order not in ("RGB", "BGR")
        ):
            raise ValueError("encoder_config_invalid")
        if (
            not isinstance(self.input_size, tuple)
            or len(self.input_size) != 2
            or any(type(size) is not int or not 1 <= size <= 512 for size in self.input_size)
            or type(self.output_dimensions) is not int
            or not 1 <= self.output_dimensions <= 4096
            or type(self.max_model_bytes) is not int
            or not 1 <= self.max_model_bytes <= 1_000_000_000
        ):
            raise ValueError("encoder_config_invalid")
        if (
            not isinstance(self.channel_mean, tuple)
            or len(self.channel_mean) != 3
            or any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x)
                   for x in self.channel_mean)
            or isinstance(self.pixel_scale, bool)
            or not isinstance(self.pixel_scale, Real)
            or not isfinite(self.pixel_scale)
            or self.pixel_scale <= 0
        ):
            raise ValueError("encoder_config_invalid")


@dataclass(frozen=True, repr=False)
class EmbeddingVector(Sequence[float]):
    """Ephemeral vector whose default representation does not reveal values."""

    _values: tuple[float, ...] = field(repr=False)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, index: int | slice) -> float | tuple[float, ...]:
        return self._values[index]

    def __repr__(self) -> str:
        return f"EmbeddingVector(dimensions={len(self._values)})"


def _verified_model(spec: EncoderModelSpec) -> Path:
    try:
        path = spec.model_path
        if (
            path.suffix.lower() != ".onnx"
        ):
            raise OnnxFaceEncoderError("model_unavailable")
        path = resolve_local_file(path)
        size = path.stat().st_size
        if size < 1 or size > spec.max_model_bytes:
            raise OnnxFaceEncoderError("model_unavailable")
        digest = sha256()
        bytes_read = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                bytes_read += len(chunk)
                if bytes_read > spec.max_model_bytes:
                    raise OnnxFaceEncoderError("model_unavailable")
                digest.update(chunk)
        if bytes_read != size:
            raise OnnxFaceEncoderError("model_unavailable")
        if digest.hexdigest().lower() != spec.expected_sha256.lower():
            raise OnnxFaceEncoderError("model_integrity_failed")
        return path
    except OnnxFaceEncoderError:
        raise
    except (LocalFileError, OSError):
        raise OnnxFaceEncoderError("model_unavailable") from None


class OnnxFaceEncoder:
    """CPU-first adapter; injected sessions are used only by synthetic tests."""

    def __init__(self, spec: EncoderModelSpec, *, session: Any = None) -> None:
        injected_session = session is not None
        model_path = _verified_model(spec)
        if session is None:
            try:
                import onnxruntime
            except ImportError:
                raise OnnxFaceEncoderError("encoder_dependency_unavailable") from None
            try:
                session = onnxruntime.InferenceSession(
                    str(model_path), providers=["CPUExecutionProvider"]
                )
            except Exception:
                raise OnnxFaceEncoderError("encoder_unavailable") from None
        try:
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError
            input_info, output_info = inputs[0], outputs[0]
            input_shape, output_shape = input_info.shape, output_info.shape
            width, height = spec.input_size
            if (
                len(input_shape) != 4
                or isinstance(input_shape[0], int) and input_shape[0] != 1
                or input_shape[1] != 3
                or input_shape[2] != height
                or input_shape[3] != width
                or len(output_shape) != 2
                or isinstance(output_shape[0], int) and output_shape[0] != 1
                or isinstance(output_shape[1], int)
                and output_shape[1] != spec.output_dimensions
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
            raise OnnxFaceEncoderError("model_layout_unsupported") from None

    @property
    def model_spec(self) -> EncoderModelSpec:
        """The verified local model specification used at initialization."""
        return self._spec

    @property
    def uses_injected_session(self) -> bool:
        return self._uses_injected_session

    def encode(self, aligned_face: Any) -> EmbeddingVector:
        """Encode one already aligned BGR uint8 face; retain no model output."""
        try:
            import numpy as np

            width, height = self._spec.input_size
            if (
                not isinstance(aligned_face, np.ndarray)
                or aligned_face.dtype != np.uint8
                or aligned_face.shape != (height, width, 3)
            ):
                raise ValueError
            image = aligned_face[:, :, ::-1] if self._spec.color_order == "RGB" else aligned_face
            values = image.astype(np.float32)
            values = (values - np.asarray(self._spec.channel_mean, dtype=np.float32)) * self._spec.pixel_scale
            blob = np.ascontiguousarray(values.transpose(2, 0, 1)[None, :, :, :])
        except Exception:
            raise OnnxFaceEncoderError("encoder_input_invalid") from None
        try:
            outputs = self._session.run([self._output_name], {self._input_name: blob})
        except Exception:
            raise OnnxFaceEncoderError("encoder_unavailable") from None
        try:
            if len(outputs) != 1:
                raise ValueError
            vector = np.asarray(outputs[0])
            if vector.shape != (1, self._spec.output_dimensions) or not np.issubdtype(vector.dtype, np.floating):
                raise ValueError
            values = tuple(float(x) for x in vector[0])
            if not all(isfinite(x) for x in values) or not any(x != 0 for x in values):
                raise ValueError
            return EmbeddingVector(values)
        except Exception:
            raise OnnxFaceEncoderError("encoder_output_invalid") from None
