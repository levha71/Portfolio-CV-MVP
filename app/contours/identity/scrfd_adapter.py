"""Local SCRFD ONNX adapter for the FaceDetectorAdapter contract.

Supports the nine-output, three-stride SCRFD layout with five landmarks.
No model download occurs. The caller supplies a local ONNX path, expected
SHA-256, and a reference to the independent license review.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from re import fullmatch
from typing import Any, Sequence

from app.contours.identity.face_geometry import FaceDetection, Point
from app.contours.identity.local_file import LocalFileError, resolve_local_file


class ScrfdAdapterError(Exception):
    """Fixed reason code without model paths, pixels, or detector outputs."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True, repr=False)
class ScrfdModelSpec:
    model_path: Path
    expected_sha256: str
    license_review_ref: str
    input_size: tuple[int, int]
    detection_threshold: float
    nms_threshold: float
    max_pre_nms_candidates: int
    max_model_bytes: int = 500_000_000

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, Path):
            raise ValueError("scrfd_config_invalid")
        if (
            not isinstance(self.expected_sha256, str)
            or not fullmatch(r"[0-9a-fA-F]{64}", self.expected_sha256)
        ):
            raise ValueError("scrfd_config_invalid")
        if not isinstance(self.license_review_ref, str) or not self.license_review_ref.strip():
            raise ValueError("scrfd_config_invalid")
        if (
            not isinstance(self.input_size, tuple)
            or len(self.input_size) != 2
            or any(type(value) is not int or not 32 <= value <= 2048 or value % 32
                   for value in self.input_size)
        ):
            raise ValueError("scrfd_config_invalid")
        for threshold in (self.detection_threshold, self.nms_threshold):
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not isfinite(threshold)
                or not 0 < threshold < 1
            ):
                raise ValueError("scrfd_config_invalid")
        if (type(self.max_pre_nms_candidates) is not int
                or not 1 <= self.max_pre_nms_candidates <= 100_000):
            raise ValueError("scrfd_config_invalid")
        if type(self.max_model_bytes) is not int or not 1 <= self.max_model_bytes <= 1_000_000_000:
            raise ValueError("scrfd_config_invalid")


def _verified_local_model(spec: ScrfdModelSpec) -> Path:
    try:
        path = spec.model_path
        if path.suffix.lower() != ".onnx":
            raise ScrfdAdapterError("model_unavailable")
        path = resolve_local_file(path)
        size = path.stat().st_size
        if not 0 < size <= spec.max_model_bytes:
            raise ScrfdAdapterError("model_unavailable")
        digest = sha256()
        bytes_read = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                bytes_read += len(chunk)
                if bytes_read > spec.max_model_bytes:
                    raise ScrfdAdapterError("model_unavailable")
                digest.update(chunk)
        if bytes_read != size:
            raise ScrfdAdapterError("model_unavailable")
        if digest.hexdigest().lower() != spec.expected_sha256.lower():
            raise ScrfdAdapterError("model_integrity_failed")
        return path
    except ScrfdAdapterError:
        raise
    except (LocalFileError, OSError):
        raise ScrfdAdapterError("model_unavailable") from None


def _centers(height: int, width: int, stride: int) -> Any:
    import numpy as np

    grid_y, grid_x = np.mgrid[:height, :width]
    centers = np.stack((grid_x, grid_y), axis=-1).reshape(-1, 2) * stride
    return np.repeat(centers, 2, axis=0).astype(np.float32)


def _nms(boxes: Any, scores: Any, threshold: float) -> list[int]:
    import numpy as np

    order = np.argsort(-scores, kind="stable")
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        rest = order[1:]
        if not rest.size:
            break
        left = np.maximum(boxes[current, :2], boxes[rest, :2])
        right = np.minimum(boxes[current, 2:], boxes[rest, 2:])
        size = np.maximum(right - left, 0)
        intersection = size[:, 0] * size[:, 1]
        union = areas[current] + areas[rest] - intersection
        overlap = np.divide(
            intersection, union, out=np.zeros_like(intersection), where=union > 0
        )
        order = rest[overlap <= threshold]
    return keep


class ScrfdFaceDetector:
    """CPU-first local ONNX adapter; session injection is for synthetic tests."""

    def __init__(self, spec: ScrfdModelSpec, *, session: Any = None) -> None:
        injected_session = session is not None
        model_path = _verified_local_model(spec)
        if session is None:
            try:
                import onnxruntime
            except ImportError:
                raise ScrfdAdapterError("scrfd_dependency_unavailable") from None
            try:
                session = onnxruntime.InferenceSession(
                    str(model_path), providers=["CPUExecutionProvider"]
                )
            except Exception:
                raise ScrfdAdapterError("detector_unavailable") from None
        try:
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if len(inputs) != 1 or len(outputs) != 9:
                raise ValueError
            input_shape = inputs[0].shape
            if len(input_shape) != 4:
                raise ValueError
            if isinstance(input_shape[2], int) and input_shape[2] != spec.input_size[1]:
                raise ValueError
            if isinstance(input_shape[3], int) and input_shape[3] != spec.input_size[0]:
                raise ValueError
            self._input_name = inputs[0].name
            self._output_names = [output.name for output in outputs]
            self._session = session
            self._spec = spec
            self._uses_injected_session = injected_session
        except Exception:
            raise ScrfdAdapterError("model_layout_unsupported") from None

    @property
    def model_spec(self) -> ScrfdModelSpec:
        """The verified local model specification used at initialization."""
        return self._spec

    @property
    def uses_injected_session(self) -> bool:
        return self._uses_injected_session

    def detect(self, pixels: Any) -> Sequence[FaceDetection]:
        """Decode scores, boxes and landmarks while retaining every face."""
        try:
            import cv2
            import numpy as np

            if (
                not isinstance(pixels, np.ndarray)
                or pixels.dtype != np.uint8
                or pixels.ndim != 3
                or pixels.shape[2] != 3
                or pixels.shape[0] <= 0
                or pixels.shape[1] <= 0
            ):
                raise ValueError
            input_width, input_height = self._spec.input_size
            frame_height, frame_width = pixels.shape[:2]
            scale = min(input_width / frame_width, input_height / frame_height)
            resized_width = max(1, int(frame_width * scale))
            resized_height = max(1, int(frame_height * scale))
            padded = np.zeros((input_height, input_width, 3), dtype=np.uint8)
            padded[:resized_height, :resized_width] = cv2.resize(
                pixels, (resized_width, resized_height)
            )
            blob = cv2.dnn.blobFromImage(
                padded, 1.0 / 128.0, self._spec.input_size,
                (127.5, 127.5, 127.5), swapRB=True
            )
            outputs = self._session.run(
                self._output_names, {self._input_name: blob}
            )
            if len(outputs) != 9:
                raise ValueError
            boxes_list = []
            scores_list = []
            landmarks_list = []
            for head, stride in enumerate((8, 16, 32)):
                count = (input_height // stride) * (input_width // stride) * 2
                scores = np.asarray(outputs[head], dtype=np.float32).reshape(-1)
                distances = np.asarray(outputs[head + 3], dtype=np.float32).reshape(-1, 4)
                offsets = np.asarray(outputs[head + 6], dtype=np.float32).reshape(-1, 5, 2)
                if (
                    scores.size != count
                    or distances.shape[0] != count
                    or offsets.shape[0] != count
                    or not np.isfinite(scores).all()
                    or not np.isfinite(distances).all()
                    or not np.isfinite(offsets).all()
                ):
                    raise ValueError
                selected = np.flatnonzero(scores >= self._spec.detection_threshold)
                if not selected.size:
                    continue
                centers = _centers(input_height // stride, input_width // stride, stride)[selected]
                distance = distances[selected] * stride
                corners = np.column_stack((
                    centers[:, 0] - distance[:, 0],
                    centers[:, 1] - distance[:, 1],
                    centers[:, 0] + distance[:, 2],
                    centers[:, 1] + distance[:, 3],
                )) / scale
                points = (centers[:, None, :] + offsets[selected] * stride) / scale
                boxes_list.append(corners)
                scores_list.append(scores[selected])
                landmarks_list.append(points)
            if not boxes_list:
                return ()
            boxes = np.concatenate(boxes_list)
            scores = np.concatenate(scores_list)
            landmarks = np.concatenate(landmarks_list)
            if len(scores) > self._spec.max_pre_nms_candidates:
                raise ValueError
            keep = _nms(boxes, scores, self._spec.nms_threshold)
            found = []
            for index in keep:
                x1, y1, x2, y2 = map(float, boxes[index])
                confidence = float(scores[index])
                if x2 <= x1 or y2 <= y1 or not 0 <= confidence <= 1:
                    raise ValueError
                points = tuple(
                    Point(float(x), float(y)) for x, y in landmarks[index]
                )
                found.append(
                    FaceDetection(
                        x=x1, y=y1, width=x2 - x1, height=y2 - y1,
                        confidence=confidence, landmarks=points,
                    )
                )
            return tuple(found)
        except Exception:
            # ORT errors may contain local paths or model internals.
            raise ScrfdAdapterError("detector_output_invalid") from None
