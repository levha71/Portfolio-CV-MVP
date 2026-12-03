"""Local experimental sequence ONNX PAD; no replay or pass claim."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from numbers import Real
from typing import Any

from app.contours.identity.frame_sampler import TemporalSamplingProfile
from app.contours.identity.onnx_pad import OnnxFramePad, OnnxPadError, PadModelSpec, _verified_model
from app.contours.identity.pad import PadInput


@dataclass(frozen=True, repr=False)
class TemporalPadModelSpec(PadModelSpec):
    frame_count: int
    min_gap_seconds: float
    max_gap_seconds: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            type(self.frame_count) is not int or not 2 <= self.frame_count <= 32
            or isinstance(self.min_gap_seconds, bool)
            or not isinstance(self.min_gap_seconds, Real)
            or not isfinite(self.min_gap_seconds) or self.min_gap_seconds <= 0
            or isinstance(self.max_gap_seconds, bool)
            or not isinstance(self.max_gap_seconds, Real)
            or not isfinite(self.max_gap_seconds)
            or self.max_gap_seconds < self.min_gap_seconds
        ):
            raise ValueError("onnx_temporal_pad_config_invalid")


class OnnxTemporalPad(OnnxFramePad):
    """One [1,T,3,H,W] inference over a fixed central contiguous window."""

    def __init__(self, spec: TemporalPadModelSpec, *, session: Any = None) -> None:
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
                input_info.shape != [1, spec.frame_count, 3, height, width]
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

    def validate_sampling_profile(self, profile: TemporalSamplingProfile) -> bool:
        """Reject clear static mismatches; actual decoded timestamps are checked later."""
        return (
            isinstance(profile, TemporalSamplingProfile)
            and profile.frame_count == self._spec.frame_count
            and self._spec.min_gap_seconds <= profile.interval_seconds
            <= self._spec.max_gap_seconds
        )

    def score(self, pad_input: PadInput) -> float:
        """Return uncalibrated evidence; reject incomplete temporal context."""
        try:
            frames = pad_input.video.frames
            metadata = pad_input.video.metadata
            detections = pad_input.detections_by_frame
            if (
                type(metadata.frame_count) is not int or metadata.frame_count < 1
                or isinstance(metadata.fps, bool)
                or not isinstance(metadata.fps, Real)
                or not isfinite(metadata.fps) or metadata.fps <= 0
            ):
                raise ValueError
            if not self._spec.frame_count <= len(frames) <= 32 or len(detections) != len(frames):
                raise ValueError
            previous_index = -1
            previous_time = None
            for frame, faces in zip(frames, detections):
                timestamp = frame.timestamp_seconds
                if (
                    type(frame.index) is not int or frame.index <= previous_index
                    or frame.index >= metadata.frame_count
                    or isinstance(timestamp, bool) or not isinstance(timestamp, Real)
                    or not isfinite(timestamp) or timestamp < 0 or len(faces) != 1
                    or not isclose(timestamp, frame.index / metadata.fps,
                                   rel_tol=0.0, abs_tol=1e-6)
                ):
                    raise ValueError
                if previous_time is not None and not (
                    self._spec.min_gap_seconds <= timestamp - previous_time
                    <= self._spec.max_gap_seconds
                ):
                    raise ValueError
                previous_index, previous_time = frame.index, timestamp
        except Exception:
            raise OnnxPadError("pad_input_invalid") from None
        try:
            import numpy as np

            start = (len(frames) - self._spec.frame_count) // 2
            stop = start + self._spec.frame_count
            sequence = np.stack(
                [self._blob(frame.pixels, faces[0])[0]
                 for frame, faces in zip(frames[start:stop], detections[start:stop])],
                axis=0,
            )[None]
        except OnnxPadError:
            raise
        except Exception:
            raise OnnxPadError("pad_input_invalid") from None
        return self._score_one(sequence)
