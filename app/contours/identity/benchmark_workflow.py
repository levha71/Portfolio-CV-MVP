"""Local evidence-only benchmark path from bound trials to aggregate JSON."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from app.contours.identity.benchmark_capture import (
    BatchTrialSpec, capture_bound_batch,
)
from app.contours.identity.benchmark_export import (
    validate_aggregate_destination, write_aggregate_report_json,
)
from app.contours.identity.benchmark_report import BenchmarkReport, summarize_benchmark
from app.contours.identity.encoder_config import EncoderConfig
from app.contours.identity.face_selection_config import FaceSelectionConfig
from app.contours.identity.matching_config import MatchingConfig
from app.contours.identity.onnx_face_encoder import OnnxFaceEncoder
from app.contours.identity.onnx_pad import OnnxFramePad
from app.contours.identity.onnx_pad_config import OnnxPadConfig
from app.contours.identity.onnx_temporal_pad import OnnxTemporalPad
from app.contours.identity.onnx_temporal_pad_config import OnnxTemporalPadConfig
from app.contours.identity.pad_config import PadConfig
from app.contours.identity.pipeline import ExperimentalPipelineConfig
from app.contours.identity.reference_source import ReferenceImageSource
from app.contours.identity.sampling_config import SamplingConfig
from app.contours.identity.scrfd_adapter import ScrfdFaceDetector
from app.contours.identity.scrfd_config import ScrfdConfig
from app.contours.identity.temporal_sampling_config import TemporalSamplingConfig
from app.contours.identity.threshold_calibration import (
    CalibrationError, calibrate_and_test, validate_calibration_target,
)


@dataclass(frozen=True, repr=False)
class LocalBenchmarkInputs:
    """Caller-supplied local media, labels, models, and fixed profiles."""

    trials: tuple[BatchTrialSpec, ...] = field(repr=False)
    source: ReferenceImageSource = field(repr=False)
    detector_adapter: ScrfdFaceDetector = field(repr=False)
    encoder_adapter: OnnxFaceEncoder = field(repr=False)
    pad_adapter: OnnxFramePad | OnnxTemporalPad = field(repr=False)
    detector: ScrfdConfig = field(repr=False)
    encoder: EncoderConfig = field(repr=False)
    pad_model: OnnxPadConfig | OnnxTemporalPadConfig = field(repr=False)
    sampling: SamplingConfig = field(repr=False)
    selection: FaceSelectionConfig = field(repr=False)
    matching: MatchingConfig = field(repr=False)
    pad: PadConfig = field(repr=False)
    pipeline: ExperimentalPipelineConfig = field(repr=False)
    temporal_sampling: TemporalSamplingConfig | None = field(default=None, repr=False)


def run_local_benchmark(
    inputs: LocalBenchmarkInputs, *, max_fmr: float, max_apcer: float,
    destination: Path, allowed_root: Path,
) -> BenchmarkReport:
    """Capture, calibrate, and write one aggregate report; no trial-level output."""
    if type(inputs) is not LocalBenchmarkInputs:
        raise CalibrationError("calibration_input_invalid")
    fmr_target = validate_calibration_target(max_fmr)
    apcer_target = validate_calibration_target(max_apcer)
    validate_aggregate_destination(destination, allowed_root=allowed_root)
    batch = capture_bound_batch(
        trials=inputs.trials, source=inputs.source,
        detector_adapter=inputs.detector_adapter,
        encoder_adapter=inputs.encoder_adapter,
        pad_adapter=inputs.pad_adapter, detector=inputs.detector,
        encoder=inputs.encoder, pad_model=inputs.pad_model,
        sampling=inputs.sampling, selection=inputs.selection,
        matching=inputs.matching, pad=inputs.pad, pipeline=inputs.pipeline,
        temporal_sampling=inputs.temporal_sampling,
    )
    calibrated = calibrate_and_test(
        batch.matching_rows, batch.pad_rows,
        max_fmr=fmr_target, max_apcer=apcer_target,
        expected_matching_score_provenance=batch.audit.matching_score_provenance,
        expected_pad_score_provenance=batch.audit.pad_score_provenance,
    )
    report = summarize_benchmark(calibrated)
    write_aggregate_report_json(report, destination, allowed_root=allowed_root)
    return report
