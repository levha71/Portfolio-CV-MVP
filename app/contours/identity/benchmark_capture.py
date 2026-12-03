"""Local scalar score capture from bound adapters; no media or embeddings retained."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from app.contours.identity.benchmark_metrics import MatchLabel, MatchTrial, PadLabel, PadTrial
from app.contours.identity.benchmark_metrics import MAX_TRIALS
from app.contours.identity.benchmark_protocol import (
    AttackType, LabelProvenance, MatchManifestRow, PadManifestRow,
    ManifestAudit, ManifestError, ScoreProvenance, Split, audit_benchmark_manifest,
)
from app.contours.identity.decision import DecisionOutcome
from app.contours.identity.encoder_config import EncoderConfig
from app.contours.identity.face_selection_config import FaceSelectionConfig
from app.contours.identity.matching_config import MatchingConfig
from app.contours.identity.onnx_face_encoder import OnnxFaceEncoder
from app.contours.identity.onnx_pad import OnnxFramePad
from app.contours.identity.onnx_pad_config import OnnxPadConfig
from app.contours.identity.onnx_temporal_pad import OnnxTemporalPad
from app.contours.identity.onnx_temporal_pad_config import OnnxTemporalPadConfig
from app.contours.identity.pad_config import PadConfig
from app.contours.identity.pipeline import ExperimentalPipelineConfig, run_local_pipeline_scores
from app.contours.identity.reference_source import ReferenceImageSource
from app.contours.identity.sampling_config import SamplingConfig
from app.contours.identity.score_contract import bind_matching_runtime, bind_pad_runtime
from app.contours.identity.scrfd_adapter import ScrfdFaceDetector
from app.contours.identity.scrfd_config import ScrfdConfig
from app.contours.identity.temporal_sampling_config import TemporalSamplingConfig


@dataclass(frozen=True, repr=False)
class BoundScoreSample:
    """One offline transaction's scalar evidence and its preflight contracts."""

    outcome: DecisionOutcome
    matching_score: float | None = field(repr=False)
    pad_score: float | None = field(repr=False)
    matching_provenance: ScoreProvenance = field(repr=False)
    pad_provenance: ScoreProvenance = field(repr=False)

    def matching_row(
        self, *, trial_key: str, split: Split,
        reference_subject_key: str, probe_subject_key: str,
        label: MatchLabel, provenance: LabelProvenance,
    ) -> MatchManifestRow:
        return MatchManifestRow(
            trial_key, split, reference_subject_key, probe_subject_key,
            MatchTrial(label, self.matching_score), provenance,
            score_provenance=self.matching_provenance,
        )

    def pad_row(
        self, *, trial_key: str, split: Split, subject_key: str,
        label: PadLabel, provenance: LabelProvenance,
        attack_type: AttackType | None,
    ) -> PadManifestRow:
        return PadManifestRow(
            trial_key, split, subject_key,
            PadTrial(label, self.pad_score), provenance, attack_type,
            score_provenance=self.pad_provenance,
        )


@dataclass(frozen=True, repr=False)
class BatchTrialSpec:
    """Local media references and externally assigned labels for one transaction."""

    reference_image_ref: str = field(repr=False)
    video_path: Path = field(repr=False)
    matching_trial_key: str = field(repr=False)
    pad_trial_key: str = field(repr=False)
    split: Split
    reference_subject_key: str = field(repr=False)
    probe_subject_key: str = field(repr=False)
    matching_label: MatchLabel
    pad_subject_key: str = field(repr=False)
    pad_label: PadLabel
    attack_type: AttackType | None
    label_provenance: LabelProvenance = field(repr=False)


@dataclass(frozen=True, repr=False)
class BoundScoreBatch:
    matching_rows: tuple[MatchManifestRow, ...] = field(repr=False)
    pad_rows: tuple[PadManifestRow, ...] = field(repr=False)
    audit: ManifestAudit


class BatchCaptureError(RuntimeError):
    """Fixed diagnostic without local paths or subject identifiers."""

    def __init__(self) -> None:
        super().__init__("benchmark_batch_capture_failed")


def _bind_runtime(
    *, detector_adapter: ScrfdFaceDetector, encoder_adapter: OnnxFaceEncoder,
    pad_adapter: OnnxFramePad | OnnxTemporalPad,
    detector: ScrfdConfig, encoder: EncoderConfig,
    pad_model: OnnxPadConfig | OnnxTemporalPadConfig,
    sampling: SamplingConfig, selection: FaceSelectionConfig,
    matching: MatchingConfig, pad: PadConfig,
    pipeline: ExperimentalPipelineConfig,
    temporal_sampling: TemporalSamplingConfig | None,
) -> tuple[ScoreProvenance, ScoreProvenance]:
    matching_provenance = bind_matching_runtime(
        detector_adapter=detector_adapter, encoder_adapter=encoder_adapter,
        detector=detector, encoder=encoder, sampling=sampling,
        selection=selection, matching=matching, pipeline=pipeline,
    )
    pad_provenance = bind_pad_runtime(
        detector_adapter=detector_adapter, pad_adapter=pad_adapter,
        detector=detector, pad_model=pad_model, sampling=sampling,
        selection=selection, pad=pad, pipeline=pipeline,
        temporal_sampling=temporal_sampling,
    )
    return matching_provenance, pad_provenance


def _capture_scores(
    *, reference_image_ref: str, video_path: Path, source: ReferenceImageSource,
    detector_adapter: ScrfdFaceDetector, encoder_adapter: OnnxFaceEncoder,
    pad_adapter: OnnxFramePad | OnnxTemporalPad,
    pipeline: ExperimentalPipelineConfig,
    matching_provenance: ScoreProvenance, pad_provenance: ScoreProvenance,
) -> BoundScoreSample:
    scores = run_local_pipeline_scores(
        reference_image_ref=reference_image_ref, video_path=video_path,
        source=source, detector=detector_adapter, encoder=encoder_adapter,
        pad_adapter=pad_adapter, config=pipeline,
    )
    return BoundScoreSample(
        scores.outcome, scores.matching_score, scores.pad_score,
        matching_provenance, pad_provenance,
    )


def capture_bound_scores(
    *, reference_image_ref: str, video_path: Path,
    source: ReferenceImageSource,
    detector_adapter: ScrfdFaceDetector, encoder_adapter: OnnxFaceEncoder,
    pad_adapter: OnnxFramePad | OnnxTemporalPad,
    detector: ScrfdConfig, encoder: EncoderConfig,
    pad_model: OnnxPadConfig | OnnxTemporalPadConfig,
    sampling: SamplingConfig, selection: FaceSelectionConfig,
    matching: MatchingConfig, pad: PadConfig,
    pipeline: ExperimentalPipelineConfig,
    temporal_sampling: TemporalSamplingConfig | None = None,
) -> BoundScoreSample:
    """Preflight both model paths before reading local reference/video media."""
    matching_provenance, pad_provenance = _bind_runtime(
        detector_adapter=detector_adapter, encoder_adapter=encoder_adapter,
        pad_adapter=pad_adapter, detector=detector, encoder=encoder,
        pad_model=pad_model, sampling=sampling, selection=selection,
        matching=matching, pad=pad, pipeline=pipeline,
        temporal_sampling=temporal_sampling,
    )
    return _capture_scores(
        reference_image_ref=reference_image_ref, video_path=video_path,
        source=source, detector_adapter=detector_adapter,
        encoder_adapter=encoder_adapter,
        pad_adapter=pad_adapter, pipeline=pipeline,
        matching_provenance=matching_provenance, pad_provenance=pad_provenance,
    )


def capture_bound_batch(
    *, trials: tuple[BatchTrialSpec, ...], source: ReferenceImageSource,
    detector_adapter: ScrfdFaceDetector, encoder_adapter: OnnxFaceEncoder,
    pad_adapter: OnnxFramePad | OnnxTemporalPad,
    detector: ScrfdConfig, encoder: EncoderConfig,
    pad_model: OnnxPadConfig | OnnxTemporalPadConfig,
    sampling: SamplingConfig, selection: FaceSelectionConfig,
    matching: MatchingConfig, pad: PadConfig,
    pipeline: ExperimentalPipelineConfig,
    temporal_sampling: TemporalSamplingConfig | None = None,
) -> BoundScoreBatch:
    """Capture a bounded local batch after metadata and runtime preflight."""
    if (
        type(trials) is not tuple or not 0 < len(trials) <= MAX_TRIALS // 2
        or any(type(trial) is not BatchTrialSpec for trial in trials)
    ):
        raise ManifestError
    matching_provenance, pad_provenance = _bind_runtime(
        detector_adapter=detector_adapter, encoder_adapter=encoder_adapter,
        pad_adapter=pad_adapter, detector=detector, encoder=encoder,
        pad_model=pad_model, sampling=sampling, selection=selection,
        matching=matching, pad=pad, pipeline=pipeline,
        temporal_sampling=temporal_sampling,
    )
    audit_benchmark_manifest(
        [MatchManifestRow(
            trial.matching_trial_key, trial.split, trial.reference_subject_key,
            trial.probe_subject_key, MatchTrial(trial.matching_label, None),
            trial.label_provenance, score_provenance=matching_provenance,
        ) for trial in trials],
        [PadManifestRow(
            trial.pad_trial_key, trial.split, trial.pad_subject_key,
            PadTrial(trial.pad_label, None), trial.label_provenance,
            trial.attack_type, score_provenance=pad_provenance,
        ) for trial in trials],
        expected_matching_score_provenance=matching_provenance,
        expected_pad_score_provenance=pad_provenance,
    )
    matching_rows = []
    pad_rows = []
    for trial in trials:
        try:
            sample = _capture_scores(
                reference_image_ref=trial.reference_image_ref,
                video_path=trial.video_path, source=source,
                detector_adapter=detector_adapter, encoder_adapter=encoder_adapter,
                pad_adapter=pad_adapter, pipeline=pipeline,
                matching_provenance=matching_provenance,
                pad_provenance=pad_provenance,
            )
        except Exception:
            raise BatchCaptureError from None
        matching_rows.append(sample.matching_row(
            trial_key=trial.matching_trial_key, split=trial.split,
            reference_subject_key=trial.reference_subject_key,
            probe_subject_key=trial.probe_subject_key,
            label=trial.matching_label, provenance=trial.label_provenance,
        ))
        pad_rows.append(sample.pad_row(
            trial_key=trial.pad_trial_key, split=trial.split,
            subject_key=trial.pad_subject_key, label=trial.pad_label,
            provenance=trial.label_provenance, attack_type=trial.attack_type,
        ))
    audit = audit_benchmark_manifest(
        matching_rows, pad_rows,
        expected_matching_score_provenance=matching_provenance,
        expected_pad_score_provenance=pad_provenance,
    )
    return BoundScoreBatch(tuple(matching_rows), tuple(pad_rows), audit)
