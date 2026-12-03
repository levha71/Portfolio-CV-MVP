"""Hash effective local CV configs for offline benchmark provenance.

No model, media or license document is read. The caller must separately verify
model file hashes, rights and that these configs were used to produce scores.
"""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json

from app.contours.identity.benchmark_protocol import ScoreProvenance
from app.contours.identity.encoder_config import EncoderConfig
from app.contours.identity.face_selection_config import FaceSelectionConfig
from app.contours.identity.implementation_digest import compute_local_implementation_sha256
from app.contours.identity.matching_config import MatchingConfig
from app.contours.identity.onnx_face_encoder import OnnxFaceEncoder
from app.contours.identity.onnx_pad import OnnxFramePad
from app.contours.identity.onnx_pad_config import OnnxPadConfig
from app.contours.identity.onnx_temporal_pad import OnnxTemporalPad
from app.contours.identity.onnx_temporal_pad_config import OnnxTemporalPadConfig
from app.contours.identity.pad_config import PadConfig
from app.contours.identity.pipeline import ExperimentalPipelineConfig
from app.contours.identity.sampling_config import SamplingConfig
from app.contours.identity.scrfd_config import ScrfdConfig
from app.contours.identity.scrfd_adapter import ScrfdFaceDetector
from app.contours.identity.temporal_sampling_config import TemporalSamplingConfig


class ScoreContractError(ValueError):
    """Fixed diagnostic without local paths, model references or scores."""

    def __init__(self) -> None:
        super().__init__("score_contract_invalid")


def _digest(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _hash(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")
    return sha256(data).hexdigest()


def _model(role: str, config: object) -> dict[str, object]:
    data = asdict(config)
    spec = data.pop("model")
    digest = spec.pop("expected_sha256").lower()
    spec.pop("model_path")
    spec.pop("license_review_ref")
    if not _digest(digest):
        raise ScoreContractError
    return {"role": role, "model_sha256": digest,
            "profile_id": data["profile_id"], "version": data["version"],
            "parameters": spec}


def _build(kind: str, models: list[dict[str, object]],
           profiles: dict[str, object], effective_pipeline: dict[str, object]) -> ScoreProvenance:
    try:
        implementation_sha256 = compute_local_implementation_sha256()
        bundle = [{"role": model["role"], "sha256": model["model_sha256"]}
                  for model in models]
        bundle_sha256 = _hash({"schema": 1, "models": bundle})
        contract_sha256 = _hash({
            "schema": 1, "kind": kind, "models": models,
            "profiles": {name: asdict(config) for name, config in profiles.items()},
            "effective_pipeline": effective_pipeline,
            "implementation_sha256": implementation_sha256,
        })
        return ScoreProvenance(bundle_sha256, contract_sha256)
    except Exception:
        raise ScoreContractError from None


def matching_score_provenance(
    *, detector: ScrfdConfig, encoder: EncoderConfig,
    sampling: SamplingConfig, selection: FaceSelectionConfig,
    matching: MatchingConfig, pipeline: ExperimentalPipelineConfig,
) -> ScoreProvenance:
    """Bind detector/encoder and matching profiles to a synthetic score run."""
    if (type(detector) is not ScrfdConfig or type(encoder) is not EncoderConfig
            or type(sampling) is not SamplingConfig
            or type(selection) is not FaceSelectionConfig
            or type(matching) is not MatchingConfig
            or type(pipeline) is not ExperimentalPipelineConfig
            or pipeline.sampling != sampling.sampling
            or pipeline.video_limits != sampling.limits
            or pipeline.face_selection != selection.selection
            or pipeline.matching != matching.matching
            or pipeline.aligned_size != encoder.model.input_size):
        raise ScoreContractError
    try:
        models = [_model("detector", detector), _model("encoder", encoder)]
        effective = asdict(pipeline)
        effective = {name: effective[name] for name in (
            "sampling", "video_limits", "reference_limits", "face_selection",
            "matching", "alignment_landmarks", "aligned_size",
        )}
        return _build("matching", models, {"sampling": sampling,
                      "selection": selection, "matching": matching},
                      effective)
    except (TypeError, ValueError, KeyError, AttributeError):
        raise ScoreContractError from None


def pad_score_provenance(
    *, detector: ScrfdConfig, pad_model: OnnxPadConfig | OnnxTemporalPadConfig,
    sampling: SamplingConfig, selection: FaceSelectionConfig, pad: PadConfig,
    pipeline: ExperimentalPipelineConfig,
    temporal_sampling: TemporalSamplingConfig | None = None,
) -> ScoreProvenance:
    """Bind spatial or temporal PAD scoring to its effective local profiles."""
    if (type(detector) is not ScrfdConfig
            or type(pad_model) not in (OnnxPadConfig, OnnxTemporalPadConfig)
            or type(sampling) is not SamplingConfig
            or type(selection) is not FaceSelectionConfig
            or type(pad) is not PadConfig
            or type(pipeline) is not ExperimentalPipelineConfig
            or pipeline.sampling != sampling.sampling
            or pipeline.video_limits != sampling.limits
            or pipeline.face_selection != selection.selection
            or pipeline.pad != pad.pad
            or (temporal_sampling is not None
                and type(temporal_sampling) is not TemporalSamplingConfig)
            or (type(pad_model) is OnnxTemporalPadConfig and temporal_sampling is None)
            or pipeline.pad_sampling != (
                temporal_sampling.sampling if temporal_sampling is not None else None)):
        raise ScoreContractError
    try:
        role = "temporal_pad" if type(pad_model) is OnnxTemporalPadConfig else "spatial_pad"
        models = [_model("detector", detector), _model(role, pad_model)]
        profiles: dict[str, object] = {"sampling": sampling, "selection": selection, "pad": pad}
        if temporal_sampling is not None:
            profiles["temporal_sampling"] = temporal_sampling
        effective = asdict(pipeline)
        effective = {name: effective[name] for name in (
            "sampling", "video_limits", "face_selection", "pad", "pad_sampling",
        )}
        return _build(role, models, profiles, effective)
    except (TypeError, ValueError, KeyError, AttributeError):
        raise ScoreContractError from None


def bind_matching_runtime(
    *, detector_adapter: ScrfdFaceDetector, encoder_adapter: OnnxFaceEncoder,
    detector: ScrfdConfig, encoder: EncoderConfig,
    sampling: SamplingConfig, selection: FaceSelectionConfig,
    matching: MatchingConfig, pipeline: ExperimentalPipelineConfig,
) -> ScoreProvenance:
    """Bind a score contract to locally initialized, non-injected adapters."""
    try:
        if (
            type(detector_adapter) is not ScrfdFaceDetector
            or type(encoder_adapter) is not OnnxFaceEncoder
            or detector_adapter.uses_injected_session
            or encoder_adapter.uses_injected_session
            or detector_adapter.model_spec != detector.model
            or encoder_adapter.model_spec != encoder.model
        ):
            raise ScoreContractError
        return matching_score_provenance(
            detector=detector, encoder=encoder, sampling=sampling,
            selection=selection, matching=matching, pipeline=pipeline,
        )
    except Exception:
        raise ScoreContractError from None


def bind_pad_runtime(
    *, detector_adapter: ScrfdFaceDetector,
    pad_adapter: OnnxFramePad | OnnxTemporalPad,
    detector: ScrfdConfig, pad_model: OnnxPadConfig | OnnxTemporalPadConfig,
    sampling: SamplingConfig, selection: FaceSelectionConfig, pad: PadConfig,
    pipeline: ExperimentalPipelineConfig,
    temporal_sampling: TemporalSamplingConfig | None = None,
) -> ScoreProvenance:
    """Bind spatial/temporal PAD contracts to the matching local adapter kind."""
    try:
        expected_type = (OnnxTemporalPad if type(pad_model) is OnnxTemporalPadConfig
                         else OnnxFramePad if type(pad_model) is OnnxPadConfig else None)
        if (
            type(detector_adapter) is not ScrfdFaceDetector
            or type(pad_adapter) is not expected_type
            or detector_adapter.uses_injected_session
            or pad_adapter.uses_injected_session
            or detector_adapter.model_spec != detector.model
            or pad_adapter.model_spec != pad_model.model
            or (type(pad_adapter) is OnnxTemporalPad
                and not pad_adapter.validate_sampling_profile(pipeline.pad_sampling))
        ):
            raise ScoreContractError
        return pad_score_provenance(
            detector=detector, pad_model=pad_model, sampling=sampling,
            selection=selection, pad=pad, pipeline=pipeline,
            temporal_sampling=temporal_sampling,
        )
    except Exception:
        raise ScoreContractError from None
