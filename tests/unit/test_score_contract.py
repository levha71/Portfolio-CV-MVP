from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from app.contours.identity.encoder_config import load_encoder_config
from app.contours.identity.benchmark_capture import capture_bound_scores
from app.contours.identity.benchmark_metrics import MatchLabel, PadLabel
from app.contours.identity.benchmark_protocol import (
    AttackType, LabelOrigin, LabelProvenance, Split, audit_benchmark_manifest,
)
from app.contours.identity.decision import DecisionOutcome, VerificationStatus
from app.contours.identity.decision_config import load_routing_config
from app.contours.identity.face_geometry import Point
from app.contours.identity.face_selection_config import load_face_selection_config
from app.contours.identity.matching_config import load_matching_config
from app.contours.identity.onnx_pad_config import load_onnx_pad_config
from app.contours.identity.onnx_temporal_pad_config import load_onnx_temporal_pad_config
from app.contours.identity.onnx_face_encoder import OnnxFaceEncoder
from app.contours.identity.onnx_pad import OnnxFramePad
from app.contours.identity.onnx_temporal_pad import OnnxTemporalPad
from app.contours.identity.pad_config import load_pad_config
from app.contours.identity.pipeline import ExperimentalPipelineConfig, LocalPipelineScores
from app.contours.identity.reference_image_decoder import ReferenceImageLimits
from app.contours.identity.reference_source import LocalMappedReferenceSource
from app.contours.identity.sampling_config import load_sampling_config
from app.contours.identity.score_contract import (
    ScoreContractError,
    bind_matching_runtime,
    bind_pad_runtime,
    matching_score_provenance,
    pad_score_provenance,
)
from app.contours.identity.scrfd_config import load_scrfd_config
from app.contours.identity.scrfd_adapter import ScrfdFaceDetector
from app.contours.identity.temporal_sampling_config import load_temporal_sampling_config


ROOT = Path(__file__).resolve().parents[2]


def config(path: str) -> Path:
    return ROOT / "configs" / path


def shared() -> tuple:
    detector = load_scrfd_config(
        config("models/scrfd_v0.example.yaml"), model_path=Path("synthetic-detector.onnx"),
        expected_sha256="a" * 64, license_review_ref="synthetic-review",
    )
    sampling = load_sampling_config(config("quality_profiles/frame_sampling_v0.example.yaml"))
    selection = load_face_selection_config(config("quality_profiles/face_selection_v0.example.yaml"))
    return detector, sampling, selection


def pipeline_config(sampling, selection, matching, pad, *, pad_sampling=None):
    routing = load_routing_config(config("routing/evidence_only_v0.example.yaml"))
    return ExperimentalPipelineConfig(
        sampling=sampling.sampling, video_limits=sampling.limits,
        reference_limits=ReferenceImageLimits(), face_selection=selection.selection,
        matching=matching.matching, pad=pad.pad, routing=routing.routing,
        routing_profile_id=routing.profile_id, routing_profile_version=routing.version,
        alignment_landmarks=(Point(20, 22), Point(44, 22), Point(32, 33),
                             Point(23, 45), Point(41, 45)),
        aligned_size=(112, 112), pad_sampling=pad_sampling,
    )


def test_matching_contract_tracks_model_and_effective_preprocessing() -> None:
    detector, sampling, selection = shared()
    encoder = load_encoder_config(
        config("models/encoder_onnx_v0.example.yaml"), model_path=Path("synthetic-encoder.onnx"),
        expected_sha256="b" * 64, license_review_ref="synthetic-review",
    )
    matching = load_matching_config(config("matching/median_v0.example.yaml"))
    pad = load_pad_config(config("pad/pad_v0.example.yaml"))
    pipeline = pipeline_config(sampling, selection, matching, pad)
    args = dict(detector=detector, encoder=encoder, sampling=sampling, selection=selection,
                matching=matching, pipeline=pipeline)
    baseline = matching_score_provenance(**args)
    assert baseline == matching_score_provenance(**args)
    changed_path = replace(encoder, model=replace(
        encoder.model, model_path=Path("private/location.onnx"),
        license_review_ref="another-local-review",
    ))
    assert matching_score_provenance(**(args | {"encoder": changed_path})) == baseline
    changed_weights = replace(encoder, model=replace(encoder.model, expected_sha256="c" * 64))
    new_model = matching_score_provenance(**(args | {"encoder": changed_weights}))
    assert new_model.model_bundle_sha256 != baseline.model_bundle_sha256
    assert new_model.score_contract_sha256 != baseline.score_contract_sha256
    changed_preprocessing = replace(encoder, model=replace(encoder.model, pixel_scale=0.01))
    new_contract = matching_score_provenance(**(args | {"encoder": changed_preprocessing}))
    assert new_contract.model_bundle_sha256 == baseline.model_bundle_sha256
    assert new_contract.score_contract_sha256 != baseline.score_contract_sha256
    changed_alignment = replace(pipeline, alignment_landmarks=(Point(21, 22),) + pipeline.alignment_landmarks[1:])
    assert matching_score_provenance(**(args | {"pipeline": changed_alignment})).score_contract_sha256 != baseline.score_contract_sha256
    with pytest.raises(ScoreContractError, match="^score_contract_invalid$"):
        matching_score_provenance(**(args | {"pipeline": replace(pipeline, matching=replace(
            pipeline.matching, min_frames=pipeline.matching.min_frames - 1))}))
    assert "private/location.onnx" not in repr(baseline)


def test_pad_contract_distinguishes_spatial_and_temporal_and_requires_window() -> None:
    detector, sampling, selection = shared()
    spatial = load_onnx_pad_config(
        config("models/pad_onnx_v0.example.yaml"), model_path=Path("synthetic-spatial.onnx"),
        expected_sha256="c" * 64, license_review_ref="synthetic-review",
    )
    temporal = load_onnx_temporal_pad_config(
        config("models/pad_temporal_onnx_v0.example.yaml"),
        model_path=Path("synthetic-temporal.onnx"), expected_sha256="c" * 64,
        license_review_ref="synthetic-review",
    )
    pad = load_pad_config(config("pad/pad_v0.example.yaml"))
    matching = load_matching_config(config("matching/median_v0.example.yaml"))
    temporal_sampling = load_temporal_sampling_config(
        config("quality_profiles/temporal_sampling_v0.example.yaml"))
    pipeline = pipeline_config(sampling, selection, matching, pad)
    temporal_pipeline = replace(pipeline, pad_sampling=temporal_sampling.sampling)
    args = dict(detector=detector, sampling=sampling, selection=selection,
                pad=pad)
    spatial_score = pad_score_provenance(**args, pad_model=spatial, pipeline=pipeline)
    temporal_score = pad_score_provenance(
        **args, pad_model=temporal, temporal_sampling=temporal_sampling,
        pipeline=temporal_pipeline)
    assert spatial_score != temporal_score
    assert spatial_score.model_bundle_sha256 != temporal_score.model_bundle_sha256
    with pytest.raises(ScoreContractError, match="^score_contract_invalid$"):
        pad_score_provenance(**args, pad_model=temporal, pipeline=pipeline)
    changed_window = replace(temporal_sampling, sampling=replace(
        temporal_sampling.sampling, interval_seconds=0.4))
    changed_score = pad_score_provenance(
        **args, pad_model=temporal, temporal_sampling=changed_window,
        pipeline=replace(temporal_pipeline, pad_sampling=changed_window.sampling))
    assert changed_score.model_bundle_sha256 == temporal_score.model_bundle_sha256
    assert changed_score.score_contract_sha256 != temporal_score.score_contract_sha256
    with pytest.raises(ScoreContractError, match="^score_contract_invalid$"):
        pad_score_provenance(**args, pad_model=temporal, temporal_sampling=changed_window,
                             pipeline=temporal_pipeline)


def test_implementation_digest_failure_is_sanitized(monkeypatch) -> None:
    detector, sampling, selection = shared()
    encoder = load_encoder_config(
        config("models/encoder_onnx_v0.example.yaml"), model_path=Path("synthetic.onnx"),
        expected_sha256="b" * 64, license_review_ref="synthetic-review",
    )
    matching = load_matching_config(config("matching/median_v0.example.yaml"))
    pad = load_pad_config(config("pad/pad_v0.example.yaml"))
    pipeline = pipeline_config(sampling, selection, matching, pad)
    def broken_digest():
        raise RuntimeError("private/path")

    monkeypatch.setattr(
        "app.contours.identity.score_contract.compute_local_implementation_sha256",
        broken_digest,
    )
    with pytest.raises(ScoreContractError, match="^score_contract_invalid$") as exc:
        matching_score_provenance(
            detector=detector, encoder=encoder, sampling=sampling, selection=selection,
            matching=matching, pipeline=pipeline)
    assert "private/path" not in str(exc.value)


def synthetic_graph(path: Path, shape: list[int], output_count: int,
                    output_dimensions: int = 3) -> str:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    outputs = []
    nodes = []
    for index in range(output_count):
        name = f"output_{index}"
        values = np.zeros((1, output_dimensions) if output_count == 1 else (1,),
                          dtype=np.float32)
        nodes.append(helper.make_node("Constant", [], [name],
                                      value=numpy_helper.from_array(values)))
        outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, list(values.shape)))
    graph = helper.make_graph(
        nodes, "synthetic-binding", [helper.make_tensor_value_info(
            "input", TensorProto.FLOAT, shape)], outputs,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.save(model, path)
    return sha256(path.read_bytes()).hexdigest()


def test_runtime_binding_accepts_local_synthetic_sessions_and_rejects_substitution(
    tmp_path: Path, monkeypatch,
) -> None:
    detector, sampling, selection = shared()
    detector_path = tmp_path / "detector.onnx"
    detector = replace(detector, model=replace(
        detector.model, model_path=detector_path,
        expected_sha256=synthetic_graph(detector_path, [1, 3, 64, 64], 9),
        input_size=(64, 64),
    ))
    encoder_path = tmp_path / "encoder.onnx"
    encoder = load_encoder_config(
        config("models/encoder_onnx_v0.example.yaml"), model_path=encoder_path,
        expected_sha256=synthetic_graph(encoder_path, [1, 3, 8, 8], 1),
        license_review_ref="synthetic-review",
    )
    encoder = replace(encoder, model=replace(
        encoder.model, input_size=(8, 8), output_dimensions=3,
    ))
    spatial_path = tmp_path / "spatial.onnx"
    spatial = load_onnx_pad_config(
        config("models/pad_onnx_v0.example.yaml"), model_path=spatial_path,
        expected_sha256=synthetic_graph(spatial_path, [1, 3, 8, 8], 1, 2),
        license_review_ref="synthetic-review",
    )
    spatial = replace(spatial, model=replace(
        spatial.model, input_size=(8, 8),
    ))
    matching = load_matching_config(config("matching/median_v0.example.yaml"))
    pad = load_pad_config(config("pad/pad_v0.example.yaml"))
    pipeline = replace(pipeline_config(sampling, selection, matching, pad),
                       aligned_size=(8, 8))
    detector_adapter = ScrfdFaceDetector(detector.model)
    encoder_adapter = OnnxFaceEncoder(encoder.model)
    pad_adapter = OnnxFramePad(spatial.model)
    bound_match = bind_matching_runtime(
        detector_adapter=detector_adapter, encoder_adapter=encoder_adapter,
        detector=detector, encoder=encoder, sampling=sampling,
        selection=selection, matching=matching, pipeline=pipeline,
    )
    assert bound_match == matching_score_provenance(
        detector=detector, encoder=encoder, sampling=sampling,
        selection=selection, matching=matching, pipeline=pipeline,
    )
    bound_pad = bind_pad_runtime(
        detector_adapter=detector_adapter, pad_adapter=pad_adapter,
        detector=detector, pad_model=spatial, sampling=sampling,
        selection=selection, pad=pad, pipeline=pipeline,
    )
    assert bound_pad == pad_score_provenance(
        detector=detector, pad_model=spatial, sampling=sampling,
        selection=selection, pad=pad, pipeline=pipeline,
    )
    changed_encoder = replace(encoder, model=replace(encoder.model, color_order="BGR"))
    with pytest.raises(ScoreContractError, match="^score_contract_invalid$"):
        bind_matching_runtime(
            detector_adapter=detector_adapter, encoder_adapter=encoder_adapter,
            detector=detector, encoder=changed_encoder, sampling=sampling,
            selection=selection, matching=matching, pipeline=pipeline,
        )
    injected_detector = ScrfdFaceDetector(detector.model, session=detector_adapter._session)
    with pytest.raises(ScoreContractError, match="^score_contract_invalid$"):
        bind_pad_runtime(
            detector_adapter=injected_detector, pad_adapter=pad_adapter,
            detector=detector, pad_model=spatial, sampling=sampling,
            selection=selection, pad=pad, pipeline=pipeline,
        )
    temporal_path = tmp_path / "temporal.onnx"
    temporal = load_onnx_temporal_pad_config(
        config("models/pad_temporal_onnx_v0.example.yaml"), model_path=temporal_path,
        expected_sha256=synthetic_graph(temporal_path, [1, 6, 3, 8, 8], 1, 2),
        license_review_ref="synthetic-review",
    )
    temporal = replace(temporal, model=replace(temporal.model, input_size=(8, 8)))
    temporal_sampling = load_temporal_sampling_config(
        config("quality_profiles/temporal_sampling_v0.example.yaml"))
    temporal_pipeline = replace(pipeline, pad_sampling=temporal_sampling.sampling)
    temporal_adapter = OnnxTemporalPad(temporal.model)
    assert bind_pad_runtime(
        detector_adapter=detector_adapter, pad_adapter=temporal_adapter,
        detector=detector, pad_model=temporal, sampling=sampling,
        selection=selection, pad=pad, pipeline=temporal_pipeline,
        temporal_sampling=temporal_sampling,
    ) == pad_score_provenance(
        detector=detector, pad_model=temporal, sampling=sampling,
        selection=selection, pad=pad, pipeline=temporal_pipeline,
        temporal_sampling=temporal_sampling,
    )
    with pytest.raises(ScoreContractError, match="^score_contract_invalid$"):
        bind_pad_runtime(
            detector_adapter=detector_adapter, pad_adapter=pad_adapter,
            detector=detector, pad_model=temporal, sampling=sampling,
            selection=selection, pad=pad, pipeline=temporal_pipeline,
            temporal_sampling=temporal_sampling,
        )

    capture_args = dict(
        reference_image_ref="opaque-missing-reference",
        video_path=tmp_path / "missing-video.avi",
        source=LocalMappedReferenceSource(tmp_path, {}),
        detector_adapter=detector_adapter, encoder_adapter=encoder_adapter,
        pad_adapter=pad_adapter, detector=detector, encoder=encoder,
        pad_model=spatial, sampling=sampling, selection=selection,
        matching=matching, pad=pad, pipeline=pipeline,
    )
    missing = capture_bound_scores(**capture_args)
    assert missing.matching_score is None and missing.pad_score is None
    assert missing.outcome.status is VerificationStatus.NOT_EVALUABLE
    assert "missing-video.avi" not in repr(missing)
    missing_provenance = LabelProvenance("a" * 64, "b" * 64, LabelOrigin.SYNTHETIC)
    assert missing.matching_row(
        trial_key="3" * 64, split=Split.TEST,
        reference_subject_key="d" * 64, probe_subject_key="d" * 64,
        label=MatchLabel.GENUINE, provenance=missing_provenance,
    ).trial.score is None
    assert missing.pad_row(
        trial_key="4" * 64, split=Split.TEST, subject_key="d" * 64,
        label=PadLabel.BONA_FIDE, provenance=missing_provenance, attack_type=None,
    ).trial.score is None
    with pytest.raises(ScoreContractError, match="^score_contract_invalid$"):
        capture_bound_scores(**(capture_args | {"encoder": changed_encoder}))

    synthetic_outcome = DecisionOutcome(
        VerificationStatus.NOT_EVALUABLE,
        ("matching_uncalibrated", "pad_uncalibrated"),
        pipeline.routing_profile_id, pipeline.routing_profile_version,
    )
    monkeypatch.setattr(
        "app.contours.identity.benchmark_capture.run_local_pipeline_scores",
        lambda **kwargs: LocalPipelineScores(synthetic_outcome, 0.8, 0.7),
    )
    sample = capture_bound_scores(**capture_args)
    provenance = LabelProvenance("a" * 64, "b" * 64, LabelOrigin.SYNTHETIC)
    matching_row = sample.matching_row(
        trial_key="1" * 64, split=Split.CALIBRATION,
        reference_subject_key="c" * 64, probe_subject_key="c" * 64,
        label=MatchLabel.GENUINE, provenance=provenance,
    )
    pad_row = sample.pad_row(
        trial_key="2" * 64, split=Split.CALIBRATION,
        subject_key="c" * 64, label=PadLabel.ATTACK,
        provenance=provenance, attack_type=AttackType.REPLAY,
    )
    audit = audit_benchmark_manifest(
        [matching_row], [pad_row], require_both_splits=False,
        expected_matching_score_provenance=sample.matching_provenance,
        expected_pad_score_provenance=sample.pad_provenance,
    )
    assert (matching_row.trial.score, pad_row.trial.score) == (0.8, 0.7)
    assert (audit.calibration_matching, audit.calibration_pad) == (1, 1)
    assert "0.8" not in repr(sample)
