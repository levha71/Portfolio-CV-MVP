"""Load experimental temporal PAD parameters without model provenance in YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.onnx_temporal_pad import TemporalPadModelSpec


@dataclass(frozen=True, repr=False)
class OnnxTemporalPadConfig:
    profile_id: str
    version: str
    model: TemporalPadModelSpec


def load_onnx_temporal_pad_config(
    config_path: Path, *, model_path: Path, expected_sha256: str,
    license_review_ref: str,
) -> OnnxTemporalPadConfig:
    try:
        data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8-sig"))
        required = {
            "profile_id", "version", "status", "input_size", "frame_count",
            "min_gap_seconds", "max_gap_seconds", "color_order", "channel_mean", "pixel_scale",
            "crop_scale", "output_dimensions", "bona_fide_index", "output_kind",
            "max_model_bytes",
        }
        if not isinstance(data, dict) or set(data) != required or data["status"] != "experimental":
            raise ValueError
        if not all(isinstance(data[name], str) and data[name].strip()
                   for name in ("profile_id", "version")):
            raise ValueError
        if not isinstance(data["input_size"], list) or not isinstance(data["channel_mean"], list):
            raise ValueError
        model_fields = required - {"profile_id", "version", "status"}
        values = {key: tuple(data[key]) if key in ("input_size", "channel_mean") else data[key]
                  for key in model_fields}
        return OnnxTemporalPadConfig(
            profile_id=data["profile_id"], version=data["version"],
            model=TemporalPadModelSpec(
                model_path=model_path, expected_sha256=expected_sha256,
                license_review_ref=license_review_ref, **values
            ),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        raise ValueError("onnx_temporal_pad_config_invalid") from None
