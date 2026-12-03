"""Load illustrative ONNX encoder parameters; provenance stays outside Git."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.onnx_face_encoder import EncoderModelSpec


@dataclass(frozen=True, repr=False)
class EncoderConfig:
    profile_id: str
    version: str
    model: EncoderModelSpec


def load_encoder_config(
    config_path: Path,
    *,
    model_path: Path,
    expected_sha256: str,
    license_review_ref: str,
) -> EncoderConfig:
    try:
        data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        required = {
            "profile_id", "version", "status", "input_size", "output_dimensions",
            "color_order", "channel_mean", "pixel_scale", "max_model_bytes",
        }
        if not isinstance(data, dict) or set(data) != required:
            raise ValueError
        if data["status"] != "experimental":
            raise ValueError
        if not all(
            isinstance(data[name], str) and data[name].strip()
            for name in ("profile_id", "version")
        ):
            raise ValueError
        if (
            not isinstance(data["input_size"], list)
            or not isinstance(data["channel_mean"], list)
        ):
            raise ValueError
        return EncoderConfig(
            profile_id=data["profile_id"],
            version=data["version"],
            model=EncoderModelSpec(
                model_path=model_path,
                expected_sha256=expected_sha256,
                license_review_ref=license_review_ref,
                input_size=tuple(data["input_size"]),
                output_dimensions=data["output_dimensions"],
                color_order=data["color_order"],
                channel_mean=tuple(data["channel_mean"]),
                pixel_scale=data["pixel_scale"],
                max_model_bytes=data["max_model_bytes"],
            ),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        raise ValueError("encoder_config_invalid") from None
