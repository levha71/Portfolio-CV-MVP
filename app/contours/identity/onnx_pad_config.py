"""Load experimental ONNX PAD parameters; model provenance stays local."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.onnx_pad import PadModelSpec


@dataclass(frozen=True, repr=False)
class OnnxPadConfig:
    profile_id: str
    version: str
    model: PadModelSpec


def load_onnx_pad_config(
    config_path: Path,
    *,
    model_path: Path,
    expected_sha256: str,
    license_review_ref: str,
) -> OnnxPadConfig:
    try:
        data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        required = {
            "profile_id", "version", "status", "input_size", "color_order",
            "channel_mean", "pixel_scale", "crop_scale", "output_dimensions",
            "bona_fide_index", "output_kind", "max_model_bytes",
        }
        if not isinstance(data, dict) or not required <= set(data) <= required | {"crop_policy"}:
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
        return OnnxPadConfig(
            profile_id=data["profile_id"],
            version=data["version"],
            model=PadModelSpec(
                model_path=model_path,
                expected_sha256=expected_sha256,
                license_review_ref=license_review_ref,
                input_size=tuple(data["input_size"]),
                color_order=data["color_order"],
                channel_mean=tuple(data["channel_mean"]),
                pixel_scale=data["pixel_scale"],
                crop_scale=data["crop_scale"],
                output_dimensions=data["output_dimensions"],
                bona_fide_index=data["bona_fide_index"],
                output_kind=data["output_kind"],
                max_model_bytes=data["max_model_bytes"],
                crop_policy=data.get("crop_policy", "center_clip"),
            ),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        raise ValueError("onnx_pad_config_invalid") from None
