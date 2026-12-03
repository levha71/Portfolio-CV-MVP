"""Load versioned SCRFD parameters; keep model provenance outside Git."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.scrfd_adapter import ScrfdModelSpec


@dataclass(frozen=True, repr=False)
class ScrfdConfig:
    profile_id: str
    version: str
    model: ScrfdModelSpec


def load_scrfd_config(
    config_path: Path,
    *,
    model_path: Path,
    expected_sha256: str,
    license_review_ref: str,
) -> ScrfdConfig:
    """Load public tuning values and attach private local model provenance."""
    try:
        data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        required = {
            "profile_id", "version", "status", "input_size",
            "detection_threshold", "nms_threshold", "max_pre_nms_candidates",
            "max_model_bytes",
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
        size = data["input_size"]
        if not isinstance(size, list) or len(size) != 2:
            raise ValueError
        return ScrfdConfig(
            profile_id=data["profile_id"],
            version=data["version"],
            model=ScrfdModelSpec(
                model_path=model_path,
                expected_sha256=expected_sha256,
                license_review_ref=license_review_ref,
                input_size=tuple(size),
                detection_threshold=data["detection_threshold"],
                nms_threshold=data["nms_threshold"],
                max_pre_nms_candidates=data["max_pre_nms_candidates"],
                max_model_bytes=data["max_model_bytes"],
            ),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        raise ValueError("scrfd_config_invalid") from None
