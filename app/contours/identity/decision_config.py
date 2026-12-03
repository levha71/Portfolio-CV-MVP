"""Load the versioned evidence-only routing profile."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.contours.identity.decision import RoutingProfile


@dataclass(frozen=True)
class RoutingConfig:
    profile_id: str
    version: str
    routing: RoutingProfile


def load_routing_config(path: Path) -> RoutingConfig:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        required = {"profile_id", "version", "status", "mode", "min_selected_frames"}
        if not isinstance(data, dict) or set(data) != required:
            raise ValueError
        if data["status"] != "experimental":
            raise ValueError
        if not all(
            isinstance(data[name], str) and data[name].strip()
            for name in ("profile_id", "version")
        ):
            raise ValueError
        return RoutingConfig(
            profile_id=data["profile_id"],
            version=data["version"],
            routing=RoutingProfile(data["min_selected_frames"], data["mode"]),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        raise ValueError("routing_config_invalid") from None
