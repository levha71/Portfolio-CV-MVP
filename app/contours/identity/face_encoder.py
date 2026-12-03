"""Replaceable face-embedding contract; aligned pixels and vectors stay ephemeral."""

from __future__ import annotations

from typing import Any, Protocol, Sequence


class FaceEncoderAdapter(Protocol):
    """The same encoder instance must process reference and video faces."""

    def encode(self, aligned_face: Any) -> Sequence[float]: ...
