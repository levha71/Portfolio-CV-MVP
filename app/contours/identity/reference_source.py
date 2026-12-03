"""Opaque reference-image source contract and bounded local test adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Protocol

from app.contours.identity.reference_image_decoder import (
    DecodedReferenceImage,
    ReferenceImageLimits,
    decode_reference_image,
)


class ReferenceSourceError(Exception):
    """A missing or disallowed reference, without the reference key or path."""

    def __init__(self) -> None:
        super().__init__("reference_unavailable")
        self.reason_code = "reference_unavailable"


class ReferenceImageSource(Protocol):
    """Resolve an upstream-selected opaque reference to one decoded image."""

    def load(
        self, reference_image_ref: str, limits: ReferenceImageLimits | None = None
    ) -> DecodedReferenceImage: ...


class LocalMappedReferenceSource:
    """Local-only adapter: explicit ref-to-relative-path mapping, no path lookup by ref."""

    def __init__(self, root: Path, mapping: Mapping[str, str]) -> None:
        try:
            root_path = Path(root)
            if (
                not root_path.is_absolute()
                or str(root_path).startswith("\\\\")
                or any(component.is_symlink() or component.is_junction()
                       for component in (root_path, *root_path.parents))
                or not root_path.is_dir()
            ):
                raise ValueError
            self._root = root_path.resolve(strict=True)
            self._mapping = dict(mapping)
        except (OSError, TypeError, ValueError):
            raise ReferenceSourceError() from None

    def load(
        self, reference_image_ref: str, limits: ReferenceImageLimits | None = None
    ) -> DecodedReferenceImage:
        try:
            if not isinstance(reference_image_ref, str) or not reference_image_ref:
                raise ValueError
            relative = self._mapping[reference_image_ref]
            if not isinstance(relative, str) or not relative:
                raise ValueError
            relative_path = Path(relative)
            if relative_path.drive or relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError
            candidate = self._root
            for segment in relative_path.parts:
                candidate = candidate / segment
                if candidate.is_symlink() or candidate.is_junction():
                    raise ValueError
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(self._root)
            if not resolved.is_file():
                raise ValueError
        except (KeyError, OSError, TypeError, ValueError):
            raise ReferenceSourceError() from None
        return decode_reference_image(resolved, limits)
