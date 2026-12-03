"""Reject nonlocal or redirected filesystem paths before media/model intake."""

from __future__ import annotations

from pathlib import Path


class LocalFileError(ValueError):
    """Fixed error without the rejected path."""

    def __init__(self) -> None:
        super().__init__("local_file_invalid")


def resolve_local_file(path: Path) -> Path:
    """Resolve an existing regular file without UNC, symlink, or junction hops."""
    try:
        if (
            not isinstance(path, Path)
            or not path.is_absolute()
            or str(path).startswith("\\\\")
            or ".." in path.parts
        ):
            raise LocalFileError
        for component in (path, *path.parents):
            if component.is_symlink() or component.is_junction():
                raise LocalFileError
        resolved = path.resolve(strict=True)
        if not resolved.is_file():
            raise LocalFileError
        return resolved
    except Exception:
        raise LocalFileError from None
