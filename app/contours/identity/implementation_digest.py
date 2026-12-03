"""Fingerprint local identity implementation source without Git or media access."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path


class ImplementationDigestError(ValueError):
    """Fixed diagnostic without local source paths or file contents."""

    def __init__(self) -> None:
        super().__init__("implementation_digest_invalid")


_MAX_SOURCE_FILES = 128
_MAX_SOURCE_BYTES = 2_000_000


def _hash_source_files(directory: Path) -> str:
    """Hash sorted direct Python files with names and lengths to delimit bytes."""
    try:
        files = sorted((path for path in directory.iterdir() if path.suffix == ".py"),
                       key=lambda path: path.name)
        if not files or len(files) > _MAX_SOURCE_FILES:
            raise ImplementationDigestError
        digest = sha256(b"ukz17-identity-python-v1\x00")
        total_bytes = 0
        for path in files:
            if path.is_symlink() or not path.is_file():
                raise ImplementationDigestError
            content = path.read_bytes()
            total_bytes += len(content)
            if total_bytes > _MAX_SOURCE_BYTES:
                raise ImplementationDigestError
            name = path.name.encode("utf-8")
            digest.update(len(name).to_bytes(2, "big"))
            digest.update(name)
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
        return digest.hexdigest()
    except (OSError, UnicodeError, OverflowError, ValueError):
        raise ImplementationDigestError from None


def compute_local_implementation_sha256() -> str:
    """Fingerprint this checkout's identity Python sources, including this file."""
    return _hash_source_files(Path(__file__).resolve().parent)
