from pathlib import Path

import pytest

from app.contours.identity.implementation_digest import (
    ImplementationDigestError,
    _hash_source_files,
    compute_local_implementation_sha256,
)


def test_fingerprint_tracks_local_python_bytes_and_names_only(tmp_path: Path) -> None:
    source = tmp_path / "a.py"
    source.write_bytes(b"answer = 1\n")
    first = _hash_source_files(tmp_path)
    assert len(first) == 64
    assert first == _hash_source_files(tmp_path)
    (tmp_path / "media.png").write_bytes(b"synthetic")
    assert _hash_source_files(tmp_path) == first
    source.write_bytes(b"answer = 2\n")
    assert _hash_source_files(tmp_path) != first
    second = _hash_source_files(tmp_path)
    source.rename(tmp_path / "b.py")
    assert _hash_source_files(tmp_path) != second


def test_empty_or_missing_source_set_fails_without_path(tmp_path: Path) -> None:
    for source_dir in (tmp_path, tmp_path / "private-subdir"):
        with pytest.raises(ImplementationDigestError, match="^implementation_digest_invalid$") as exc:
            _hash_source_files(source_dir)
        assert str(source_dir) not in str(exc.value)


def test_current_implementation_digest_has_sha256_shape() -> None:
    digest = compute_local_implementation_sha256()
    assert len(digest) == 64
    assert set(digest) <= set("0123456789abcdef")
