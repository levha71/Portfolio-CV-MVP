"""Local path gate tests use generated empty files only."""

from pathlib import Path
from unittest.mock import patch

import pytest

from app.contours.identity.local_file import LocalFileError, resolve_local_file


def test_local_regular_file_and_nonlocal_paths(tmp_path: Path) -> None:
    model = tmp_path / "synthetic.onnx"
    model.write_bytes(b"synthetic")
    assert resolve_local_file(model) == model.resolve(strict=True)
    for path in (Path("relative.onnx"), Path(r"\\example.invalid\share\model.onnx")):
        with pytest.raises(LocalFileError, match="^local_file_invalid$"):
            resolve_local_file(path)


def test_junction_ancestor_is_rejected_before_file_read(tmp_path: Path) -> None:
    directory = tmp_path / "models"
    directory.mkdir()
    model = directory / "synthetic.onnx"
    model.write_bytes(b"synthetic")
    with patch.object(Path, "is_junction", autospec=True,
                      side_effect=lambda path: path == directory):
        with pytest.raises(LocalFileError, match="^local_file_invalid$"):
            resolve_local_file(model)
    with patch.object(Path, "is_symlink", autospec=True,
                      side_effect=lambda path: path == directory):
        with pytest.raises(LocalFileError, match="^local_file_invalid$"):
            resolve_local_file(model)
