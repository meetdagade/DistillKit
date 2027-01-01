"""Path confinement: symlink escapes, null bytes and mixed separators."""

from pathlib import Path

import pytest

from distillkit.core.exceptions import SecurityError
from distillkit.utils.security import safe_resolve_path


@pytest.mark.parametrize(
    "part",
    ["a\x00b", "\x00", "../x", "a/../../x", "a\\..\\..\\x", "a/..\\x", "/etc/passwd"],
)
def test_bad_segment_is_rejected(tmp_path: Path, part: str) -> None:
    with pytest.raises(SecurityError):
        safe_resolve_path(tmp_path, part)


@pytest.mark.parametrize("part", ["link", "link/secret.txt", "link\\secret.txt"])
def test_symlink_escape_is_rejected(tmp_path: Path, part: str) -> None:
    base = tmp_path / "workspace"
    outside = tmp_path / "outside"
    base.mkdir()
    outside.mkdir()
    try:
        (base / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not permitted on this system")
    with pytest.raises(SecurityError):
        safe_resolve_path(base, part)


def test_mixed_separators_inside_workspace(tmp_path: Path) -> None:
    assert safe_resolve_path(tmp_path, "a\\b/c.txt") == tmp_path.resolve() / "a" / "b" / "c.txt"
