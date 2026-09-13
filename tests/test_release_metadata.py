from pathlib import Path
import re

from mastermlx import __version__


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_project_and_changelog_versions_match():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', pyproject, flags=re.MULTILINE)

    assert match is not None
    assert match.group(1) == __version__
    assert f"## {__version__}" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
