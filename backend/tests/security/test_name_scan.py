"""The private-name scan.

The scan is run as a script, the way the Makefile and the commit hooks run it. The
names used here are made up for the test.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "name_scan.py"
NAMES = "# made-up names for the test\nZephyrine\nQuill Harbour\n"

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def scan(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def folder(tmp_path: Path, names: str | None = NAMES) -> Path:
    if names is not None:
        (tmp_path / "private-names.txt").write_text(names, encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "notes.md").write_text("An ordinary line.\n", encoding="utf-8")
    return tmp_path


def git(root: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, check=True)


def test_a_clean_folder_passes(tmp_path):
    result = scan(folder(tmp_path))

    assert result.returncode == 0, result.stdout + result.stderr
    assert "clean" in result.stdout


def test_a_name_is_found_and_never_printed(tmp_path):
    root = folder(tmp_path)
    (root / "docs" / "thanks.md").write_text(
        "First line.\n\nThanks to zephyrine for the idea.\n", encoding="utf-8"
    )

    result = scan(root)

    assert result.returncode == 1
    assert "docs/thanks.md:3" in result.stdout
    assert "zephyrine" not in (result.stdout + result.stderr).lower()


def test_spacing_and_case_do_not_hide_a_name(tmp_path):
    root = folder(tmp_path)
    (root / "a.txt").write_text("see QUILL-HARBOUR\n", encoding="utf-8")
    (root / "b.txt").write_text("one\ntwo quillharbour\n", encoding="utf-8")
    (root / "c.txt").write_text("split quill\nharbour here\n", encoding="utf-8")

    result = scan(root)

    assert result.returncode == 1
    for expected in ("a.txt:1", "b.txt:2", "c.txt:1"):
        assert expected in result.stdout


def test_only_whole_words_count(tmp_path):
    root = folder(tmp_path)
    (root / "a.txt").write_text("zephyrines and tranquillharbour\n", encoding="utf-8")

    assert scan(root).returncode == 0


def test_a_name_in_a_file_name_is_found(tmp_path):
    root = folder(tmp_path)
    (root / "docs" / "zephyrine-notes.md").write_text("Nothing here.\n", encoding="utf-8")

    result = scan(root)

    assert result.returncode == 1
    assert "file's own name" in result.stdout


def test_private_files_are_left_out_of_a_plain_folder(tmp_path):
    root = folder(tmp_path)
    (root / "NOTES_PRIVATE.md").write_text("Zephyrine said so.\n", encoding="utf-8")
    (root / "NOTES.local.md").write_text("Zephyrine again.\n", encoding="utf-8")

    assert scan(root).returncode == 0


def test_a_missing_names_file_stops_the_scan_unless_allowed(tmp_path):
    root = folder(tmp_path, names=None)

    assert scan(root).returncode == 2
    assert scan(root, "--allow-missing").returncode == 0


def test_a_commit_message_is_scanned(tmp_path):
    root = folder(tmp_path)
    message = root / "message.txt"

    message.write_text("Add the walkthrough\n\nAs agreed with Zephyrine.\n", encoding="utf-8")
    result = scan(root, "--message", str(message))
    assert result.returncode == 1
    assert "line 3" in result.stdout
    assert "zephyrine" not in result.stdout.lower()

    message.write_text("Add the walkthrough\n", encoding="utf-8")
    assert scan(root, "--message", str(message)).returncode == 0


@needs_git
def test_a_private_file_that_git_does_not_ignore_fails_the_scan(tmp_path):
    root = folder(tmp_path)
    git(root, "init", "-q")

    result = scan(root)

    assert result.returncode == 1
    assert "private-names.txt is private and git does not ignore it" in result.stdout


@needs_git
def test_in_a_repository_ignored_files_are_skipped_and_new_files_are_scanned(tmp_path):
    root = folder(tmp_path)
    git(root, "init", "-q")
    (root / ".gitignore").write_text("private-names.txt\nbuild/\n", encoding="utf-8")
    (root / "build").mkdir()
    (root / "build" / "out.txt").write_text("zephyrine\n", encoding="utf-8")

    assert scan(root).returncode == 0

    (root / "new.md").write_text("not added yet: Zephyrine\n", encoding="utf-8")
    result = scan(root)
    assert result.returncode == 1
    assert "new.md:1" in result.stdout
