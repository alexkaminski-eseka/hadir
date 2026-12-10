"""Fail when a private name appears in a file that could be committed.

The names live in ``private-names.txt`` at the repo root, one per line.
Git ignores that file and it must stay that way. Matching ignores case and the spacing
inside a name, and only whole words count.

The output gives the file and the line number and never the name, so a log of this scan
cannot leak what it is looking for.

    python scripts/name_scan.py                  scan the repo
    python scripts/name_scan.py --message FILE   scan one file, such as a commit message
    python scripts/name_scan.py --allow-missing  pass when there is no names file

Exit codes: 0 clean, 1 a name was found or a private file is not ignored, 2 no names file.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess  # noqa: S404 - asks git for the list of files, with fixed arguments
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NAMES_FILE = "private-names.txt"

# Never committed. If git does not ignore one of these, the scan fails whatever it contains.
PRIVATE_FILES = ("*_PRIVATE.md", "*.local.md", NAMES_FILE, ".env")

# Left out when the folder is not a git repository yet, where git cannot say what is ignored.
SKIPPED_FOLDERS = frozenset(
    {".git", ".venv", "node_modules", "dist", "__pycache__", ".pytest_cache", ".ruff_cache"}
)
SKIPPED_PREFIXES = ("data/raw/",)


def read_names(path: Path) -> list[str]:
    """One name per line. Blank lines and lines that start with # are skipped."""
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.append(line)
    return names


def build_pattern(names: list[str]) -> re.Pattern[str]:
    """Whole words only. A space in a name also matches a hyphen, an underscore or nothing."""
    alternatives = []
    for name in names:
        words = [re.escape(word) for word in name.split()]
        alternatives.append(r"[\s_-]*".join(words))
    return re.compile(
        r"(?<![A-Za-z0-9])(?:" + "|".join(alternatives) + r")(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


def is_private(relative: str) -> bool:
    name = relative.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(name, pattern) for pattern in PRIVATE_FILES)


def git_files(root: Path, *arguments: str) -> list[str] | None:
    """Paths from ``git ls-files``, or None when this is not a git repository."""
    try:
        result = subprocess.run(  # noqa: S603 - fixed arguments, no shell
            ["git", "-C", str(root), "ls-files", "-z", *arguments],  # noqa: S607
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return [path for path in result.stdout.decode("utf-8", "replace").split("\0") if path]


def candidate_files(root: Path) -> tuple[list[str], list[str]]:
    """The files that are or could be committed, and the private files git does not ignore."""
    tracked = git_files(root, "--cached")
    if tracked is None:
        found = []
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root).as_posix()
            if not path.is_file() or SKIPPED_FOLDERS.intersection(relative.split("/")):
                continue
            if relative.startswith(SKIPPED_PREFIXES) or is_private(relative):
                continue
            found.append(relative)
        return found, []
    untracked = git_files(root, "--others", "--exclude-standard") or []
    everything = sorted(set(tracked) | set(untracked))
    return (
        [path for path in everything if not is_private(path)],
        [path for path in everything if is_private(path)],
    )


def lines_with_a_name(text: str, pattern: re.Pattern[str]) -> list[int]:
    return sorted({text.count("\n", 0, match.start()) + 1 for match in pattern.finditer(text)})


def scan_file(path: Path, pattern: re.Pattern[str]) -> list[int]:
    try:
        data = path.read_bytes()
    except OSError:
        return []
    if b"\0" in data:
        return []  # a binary file
    return lines_with_a_name(data.decode("utf-8", "replace"), pattern)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Look for private names before a commit.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="the repo to scan")
    parser.add_argument("--names", type=Path, help=f"the names file (default: {NAMES_FILE})")
    parser.add_argument("--message", type=Path, help="scan this one file and nothing else")
    parser.add_argument(
        "--allow-missing", action="store_true", help="pass when there is no names file"
    )
    arguments = parser.parse_args(argv)

    root = arguments.root.resolve()
    names_path = arguments.names or root / NAMES_FILE
    if not names_path.is_file():
        if arguments.allow_missing:
            print(f"name scan: no {NAMES_FILE}, so there is nothing to look for")
            return 0
        print(
            f"name scan: {NAMES_FILE} is missing. Create it at the repo root with one private "
            "name per line. Git ignores it.",
            file=sys.stderr,
        )
        return 2
    names = read_names(names_path)
    if not names:
        print(f"name scan: {NAMES_FILE} has no names in it", file=sys.stderr)
        return 2
    pattern = build_pattern(names)

    if arguments.message:
        lines = scan_file(arguments.message, pattern)
        if lines:
            listed = ", ".join(str(line) for line in lines)
            print(f"name scan: a private name is in the message, on line {listed}")
            return 1
        return 0

    files, exposed = candidate_files(root)
    hits = []
    for relative in files:
        if pattern.search(relative):
            hits.append(f"{relative} (in the file's own name)")
        hits.extend(f"{relative}:{line}" for line in scan_file(root / relative, pattern))

    for relative in exposed:
        print(f"name scan: {relative} is private and git does not ignore it")
    if hits:
        print(f"name scan: a private name was found in {len(hits)} place(s)")
        for hit in hits:
            print(f"  {hit}")
    if hits or exposed:
        return 1
    print(f"name scan: clean ({len(files)} files, {len(names)} names)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
