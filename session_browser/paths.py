"""Working directories as text: compared, searched and shown.

Every path here is one a transcript recorded, often of a directory long
gone, so nothing asks the disk about it. On macOS and Linux a path is its own
spelling and these functions compare strings. Windows takes either slash and
any case for one directory, so there two paths are compared folded, and shown
as they were written.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

# os.path, under a name of our own: the tests put ntpath here, so that what
# Windows does is tried on every platform.
flavour = os.path

# How Rust's canonicalize, and so Codex, spells an ordinary path on Windows.
_VERBATIM = "\\\\?\\"


def plain(path: str) -> str:
    """*path* without the ``\\\\?\\`` that says to take it verbatim, which
    PowerShell and cmd do not ``cd`` to."""
    if not path.startswith(_VERBATIM) or flavour.sep == "/":
        return path
    rest = path[len(_VERBATIM) :]
    return "\\\\" + rest[4:] if rest[:4].upper() == "UNC\\" else rest


def fold(path: str) -> str:
    """*path* as something to compare: equal for one directory's spellings."""
    if flavour.sep == "/":
        return path
    return flavour.normcase(plain(path)).rstrip("\\")


def searchable(text: str) -> str:
    """*text*, a path or a piece of one, for a search that ignores case; on
    Windows it ignores which slash as well."""
    text = text.lower()
    return text if flavour.sep == "/" else text.replace("/", "\\")


def under(base: str) -> Callable[[str], bool]:
    """A test for being *base* or somewhere below it."""
    base = fold(base)
    below = base + flavour.sep

    def holds(path: str) -> bool:
        path = fold(path)
        return path == base or path.startswith(below)

    return holds


def name(path: str) -> str:
    """The last part of *path*, or *path* itself when it has none: a root."""
    trimmed = path.rstrip("/" if flavour.sep == "/" else "\\/")
    return flavour.basename(trimmed) or path


def tilde(path: str) -> str:
    """*path* with the home directory written as ``~``."""
    home = str(Path.home())
    if not under(home)(path):
        return path
    return "~" + plain(path)[len(home) :]
