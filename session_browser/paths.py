"""Working directories as text: compared, searched and shown.

Every path here is one a transcript recorded, often of a directory long
gone, so nothing asks the disk about it. On macOS and Linux a path is its own
spelling and these functions compare strings. Windows takes either slash and
any case for one directory, so there two paths are compared folded. A session's
directory is also put in one spelling, ``plain``, when it is discovered: rows
are grouped by it, and the agents do not agree on how to write one.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

# os.path, under a name of our own: the tests put ntpath here, so that what
# Windows does is tried on every platform.
flavour = os.path

# How Rust's canonicalize, and so Codex, spells an ordinary path on Windows.
_VERBATIM = "\\\\?\\"


def plain(path: str) -> str:
    """*path* as Windows writes it itself.

    With backslashes, where OpenCode records "/"; with the drive in capitals;
    and without the ``\\\\?\\`` that says to take a path verbatim, which
    PowerShell and cmd do not ``cd`` to. A path that is not a Windows one, from
    a session run in WSL, is left as it is.
    """
    if flavour.sep == "/":
        return path
    if path.startswith(_VERBATIM):
        path = path[len(_VERBATIM) :]
        if path[:4].upper() == "UNC\\":
            path = "\\\\" + path[4:]
    if path[1:3] in (":/", ":\\"):
        return path[0].upper() + path[1:].replace("/", "\\")
    return path.replace("/", "\\") if path.startswith("//") else path


def verbatim(path: str) -> str:
    """The absolute *path* as Windows opens it at any length. As :func:`plain`
    leaves it, Windows stops at 260 characters unless the machine has long paths
    switched on, while Node and Bun write past that either way."""
    if flavour.sep == "/" or path.startswith(_VERBATIM):
        return path
    path = flavour.normpath(path)
    return _VERBATIM + ("UNC" + path[1:] if path.startswith("\\\\") else path)


def fold(path: str) -> str:
    """*path* as something to compare: equal for one directory's spellings."""
    if flavour.sep == "/":
        return path
    return flavour.normcase(plain(path)).rstrip("\\")


def same(one: str, other: str) -> bool:
    """Whether two paths name one place. A provider records its directory with
    a trailing slash where a terminal multiplexer reports it without."""
    normal = flavour.normpath
    return fold(normal(one)) == fold(normal(other))


# How a command writes the home directory, in a POSIX shell and on Windows, in
# PowerShell and cmd too.
_HOME = re.compile(r"(?:~|\$HOME|\$\{HOME\})(?=/|\Z)")
_WINDOWS_HOME = re.compile(
    r"(?:~|\$\{?(?:HOME|(?:env:)?USERPROFILE)\}?|%USERPROFILE%)(?=[/\\]|\Z)",
    re.IGNORECASE,
)
# C:\ as Git Bash writes it, and as WSL does.
_MOUNTED = re.compile(r"/(?:mnt/)?([a-z])(?=/|\Z)", re.IGNORECASE)


def resolve(word: str, cwd: str | None, *, at_home: bool = True) -> str | None:
    """*word* of a command as an absolute path, read from *cwd*; None when it
    cannot be one.

    Only the home directory is expanded, and only *at_home*: a script that ran
    somewhere else, as in WSL, had another one.
    """
    windows = flavour.sep == "\\"
    m = (_WINDOWS_HOME if windows else _HOME).match(word)
    if m is not None:
        if not at_home:
            return None
        word = flavour.expanduser("~") + word[m.end() :]
    elif windows and (m := _MOUNTED.match(word)):
        word = f"{m[1]}:{word[m.end() :] or '/'}"
    elif not (flavour.isabs(word) or word.startswith("/")):
        # On Windows /home/x is a place in WSL or Git's Bash, not on C:.
        if not cwd:
            return None
        word = flavour.join(cwd, word)
    # Longer than any system takes: a sentence, or a script that says cd a
    # thousand times over.
    if len(word) > 4096:
        return None
    word = flavour.normpath(word)
    # normpath keeps two leading slashes, which POSIX lets a system give a
    # meaning of its own. Neither macOS nor Linux does. On Windows they begin a
    # share, and are backslashes by now.
    return word[1:] if word.startswith("//") else word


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
