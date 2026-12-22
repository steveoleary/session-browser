"""Which sessions worked in a directory, wherever they were started.

Where a session started says little about where it worked. In one history
(3,216 sessions, 2026-12-22), 413 sessions named a path inside one of its 60
busiest directories in a tool call without having started there: 154 of them
for the busiest alone, beside the 588 that had.

A path counts where a tool would act on it: a field that holds one, a word of
a shell command, a patch's file header. Text that only mentions it does not:
prose, a prompt for a subagent, a file's new content, a heredoc's body, any
output.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator

from . import transcript
from .discovery import Session
from .shell_commands import (
    call_scripts,
    js_strings,
    resolve_path,
    script_dirs,
    script_paths,
)
from .transcript import TranscriptEntry, TranscriptUnreadable

# The input fields that held a path, over 148,742 calls of five providers'
# tools (2026-12-22). "workdir" and "cwd" are read apart: the others are
# relative to them. A field not listed that sometimes holds one is another
# agent's address (Codex's "target"), a report, or prose.
_PATH_FIELDS = frozenset(
    (
        "file_path",
        "filePath",
        "filename",
        "notebook_path",
        "path",
        "paths",
        "screenshotPath",
        "scriptPath",
        "target_directory",
        "target_file",
    )
)
# Tools handed a patch: Codex's own takes it bare, OpenCode's as a JSON field.
_PATCH_TOOLS = frozenset(("apply_patch", "patch"))
_PATCH = "*** Begin Patch"
_PATCHED = re.compile(
    r"^\*\*\* (?:(?:Add|Update|Delete) File|Move to): (.+)$", re.MULTILINE
)
_JS_WORKDIR = re.compile(r"""\bworkdir["']?\s*:\s*(["'`])(.*?)\1""")
_SPACE = re.compile(r"\s")
_DECODER = json.JSONDecoder()


class PathFilter:
    """``--touches PATH``. *path* is made absolute; it need not exist."""

    def __init__(self, path: str):
        self.path = resolve_path(path, None) or os.path.abspath(path)
        # Compared without case, as --cwd and --repo are.
        self._path = self.path.casefold()
        self._inside = self._path.rstrip("/") + "/"
        # What the text of a call inside PATH cannot be without: PATH's last
        # component, or the longest run of it that JSON and shell quoting both
        # leave alone. Not so when PATH holds the home directory, which calls
        # write as ~.
        name = os.path.basename(self._path)
        runs = re.findall(r"[\w.-]+", name, re.ASCII)
        self._needles = [max(runs, key=len, default=name) or "/"]
        if self.holds(os.path.expanduser("~")):
            self._needles += ["~", "$home", "${home}"]

    def holds(self, path: str | None, *, word: bool = False) -> bool:
        """Whether *path* is PATH or under it. A *word* of a script with a
        space in the part below PATH is a sentence that starts with a path."""
        if not path:
            return False
        path = path.casefold()
        if path == self._path:
            return True
        if not path.startswith(self._inside):
            return False
        return not word or _SPACE.search(path, len(self._path)) is None

    def split(self, sessions: list[Session]) -> tuple[list[Session], list[Session]]:
        """(the *sessions* that touch PATH, those that could not be read).

        One started inside PATH is never opened. Of the rest, a scan of the
        cached text rules out those that never write PATH's name, and only the
        calls of what is left are read.
        """
        kept = {id(s) for s in sessions if self.holds(s.cwd)}
        unread: list[Session] = []
        unsettled: list[Session] = []
        for r in transcript.search_sessions(
            [s for s in sessions if id(s) not in kept], self._needles, defer=True
        ):
            if r.deferred:
                unsettled.append(r.session)
            elif r.unreadable:
                unread.append(r.session)
            elif self.named_in((m.entry for m in r.matches), r.session.cwd):
                kept.add(id(r.session))
        for session, touched in zip(unsettled, self._check(unsettled), strict=True):
            if touched is None:
                unread.append(session)
            elif touched:
                kept.add(id(session))
        return [s for s in sessions if id(s) in kept], unread

    def _check(self, sessions: list[Session]) -> list[bool | None]:
        """For each of *sessions*, whether its calls name PATH; None when it
        cannot be read.

        On worker processes when there are many. It is all Python, so threads
        only get in each other's way: the 2,100 sessions that hold one short
        name took 1.9 s on eight threads, 1.6 s on one and 0.5 s on six
        processes. In batches, because each takes under a millisecond: handed
        out singly on a busy machine they took 4.8 s, and by 32 they took 0.8.
        """
        jobs = [
            (n, (self, sessions[at : at + 32]))
            for n, at in enumerate(range(0, len(sessions), 32))
        ]
        done = transcript._PROC_FALLBACK
        if len(sessions) >= transcript._PROC_MIN_CANDIDATES:
            done = transcript._map_in_processes(_read_batch, jobs, None)
        if done is transcript._PROC_FALLBACK:
            done = {n: _read_batch(job) for n, job in jobs}
        return [touched for n, _ in jobs for touched in done[n]]

    def named_in(self, entries: Iterable[TranscriptEntry], cwd: str | None) -> bool:
        """Whether a tool call among *entries* names PATH, in a session
        started in *cwd*."""
        for entry in entries:
            meta = entry.metadata
            if not meta or meta.get("kind") != "call":
                continue
            text = entry.text.casefold()
            if not any(needle in text for needle in self._needles):
                continue
            for path, word in _call_paths(meta.get("tool") or "", entry.text, cwd):
                if self.holds(path, word=word):
                    return True
        return False


def _read_batch(job: tuple[PathFilter, list[Session]]) -> list[bool | None]:
    wanted, sessions = job
    answers: list[bool | None] = []
    for session in sessions:
        try:
            entries = transcript.iter_entries(session, [])
            answers.append(wanted.named_in(entries, session.cwd))
        except (TranscriptUnreadable, OSError):
            answers.append(None)
    return answers


def _call_paths(
    tool: str, text: str, cwd: str | None
) -> Iterator[tuple[str | None, bool]]:
    """What one call, recorded as *text*, names: (absolute path, whether it is
    only a word of a script, which may be no path at all)."""
    dirs = [cwd]
    if tool == "exec":
        # Codex's JavaScript. A string that is a path from its first character
        # is handed to something, by way of a variable or not.
        for string in js_strings(text):
            if _PATCH in string:
                yield from _patched(string, cwd)
            elif string[:1] in ("/", "~", "$"):
                yield resolve_path(string, cwd), True
        # Which script ran in which is not followed: 128 of 29,461 such calls
        # name more than one directory.
        dirs = [resolve_path(m[2], cwd) for m in _JS_WORKDIR.finditer(text)] or dirs
    else:
        try:
            value = _DECODER.raw_decode(text, len(tool) + 1)[0]
        except (ValueError, RecursionError):
            if tool in _PATCH_TOOLS:
                yield from _patched(text, cwd)
            return
        if type(value) is not dict:
            return
        at = value.get("workdir") or value.get("cwd")
        if type(at) is str:
            dirs = [resolve_path(at, cwd)]
        for path in _path_fields(value):
            yield resolve_path(path, dirs[0]), False
        if tool in _PATCH_TOOLS:
            for given in value.values():
                if type(given) is str and _PATCH in given:
                    yield from _patched(given, dirs[0])
    scripts = call_scripts(tool, text)
    for at in dict.fromkeys(dirs):
        yield at, False
        for script in scripts:
            if _PATCH in script:
                # Where it had got to by the patch is not followed.
                for where in script_dirs(script, at):
                    yield from _patched(script, where)
            for path in script_paths(script, at):
                yield path, True


def _patched(patch: str, cwd: str | None) -> Iterator[tuple[str | None, bool]]:
    for path in _PATCHED.findall(patch):
        yield resolve_path(path.strip(), cwd), False


def _path_fields(value: dict) -> Iterator[str]:
    """The strings in *value*'s path fields, however deep."""
    pending: list[tuple[str, object]] = [("", value)]
    while pending:
        key, value = pending.pop()
        if type(value) is str:
            if key in _PATH_FIELDS:
                yield value
        elif type(value) is dict:
            pending.extend(value.items())
        elif type(value) is list:
            pending.extend((key, item) for item in value)
