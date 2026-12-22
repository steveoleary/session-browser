"""Which sessions an agent process still has open, right now.

Claude Code and Grok say so themselves: each running Claude Code keeps
``~/.claude/sessions/<pid>.json`` naming its session, and Grok lists the
sessions it has open in ``~/.grok/active_sessions.json`` (discovery reads
both). The other agents keep no such record, so the answer comes from the
running processes themselves:

- a session id in a process's arguments -- ``codex resume <id>``,
  ``pi --session <id>``, ``opencode -s <id>`` -- names the session it runs;
- a transcript a process holds open is the one it is writing. Codex keeps
  its rollout open for as long as the session runs;
- Pi appends by path and OpenCode writes one shared database, so a Pi or
  OpenCode started without naming a session is placed by its folder: a
  session in the folder it runs in, written to since it started, is one it
  is running (OpenCode can switch sessions inside, so each counts). The rule
  is inlet/herdr-sessions' (MIT) for OpenCode.

Three answers, as everywhere on a Session: True when a running process is
shown to hold the session, False when no process of that agent is running at
all, and None when one is running but nothing ties it to this session -- a
Pi in another folder, or one whose sessions there are older than it -- and
saying False would be a guess.

Cheap and quiet by construction. The process table is read through the
kernel's own calls (``proc_listallpids`` and ``sysctl`` on macOS, ``/proc``
on Linux): about 2 ms for 840 processes here, 2026-11-24, with no
subprocess. ``lsof`` runs only on macOS when a Codex process exists, for those
pids alone (13 ms); Linux has the same in ``/proc``. Any failure marks nothing:
a session is never called live, or not live, on the strength of a probe that
did not work. What could not be found out is said, though, and a delete is
refused for it.

On Windows ``windows.py`` answers the same questions. There is no ``lsof``, so
which rollout a Codex holds open is asked of the Restart Manager, a file at a
time where lsof is asked a process at a time.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from .discovery import (
    Session,
    _claude_live_session_ids,
    _grok_live_session_ids,
    pid_running,
)
from .paths import plain

log = logging.getLogger(__name__)

# The agents found by their processes, by the program name each runs as.
# Pi is a node script (``node /opt/homebrew/bin/pi``); the rest are native
# binaries. Claude Code and Grok are not here: each keeps a registry of the
# sessions open right now, which discovery reads and which answers for them.
_AGENTS = frozenset({"codex", "pi", "opencode"})
_REGISTRIES = {"claude": _claude_live_session_ids, "grok": _grok_live_session_ids}
_INTERPRETERS = frozenset({"node", "bun"})
# Agents whose process keeps its own transcript open while it runs.
_HOLDS_TRANSCRIPT_OPEN = frozenset({"codex"})
# Agents whose process, started without naming a session, is placed by its
# folder: a session there written to since the process started is what it
# is running. OpenCode can switch sessions inside, so each such one counts.
# The rule inlet/herdr-sessions (MIT) reads OpenCode by; Pi has the same shape.
_PLACED_BY_FOLDER = frozenset({"opencode", "pi"})
# Slack for a session written a moment before its process's start time is
# rounded down to the second.
_START_SLACK = 2.0


# A program's file can keep the name of what it was built for: Homebrew and
# WinGet install codex-aarch64-apple-darwin and codex-x86_64-pc-windows-msvc.exe
# and only link "codex" to it, and a process table gives the file's own name.
# Linux cuts that name at 15 characters.
_BUILT_FOR = re.compile(r"-(?:x86_64|aarch64)(?:-.*)?\Z")
# Two more names that an agent goes by: the OpenCode that its desktop app
# brings, and a Pi that another program runs, which calls itself so.
_ALSO_NAMED = {"opencode-cli": "opencode", "pi-rpc": "pi"}


def bare_name(program: str) -> str:
    """The name an agent goes by, of *program*, the name of its file."""
    name = _BUILT_FOR.sub("", program)
    return _ALSO_NAMED.get(name, name)


@dataclass(frozen=True)
class AgentProcess:
    pid: int
    agent: str
    argv: tuple[str, ...]


def _program(argv: list[str]) -> str:
    """The agent *argv* runs, or "": its first argument, or its second when
    the first is an interpreter."""
    if not argv:
        return ""
    if sys.platform == "win32":
        return _windows_program(argv)
    name = os.path.basename(argv[0])
    if name in _INTERPRETERS and len(argv) > 1:
        name = os.path.basename(argv[1])
    name = bare_name(name)
    return name if name in _AGENTS else ""


# Agents whose script is not named for them, by the npm package it belongs to.
_PACKAGES = {"pi-coding-agent": "pi", "claude-code": "claude"}


def _windows_program(argv: Sequence[str], agents: Collection[str] = _AGENTS) -> str:
    """:func:`_program` for a Windows command line: which of *agents* it runs.

    A program there has an extension and either slash in its path. And npm
    has no links to make: where macOS runs ``node /opt/homebrew/bin/pi``, the
    ``.cmd`` it writes on Windows runs the package's own script,
    ``node.exe ...\\@openai\\codex\\bin\\codex.js``. So a script goes by its
    name less the ``.js``, and Pi's, which is a ``cli.js``, by its package:
    the one it is installed in, since a folder of that name further up is
    only where somebody keeps a checkout.

    The script is the first argument that is no option, or one further on
    that npm installed: an option can take a value of its own ahead of it
    (``node --import tsx ...``).
    """
    from . import windows

    name = windows.program_name(argv[0])
    if name not in _INTERPRETERS:
        return name if name in agents else ""
    first, *others = [a for a in argv[1:] if not a.startswith("-")] or [""]
    for script in (first, *(a for a in others if _npm_package(a))):
        name = windows.program_name(script).removesuffix(".js")
        name = _PACKAGES.get(_npm_package(script), name)
        if name in agents:
            return name
    return ""


def running_in(pid: int, argv: Sequence[str]) -> AgentProcess | None:
    """The agent in a Windows terminal that was opened on the program *pid*,
    started with *argv*: that program itself, or the nearest agent below it,
    which is what a shell is running."""
    from . import windows

    agents = _AGENTS | _REGISTRIES.keys()
    itself = _windows_program(argv, agents) if argv else ""
    below = None
    try:
        for child, given in windows.processes_below(pid, agents | _INTERPRETERS):
            if agent := _windows_program(given, agents):
                below = AgentProcess(child, agent, tuple(given))
                break
    except Exception as exc:
        log.debug("could not read what runs below %s: %s", pid, exc)
    # Scoop starts a program through one of the same name, and Claude Code's
    # package can through a script: each hands on what it was told, and the
    # record of the session goes by the program's own pid. Any other agent below
    # an agent is one that it started.
    if below and (
        not itself or (itself, _told(argv)) == (below.agent, _told(below.argv))
    ):
        return running_in(below.pid, below.argv)
    return AgentProcess(pid, itself, tuple(argv)) if itself else None


def _told(argv: Sequence[str]) -> tuple[str, ...]:
    """What *argv* has for the agent: all after the program, or its script."""
    scripts = (i for i, a in enumerate(argv) if i and _npm_package(a) in _PACKAGES)
    return tuple(argv[next(scripts, 0) + 1 :])


def _npm_package(script: str) -> str:
    """The npm package *script* is installed in, without its scope, or ""."""
    import ntpath

    # What npx starts, it starts by way of the folder of commands:
    # node_modules\.bin\\..\@scope\package\cli.js.
    path = ntpath.normpath(script.lower()).replace("\\", "/")
    # With a slash in front, since it may be a relative one.
    _, installed, inside = f"/{path}".rpartition("/node_modules/")
    if not installed:
        return ""
    if inside.startswith("@"):
        inside = inside.partition("/")[2]
    return inside.partition("/")[0]


def _system_is_known() -> bool:
    return sys.platform in ("darwin", "win32") or sys.platform.startswith("linux")


def agent_processes() -> list[AgentProcess] | None:
    """Every running agent process, or None when the process table cannot be
    read on this machine."""
    try:
        if sys.platform == "darwin":
            table = _darwin_processes()
        elif sys.platform.startswith("linux"):
            table = _linux_processes()
        elif sys.platform == "win32":
            from . import windows

            table = windows.processes(_CANDIDATE_NAMES)
        else:
            return None
    except Exception as exc:
        log.debug("could not read the process table: %s", exc)
        return None
    found = []
    for pid, argv in table:
        agent = _program(argv)
        if agent:
            found.append(AgentProcess(pid, agent, tuple(argv)))
    return found


# Names worth reading the arguments of: the agents themselves, and the
# interpreters one of them runs under. Everything else is skipped on its
# name alone, which is what keeps a scan of every process at a few ms.
_CANDIDATE_NAMES = _AGENTS | _INTERPRETERS


def _darwin_processes() -> list[tuple[int, list[str]]]:
    # Imported here, not at the top: ctypes is 3 ms of import, and only a
    # command that asks about live sessions on macOS should pay it.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    count = libc.proc_listallpids(None, 0)
    if count <= 0:
        raise OSError("proc_listallpids reported no processes")
    pids = (ctypes.c_int * (count + 64))()
    count = libc.proc_listallpids(pids, ctypes.sizeof(pids))
    name = ctypes.create_string_buffer(64)
    out = []
    for i in range(max(count, 0)):
        pid = pids[i]
        if pid <= 0 or libc.proc_name(pid, name, len(name)) <= 0:
            continue
        if bare_name(name.value.decode(errors="replace")) not in _CANDIDATE_NAMES:
            continue
        argv = _darwin_argv(ctypes, libc, pid)
        if argv:
            out.append((pid, argv))
    return out


_CTL_KERN, _KERN_PROCARGS2 = 1, 49


def _darwin_argv(ctypes, libc, pid: int) -> list[str]:
    """A process's arguments, from ``sysctl kern.procargs2``: the argument
    count, the executable's path, NUL padding, then the arguments."""
    import struct

    mib = (ctypes.c_int * 3)(_CTL_KERN, _KERN_PROCARGS2, pid)
    size = ctypes.c_size_t(0)
    if libc.sysctl(mib, 3, None, ctypes.byref(size), None, 0) != 0:
        return []
    buf = ctypes.create_string_buffer(size.value)
    if libc.sysctl(mib, 3, buf, ctypes.byref(size), None, 0) != 0:
        return []
    raw = buf.raw[: size.value]
    if len(raw) < 4:
        return []
    (argc,) = struct.unpack_from("i", raw)
    rest = raw[4:]
    rest = rest[rest.find(b"\0") :].lstrip(b"\0")
    return [a.decode(errors="replace") for a in rest.split(b"\0")[:argc]]


def _linux_processes() -> list[tuple[int, list[str]]]:
    out = []
    user = os.geteuid()
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"/proc/{entry.name}/comm", "rb") as fh:
                name = fh.read().strip().decode(errors="replace")
            if bare_name(name) not in _CANDIDATE_NAMES:
                continue
            # Another user's has that user's sessions, and will not say where
            # it runs. macOS does not even give its arguments.
            if user and os.stat(entry.path).st_uid != user:
                continue
            with open(f"/proc/{entry.name}/cmdline", "rb") as fh:
                raw = fh.read()
        except OSError:
            continue  # gone, or not ours to read
        argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
        if argv:
            out.append((int(entry.name), argv))
    return out


_TRANSCRIPTS = (".jsonl", ".jsonl.zst")


def _lsof(*asked: str) -> str | None:
    """What macOS's lsof prints, or None when it does not run."""
    try:
        result = subprocess.run(
            # By its full path: whoever started this may leave /usr/sbin out of
            # PATH. In the C locale it writes a letter such as é as \xc3\xa9.
            ["/usr/sbin/lsof", *asked],
            env=os.environ | {"LC_ALL": "en_US.UTF-8"},
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("lsof failed: %s", exc)
        return None
    # It exits 1 when one of the pids has gone since the scan, and still lists
    # the others, so the output is what decides.
    return result.stdout if result.returncode in (0, 1) else None


def _open_transcripts(pids: list[int], among: Iterable[str]) -> set[str] | None:
    """The names of the transcripts *pids* hold open, or None if that cannot
    be read. *among* is the transcripts it matters for, which only Windows
    needs to be told.

    A name is enough, for it holds the session's id. And it is the same
    wherever the process sees the file: below a link, or where a container has
    its own path to it.
    """
    if not pids:
        return set()
    if sys.platform == "win32":
        found = _windows_open_files(pids, among)
    elif sys.platform.startswith("linux"):
        found = _linux_open_files(pids)
    else:
        listed = _lsof("-n", "-P", "-Fn", "-p", ",".join(map(str, pids)))
        found = None if listed is None else listed.splitlines()
    if found is None:
        return None
    return {os.path.basename(path) for path in found if path.endswith(_TRANSCRIPTS)}


def _linux_open_files(pids: list[int]) -> list[str] | None:
    # From /proc, which is where lsof reads it, and not every Linux has that.
    found = []
    for pid in pids:
        folder = f"/proc/{pid}/fd"
        try:
            for number in os.listdir(folder):
                with contextlib.suppress(FileNotFoundError):  # closed since
                    found.append(os.readlink(f"{folder}/{number}"))
        except (FileNotFoundError, ProcessLookupError):
            continue  # it has ended since the scan
        except OSError as exc:
            log.debug("could not read what process %s has open: %s", pid, exc)
            return None
    return found


def _windows_open_files(pids: list[int], among: Iterable[str]) -> list[str] | None:
    from . import windows

    def written(path: str) -> float:
        try:
            return os.stat(path).st_mtime
        except OSError:
            return 0.0

    # The one a process has open was nearly always written last.
    paths = sorted(filter(None, among), key=written, reverse=True)
    try:
        return list(windows.open_files(paths, pids))
    except Exception as exc:
        log.debug("could not read which transcripts are open: %s", exc)
        return None


def fill_live(sessions: Iterable[Session], *, refresh: bool = False) -> dict[str, str]:
    """Say, for each session, whether a running agent process holds it.

    Claude and Grok sessions keep what discovery read from their registries,
    unless *refresh* asks for them again -- what a guard about to act
    on the answer wants. Everything else is asked of the process table, once.

    What could not be found out is returned, by agent. A session of one that
    is not in there and is left at None is one that no running process was seen
    to hold, though all of them were looked at. (On a system whose processes
    are not read here at all, nothing is ever in there.)
    """
    sessions = list(sessions)
    if refresh:
        for provider, read in _REGISTRIES.items():
            listed = [
                s for s in sessions if s.provider == provider and not s.subagent_kind
            ]
            if not listed:
                continue
            ids = read()
            if ids is None:
                continue  # a registry that cannot be read leaves the answer
            for s in listed:
                s.live = s.id in ids
    others = [s for s in sessions if s.provider in _AGENTS]
    if not others:
        return {}
    procs = agent_processes()
    if procs is None:
        return dict.fromkeys(_AGENTS, "what is running") if _system_is_known() else {}
    unknown = {}
    by_agent: dict[str, list[AgentProcess]] = {}
    for proc in procs:
        by_agent.setdefault(proc.agent, []).append(proc)
    holding = [p.pid for p in procs if p.agent in _HOLDS_TRANSCRIPT_OPEN]
    open_names = _open_transcripts(
        holding,
        (s.content_path for s in others if s.provider in _HOLDS_TRANSCRIPT_OPEN),
    )
    if open_names is None:
        unknown |= dict.fromkeys(_HOLDS_TRANSCRIPT_OPEN, "which files it has open")
        open_names = set()
    unnamed = [
        p for p in procs if p.agent in _PLACED_BY_FOLDER and not _names_one(p, others)
    ]
    places = _process_places([p.pid for p in unnamed])
    unknown |= {
        p.agent: "which folder it is in"
        for p in unnamed
        if p.pid in places and places[p.pid] is None
    }
    for s in others:
        running = by_agent.get(s.provider)
        if not running:
            s.live = False
            continue
        # By id, or by the transcript's path, which Pi's --session also takes.
        named = any(_names(proc, s) for proc in running)
        held = (
            s.provider in _HOLDS_TRANSCRIPT_OPEN
            and os.path.basename(s.content_path) in open_names
        )
        placed = any(
            _placed(s, places.get(proc.pid))
            for proc in unnamed
            if proc.agent == s.provider
        )
        s.live = True if named or held or placed else None
    return unknown


def _names(proc: AgentProcess, s: Session) -> bool:
    if s.id in proc.argv or bool(s.content_path and s.content_path in proc.argv):
        return True
    if sys.platform != "win32" or not s.content_path:
        return False
    # The same path in another case, or with the other slash, is the same file.
    path = os.path.normcase(s.content_path)
    return any(os.path.normcase(arg) == path for arg in proc.argv)


def _names_one(proc: AgentProcess, sessions: list[Session]) -> bool:
    return any(_names(proc, s) for s in sessions if s.provider == proc.agent)


def _placed(s: Session, place: tuple[str, float] | None) -> bool:
    """Whether *s* is in the folder a process runs in, written since it began."""
    if place is None or not s.cwd:
        return False
    folder, started = place
    written = _epoch(s.updated_at)
    return (
        written is not None
        and written >= started - _START_SLACK
        and _realpath(s.cwd) == folder
    )


def _epoch(stamp: str) -> float | None:
    try:
        return datetime.fromisoformat(stamp).timestamp()
    except (ValueError, AttributeError):
        return None


def _process_places(pids: list[int]) -> dict[int, tuple[str, float] | None]:
    """{pid: (real path of its working directory, start time)} for *pids*: None
    for one that will not say, and nothing for one that has ended since."""
    if not pids:
        return {}
    read = {"win32": _windows_places, "darwin": _darwin_places}
    try:
        places = read.get(sys.platform, _linux_places)(pids)
    except Exception as exc:
        log.debug("could not read where processes %s run: %s", pids, exc)
        places = {}
    return {
        pid: (_realpath(places[pid][0]), places[pid][1]) if pid in places else None
        for pid in pids
        if pid in places or pid_running(pid)
    }


def _windows_places(pids: list[int]) -> dict[int, tuple[str, float]]:
    from . import windows

    places = {}
    for pid in pids:
        try:
            place = windows.process_place(pid)
        except Exception as exc:
            log.debug("could not read where process %s runs: %s", pid, exc)
            continue
        if place is not None:
            places[pid] = place
    return places


def _linux_places(pids: list[int]) -> dict[int, tuple[str, float]]:
    # All of it from /proc: a small Linux may have no ps, or one that cannot be
    # asked about a single process.
    booted = time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)
    places = {}
    for pid in pids:
        try:
            folder = os.readlink(f"/proc/{pid}/cwd")
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
                stat = fh.read()
        except OSError as exc:
            log.debug("could not read where process %s runs: %s", pid, exc)
            continue
        # So it writes a folder that has been removed, as a worktree can be with
        # the agent still in it.
        if not os.path.isdir(folder):
            folder = folder.removesuffix(" (deleted)")
        # The 22nd field, in ticks since the machine started. The second is the
        # program's name in brackets, which may hold a space or a bracket itself.
        began = int(stat.rpartition(")")[2].split()[19]) / os.sysconf("SC_CLK_TCK")
        places[pid] = folder, booted + began
    return places


def _darwin_places(pids: list[int]) -> dict[int, tuple[str, float]]:
    # Two subprocesses, run only when an agent placed by its folder is running.
    wanted = ",".join(map(str, pids))
    ps = subprocess.run(
        ["ps", "-o", "pid=,etime=", "-p", wanted],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=5,
        check=False,
    )
    now = time.time()
    folders, pid = {}, ""
    for line in (_lsof("-a", "-d", "cwd", "-Fpn", "-p", wanted) or "").splitlines():
        if line.startswith("p"):
            pid = line[1:]
        elif line.startswith("n"):
            folders[pid] = line[1:]
    places = {}
    for line in ps.stdout.splitlines():
        pid, _, etime = line.strip().partition(" ")
        elapsed = _elapsed_seconds(etime.strip())
        if pid in folders and elapsed is not None:
            places[int(pid)] = folders[pid], now - elapsed
    return places


def _elapsed_seconds(etime: str) -> int | None:
    """ps's elapsed time, ``[[days-]hours:]minutes:seconds``, in seconds."""
    days, _, clock = etime.rpartition("-")
    parts = clock.split(":")
    if not (1 < len(parts) <= 3) or not all(x.isdigit() for x in parts):
        return None
    if days and not days.isdigit():
        return None
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    return seconds + int(days or 0) * 86400


def _realpath(path: str) -> str:
    # The last line is what makes two spellings of one Windows path compare
    # equal, and leaves a path as it is everywhere else.
    if not path:
        return ""
    # Windows raises, of a share whose server does not answer.
    with contextlib.suppress(OSError):
        path = os.path.realpath(path)
    return os.path.normcase(plain(path))


def is_live(session: Session) -> bool:
    """Whether a running process holds *session*, asked afresh: for a delete
    or a resume about to act on the answer."""
    fill_live([session], refresh=True)
    return session.live is True


def describe(session: Session) -> str:
    """A few words on what holds *session* open, for a warning."""
    return f"open in a {session.provider} process"
