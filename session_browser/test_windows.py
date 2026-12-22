"""The Windows port, as far as a machine that is not Windows can hold it.

Written on macOS with no Windows machine to hand, so most of what is here runs
anywhere: the locale is forced to one that is not UTF-8, the Windows path rules
come from ``ntpath``, and command lines, handles and structures are supplied by
hand. What only Windows itself can answer is marked so and runs in CI's Windows
job.
"""

from __future__ import annotations

import ast
import ctypes
import io
import json
import ntpath
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import time
import zipfile
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from rich.console import Console

from session_browser import (
    app,
    cli,
    compressed,
    config,
    deletion,
    demo,
    discovery,
    entry_cache,
    launch,
    live,
    paths,
    perf_budget,
    resume,
    transcript,
    windows,
)
from session_browser.discovery import Session
from session_browser.live import fill_live
from session_browser.paths import verbatim
from session_browser.touches import PathFilter

ROOT = Path(__file__).resolve().parent.parent

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself")


def _records(*turns: tuple[str, str], cwd: str = "/Users/test/proj") -> list[bytes]:
    """Claude Code records, one per (role, text), as it writes them: UTF-8,
    with characters as themselves rather than escaped."""
    return [
        json.dumps(
            {
                "type": role,
                "cwd": cwd,
                "timestamp": f"2026-12-01T10:00:{n:02d}Z",
                "message": {"role": role, "content": text},
            },
            ensure_ascii=False,
        ).encode()
        for n, (role, text) in enumerate(turns)
    ]


def _claude_transcript(home: Path, sid: str, lines: list[bytes]) -> Path:
    project = home / ".claude" / "projects" / "-Users-test-proj"
    project.mkdir(parents=True, exist_ok=True)
    path = project / f"{sid}.jsonl"
    path.write_bytes(b"\n".join(lines) + b"\n")
    return path


def _run(home: Path, *argv: str, **env: str) -> subprocess.CompletedProcess[bytes]:
    """The command itself, in a process of its own, on *home*."""
    return subprocess.run(
        [sys.executable, "-m", "session_browser", *argv],
        cwd=ROOT,
        capture_output=True,
        check=False,
        env={
            **os.environ,
            "HOME": str(home),
            "USERPROFILE": str(home),
            "XDG_CACHE_HOME": str(home / "cache"),
            **env,
        },
    )


# A locale whose encoding is ASCII, with Python's own two ways out of it shut.
# It stands in for Windows' cp1252: both are an encoding a transcript is not in.
NOT_UTF8 = {"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}


# -- Encodings ----------------------------------------------------------------


def test_a_transcript_is_read_as_utf8_whatever_the_locale(tmp_path):
    _claude_transcript(
        tmp_path,
        "aaaa",
        _records(("user", "find the wombat’s burrow … 有袋類"), ("assistant", "ok")),
    )
    done = _run(tmp_path, "list", "--format", "json", **NOT_UTF8)
    assert done.stderr == b""
    (session,) = json.loads(done.stdout)["sessions"]
    assert session["summary"] == "find the wombat’s burrow … 有袋類"


@pytest.mark.parametrize("cache", ["1", "0"])
def test_a_line_that_is_not_utf8_costs_neither_the_session_nor_the_line(
    tmp_path, cache
):
    lines = _records(
        ("user", "find the wombat"), ("assistant", "it is XX here"), ("user", "ta")
    )
    lines[1] = lines[1].replace(b"XX", b"\xff\xfe")
    _claude_transcript(tmp_path, "aaaa", lines)
    listed = _run(tmp_path, "list", "--format", "json", SESSION_BROWSER_CACHE=cache)
    assert [s["session_id"] for s in json.loads(listed.stdout)["sessions"]] == ["aaaa"]
    got = _run(tmp_path, "get", "aaaa", "--format", "json", SESSION_BROWSER_CACHE=cache)
    assert got.returncode == 0, got.stderr
    payload = json.loads(got.stdout)
    assert [e["text"] for e in payload["entries"]] == [
        "find the wombat",
        "it is �� here",
        "ta",
    ]
    assert payload["warnings"] == ["line 2: invalid UTF-8, read around"]


def _json_lines(*records: dict) -> bytes:
    return b"".join(json.dumps(r).encode() + b"\n" for r in records)


def _codex_files(home: Path) -> dict[Path, bytes]:
    turns = (("user", "input_text", "a HEAD"), ("assistant", "output_text", "a LATER"))
    return {
        home / ".codex/sessions/2026/12/01/rollout-a.jsonl": _json_lines(
            {
                "type": "session_meta",
                "payload": {"id": "s-1", "cwd": "/Users/test/proj", "note": "META"},
            },
            *(
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": role,
                        "content": [{"type": kind, "text": text}],
                    },
                }
                for role, kind, text in turns
            ),
        )
    }


def _pi_files(home: Path) -> dict[Path, bytes]:
    folder = home / ".pi/agent/sessions/--Users-test-proj--"
    turns = (("user", "a HEAD"), ("assistant", "a LATER"))
    return {
        folder / "2026-12-01T10-00-00-000Z_s-1.jsonl": _json_lines(
            {"type": "session", "id": "s-1", "cwd": "/Users/test/proj", "note": "META"},
            *(
                {
                    "type": "message",
                    "message": {
                        "role": role,
                        "content": [{"type": "text", "text": text}],
                    },
                }
                for role, text in turns
            ),
        )
    }


def _grok_files(home: Path) -> dict[Path, bytes]:
    folder = home / ".grok/sessions/a-name-too-long-to-be-the-path"
    turns = (("user_message_chunk", "a HEAD"), ("agent_message_chunk", "a LATER"))
    return {
        folder / ".cwd": b"/Users/test/proj FOLDER",
        folder / "s-1/summary.json": json.dumps(
            {"info": {"id": "s-1"}, "note": "META"}
        ).encode(),
        folder / "s-1/updates.jsonl": _json_lines(
            *(
                {
                    "timestamp": 1794514892,
                    "params": {
                        "update": {
                            "sessionUpdate": kind,
                            "content": {"type": "text", "text": text},
                        }
                    },
                }
                for kind, text in turns
            )
        ),
    }


@pytest.mark.parametrize(
    ("provider", "files", "where"),
    [
        (provider, files, where)
        for provider, files, places in (
            ("codex", _codex_files, ("META", "HEAD", "LATER")),
            ("pi", _pi_files, ("META", "HEAD", "LATER")),
            ("grok", _grok_files, ("FOLDER", "META", "HEAD", "LATER")),
        )
        for where in places
    ],
)
def test_a_damaged_byte_costs_no_provider_its_session(
    tmp_path, monkeypatch, provider, files, where
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for path, content in files(tmp_path).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.replace(where.encode(), b"\xff wombat"))
    (found,) = discovery.discover_all([provider])
    assert found.id == "s-1"
    assert found.cwd.startswith("/Users/test/proj")
    texts = {"HEAD": "a HEAD", "LATER": "a LATER"}
    if where in texts:
        texts[where] = "a \ufffd wombat"
    assert found.summary == texts["HEAD"]
    read = transcript.load_transcript(found)
    assert [e.text for e in read.entries] == [*texts.values()]


@pytest.mark.parametrize("cache", ["1", "0"])
def test_a_damaged_byte_beside_a_transcript_costs_nothing(tmp_path, monkeypatch, cache):
    """The registries of what is open, and a subagent's label: read for a mark
    on a list, so a bad byte in one must never cost the list."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("SESSION_BROWSER_CACHE", cache)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    main = _claude_transcript(tmp_path, "aaaa", _records(("user", "a wombat")))
    child = main.with_name("aaaa") / "subagents" / "agent-1.jsonl"
    child.parent.mkdir(parents=True)
    child.write_bytes(_records(("user", "dig"))[0] + b"\n")
    child.with_name("agent-1.meta.json").write_bytes(
        b'{"agentType": "digger", "note": "\xff"}'
    )
    here = os.getpid()
    registry = tmp_path / ".claude" / "sessions" / "1.json"
    registry.parent.mkdir()
    registry.write_bytes(b'{"pid": %d, "sessionId": "aaaa", "x": "\xff"}' % here)
    grok = tmp_path / ".grok" / "active_sessions.json"
    grok.parent.mkdir()
    grok.write_bytes(b'[{"pid": %d, "session_id": "g", "x": "\xff"}]' % here)

    found = {s.subagent_kind: s for s in discovery.scan_claude()}
    assert set(found) == {"", "digger"}
    assert found[""].live is True
    assert discovery._grok_live_session_ids() == {"g"}


def test_half_an_emoji_does_not_fail_a_file_being_written(tmp_path):
    # JSON can spell one half of a surrogate pair, and UTF-8 cannot.
    text = "half \ud83d of it\r\nnext"
    record = {"type": "user", "message": {"role": "user", "content": text}}
    home = tmp_path / "home"
    _claude_transcript(home, "aaaa", [json.dumps(record).encode()])
    out = tmp_path / "out.md"
    done = _run(home, "get", "aaaa", "--output", str(out))
    assert done.returncode == 0, done.stderr
    session = SimpleNamespace(provider="claude", id="aaaa")
    export = resume.export_chat_to_file(session, text, output_dir=tmp_path)
    for written in (out.read_bytes(), export.read_bytes()):
        assert b"half \\ud83d of it\r\nnext" in written
        assert b"\r\r\n" not in written


def _unnamed_encodings(source: str) -> list[int]:
    """Lines of *source* that open text without saying in what encoding."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        given = {k.arg: k.value for k in node.keywords}
        if "encoding" in given:
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        text = given.get("text") or given.get("universal_newlines")
        if isinstance(node.func, ast.Name) and node.func.id == "open":
            name = "open"
        if name in ("open", "fdopen"):
            # The mode is open's and fdopen's second argument, and a method
            # open()'s first. Whichever string is there, a "b" settles it.
            modes = [given.get("mode"), *node.args[:2]]
            binary = any(
                isinstance(m, ast.Constant)
                and isinstance(m.value, str)
                and "b" in m.value
                for m in modes
            )
            if not binary:
                found.append(node.lineno)
        elif name in ("read_text", "write_text") or (
            isinstance(text, ast.Constant) and text.value is True
        ):
            found.append(node.lineno)
    return found


def test_the_encoding_check_sees_each_way_of_leaving_it_out():
    source = """
open(p)
open(p, "w")
p.open()
os.fdopen(fd, "w")
p.read_text()
p.write_text("x")
subprocess.run(argv, text=True)
open(p, "rb")
p.open("rb")
open(p, mode="wb")
open(p, encoding="utf-8")
p.read_text(encoding="utf-8")
subprocess.run(argv, capture_output=True)
"""
    assert _unnamed_encodings(source) == [2, 3, 4, 5, 6, 7, 8]


def test_every_text_read_and_write_names_its_encoding():
    """No default encoding anywhere outside the tests.

    The default is the locale's, which is UTF-8 on the machines this is
    written on and cp1252 on Windows, so leaving it out is a bug nothing here
    would otherwise notice.
    """
    # zipfile.open, tarfile.open and zstd.open are binary and need a mode that
    # says so; Textual's own open() methods are not called here.
    files = [
        *(ROOT / "session_browser").glob("*.py"),
        *(ROOT / "benchmarks").glob("*.py"),
        *(ROOT / "scripts").glob("*.py"),
        *(ROOT / "docs" / "fixtures").rglob("*.py"),
    ]
    found = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in files
        if not path.name.startswith("test") and path.name != "conftest.py"
        for line in _unnamed_encodings(path.read_text(encoding="utf-8"))
    ]
    assert len(files) > 20
    assert found == []


# -- Output -------------------------------------------------------------------

# Runs the command as Windows would. The platform is changed only after
# everything is imported: the standard library picks its own modules by it.
AS_WINDOWS = """
import sys
from session_browser import cli, launch
sys.platform = "win32"
sys.argv = ["session-browser", *sys.argv[1:]]
launch.main()
"""


def test_piped_output_is_utf8_on_windows(tmp_path):
    # "\ud83d" is half of an emoji, which JSON can spell and UTF-8 cannot.
    text = "the wombat’s burrow … 有袋類 \ud83d end\r\nnext"
    records = _records(("user", "a wombat"))
    records.append(
        json.dumps(
            {
                "type": "assistant",
                "timestamp": "2026-12-01T10:01:00Z",
                "message": {"role": "assistant", "content": text},
            }
        ).encode()
    )
    _claude_transcript(tmp_path, "aaaa", records)
    done = subprocess.run(
        [sys.executable, "-c", AS_WINDOWS, "get", "aaaa"],
        cwd=ROOT,
        capture_output=True,
        check=False,
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "USERPROFILE": str(tmp_path),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            **NOT_UTF8,
        },
    )
    assert done.returncode == 0, done.stderr
    # Nothing about the process table either: it could not be read here, and
    # that marks nothing and says nothing.
    assert done.stderr == b""
    assert "the wombat’s burrow … 有袋類 \\ud83d end\r\nnext".encode() in done.stdout


def test_a_stream_somebody_replaced_is_left_alone(monkeypatch):
    monkeypatch.setattr(launch.sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", None)
    launch.set_output()
    print("wombat …")
    assert sys.stdout.getvalue() == "wombat …\n"


def test_a_console_keeps_its_own_encoding(monkeypatch):
    class Console(io.TextIOWrapper):
        def isatty(self):
            return True

    console = Console(io.BytesIO(), encoding="cp437", newline="\r\n")
    monkeypatch.setattr(launch.sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdout", console)
    launch.set_output()
    print("wombat …")
    sys.stdout.flush()
    assert console.encoding == "cp437"
    assert console.buffer.getvalue() == b"wombat \\u2026\r\n"


def test_a_pipe_keeps_its_own_encoding_everywhere_else(monkeypatch):
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr(launch.sys, "platform", "linux")
    monkeypatch.setattr(sys, "stdout", stream)
    launch.set_output()
    print("wombat …")
    sys.stdout.flush()
    assert stream.encoding == "ascii"
    assert stream.buffer.getvalue().split() == [b"wombat", b"\\u2026"]


# -- Processes ----------------------------------------------------------------


class _Call:
    """One function of a fake DLL: argtypes and restype can be declared on it,
    as ctypes needs, and calling it runs *answer*."""

    def __init__(self, answer):
        self._answer = answer
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self._answer(*args)


_LOADERS = ("_kernel32", "_ntdll", "_shell32", "_restart_manager")
_SNAPSHOT = 9999
_RESTART_SESSION = 9998


class FakeWindows:
    """The Win32 calls ``windows`` makes, over a table of made-up processes.

    What a real DLL checks is that the declarations are right, which only
    Windows can say. What this checks is what is made of each answer.
    """

    def __init__(self, monkeypatch, processes=()):
        self.processes = {p["pid"]: p for p in processes}
        self.error = 0
        self.walk_ends_with = 18  # ERROR_NO_MORE_FILES
        self.no_command_lines = False
        self.no_restart_manager = False
        self.held = {}  # path -> the pids that have it open
        self.asked = []  # how many files each question was about
        self.open_handles = set()
        self.dlls = {}
        # Loaded once per process, so each fake gets a loader of its own.
        for name in _LOADERS:
            loader = getattr(windows, name).__wrapped__
            monkeypatch.setattr(windows, name, lru_cache(maxsize=1)(loader))
        monkeypatch.setattr(ctypes, "WinDLL", self._load, raising=False)
        monkeypatch.setattr(ctypes, "get_last_error", lambda: self.error, raising=False)
        monkeypatch.setattr(
            ctypes, "WinError", lambda code=0: OSError(code, "faked"), raising=False
        )

    def _load(self, name, use_last_error=False):
        return self.dlls.setdefault(name, _FakeDll(self))

    def open_process(self, access, inherit, pid):
        process = self.processes.get(pid)
        if process is None:
            self.error = 87  # ERROR_INVALID_PARAMETER: no such process
            return None
        if process.get("denied"):
            self.error = 5
            return None
        self.open_handles.add(pid)
        return pid  # the handle is the pid, which is all the fake needs


class _FakeDll:
    def __init__(self, world):
        def exit_code(handle, out):
            out._obj.value = world.processes[handle].get("exit", 259)
            return 1

        def times(handle, created, *rest):
            ticks = int((world.processes[handle]["started"] + 11644473600) * 10**7)
            created._obj[0], created._obj[1] = ticks & 0xFFFFFFFF, ticks >> 32
            return 1

        def snapshot(flags, pid):
            world.open_handles.add(_SNAPSHOT)
            world.walk = iter(world.processes.values())
            return _SNAPSHOT

        def next_process(handle, entry):
            process = next(world.walk, None)
            if process is None:
                world.error = world.walk_ends_with
                return 0
            name = (process["exe"] + "\0").encode("utf-16-le")
            entry._obj.th32ProcessID = process["pid"]
            entry._obj.th32ParentProcessID = process.get("parent", 0)
            ctypes.memmove(
                ctypes.addressof(entry._obj) + windows._ProcessEntry.szExeFile.offset,
                name,
                len(name),
            )
            return 1

        def query(handle, kind, out, size, needed):
            process = world.processes[handle]
            if kind == 0:
                out._obj.PebBaseAddress = process["peb"]
                return 0
            assert kind == 60
            if world.no_command_lines:
                return ctypes.c_int32(0xC0000003).value
            line = process["line"].encode("utf-16-le")
            header = ctypes.sizeof(windows._UnicodeString)
            needed._obj.value = header + len(line)
            if size < header + len(line):
                return ctypes.c_int32(0xC0000004).value
            at = ctypes.addressof(out)
            text = windows._UnicodeString(len(line), len(line), at + header)
            ctypes.memmove(at, ctypes.byref(text), header)
            ctypes.memmove(at + header, line, len(line))
            return 0

        def split(line, count):
            words = [a or b for a, b in re.findall(r'"([^"]*)"|(\S+)', line)]
            count._obj.value = len(words)
            return (ctypes.c_wchar_p * len(words))(*words)

        def read(handle, base, out, size, got):
            # The "other process" is this one, so its addresses can be read.
            ctypes.memmove(ctypes.addressof(out._obj), base, size)
            got._obj.value = size
            return 1

        def narrow(handle, out):
            out._obj.value = world.processes[handle].get("32-bit", 0)
            return 1

        def start_session(session, flags, key):
            if world.no_restart_manager:
                return 5  # ERROR_ACCESS_DENIED
            world.open_handles.add(_RESTART_SESSION)
            session._obj.value = _RESTART_SESSION
            return 0

        def register(session, count, names, *rest):
            world.registered = list(names[:count])
            world.asked.append(count)
            return 0

        def holders(session, needed, count, found, why):
            pids = sorted({p for f in world.registered for p in world.held.get(f, ())})
            needed._obj.value = len(pids)
            if len(pids) > count._obj.value:
                return 234  # ERROR_MORE_DATA
            count._obj.value = len(pids)
            for n, pid in enumerate(pids):
                found[n].dwProcessId = pid
            return 0

        self._answers = {
            "RmStartSession": start_session,
            "RmRegisterResources": register,
            "RmGetList": holders,
            "RmEndSession": lambda session: (
                world.open_handles.discard(session.value) or 0
            ),
            "OpenProcess": world.open_process,
            "CloseHandle": lambda handle: world.open_handles.discard(handle) or 1,
            "GetExitCodeProcess": exit_code,
            "GetProcessTimes": times,
            "CreateToolhelp32Snapshot": snapshot,
            "Process32FirstW": next_process,
            "Process32NextW": next_process,
            "NtQueryInformationProcess": query,
            "CommandLineToArgvW": split,
            "LocalFree": lambda address: None,
            "IsWow64Process": narrow,
            "ReadProcessMemory": read,
        }

    def __getattr__(self, name):
        call = _Call(self._answers.get(name, lambda *a: pytest.fail(f"called {name}")))
        setattr(self, name, call)
        return call


class TestPidRunningOnWindows:
    @pytest.fixture
    def world(self, monkeypatch):
        monkeypatch.setattr(discovery.sys, "platform", "win32")
        # Were the POSIX probe ever reached here, it would be Ctrl-C.
        monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("os.kill on Windows"))
        yield (
            world := FakeWindows(
                monkeypatch,
                [
                    {"pid": 100, "started": 1000.0},
                    {"pid": 200, "started": 1000.0, "exit": 0},
                    {"pid": 300, "started": 1000.0, "denied": True},
                ],
            )
        )
        assert world.open_handles == set()  # each one was closed

    @pytest.mark.parametrize(
        ("pid", "running"),
        [
            (100, True),
            (200, False),  # exited, and something still holds a handle on it
            (300, True),  # not ours to open, so there is one
            (400, False),
            (0, False),
            (-1, False),
            (2**40, False),
        ],
    )
    def test_a_pid_is_running(self, world, pid, running):
        assert discovery.pid_running(pid) is running

    def test_a_number_given_out_again_is_another_process(self, world):
        assert discovery.pid_running(100, begun_by=1002.0)
        assert not discovery.pid_running(100, begun_by=500.0)

    def test_a_marker_left_by_a_crash_does_not_name_the_next_process(
        self, world, tmp_path, monkeypatch
    ):
        registry = tmp_path / ".claude" / "sessions"
        registry.mkdir(parents=True)
        for sid, pid, started in (
            ("live", 100, 1_001_000),
            ("recycled", 100, 500_000),
            ("gone", 400, 1_001_000),
            ("unstamped", 100, None),
        ):
            (registry / f"{sid}.json").write_text(
                json.dumps({"pid": pid, "sessionId": sid, "startedAt": started})
            )
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        assert discovery._claude_live_session_ids() == {"live", "unstamped"}


def test_a_probe_that_cannot_run_costs_no_sessions(tmp_path, monkeypatch):
    # The Windows branch with no Windows under it: every call it makes fails.
    registry = tmp_path / ".claude" / "sessions"
    registry.mkdir(parents=True)
    (registry / "1.json").write_text(json.dumps({"pid": 1, "sessionId": "aaaa"}))
    _claude_transcript(tmp_path, "aaaa", _records(("user", "a wombat")))
    monkeypatch.setattr(discovery.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", None, raising=False)
    windows._kernel32.cache_clear()  # on Windows an earlier test has loaded it
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert [(s.id, s.live) for s in discovery.scan_claude()] == [("aaaa", False)]


def test_a_pid_is_running_on_this_machine():
    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait()
    assert discovery.pid_running(os.getpid())
    assert not discovery.pid_running(dead.pid)
    assert not discovery.pid_running(0)
    assert not discovery.pid_running(2**40)


@windows_only
def test_a_process_begun_after_the_record_does_not_count():
    assert discovery.pid_running(os.getpid(), begun_by=time.time())
    assert not discovery.pid_running(os.getpid(), begun_by=1_000_000_000.0)


NODE = r"C:\Program Files\nodejs\node.exe"
NPM = r"C:\Users\test\AppData\Roaming\npm\node_modules"


@pytest.mark.parametrize(
    ("argv", "agent"),
    [
        ([r"C:\Users\test\bin\codex.exe", "resume", "x"], "codex"),
        (["CODEX.EXE"], "codex"),
        (["codex"], "codex"),
        (["C:/tools/opencode.exe", "-s", "ses_1"], "opencode"),
        # npm's .cmd files run the package's script by its own path.
        ([NODE, NPM + r"\@openai\codex\bin\codex.js", "resume", "x"], "codex"),
        ([NODE, NPM + r"\opencode-ai\bin\opencode"], "opencode"),
        ([NODE, NPM + r"\@frob\pi-coding-agent\dist\cli.js", "--session", "x"], "pi"),
        (["node", "--no-warnings", NPM + r"\pi-coding-agent\dist\cli.js"], "pi"),
        # The package a script is in, and not a folder further up: a dev
        # server in a checkout of Pi, a package Pi depends on, and a name that
        # is only a folder inside another package.
        (["node", r"C:\src\pi-coding-agent\node_modules\vite\bin\vite.js"], ""),
        ([NODE, NPM + r"\@x\pi-coding-agent\node_modules\frob\cli.js"], ""),
        ([NODE, NPM + r"\frob\pi-coding-agent\cli.js"], ""),
        (["node", r"C:\src\pi-coding-agent\build.js"], ""),
        (["node", r"node_modules\@x\pi-coding-agent\dist\cli.js"], "pi"),
        # npx's, from npm's .cmd and from its .ps1.
        (["node", NPM + r"\.bin\\..\@x\pi-coding-agent\dist\cli.js"], "pi"),
        (["node", NPM + r"\.bin/../@x/pi-coding-agent/dist/cli.js"], "pi"),
        (["node", r"C:\src\pi-coding-agent\.bin\\..\cli.js"], ""),
        # pnpm keeps the package below a folder named for its version.
        (
            ["node", NPM + r"\.pnpm\@x+pi@1\node_modules\@x\pi-coding-agent\cli.js"],
            "pi",
        ),
        ([r"C:\bun\bun.exe", r"C:\x\pi"], "pi"),
        # An option's own value can stand ahead of the script. A folder that
        # some other script is given is not one.
        (["node", "--import", "tsx", NPM + r"\@x\pi-coding-agent\cli.js"], "pi"),
        (["node", "-r", "./x.js", NPM + r"\@openai\codex\bin\codex.js"], "codex"),
        (["node", "serve.js", "--root", r"C:\src\opencode"], ""),
        ([NODE, NPM + r"\frob\dist\cli.js"], ""),
        ([NODE], ""),
        ([r"C:\Windows\System32\cmd.exe", "/c", "codex.cmd"], ""),
        (["notepad.exe", "pi"], ""),
        ([], ""),
    ],
)
def test_the_agent_a_windows_command_line_runs(argv, agent, monkeypatch):
    monkeypatch.setattr(live.sys, "platform", "win32")
    assert live._program(argv) == agent


def test_the_structures_are_laid_out_as_windows_has_them():
    # Sizes and offsets from the 64-bit SDK headers, tlhelp32.h and winternl.h.
    entry = windows._ProcessEntry
    assert ctypes.sizeof(entry) == 568
    assert entry.th32ProcessID.offset == 8
    assert entry.th32DefaultHeapID.offset == 16
    assert entry.szExeFile.offset == 44
    assert ctypes.sizeof(windows._UnicodeString) == 16
    assert windows._UnicodeString.Buffer.offset == 8
    assert ctypes.sizeof(windows._HoldingProcess) == 668
    assert ctypes.sizeof(windows._BasicInformation) == 48
    assert windows._BasicInformation.PebBaseAddress.offset == 8


class TestLiveOnWindows:
    STARTED = datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp()

    @pytest.fixture
    def world(self, monkeypatch, tmp_path):
        monkeypatch.setattr(live.sys, "platform", "win32")
        monkeypatch.setattr(
            live.subprocess, "run", lambda *a, **k: pytest.fail("no ps or lsof there")
        )
        world = FakeWindows(monkeypatch)
        world.folder = tmp_path
        yield world
        assert world.open_handles == set()

    def _add(self, world, pid, exe, line, folder=None, **more):
        """A process, with its directory laid out in memory as Windows does."""
        process = {"pid": pid, "exe": exe, "line": line, "started": self.STARTED}
        if folder is not None:
            text = ctypes.create_string_buffer(str(folder).encode("utf-16-le"))
            size = len(text) - 1
            parameters = ctypes.create_string_buffer(0x100)
            at = windows._UnicodeString(size, size, ctypes.addressof(text))
            ctypes.memmove(ctypes.addressof(parameters) + 0x38, ctypes.byref(at), 16)
            peb = ctypes.create_string_buffer(0x100)
            pointer = ctypes.c_void_p(ctypes.addressof(parameters))
            ctypes.memmove(ctypes.addressof(peb) + 0x20, ctypes.byref(pointer), 8)
            process["peb"] = ctypes.addressof(peb)
            process["keep"] = (text, parameters, peb)
        world.processes[pid] = process | more

    def _session(self, sid, provider="codex", **fields):
        return Session(id=sid, provider=provider, **fields)

    def test_a_session_named_on_a_command_line_is_live(self, world):
        long_prompt = "x" * 9000  # past the first buffer the line is read into
        self._add(world, 4, "System", "", denied=True)
        self._add(
            world, 8, "codex.exe", rf'"C:\a b\codex.exe" resume cx-1 {long_prompt}'
        )
        self._add(world, 12, "explorer.exe", "explorer.exe cx-2")
        sessions = [self._session("cx-1"), self._session("cx-2")]
        fill_live(sessions)
        # cx-2 may be open in a codex all the same. None says so.
        assert [s.live for s in sessions] == [True, None]

    def test_a_codex_that_winget_installed_is_a_codex(self, world):
        exe = "codex-x86_64-pc-windows-msvc.exe"
        self._add(world, 8, exe, "codex resume cx-1")
        self._add(world, 12, "codex-command-runner.exe", "x resume cx-2")
        sessions = [self._session("cx-1"), self._session("p", "pi")]
        fill_live(sessions)
        assert [s.live for s in sessions] == [True, False]
        del world.processes[8]
        fill_live(sessions)
        assert [s.live for s in sessions] == [False, False]

    def test_the_agent_a_shell_runs_is_found_below_it(self, world):
        self._add(world, 0, "[System Process]", "", denied=True)  # its own parent
        self._add(world, 8, "pwsh.exe", "pwsh -NoExit")
        self._add(world, 12, "pwsh.exe", "pwsh -NoExit")
        shell = ["pwsh.exe", "-NoExit"]
        assert live.running_in(8, shell) is None
        # npm's codex: a script that node runs, which runs the program.
        script = rf"{NPM}\@openai\codex\bin\codex.js"
        self._add(world, 16, "node.exe", f"node {script} resume cx-1", parent=8)
        self._add(world, 20, "codex.exe", "codex.exe resume cx-1", parent=16)
        self._add(world, 24, "claude.exe", "claude", parent=12)
        self._add(world, 28, "node.exe", "node serve.js", parent=12)
        codex, claude = live.running_in(8, shell), live.running_in(12, shell)
        assert (codex.pid, codex.agent, codex.argv[-1]) == (16, "codex", "cx-1")
        assert (claude.pid, claude.agent) == (24, "claude")
        world.walk_ends_with = 8  # the process table cannot be read
        assert live.running_in(12, shell) is None

    def test_a_terminal_opened_on_an_agent_is_that_agents(self, world):
        self._add(world, 8, "claude.exe", "claude")
        # What it started, which is no more the terminal's for being an agent.
        self._add(world, 12, "codex.exe", "codex mcp-server", parent=8)
        self._add(world, 16, "claude.exe", "claude -p hello", parent=8)
        assert live.running_in(8, [r"C:\bin\claude.exe"]).pid == 8
        world.walk_ends_with = 8  # the process table cannot be read
        assert live.running_in(8, [r"C:\bin\claude.exe"]).pid == 8

    def test_an_agent_that_scoop_starts_is_the_one_behind_its_shim(self, world):
        self._add(world, 8, "pwsh.exe", "pwsh")
        self._add(world, 12, "claude.exe", "claude --resume x", parent=8)
        self._add(world, 16, "claude.exe", r"C:\app\claude.exe --resume x", parent=12)
        self._add(world, 20, "codex.exe", "codex mcp-server", parent=16)
        assert live.running_in(8, ["pwsh"]).pid == 16
        assert live.running_in(12, ["claude", "--resume", "x"]).pid == 16
        # Claude Code's own launcher does the same from a script.
        script = NPM + r"\@anthropic-ai\claude-code\cli-wrapper.cjs"
        assert live.running_in(12, ["node", script, "--resume", "x"]).pid == 16
        assert live.running_in(12, ["node", script, "--resume", "y"]).pid == 12

    def test_an_agent_is_not_below_a_shell_that_began_after_it(self, world):
        # Its parent has ended, and the shell has been given the number.
        self._add(world, 8, "pwsh.exe", "pwsh")
        self._add(
            world, 12, "codex.exe", "codex", parent=8, started=self.STARTED - 0.001
        )
        assert live.running_in(8, ["pwsh"]) is None
        world.processes[12]["started"] = self.STARTED
        assert live.running_in(8, ["pwsh"]).pid == 12

    def test_a_program_is_its_file_whatever_it_was_started_as(self, world):
        self._add(world, 8, "codex.exe", "cx resume cx-1")
        # Windows runs a path with no quotes round it, cut at each space in turn.
        self._add(world, 12, "pi.exe", r"C:\Program Files\pi\pi.exe --session p")
        self._add(
            world,
            16,
            "node.exe",
            rf"C:\Program Files\nodejs\node.exe {NPM}\opencode-ai\bin\opencode -s o",
        )
        named = [("cx-1", "codex"), ("p", "pi"), ("o", "opencode")]
        sessions = [self._session(sid, provider) for sid, provider in named]
        fill_live(sessions)
        assert [s.live for s in sessions] == [True, True, True]

    def test_a_codex_session_is_live_when_a_codex_has_its_rollout_open(self, world):
        # Codex runs its sessions in a daemon, whose arguments name none.
        self._add(world, 8, "codex.exe", "codex.exe app-server --listen unix://")
        paths = [str(world.folder / f"rollout-{n}.jsonl") for n in range(40)]
        for n, path in enumerate(paths):
            Path(path).touch()
            os.utime(path, (n, n))
        world.held = {paths[39]: {8}, paths[2]: {8, 999}, paths[5]: {999}}
        sessions = [
            self._session(f"cx-{n}", content_path=p) for n, p in enumerate(paths)
        ]
        fill_live(sessions)
        assert [s.id for s in sessions if s.live] == ["cx-2", "cx-39"]
        # One that some other program has open is nobody's session.
        assert {s.live for s in sessions} == {True, None}

    def test_a_codex_with_nothing_open_costs_one_question(self, world):
        self._add(world, 8, "codex.exe", "codex.exe app-server --listen unix://")
        fill_live([self._session(f"cx-{n}", content_path=f"r{n}") for n in range(90)])
        assert world.asked == [90]

    def test_more_programs_may_have_a_file_open_than_there_was_room_for(self, world):
        world.held = {"r": set(range(100, 140))}
        assert windows.open_files(["r"], {139}) == {"r"}

    def test_a_restart_manager_that_will_not_say_marks_nothing(self, world):
        self._add(world, 8, "codex.exe", "codex.exe app-server --listen unix://")
        world.no_restart_manager = True
        s = self._session("cx-1", content_path="r")
        fill_live([s])
        assert s.live is None

    def test_a_transcript_is_named_whatever_its_case_and_slashes(
        self, world, monkeypatch
    ):
        monkeypatch.setattr(live.os.path, "normcase", ntpath.normcase)
        path = r"C:\Users\Test\.pi\agent\sessions\--C--w--\p1.jsonl"
        spelled = "c:/users/test/.pi/agent/sessions/--C--w--/p1.jsonl"
        self._add(world, 8, "node.exe", rf"node C:\pi --session {spelled}")
        s = self._session("0199-p", "pi", content_path=path)
        fill_live([s])
        assert s.live is True

    def test_no_process_of_an_agent_means_none_of_its_sessions_is_live(self, world):
        self._add(world, 8, "node.exe", r"node C:\frob\main.js")
        sessions = [self._session("cx-1"), self._session("p", "pi")]
        fill_live(sessions)
        assert [s.live for s in sessions] == [False, False]

    def test_an_agent_that_may_not_be_looked_into_is_still_running(self, world):
        self._add(world, 8, "codex.exe", "codex.exe resume cx-1", denied=True)
        s = self._session("cx-1")
        fill_live([s])
        assert s.live is None

    def test_a_pi_that_names_nothing_is_placed_by_its_folder(self, world):
        self._add(world, 8, "node.exe", r"node C:\bin\pi", world.folder)
        here, before, elsewhere = (
            self._session("a", "pi", cwd=str(world.folder), updated_at=at)
            for at in ("2026-12-01T10:05:00Z", "2026-12-01T09:00:00Z", "")
        )
        elsewhere.cwd, elsewhere.updated_at = "/elsewhere", here.updated_at
        fill_live([here, before, elsewhere])
        assert [s.live for s in (here, before, elsewhere)] == [True, None, None]

    def test_a_folder_that_cannot_be_read_marks_nothing(self, world):
        # A 32-bit process keeps its directory somewhere else.
        self._add(world, 8, "opencode.exe", "opencode", world.folder, **{"32-bit": 1})
        s = self._session(
            "a", "opencode", cwd=str(world.folder), updated_at="2026-12-01T10:05:00Z"
        )
        fill_live([s])
        assert s.live is None

    def test_a_windows_that_gives_no_command_lines_marks_nothing(self, world):
        self._add(world, 8, "node.exe", r"node C:\bin\pi --session p")
        world.no_command_lines = True
        s = self._session("p", "pi")
        fill_live([s])
        assert s.live is None

    def test_a_process_table_cut_short_marks_nothing(self, world):
        self._add(world, 8, "explorer.exe", "explorer.exe")
        world.walk_ends_with = 8  # ERROR_NOT_ENOUGH_MEMORY, not the end
        s = self._session("cx-1")
        fill_live([s])
        assert s.live is None

    def test_no_delete_while_windows_will_not_say_what_an_agent_holds(
        self, world, monkeypatch
    ):
        monkeypatch.setattr(deletion.shutil, "which", lambda name: name)
        codex = self._session("0199a213-81c0-7800-8aa1-bbab2a035a53", content_path="r")
        other = self._session("ses_a", "opencode", cwd=str(world.folder))

        def refused(s, why):
            with pytest.raises(deletion.DeleteRefused, match=f"^{s} .* tell {why}$"):
                deletion.plan_delete(sessions[s], [])

        sessions = {"codex": codex, "opencode": other}
        self._add(world, 8, "codex.exe", "codex.exe app-server --listen unix://")
        # It says that this Codex has no such file open, so the delete is on.
        assert deletion.plan_delete(codex, []).command
        world.no_restart_manager = True
        refused("codex", "which files it has open")
        # One run as administrator says what it was told, and not where it is.
        self._add(world, 12, "opencode.exe", "opencode", world.folder, **{"32-bit": 1})
        refused("opencode", "which folder it is in")
        world.walk_ends_with = 8  # ERROR_NOT_ENOUGH_MEMORY, not the end
        refused("codex", "what is running")
        refused("opencode", "what is running")

    def test_a_pi_transcript_is_not_deleted_under_a_pi_that_may_hold_it(self, world):
        elsewhere = world.folder / "elsewhere"
        elsewhere.mkdir()
        assert not deletion._pi_running_in(str(world.folder))
        self._add(world, 8, "node.exe", r"node C:\bin\pi", elsewhere)
        assert not deletion._pi_running_in(str(world.folder))
        self._add(world, 12, "node.exe", r"node C:\bin\pi", world.folder)
        assert deletion._pi_running_in(str(world.folder))
        del world.processes[12]
        self._add(world, 16, "pi.exe", "pi", denied=True)
        assert deletion._pi_running_in(str(world.folder))

    def test_a_pi_transcript_is_not_deleted_when_windows_will_not_say(self, world):
        # No command lines: what this node runs may be a pi, and in here.
        self._add(world, 8, "node.exe", r"node C:\bin\pi", world.folder)
        world.no_command_lines = True
        sid = "0199a213-81c0-7800-8aa1-bbab2a035a53"
        pi = self._session(sid, "pi", cwd=str(world.folder), content_path="x")
        with pytest.raises(deletion.DeleteRefused, match="cannot tell what is running"):
            deletion.plan_delete(pi, [])
        # With nothing running that could be one, there is nothing to ask, and
        # it goes on to the next thing that is wrong with this one.
        world.processes.clear()
        with pytest.raises(deletion.DeleteRefused, match="Unexpected transcript"):
            deletion.plan_delete(pi, [])
        world.walk_ends_with = 8  # the process table itself cannot be read
        with pytest.raises(deletion.DeleteRefused, match="cannot tell what is running"):
            deletion.plan_delete(pi, [])


def test_live_marks_nothing_when_windows_cannot_be_asked(monkeypatch):
    monkeypatch.setattr(live.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", None, raising=False)
    windows._kernel32.cache_clear()  # on Windows an earlier test has loaded it
    s = Session(id="cx-1", provider="codex")
    fill_live([s])
    assert s.live is None


@windows_only
@pytest.mark.parametrize("spelled", [str, verbatim])
def test_a_real_process_says_what_it_runs_and_where(tmp_path, spelled):
    words = ["wombat burrow", 'a "quoted" one', "back\\slash\\", "…", ""]
    before = time.time()
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", *words],
        cwd=spelled(str(tmp_path)),
    )
    try:
        name = windows.program_name(sys.executable)
        table = dict(windows.processes({name}))
        assert table[child.pid][-len(words) :] == words
        folder, started = live._process_places([child.pid])[child.pid]
        assert folder == live._realpath(str(tmp_path))
        assert before - 5 < started < time.time() + 5
    finally:
        child.kill()
        child.wait()
    assert child.pid not in dict(windows.processes({name}))
    assert live._process_places([child.pid]) == {}


@windows_only
def test_a_real_open_file_is_traced_to_the_process_that_has_it(tmp_path):
    held, free = tmp_path / "held … .jsonl", tmp_path / "free.jsonl"
    free.touch()
    hold = (
        "import sys; fh = open(sys.argv[1], 'a'); print('ready', flush=True); input()"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", hold, held],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        assert child.stdout.readline().strip() == b"ready"
        # A venv's python.exe runs the real one as a child of its own.
        holders = windows._holders([str(held)])
        assert holders
        paths = [str(free), str(tmp_path / "missing.jsonl"), str(held)]
        assert windows.open_files(paths, holders) == {str(held)}
        assert windows.open_files(paths, {os.getpid()}) == set()
    finally:
        child.communicate(b"\n")
    assert windows._holders([str(held)]) == set()


# -- SQLite and ripgrep -------------------------------------------------------


# Path.as_uri() is what the code calls; a pure path of the other platform, which
# is what lets this run on either, has a deprecated one.
@pytest.mark.filterwarnings("ignore:pathlib.PurePath.as_uri:DeprecationWarning")
@pytest.mark.parametrize(
    ("path", "uri"),
    [
        (
            PureWindowsPath(r"C:\Users\test\.codex\state_5.sqlite"),
            "file:///C:/Users/test/.codex/state_5.sqlite?mode=ro",
        ),
        (
            PureWindowsPath(r"C:\Users\a b#1\x.db"),
            "file:///C:/Users/a%20b%231/x.db?mode=ro",
        ),
        # A host in the URI is refused by SQLite; this is the same path.
        (PureWindowsPath(r"\\srv\home\x.db"), "file:////srv/home/x.db?mode=ro"),
        (PurePosixPath("/Users/test/x.db"), "file:///Users/test/x.db?mode=ro"),
    ],
)
def test_a_database_is_named_as_sqlite_reads_it(path, uri):
    assert discovery._readonly_uri(path) == uri


@pytest.mark.skipif(sys.platform == "win32", reason="no such file name on Windows")
def test_an_opencode_database_is_read_from_any_home(tmp_path):
    # The two readers in transcript.py built the URI by hand, so a home with
    # one of these in its name was listed and then could not be opened.
    db = tmp_path / "what? #1 100%25" / "opencode.db"
    db.parent.mkdir()
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE message (id, session_id, data, time_created);
        CREATE TABLE part (id, message_id, session_id, data, time_created);
        INSERT INTO message VALUES ('m1', 'ses_a', '{"role": "user"}', 1);
        INSERT INTO part VALUES
            ('p1', 'm1', 'ses_a', '{"type": "text", "text": "a wombat"}', 1);
        """
    )
    conn.close()
    entries = list(transcript._parse_opencode(db, "ses_a"))
    assert [e.text for e in entries] == ["a wombat"]
    s = Session(id="ses_a", provider="opencode", content_path=str(db))
    with patch.object(transcript, "_opencode_db_path", return_value=db):
        (found,) = transcript.search_sessions([s], "wombat")
    assert found.match_count == 1


class TestArgvBatches:
    def _names(self, n, prefix=""):
        return [f"{prefix}{i:04d}.txt" for i in range(n)]

    def test_a_windows_batch_fits_on_a_windows_command_line(self, monkeypatch):
        monkeypatch.setattr(transcript.sys, "platform", "win32")
        fixed = ["C:\\Program Files\\rg.exe", "--regexp", '(?i:"a b"|\\*)' * 50, "--"]
        names = self._names(3000, "C:\\Users\\a b\\🦘\\")
        batches = transcript._argv_batches(fixed, names)
        assert [name for batch in batches for name in batch] == names
        lengths = [
            len(subprocess.list2cmdline([*fixed, *b]).encode("utf-16-le")) // 2
            for b in batches
        ]
        assert max(lengths) <= 32_000
        assert min(lengths[:-1]) > 31_900  # and none is cut much short

    def test_a_query_too_long_to_pass_is_scanned_without_ripgrep(self, monkeypatch):
        monkeypatch.setattr(transcript.sys, "platform", "win32")
        fixed = ["rg", "--regexp", "x" * 32_000, "--"]
        assert transcript._argv_batches(fixed, ["a.txt"]) is None

    def test_elsewhere_a_whole_history_is_one_batch(self, monkeypatch):
        monkeypatch.setattr(transcript.sys, "platform", "darwin")
        # 49 bytes a name with its separator, as in the entry cache.
        names = self._names(5000, "x" * 40)
        assert transcript._argv_batches(["rg", "--"], names) == [names]
        cut = transcript._argv_batches(["rg", "--"], names, most=512)
        assert [len(b) for b in cut] == [512] * 9 + [392]

    def test_no_names_is_no_batches(self):
        assert transcript._argv_batches(["rg", "--"], []) == []


def test_a_batch_file_is_no_ripgrep(monkeypatch):
    # cmd.exe would run what follows the | in a pattern.
    for found, used in (
        (r"C:\npm\rg.CMD", None),
        (r"C:\bin\rg.EXE", r"C:\bin\rg.EXE"),
        (None, None),
    ):
        monkeypatch.setattr(transcript.shutil, "which", lambda _name, f=found: f)
        assert transcript._ripgrep() == used


# -- Paths --------------------------------------------------------------------


@pytest.fixture
def windows_paths(monkeypatch):
    """Working directories read as Windows reads them, home being C:\\Users\\test."""
    monkeypatch.setattr(paths, "flavour", ntpath)
    monkeypatch.setattr(Path, "home", lambda: PureWindowsPath(r"C:\Users\test"))
    monkeypatch.setenv("USERPROFILE", r"C:\Users\test")
    monkeypatch.setattr(
        app, "worktree_project", discovery._either_slash(discovery.worktree_project)
    )


def _run_in(cwd, sid="a", **fields):
    return Session(id=sid, provider="claude", cwd=cwd, **fields)


class TestPathsOnWindows:
    @pytest.mark.parametrize(
        ("one", "other"),
        [
            (r"C:\Users\test\Proj", "c:/users/TEST/proj"),
            (r"C:\Users\test\Proj", "C:\\Users\\test\\Proj\\"),
            (r"C:\Users\test\Proj", r"\\?\C:\Users\test\Proj"),
            (r"\\srv\home\proj", r"\\?\UNC\srv\home\proj"),
            ("C:\\", "c:/"),
        ],
    )
    def test_spellings_of_one_directory_are_equal(self, windows_paths, one, other):
        assert paths.fold(one) == paths.fold(other)

    @pytest.mark.parametrize(
        ("path", "opened"),
        [
            (r"C:\Users\test\a", r"\\?\C:\Users\test\a"),
            ("C:/Users/test/b/../a", r"\\?\C:\Users\test\a"),
            (r"\\srv\home\a", r"\\?\UNC\srv\home\a"),
            (r"\\?\C:\Users\test\a", r"\\?\C:\Users\test\a"),
        ],
    )
    def test_a_path_of_any_length_can_be_opened(self, windows_paths, path, opened):
        assert paths.verbatim(path) == opened
        assert paths.same(opened, path.replace("/b/..", ""))

    @pytest.mark.parametrize(
        ("spelled", "listed"),
        [
            ("C:/Users/test/Proj", r"C:\Users\test\Proj"),
            (r"c:\Users\test\Proj", r"C:\Users\test\Proj"),
            (r"\\?\C:\Users\test\Proj", r"C:\Users\test\Proj"),
            ("//wsl.localhost/distro/home/x", r"\\wsl.localhost\distro\home\x"),
            ("/home/x/proj", "/home/x/proj"),
            ("", ""),
        ],
    )
    def test_a_directory_is_listed_in_one_spelling(
        self, windows_paths, monkeypatch, spelled, listed
    ):
        scanners = {"pi": lambda: [_run_in(spelled)]}
        monkeypatch.setattr(discovery, "ALL_SCANNERS", scanners)
        assert [s.cwd for s in discovery.discover_all()] == [listed]

    def test_a_directory_is_under_another(self, windows_paths):
        proj = paths.under(r"C:\Users\test\proj")
        assert proj("c:/users/test/proj/src")
        assert proj(r"C:\Users\test\proj")
        assert not proj(r"C:\Users\test\proj-two")
        assert not proj(r"D:\Users\test\proj")
        assert paths.under("C:\\")(r"C:\Users")

    @pytest.mark.parametrize(
        ("path", "shown"),
        [
            (r"C:\Users\test\proj", r"~\proj"),
            ("c:/users/test/proj", r"~\proj"),
            (r"\\?\C:\Users\test\proj", r"~\proj"),
            (r"C:\Users\test", "~"),
            (r"C:\Users\tester", r"C:\Users\tester"),
            (r"D:\proj", r"D:\proj"),
        ],
    )
    def test_home_is_a_tilde(self, windows_paths, path, shown):
        assert paths.tilde(path) == shown

    @pytest.mark.parametrize(
        ("path", "name"),
        [
            (r"C:\Users\test\proj", "proj"),
            ("C:\\Users\\test\\proj\\", "proj"),
            ("C:/Users/test/proj/", "proj"),
            ("C:\\", "C:\\"),
        ],
    )
    def test_a_project_is_its_directorys_name(self, windows_paths, path, name):
        assert app._project_name(path) == name

    @pytest.mark.parametrize(
        ("cwd", "project"),
        [
            (r"C:\Users\test\worktrees\proj\quiet-cloud", "proj"),
            (r"C:\Users\test\proj\.claude\worktrees\quiet-cloud", "proj"),
            (r"C:\Users\test\.codex\worktrees\12cd\proj", "proj"),
            ("C:/Users/test/worktrees/proj/quiet-cloud", "proj"),
            (r"C:\Users\test\proj", ""),
        ],
    )
    def test_a_worktree_is_filed_under_its_project(self, windows_paths, cwd, project):
        assert app.worktree_project(cwd) == project

    def test_the_name_a_session_is_filed_under(self):
        name = discovery._either_slash(discovery._repo_name)
        assert name("C:\\Users\\test\\proj\\") == "proj"
        codex = discovery._either_slash(discovery._codex_repo_name)
        assert codex(r"C:\x\checkout", r"D:\repos\proj.git") == "proj"
        assert codex(r"C:\x\checkout", "https://git.test/o/proj.git") == "proj"

    @pytest.mark.parametrize("cwd", [None, r"C:\Users\test\my-proj"])
    def test_a_claude_folder_is_decoded_only_without_a_cwd(self, tmp_path, cwd):
        project = tmp_path / ".claude" / "projects" / "C--Users-test-my-proj"
        project.mkdir(parents=True)
        record = {"type": "user", "message": {"role": "user", "content": "a wombat"}}
        if cwd:
            record["cwd"] = cwd
        f = project / "aaaa.jsonl"
        f.write_text(json.dumps(record) + "\n")
        with patch.object(Path, "home", return_value=tmp_path):
            (found,) = discovery.scan_claude()
        assert found.cwd == (cwd or r"C:\Users\test\my\proj")

    def test_a_rollout_is_matched_however_the_index_spells_it(self, windows_paths):
        same = {
            discovery._realpath_by_directory()(path)
            for path in ("/Users/test/R-1.jsonl", "/users/TEST/r-1.jsonl")
        }
        assert len(same) == 1

    def test_a_rollout_on_a_share_that_is_away_costs_only_itself(
        self, windows_paths, monkeypatch
    ):
        real = discovery.os.path.realpath

        def realpath(path, **kwargs):
            if path.startswith("/srv"):
                raise OSError(64, "The specified network name is no longer available")
            return real(path, **kwargs)

        monkeypatch.setattr(discovery.os.path, "realpath", realpath)
        resolve = discovery._realpath_by_directory()
        assert resolve("/srv/home/R-1.jsonl") == paths.fold("/srv/home/R-1.jsonl")
        assert resolve("/Users/test/R-1.jsonl") == resolve("/users/TEST/r-1.jsonl")

    def test_a_directory_is_recorded_without_rusts_prefix(
        self, windows_paths, monkeypatch
    ):
        found = [
            _run_in("\\\\?\\C:\\work\\proj", "a"),
            _run_in("\\\\?\\UNC\\srv\\home", "b"),
            _run_in("C:\\work\\proj", "c"),
        ]
        monkeypatch.setattr(discovery, "ALL_SCANNERS", {"codex": lambda: found})
        assert {s.id: s.cwd for s in discovery.discover_all()} == {
            "a": "C:\\work\\proj",
            "b": "\\\\srv\\home",
            "c": "C:\\work\\proj",
        }

    def _filter(self, sessions, *argv):
        args = cli.build_parser().parse_args(["list", "--no-ignore", *argv])
        warnings = []
        found = cli.apply_filters(sessions, args, warnings=warnings)
        return [s.id for s in found], warnings

    def test_here_is_this_directory_in_any_spelling(self, windows_paths, monkeypatch):
        monkeypatch.setattr(cli.os, "getcwd", lambda: r"c:\users\test\proj")
        sessions = [
            _run_in(r"C:\Users\test\proj", "a"),
            _run_in("C:/Users/test/proj/src", "b"),
            _run_in(r"C:\Users\test\proj-two", "c"),
        ]
        assert sorted(self._filter(sessions, "--here")[0]) == ["a", "b"]

    @pytest.mark.parametrize("asked", ["test/proj", r"Test\Proj"])
    def test_cwd_takes_either_slash(self, windows_paths, asked):
        sessions = [_run_in(r"C:\Users\test\proj", "a"), _run_in("C:/Other", "b")]
        assert self._filter(sessions, "--cwd", asked)[0] == ["a"]
        assert self._filter(sessions, "--exclude-cwd", asked)[0] == ["b"]

    def test_a_near_miss_is_suggested(self, windows_paths, monkeypatch):
        monkeypatch.setattr(cli, "Path", PureWindowsPath)
        sessions = [_run_in(r"C:\work\coffee_run")]
        found, (warning,) = self._filter(sessions, "--cwd", "coffe_run")
        assert found == []
        assert "did you mean 'C:\\\\work\\\\coffee_run'" in warning
        # A drive is no suggestion: every directory is on one.
        assert self._filter(sessions, "--cwd", r"c:\\") == ([], [])

    def test_the_projects_to_pick_from(self, windows_paths):
        sessions = [
            _run_in(r"C:\Users\test\proj", "a", updated_at="2026-12-01"),
            _run_in("c:/users/test/proj", "b", updated_at="2026-12-03"),
            _run_in(r"C:\Users\test\proj\src", "c", updated_at="2026-12-02"),
            _run_in(r"C:\Users\test\worktrees\proj\x", "d", updated_at="2026-12-01"),
        ]
        found = [(c.name, c.sessions) for c in app.project_choices(sessions)]
        assert found == [("proj", 4), ("src", 1)]

    def test_home_and_the_shelf_below_it_are_not_a_place(self, windows_paths):
        home = r"C:\Users\test"
        grades = transcript._metadata_grades(
            _run_in(r"c:\Users\Test\Projects\Wombat"),
            ["test", "projects", "wombat"],
            home,
        )
        assert grades == [0, 1, 2]

    @pytest.mark.parametrize(
        "pattern",
        [
            "~/Noise/",
            "~\\noise\\",
            "C:/Users/test/noise/",
            r"c:\Users\Test\Noise",
            "noise/",
        ],
    )
    def test_the_ignore_file(self, windows_paths, tmp_path, monkeypatch, pattern):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        ignore = tmp_path / "session-browser" / "ignore"
        ignore.parent.mkdir()
        ignore.write_text("\ufeff" + pattern + "\n", encoding="utf-8")
        rules = config.load_ignore()
        assert rules.ignores(r"C:\Users\test\noise\run-1")
        assert not rules.ignores(r"C:\Users\test\proj")

    def test_a_delete_lists_what_goes_under_its_folder(
        self, windows_paths, monkeypatch
    ):
        monkeypatch.setattr(app.os.path, "isabs", ntpath.isabs)
        folder = r"C:\Users\test\.claude\projects\C--Users-test-proj"
        plan = SimpleNamespace(
            removes=[
                deletion.Removal("transcript", folder + r"\aaaa.jsonl"),
                deletion.Removal("subagents", folder + r"\aaaa"),
            ],
            subagents=0,
        )
        screen = SimpleNamespace(_plan=plan)
        shown = app.ConfirmDelete._removals(screen)
        console = Console(file=io.StringIO(), width=100)
        console.print(shown)
        lines = [line.strip() for line in console.file.getvalue().splitlines()]
        assert lines == [
            "~\\.claude\\projects\\C--Users-test-proj\\",
            "transcript  aaaa.jsonl",
            "subagents   aaaa",
        ]


def _called(tool: str, given) -> transcript.TranscriptEntry:
    text = given if isinstance(given, str) else json.dumps(given)
    return transcript.TranscriptEntry(
        "tool", f"{tool}({text})", "", {"kind": "call", "tool": tool}
    )


def _touches(entry, path=r"C:\Users\test\proj", cwd=r"C:\Users\test\other") -> bool:
    return PathFilter(path).named_in([entry], cwd)


@pytest.mark.usefixtures("windows_paths")
class TestTouchesOnWindows:
    """``--touches`` over what agents write there: Claude's Read and Codex's
    workdir with backslashes, Git's Bash with /c/ or C:/, PowerShell with
    everything."""

    @pytest.mark.parametrize(
        ("tool", "given"),
        [
            ("Read", {"file_path": r"C:\Users\test\proj\a.py"}),
            ("Read", {"file_path": r"c:\users\TEST\Proj\two words.md"}),
            ("read", {"path": "C:/Users/test/proj/a.py"}),
            ("read", {"filePath": r"\\?\C:\Users\test\proj\a.py"}),
            ("grep", {"pattern": "x", "path": "a.py", "workdir": r"..\proj"}),
            ("shell_command", {"command": "ls", "workdir": r"C:\Users\test\proj\src"}),
            ("shell_command", {"command": "ls proj", "workdir": r"C:\Users\test"}),
        ],
    )
    def test_a_field_that_holds_a_path(self, tool, given):
        assert _touches(_called(tool, given))

    @pytest.mark.parametrize(
        "command",
        [
            "ls /c/Users/test/proj",
            "ls C:/Users/test/proj/",
            "cd ~/proj && make",
            "ls $HOME/proj",
            'ls "$USERPROFILE/proj"',
            r'cat "C:\Users\test\proj\a.py"',
            r"cat 'C:\Users\test\proj\a.py'",
            r'cat "C:\\Users\\test\\proj\\a.py"',
            r'"C:\Users\test\proj\run.exe" --fast',
            "wsl -- ls /mnt/c/Users/test/proj",
            "cd /c/Users/test && ls proj",
        ],
    )
    def test_a_word_of_gits_bash(self, command):
        assert _touches(_called("Bash", {"command": command}))

    @pytest.mark.parametrize("tool", ["PowerShell", "shell_command", "bash"])
    @pytest.mark.parametrize(
        "command",
        [
            r"Get-Content C:\Users\test\proj\a.py",
            r'Get-Content "C:\Users\test\proj\a.py" | Select-String wombat',
            r"Get-ChildItem 'C:\Users\test\proj\'",
            r"Set-Location -LiteralPath ~\proj; ls",
            r"cd ..\proj; git status",
            r"cd C:\Users\test; ls .\proj",
            r"Set-Location C:\Users\test; ls proj",
            r"ls $HOME\proj",
            r'ls "$env:USERPROFILE\proj\src"',
            r"ls ${env:USERPROFILE}\proj",
            r"cmd /c dir %USERPROFILE%\proj",
            r"git -C C:\Users\test\proj log",
            r"& 'C:\Users\test\proj\run.ps1' -Fast",
            r"$at = 'C:\Users\test\proj'; ls $at",
            r"Get-Content C:\x\a.py,C:\Users\test\proj\a.py",
            r"[IO.File]::ReadAllText('C:\Users\test\proj\a.py')",
            r"if (Test-Path C:\Users\test\proj) { ls }",
            "Get-ChildItem `\n  -Path C:\\Users\\test\\proj `\n  -Recurse",
        ],
    )
    def test_a_word_of_powershell(self, tool, command):
        assert _touches(_called(tool, {"command": command}))

    @pytest.mark.parametrize(
        "javascript",
        [
            r'tools.exec_command({cmd: "ls", workdir: "C:\\Users\\test\\proj"})',
            r"tools.exec_command({'cmd': 'ls', 'workdir': '..\\proj'})",
            r'tools.exec_command({cmd: "cat C:\\Users\\test\\proj\\a.py"})',
            r'const at = "C:\\Users\\test\\proj"; run(at)',
            r"tools.view_image({path: 'C:/Users/test/proj/a.png'})",
        ],
    )
    def test_codex_javascript(self, javascript):
        assert _touches(_called("exec", javascript))

    @pytest.mark.parametrize(
        ("tool", "given"),
        [
            (
                "exec",
                r'show({path: "\\\\wsl.localhost\\distro\\home\\x\\proj\\a.png"})',
            ),
            (
                "exec",
                r"""tools.exec_command({cmd: "ls proj",
                workdir: "\\\\wsl.localhost\\distro\\home\\x"})""",
            ),
            ("Bash", {"command": r"ls '\\wsl.localhost\distro\home\x\proj\a'"}),
            ("Read", {"file_path": "//wsl.localhost/distro/home/x/proj/a.py"}),
        ],
    )
    def test_a_directory_on_a_share(self, tool, given):
        share = r"\\wsl.localhost\distro\home\x\proj"
        assert _touches(_called(tool, given), share)

    @pytest.mark.parametrize(
        ("command", "found"),
        [
            ("wsl -- bash -lc 'cd ~/proj && ls src'", False),
            ("wsl -d Distro bash -c 'ls $HOME/proj'", False),
            ("wsl.exe -e sh -c \"bash -c 'AT=~/proj frob'\"", False),
            ("wsl -- bash -lc 'cd /mnt/c/Users/test/proj && ls'", True),
            ("wsl -- bash -lc 'ls ../proj'", True),
            ("wsl -- bash -lc 'ls ~'; ls ~/proj", True),
            ("bash -lc 'cd ~/proj && ls'", True),
        ],
    )
    @pytest.mark.parametrize("tool", ["Bash", "shell_command"])
    def test_wsl_has_a_home_of_its_own(self, tool, command, found):
        assert _touches(_called(tool, {"command": command})) is found

    def test_a_patch_in_a_here_string(self):
        patch_text = "*** Begin Patch\n*** Update File: src\\a,b.py\n@@\n-x\n+y\n"
        command = f"cd ..\\proj; @'\n{patch_text}'@ | apply_patch"
        call = _called("shell_command", {"command": command})
        assert _touches(call, r"C:\Users\test\proj\src\a,b.py")

    def test_a_share_that_does_not_answer(self, monkeypatch):
        def realpath(path):
            raise OSError(64, "The specified network name is no longer available")

        monkeypatch.setattr(ntpath, "realpath", realpath)
        call = _called("Read", {"file_path": r"\\srv\work\proj\a.py"})
        assert _touches(call, r"\\srv\work\proj")
        assert not _touches(call, r"\\srv\work\other")

    @pytest.mark.parametrize("cwd", [r"C:\Users\test", "/home/x/other"])
    @pytest.mark.parametrize(
        "command", ["wsl -- bash -c 'cd /home/x && ls proj'", "ls /home/x/proj/a"]
    )
    def test_a_directory_in_wsl(self, cwd, command):
        entry = _called("shell_command", {"command": command})
        assert _touches(entry, "/home/x/proj", cwd)
        inside = [_run_in("/home/x/proj/src", content_path="/nonexistent")]
        assert PathFilter("/home/x/proj").split(inside) == (inside, [])

    def test_a_backslash_is_an_escape_in_gits_bash_alone(self):
        spaced = r"C:\Users\test\My Proj"
        call = {"command": r"cd ~/My\ Proj && ls"}
        assert _touches(_called("Bash", call), spaced)
        assert not _touches(_called("PowerShell", call), spaced)

    @pytest.mark.parametrize("header", ["Add File", "Update File", "Delete File"])
    def test_a_patch_header(self, header):
        text = f"*** Begin Patch\n*** {header}: C:\\Users\\test\\proj\\a b.py\n"
        assert _touches(_called("apply_patch", text))

    @pytest.mark.parametrize(
        ("tool", "given"),
        [
            ("Read", {"file_path": r"C:\Users\test\proj-old\a.py"}),
            ("Read", {"file_path": r"D:\Users\test\proj\a.py"}),
            ("PowerShell", {"command": r"Write-Host 'C:\Users\test\proj\a.py is it'"}),
            ("PowerShell", {"command": r"ls proj .\proj C:\Users\test\more\proj"}),
            ("Bash", {"command": "wsl ls /Users/test/proj"}),
            ("Bash", {"command": "ls /d/Users/test/proj /Users/other/proj"}),
            ("Write", {"file_path": "x", "content": r"C:\Users\test\proj\a.py"}),
        ],
    )
    def test_what_does_not_count(self, tool, given):
        assert not _touches(_called(tool, given))

    @pytest.mark.parametrize(
        "path",
        [
            "~/proj",
            "~\\proj\\",
            "/c/Users/test/proj",
            r"$env:USERPROFILE\PROJ",
            "c:/users/test/x/../proj",
        ],
    )
    def test_ways_to_write_the_path_itself(self, path):
        assert PathFilter(path).path.casefold() == r"c:\users\test\proj"
        assert _touches(_called("Bash", {"command": "ls ~/proj/src"}), path)

    @pytest.mark.parametrize(
        ("path", "command"),
        [
            ("C:\\", r"ls C:\x"),
            ("C:\\", "ls C:/x"),
            (r"C:\Users\test", r"ls $env:USERPROFILE\x"),
            (r"C:\Users", "ls ~"),
        ],
    )
    def test_one_that_need_not_be_named(self, tmp_path, path, command):
        """The scan before the reading has to let such a call through too."""
        block = {
            "type": "tool_use",
            "name": "PowerShell",
            "input": {"command": command},
        }
        record = {"type": "assistant", "message": {"content": [block]}}
        f = tmp_path / "a.jsonl"
        f.write_text(json.dumps(record) + "\n", encoding="utf-8")
        session = _run_in("D:\\work", content_path=str(f))
        assert PathFilter(path).split([session]) == ([session], [])

    @pytest.mark.parametrize(
        ("path", "cwd"),
        [
            ("~/proj", "c:/Users/test/PROJ/src"),
            ("~/proj", r"C:\Users\test\proj"),
            (r"\\?\C:\Users\test\proj", r"C:\Users\test\proj"),
            ("C:\\", "C:\\"),
        ],
    )
    def test_a_session_started_inside_is_never_opened(self, path, cwd):
        inside = [_run_in(cwd, content_path="/nonexistent")]
        assert PathFilter(path).split(inside) == (inside, [])


def test_the_demo_names_folders_as_the_agents_do():
    assert demo._claude_project_dir(r"C:\Users\test") == "C--Users-test"
    assert demo._pi_project_dir(r"C:\Users\test") == "--C--Users-test--"
    assert demo._claude_project_dir("/Users/test") == "-Users-test"
    assert demo._pi_project_dir("/Users/test") == "--Users-test--"


@pytest.mark.parametrize(
    "path",
    [
        r"C:\Users\test\AppData\Local\Temp\claude\C--w\{}\scratchpad\brief.md",
        "/private/tmp/claude-501/-Users-test-proj/{}/scratchpad/brief.md",
    ],
)
def test_a_brief_in_a_scratchpad_names_who_wrote_it(path):
    writer = "0a1b2c3d-0000-4000-8000-00000000000a"
    path = path.format(writer)
    entry = transcript.TranscriptEntry(role="user", text=f"Read {path}, please.")
    assert cli._briefed_by(_run_in("", "other"), [entry]) == (writer, path)


@pytest.mark.parametrize("token", ["Zm9v", "Zm9v/", "/claude", "\\claude-1\\x"])
def test_a_long_unbroken_token_costs_no_time_to_look_through(token):
    """A prompt can hold a file in base64, and every `get` looks through it.

    Starting a match at every character of the token took 12 s on one this
    long, and starting only at its first takes 1 ms, so the line drawn between
    them is not a measurement. It is processor time, which a busy machine does
    not stretch.
    """
    text = "decode this " + token * (50_000 // len(token))
    entry = transcript.TranscriptEntry(role="user", text=text)
    began = time.process_time()
    assert cli._briefed_by(_run_in("", "other"), [entry]) is None
    assert time.process_time() - began < 1


# -- Handing a session on -----------------------------------------------------


@pytest.mark.parametrize(
    ("cwd", "quoted"),
    [
        (r"C:\Users\a b\proj", r"'C:\Users\a b\proj'"),
        (r"D:\app\[slug]", r"'D:\app\[slug]'"),
        (r"D:\it's", r"'D:\it''s'"),
        # Any quote ends the string there, a curly one too.
        ("D:\\Test\u2019s notes", "'D:\\Test\u2019\u2019s notes'"),
    ],
)
def test_a_resume_command_for_powershell(cwd, quoted, monkeypatch):
    monkeypatch.setattr(resume.sys, "platform", "win32")
    monkeypatch.delenv("MSYSTEM", raising=False)
    assert resume.resume_command("pi", "x-1", cwd) == (
        f"Set-Location -LiteralPath {quoted} -ErrorAction Stop; pi --session x-1"
    )
    assert resume.resume_command("pi", "x-1") == "pi --session x-1"
    monkeypatch.setenv("MSYSTEM", "UCRT64")  # as Git Bash sets it
    assert resume.resume_command("pi", "x-1", cwd) == (
        f"cd {shlex.quote(cwd)} && pi --session x-1"
    )


@windows_only
@pytest.mark.parametrize("shell", ["pwsh", "powershell"])
def test_a_resume_command_lands_in_the_folder_it_names(shell, tmp_path, monkeypatch):
    if not shutil.which(shell):
        pytest.skip(f"no {shell} here")
    monkeypatch.delenv("MSYSTEM", raising=False)
    monkeypatch.setitem(resume.RESUME_PATTERNS, "pi", "(Get-Location).Path")
    # As a pattern, the second would be the first.
    folders = [tmp_path / name for name in ("app1", "app[1]", "Test\u2019s", "gone")]
    for folder in folders[:-1]:
        folder.mkdir()
    lines = "; ".join(
        f"try {{ {resume.resume_command('pi', 'x', str(folder))} }} catch {{ 'none' }}"
        for folder in folders
    )
    script = tmp_path / "try.ps1"
    utf8 = "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
    script.write_text(utf8 + lines, encoding="utf-8-sig")
    said = subprocess.run(
        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    names = [PureWindowsPath(line).name for line in said.stdout.splitlines()]
    assert names == ["app1", "app[1]", "Test\u2019s", "none"]


class TestClipboardOnWindows:
    @pytest.fixture
    def clipboard(self, monkeypatch):
        """The clipboard calls over one real block of memory."""
        monkeypatch.setattr(resume.platform, "system", lambda: "Windows")
        world = FakeWindows(monkeypatch)
        loader = windows._user32.__wrapped__
        monkeypatch.setattr(windows, "_user32", lru_cache(maxsize=1)(loader))
        world.text, world.calls, world.busy = None, [], 0
        world.slept = []
        monkeypatch.setattr(windows.time, "sleep", world.slept.append)

        def note(name, answer=1):
            def call(*args):
                world.calls.append(name)
                return answer(*args) if callable(answer) else answer

            return call

        def opens():
            world.busy -= 1
            return world.busy < 0

        def alloc(flags, size):
            world.block = ctypes.create_string_buffer(size)
            return 7

        def take(kind, block):
            assert (kind, block) == (13, 7)
            world.text = world.block.raw.decode("utf-16-le")
            return block

        for dll, name, answer in (
            ("user32", "CreateWindowExW", 5),
            ("user32", "DestroyWindow", 1),
            ("user32", "OpenClipboard", lambda owner: int(world.opens())),
            ("user32", "EmptyClipboard", 1),
            ("user32", "SetClipboardData", take),
            ("user32", "CloseClipboard", 1),
            ("kernel32", "GlobalAlloc", alloc),
            ("kernel32", "GlobalLock", lambda block: ctypes.addressof(world.block)),
            ("kernel32", "GlobalUnlock", 1),
        ):
            world._load(name=dll)._answers[name] = note(name, answer)
        world.opens = opens
        return world

    def test_text_goes_as_unicode_with_windows_line_ends(self, clipboard):
        assert resume.copy_to_clipboard("wombat › 🦘\nburrow\r\nend")
        assert clipboard.text == "wombat › 🦘\r\nburrow\r\nend\0"
        assert clipboard.calls[-2:] == ["CloseClipboard", "DestroyWindow"]

    def test_a_clipboard_another_program_has_open_is_waited_for(self, clipboard):
        clipboard.busy = 3
        assert resume.copy_to_clipboard("wombat")
        assert clipboard.text == "wombat\0"

    def test_one_that_another_program_keeps_is_a_no(self, clipboard):
        clipboard.busy = 1000
        assert not resume.copy_to_clipboard("wombat")
        assert clipboard.calls[-1] == "DestroyWindow"
        assert 0.1 < sum(clipboard.slept) < 0.5

    def test_no_clipboard_does_not_reach_the_app(self, monkeypatch):
        monkeypatch.setattr(resume.platform, "system", lambda: "Windows")
        monkeypatch.setattr(windows, "copy_text", lambda text: 1 / 0)
        assert resume.copy_to_clipboard("wombat") is False


# -- Files in use, and worker processes ---------------------------------------


def _held(real, held):
    """*real*, refusing as Windows does to touch a file that is open."""

    def call(path, *args):
        if any(os.fspath(p).endswith(held) for p in (path, *args)):
            raise PermissionError(13, "used by another process")
        return real(path, *args)

    return call


class TestFilesInUse:
    @pytest.fixture(autouse=True)
    def cache(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
        monkeypatch.delenv("SESSION_BROWSER_CACHE", raising=False)

    def _cached(self, tmp_path):
        f = _claude_transcript(tmp_path, "aaaa", _records(("user", "a wombat")))
        s = Session(id="aaaa", provider="claude", content_path=str(f))
        (found,) = transcript.search_sessions([s], "wombat")
        assert found.match_count == 1
        return f, s

    def test_a_deleted_sessions_text_is_not_lost_track_of(self, tmp_path, monkeypatch):
        f, _ = self._cached(tmp_path)
        f.unlink()
        with monkeypatch.context() as mp:
            mp.setattr(os, "unlink", _held(os.unlink, entry_cache.TEXT_SUFFIX))
            assert entry_cache.sweep() == 0
        assert entry_cache.sweep() == 1
        assert entry_cache.listing() == set()

    def test_an_earlier_parse_in_use_is_not_lost_track_of(self, tmp_path, monkeypatch):
        f, s = self._cached(tmp_path)
        with f.open("ab") as fh:
            fh.write(_records(("user", "another wombat"))[0] + b"\n")
        with monkeypatch.context() as mp:
            mp.setattr(os, "unlink", _held(os.unlink, entry_cache.TEXT_SUFFIX))
            (found,) = transcript.search_sessions([s], "wombat")
        assert found.match_count == 2
        f.unlink()
        entry_cache.sweep()
        assert entry_cache.listing() == set()

    def test_a_file_that_cannot_be_replaced_is_a_miss(self, tmp_path, monkeypatch):
        monkeypatch.setattr(os, "replace", _held(os.replace, ""))
        _, s = self._cached(tmp_path)
        (found,) = transcript.search_sessions([s], "wombat")
        assert found.match_count == 1
        left = [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]
        assert [p for p in left if p.name.startswith(".partial-")] == []

    def test_a_copy_another_process_made_and_is_reading_is_used(
        self, tmp_path, monkeypatch
    ):
        rollout = tmp_path / "rollout-a.jsonl.zst"
        rollout.write_bytes(compressed.zstd.compress(b"{}\n"))
        target = compressed.readable(rollout)
        with monkeypatch.context() as mp:
            mp.setattr(os, "replace", _held(os.replace, ""))
            compressed._decompress(rollout, target)
            assert os.listdir(target.parent) == [target.name]
            target.unlink()
            with pytest.raises(OSError, match="another process"):
                compressed._decompress(rollout, target)
        assert os.listdir(target.parent) == []


def test_a_console_script_in_a_zip_may_start_workers(tmp_path):
    """What an installer writes on Windows: a script in a zip on the end of an
    .exe, which Python runs as the module ``__main__``."""
    script = tmp_path / "session-browser.exe"
    with zipfile.ZipFile(script, "w") as z:
        z.writestr(
            "__main__.py",
            textwrap.dedent(
                """
                import multiprocessing
                import sys

                sys.path[:0] = sys.argv[1:]
                from session_browser import transcript

                # No guard, so that a worker which ran this again would say so.
                print("ran")
                transcript._PROC_CTX = multiprocessing.get_context("spawn")
                transcript._PROC_CTX_TRIED = True
                print(transcript._map_in_processes(len, [(1, "ab"), (2, "abc")], None))
                """
            ),
        )
    done = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        capture_output=True,
        check=False,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n") in (
        ["ran", "{1: 2, 2: 3}", ""],
        ["ran", "{2: 3, 1: 2}", ""],
    )
    assert done.stderr == ""


def test_no_resource_tracker_is_asked_for_on_windows(monkeypatch):
    monkeypatch.setattr(transcript.sys, "platform", "win32")
    monkeypatch.setattr(
        transcript, "_process_pool_usable", lambda: pytest.fail("asked for a tracker")
    )
    transcript.prepare_worker_processes()


# -- The perf gate ------------------------------------------------------------


def test_windows_is_held_to_the_budgets_it_shares(monkeypatch):
    budgets = {"w": dict.fromkeys(perf_budget.COUNTERS, 1)}
    measured = {"w": budgets["w"] | {"rg_subprocess_calls": 6}}
    monkeypatch.setattr(perf_budget.sys, "platform", "win32")
    assert perf_budget.compare(measured, budgets) == ([], [])
    measured["w"]["transcripts_parsed"] = 2
    (breach,), _ = perf_budget.compare(measured, budgets)
    assert breach.counter == "transcripts_parsed"
    assert not perf_budget.loops_enforceable(perf_budget.python_tag())
    with pytest.raises(SystemExit):
        perf_budget.main(["bless"])

    monkeypatch.setattr(perf_budget.sys, "platform", "linux")
    assert len(perf_budget.compare(measured, budgets)[0]) == 2


def test_a_checkout_fits_where_uv_puts_it():
    r"""git stops at 260 characters on Windows, and uv checks this repository out
    in C:\Users\<name>\AppData\Local\uv\cache\git-v0\checkouts\<16>\<7>, so a
    fixture with one long path was all it took for nobody to install it there."""
    listed = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[1]), "ls-files"],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if listed.returncode:
        pytest.skip("not a checkout")
    longest = max(listed.stdout.splitlines(), key=len)
    assert len(longest) <= 160, longest
