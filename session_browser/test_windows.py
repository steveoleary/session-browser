"""The Windows port, as far as a machine that is not Windows can hold it.

Written on macOS with no Windows machine to hand, so most of what is here runs
anywhere: the locale is forced to one that is not UTF-8, the Windows path rules
come from ``ntpath``, and command lines, handles and structures are supplied by
hand. What only Windows itself can answer is marked so and runs in CI's Windows
job.
"""

from __future__ import annotations

import ast
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from session_browser import launch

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
    launch.utf8_output()
    print("wombat …")
    assert sys.stdout.getvalue() == "wombat …\n"


def test_a_console_keeps_its_own_encoding(monkeypatch):
    class Console(io.TextIOWrapper):
        def isatty(self):
            return True

    console = Console(io.BytesIO(), encoding="cp437", newline="\r\n")
    monkeypatch.setattr(launch.sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdout", console)
    launch.utf8_output()
    print("wombat …")
    sys.stdout.flush()
    assert console.encoding == "cp437"
    assert console.buffer.getvalue() == b"wombat \\u2026\r\n"


def test_output_is_left_alone_everywhere_else(monkeypatch):
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr(launch.sys, "platform", "linux")
    monkeypatch.setattr(sys, "stdout", stream)
    launch.utf8_output()
    assert (stream.encoding, stream.errors) == ("ascii", "strict")
