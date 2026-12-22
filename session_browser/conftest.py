"""Suite-wide isolation from the developer's own configuration.

``config.py`` reads ``$XDG_CONFIG_HOME/session-browser`` (else
``~/.config/session-browser``). Many tests leave the real HOME alone, so without
this a developer's ignore file would silently drop fixture sessions -- a suite
that passes or fails depending on whose machine it runs on. Subprocesses inherit
the variable too, so CLI and capture tests are covered by the same line.

``$XDG_CACHE_HOME`` gets the same treatment: ``compressed.py`` writes
decompressed rollouts there, and the entry cache its parses, and a fixture must
neither fill the developer's cache nor find a copy a previous run left behind.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from xdist import is_xdist_worker

from session_browser import resume, transcript


@pytest.fixture(autouse=True, scope="session")
def _isolated_config_home(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    patch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config-home")))
    patch.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("cache-home")))
    yield
    patch.undo()


@pytest.fixture(autouse=True, scope="session")
def _text_files_as_everywhere_else():
    """A test that writes a fixture without naming an encoding means UTF-8 and
    "\\n", which is what it gets on macOS and Linux. On Windows it would get the
    machine's code page and "\\r\\n", and be testing that.

    This hides nothing in the code under test: that names its encoding at
    every call, and test_windows.py holds it to it.
    """
    if sys.platform != "win32":
        yield
        return
    patch = pytest.MonkeyPatch()
    patch.setattr(Path, "read_text", _named(Path.read_text, encoding="utf-8"))
    patch.setattr(
        Path, "write_text", _named(Path.write_text, encoding="utf-8", newline="\n")
    )
    yield
    patch.undo()


@pytest.fixture(autouse=True, scope="session")
def _an_app_at_work_does_not_look_idle():
    """``Pilot.pause()`` goes on once the process has stopped using the CPU,
    which Textual reads off ``process_time()``. Windows moves that clock in
    steps of 15.6 ms, so an app halfway through its work looks idle, and a test
    goes on to check for results that are not in yet: one failed four times in
    six. Its count of CPU cycles has no such steps.
    """
    if sys.platform != "win32":
        yield
        return
    import ctypes

    from textual import _wait

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.QueryProcessCycleTime.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
    )
    this_process = kernel32.GetCurrentProcess()

    def process_time() -> float:
        cycles = ctypes.c_uint64()
        kernel32.QueryProcessCycleTime(this_process, ctypes.byref(cycles))
        return cycles.value / 3e9  # 3 GHz, near enough to be compared with 1 ms

    patch = pytest.MonkeyPatch()
    patch.setattr(_wait, "process_time", process_time)
    yield
    patch.undo()


def _named(method, **defaults):
    def call(self, *args, **kwargs):
        return method(self, *args, **{**defaults, **kwargs})

    return call


@pytest.fixture
def worker_processes(request, monkeypatch):
    """Lets the app start worker processes in a parallel run too. It refuses to
    when the main module is no file, which is so in every xdist worker, though
    processes start from one perfectly well."""
    if is_xdist_worker(request):
        monkeypatch.setattr(transcript, "_process_pool_usable", lambda: True)


@pytest.fixture
def posix_shell(monkeypatch):
    """A resume command as macOS and Linux spell it, on any platform."""
    monkeypatch.setattr(resume, "_for_powershell", lambda: False)


@pytest.fixture(autouse=True)
def _a_status_message_outlasts_the_check_for_it(monkeypatch):
    """The TUI's status line shows a message for 1.2 s, which a machine busy
    with other test runs can take to get from the key press to the check."""
    app = sys.modules.get("session_browser.app")
    if app is not None:  # and not imported for the tests that have no use for it
        monkeypatch.setattr(app.SessionBrowser, "_FLASH_DURATION", 60)
