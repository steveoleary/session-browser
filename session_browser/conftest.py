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

from session_browser import resume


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


def _named(method, **defaults):
    def call(self, *args, **kwargs):
        return method(self, *args, **{**defaults, **kwargs})

    return call


@pytest.fixture
def posix_shell(monkeypatch):
    """A resume command as macOS and Linux spell it, on any platform."""
    monkeypatch.setattr(resume, "_POWERSHELL", False)
