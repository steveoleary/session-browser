"""The ``session-browser`` command: the CLI with arguments, the TUI without.

Its own module so that the command line never imports the TUI. ``app.py``
defines Textual widgets at import time, so importing it to reach ``main()``
loaded Textual and Rich on every ``list``, ``get`` and ``search`` -- 130 ms of
a command whose own work can now take less than that (measured 2026-11-14,
``python -X importtime``: 132 ms for ``session_browser.app`` against 59 ms
for ``session_browser.cli``).
"""

from __future__ import annotations

import sys


def set_output() -> None:
    """Say how standard output and error write what their encoding cannot.

    A transcript can hold half of a surrogate pair, which no encoding can
    write, and any character that a terminal's own cannot. Strict, one of them
    ended the whole answer in a traceback. It prints as its escape, which is
    how JSON output has it anyway.

    Windows needs more, because a pipe or a file there, which is how an agent
    reads this command, gets the ANSI code page: cp1252 turned "…" into a byte
    no reader expects. So it gets UTF-8, with line ends left alone: a tool's
    output captured on Windows ends its lines "\\r\\n" already, and would come
    out "\\r\\r\\n".

    A stream somebody replaced is theirs: one with no ``reconfigure`` is not
    touched, nor is the None that a windowless Python has.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        reconfigure(errors="backslashreplace")
        if sys.platform == "win32" and not stream.isatty():
            reconfigure(encoding="utf-8", newline="\n", errors="backslashreplace")


def main() -> None:
    set_output()
    if len(sys.argv) > 1:
        from .cli import run_cli

        raise SystemExit(run_cli(sys.argv[1:]))
    from .app import SessionBrowser

    SessionBrowser().run()


if __name__ == "__main__":
    main()
