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


def utf8_output() -> None:
    """Print as UTF-8 on Windows, where Python does not by default.

    To a console it already does. To a pipe or a file, which is how an agent
    reads this command, it writes the ANSI code page: cp1252 turned "…" into
    a byte no reader expects and raised on any script it lacks. macOS and
    Linux are left as they are.

    A lone surrogate, which a transcript can hold and UTF-8 cannot, prints as
    its escape. Line ends are left alone too, since a tool's output captured
    on Windows ends its lines "\\r\\n" already and would come out "\\r\\r\\n".

    A stream somebody replaced is theirs: one with no ``reconfigure`` is not
    touched, nor is the None that a windowless Python has.
    """
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        if stream.isatty():
            reconfigure(errors="backslashreplace")
        else:
            reconfigure(encoding="utf-8", errors="backslashreplace", newline="\n")


def main() -> None:
    utf8_output()
    if len(sys.argv) > 1:
        from .cli import run_cli

        raise SystemExit(run_cli(sys.argv[1:]))
    from .app import SessionBrowser

    SessionBrowser().run()


if __name__ == "__main__":
    main()
