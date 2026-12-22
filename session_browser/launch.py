"""The ``session-browser`` command: the CLI with arguments, the TUI without.

Its own module so that the command line never imports the TUI. ``app.py``
defines Textual widgets at import time, so importing it to reach ``main()``
loaded Textual and Rich on every ``list``, ``get`` and ``search`` -- 130 ms of
a command whose own work can now take less than that (measured 2026-11-14,
``python -X importtime``: 132 ms for ``session_browser.app`` against 59 ms
for ``session_browser.cli``).
"""

from __future__ import annotations

import errno
import os
import sys

# What a shell calls the end of a program whose reader went away: 128 and
# SIGPIPE's number.
READER_GONE = 141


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


def _run(argv: list[str]) -> int | str | None:
    """Run a command line. What to exit with.

    ``| head`` stops reading once it has its lines, and writing the rest then
    fails. That was fourteen lines of traceback after the ten an agent had
    asked for. Nothing went wrong, so nothing is said.
    """
    from .cli import run_cli

    try:
        try:
            status = run_cli(argv)
        except SystemExit as exc:  # argparse, after --help or over a mistake
            status = exc.code
        if sys.stdout is not None:
            sys.stdout.flush()  # here, and not on the way out: too late to catch
        return status
    except OSError as exc:
        if not _reader_is_gone(exc):
            raise
    # What is still held would be written once more on the way out.
    with open(os.devnull, "wb") as nowhere:
        for stream in (sys.stdout, sys.stderr):
            os.dup2(nowhere.fileno(), stream.fileno())
    return READER_GONE


def _reader_is_gone(exc: OSError) -> bool:
    """Whether *exc* is a write to a pipe that nobody reads any more. Windows
    mostly calls that an invalid argument, as it does a file name it cannot
    have, but then *exc* has the name."""
    return isinstance(exc, BrokenPipeError) or (
        sys.platform == "win32" and exc.errno == errno.EINVAL and exc.filename is None
    )


def main() -> None:
    set_output()
    if len(sys.argv) > 1:
        raise SystemExit(_run(sys.argv[1:]))
    from .app import SessionBrowser

    SessionBrowser().run()


if __name__ == "__main__":
    main()
