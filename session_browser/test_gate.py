"""scripts/gate passes only when every part of it did."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="its stand-ins for uv, Python and ruff are shell scripts",
)

GATE = Path(__file__).resolve().parents[1] / "scripts/gate"
# Fails when what it was started as and with holds the text it is told to fail on.
STAND_IN = """#!/bin/sh
echo "ran: ${0##*/} $*"
case "${0##*/} $*" in *"$FAIL_ON"*) echo "it broke here"; echo "last line"; exit 1 ;; esac
"""


@pytest.mark.parametrize(
    ("fail_on", "part"),
    [
        ("nothing at all", None),
        ("-m pytest", "tests"),
        ("ruff check", "lint"),
        ("ruff format", "format"),
        ("case_runner", "fixtures"),
        ("uv sync", None),
    ],
)
def test_one_failing_part_fails_the_gate(
    tmp_path: Path, fail_on: str, part: str | None
) -> None:
    gate = tmp_path / "scripts/gate"
    gate.parent.mkdir()
    shutil.copy2(GATE, gate)
    for name in ("bin/uv", ".venv/bin/python", ".venv/bin/ruff"):
        stand_in = tmp_path / name
        stand_in.parent.mkdir(parents=True, exist_ok=True)
        stand_in.write_text(STAND_IN)
        stand_in.chmod(0o755)
    path = os.pathsep.join((str(tmp_path / "bin"), os.environ["PATH"]))

    done = subprocess.run(
        [str(gate)],
        cwd="/",
        env={**os.environ, "PATH": path, "FAIL_ON": fail_on},
        text=True,
        capture_output=True,
        check=False,
    )

    if fail_on == "nothing at all":
        assert done.returncode == 0
        assert done.stdout.splitlines()[-1] == "GATE PASSED"
        assert done.stdout.count("ok    ") == 4
        return
    assert done.returncode == 1
    assert "GATE PASSED" not in done.stdout
    assert "GATE FAILED" in done.stdout + done.stderr
    if part is not None:
        assert f"FAIL  {part}\n" in done.stdout
        assert "it broke here\nlast line\n" in done.stdout
        assert done.stdout.count("ok    ") == 3
