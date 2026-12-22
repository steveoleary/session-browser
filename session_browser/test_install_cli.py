"""The installed command runs main's last commit, whatever the checkout is doing.

Real Git repositories and the real scripts; only ``uv`` is a stand-in, which
"installs" a path by writing an interpreter that imports from it, as an
editable install does.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="its stand-ins for uv and Python are shell scripts, which only a shell runs",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    "scripts/install-cli.sh",
    "scripts/install-hooks.sh",
    "scripts/hooks/leak-patterns.sh",
    "scripts/hooks/leak-names.sh",
    "scripts/hooks/leak-guard",
    "scripts/hooks/leak-guard-msg",
    "scripts/hooks/lint-guard",
)
FAKE_UV = f"""#!/bin/sh
case "$1 $2" in
  "tool dir") echo "$FAKE_TOOLS" ;;
  "tool install")
    for path; do :; done
    mkdir -p "$FAKE_TOOLS/session-browser/bin"
    printf '%s\\n' '#!/bin/sh' \\
      "PYTHONPATH=\\"\\${{PYTHONPATH:+\\$PYTHONPATH:}}$path\\" exec {sys.executable} \\"\\$@\\"" \\
      > "$FAKE_TOOLS/session-browser/bin/python"
    chmod +x "$FAKE_TOOLS/session-browser/bin/python"
    echo "$path" >> "$FAKE_TOOLS/installs" ;;
  *) echo "unexpected: uv $*" >&2; exit 64 ;;
esac
"""


class Checkout:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "checkout"
        self.tools = tmp_path / "tools"
        self.copy = tmp_path / "data" / "session-browser" / "main"
        fake_bin = tmp_path / "bin"
        for directory in (self.root, self.tools, fake_bin):
            directory.mkdir()
        (fake_bin / "uv").write_text(FAKE_UV)
        (fake_bin / "uv").chmod(0o755)
        # The guards ask this for the names of the machine; not for the author's.
        (fake_bin / "session-browser").write_text("#!/bin/sh\n")
        (fake_bin / "session-browser").chmod(0o755)
        self.env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.test",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.test",
            "XDG_DATA_HOME": str(tmp_path / "data"),
            "FAKE_TOOLS": str(self.tools),
            "PATH": os.pathsep.join((str(fake_bin), os.environ["PATH"])),
        }
        for relative in SCRIPTS:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / relative, target)
        self.write("pyproject.toml", "[project]\nname = 'x'\n")
        self.write("session_browser/__init__.py", "")
        self.write("session_browser/app.py", "from .cli import ANSWER\n")
        self.write("session_browser/cli.py", "ANSWER = 'first'\n")
        self.git("init", "--quiet", "--initial-branch=main")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "first")

    def write(self, relative: str, text: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def run(self, *command: str, cwd: Path | None = None, check: bool = True):
        done = subprocess.run(
            command,
            cwd=cwd or self.root,
            env=self.env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert not check or done.returncode == 0, done.stdout + done.stderr
        return done

    def git(self, *args: str, cwd: Path | None = None, check: bool = True):
        return self.run("git", *args, cwd=cwd, check=check)

    def script(self, *args: str, check: bool = True):
        return self.run(str(self.root / "scripts/install-cli.sh"), *args, check=check)

    def answer(self) -> str:
        """What the installed command would run, asked from a neutral place."""
        python = self.tools / "session-browser" / "bin" / "python"
        code = "import session_browser.app as a; print(a.ANSWER)"
        done = self.run(str(python), "-P", "-c", code, cwd=Path("/"), check=False)
        return done.stdout.strip() or done.stderr.strip().splitlines()[-1]

    def commit_answer(self, value: str) -> subprocess.CompletedProcess[str]:
        self.write("session_browser/cli.py", f"ANSWER = {value!r}\n")
        return self.git("commit", "--quiet", "-am", value)

    def installs(self) -> int:
        log = self.tools / "installs"
        return len(log.read_text().splitlines()) if log.exists() else 0


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    return Checkout(tmp_path)


@pytest.fixture
def installed(checkout: Checkout) -> Checkout:
    checkout.run(str(checkout.root / "scripts/install-hooks.sh"))
    checkout.script()
    return checkout


def test_a_broken_working_tree_never_reaches_the_command(installed: Checkout) -> None:
    installed.write("session_browser/cli.py", "<<<<<<< HEAD\nANSWER = 'half\n")

    assert installed.answer() == "first"
    assert installed.script("--check").returncode == 0


def test_a_conflicted_merge_leaves_the_command_on_the_last_commit(
    installed: Checkout,
) -> None:
    installed.git("switch", "--quiet", "-c", "side")
    installed.commit_answer("side")
    installed.git("switch", "--quiet", "main")
    installed.commit_answer("second")

    merged = installed.git("merge", "side", check=False)

    assert merged.returncode != 0
    assert "<<<<<<<" in (installed.root / "session_browser/cli.py").read_text()
    assert installed.answer() == "second"


def test_a_commit_on_main_publishes_and_leaves_the_repository_clean(
    installed: Checkout,
) -> None:
    done = installed.commit_answer("second")

    assert installed.answer() == "second"
    assert "now runs main at" in done.stdout + done.stderr
    # A hook runs with GIT_INDEX_FILE naming this repository's index. Obeyed for
    # the copy, it would leave the checkout's own index describing the copy.
    assert installed.git("status", "--porcelain").stdout == ""
    assert installed.installs() == 1, "a code change needs no reinstall"


@pytest.mark.parametrize("how", ["amend", "fast-forward", "rebase"])
def test_every_way_main_moves_publishes(installed: Checkout, how: str) -> None:
    if how == "amend":
        installed.write("session_browser/cli.py", "ANSWER = 'moved'\n")
        installed.git("commit", "--quiet", "--amend", "-am", "moved")
    else:
        installed.git("switch", "--quiet", "-c", "side")
        installed.commit_answer("moved")
        installed.git("switch", "--quiet", "main")
        if how == "fast-forward":
            installed.git("merge", "--quiet", "--ff-only", "side")
        else:
            installed.write("notes.txt", "x\n")
            installed.git("add", "notes.txt")
            installed.git("commit", "--quiet", "-m", "on main")
            installed.git("rebase", "--quiet", "side")

    assert installed.answer() == "moved"
    assert installed.script("--check").returncode == 0


def test_only_main_publishes_from_a_linked_worktree_too(
    installed: Checkout, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    installed.git("worktree", "add", "--quiet", "-b", "side", str(other))
    (other / "session_browser/cli.py").write_text("ANSWER = 'side'\n")
    installed.git("commit", "--quiet", "-am", "side", cwd=other)

    assert installed.answer() == "first"

    # Main advanced from the other worktree, as when a branch is merged there.
    installed.git("switch", "--quiet", "--detach")
    installed.git("switch", "--quiet", "main", cwd=other)
    installed.git("merge", "--quiet", "--ff-only", "side", cwd=other)

    assert installed.answer() == "side"


def test_a_commit_that_does_not_import_is_refused_until_it_does(
    installed: Checkout,
) -> None:
    installed.write("session_browser/app.py", "from .cli import RENAMED\n")
    done = installed.git("commit", "--quiet", "-am", "broken")

    assert "does not import" in done.stderr
    assert "RENAMED" in done.stderr
    assert installed.answer() == "first"
    behind = installed.script("--check", check=False)
    assert behind.returncode == 1
    assert "main is at" in behind.stdout

    installed.write("session_browser/app.py", "from .cli import ANSWER\n")
    installed.commit_answer("mended")

    assert installed.answer() == "mended"


def test_new_dependencies_reinstall(installed: Checkout) -> None:
    installed.write("pyproject.toml", "[project]\nname = 'x'\ndependencies = ['y']\n")
    installed.git("commit", "--quiet", "-am", "needs y")

    assert installed.installs() == 2
    assert installed.answer() == "first"


def test_a_clone_that_never_installed_is_left_alone(checkout: Checkout) -> None:
    checkout.run(str(checkout.root / "scripts/install-hooks.sh"))
    done = checkout.commit_answer("second")

    assert "install-cli" not in done.stdout + done.stderr
    assert not checkout.copy.exists()
    assert checkout.script("--update").stdout == ""
    assert checkout.installs() == 0


def test_a_command_pointed_elsewhere_is_reported_and_not_taken_back(
    installed: Checkout,
) -> None:
    installed.run("uv", "tool", "install", str(installed.root))

    found = installed.script("--check", check=False)
    assert found.returncode == 1
    assert f"runs {os.path.realpath(installed.root)}, not a copy" in found.stdout

    installed.commit_answer("second")
    assert installed.installs() == 2, "the hook must not reinstall over a choice"

    installed.script()
    assert installed.script("--check").returncode == 0
    assert installed.installs() == 3


def test_edits_in_the_copy_are_hard_to_make_and_repaired(installed: Checkout) -> None:
    source = installed.copy / "session_browser/cli.py"
    assert not os.access(source, os.W_OK) or os.geteuid() == 0

    source.unlink()
    source.write_text("ANSWER = 'edited in the copy'\n")
    installed.script()

    assert installed.answer() == "first"


def test_check_before_any_install(checkout: Checkout) -> None:
    found = checkout.script("--check", check=False)

    assert found.returncode == 1
    assert "not installed" in found.stdout


def test_a_directory_that_is_not_a_clone_is_not_touched(checkout: Checkout) -> None:
    checkout.copy.mkdir(parents=True)
    (checkout.copy / "keep.txt").write_text("somebody's\n")

    refused = checkout.script(check=False)

    assert refused.returncode == 1
    assert "is not a clone" in refused.stderr
    assert (checkout.copy / "keep.txt").read_text() == "somebody's\n"
