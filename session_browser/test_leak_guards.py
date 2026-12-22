"""Hermetic integration tests for what the repository's git hooks refuse."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the scripts are bash, for a developer's checkout, and stay so",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GUARD_SCRIPTS = (
    "scripts/hooks/leak-patterns.sh",
    "scripts/hooks/leak-names.sh",
    "scripts/hooks/leak-guard",
    "scripts/hooks/leak-guard-msg",
    "scripts/hooks/lint-guard",
    "scripts/install-hooks.sh",
    "scripts/preflight-public.sh",
)
MARKER = "synthetic-marker-zqx"
SCISSORS = "------------------------ >8 ------------------------"


class GuardRepo:
    """A throwaway Git repository containing only the real guard scripts."""

    def __init__(self, root: Path, env: dict[str, str]) -> None:
        self.root = root
        self.env = env

    def run(
        self, *command: str, check: bool = False
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
            check=check,
        )

    def git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return self.run("git", *args, check=check)

    def script(self, relative: str, *args: str) -> subprocess.CompletedProcess[str]:
        return self.run(str(self.root / relative), *args)

    def write(self, relative: str, text: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def configure_marker(self) -> None:
        self.git("config", "--add", "hooks.leakpattern", MARKER)

    def knows(self, *rows: tuple[str, str]) -> None:
        """What the installed command lists here: sessions and where they ran."""
        listed = "".join(
            f"{session}\t2027-01-01T00:00:00Z\t9\t1m\t{cwd}\ta title\n"
            for session, cwd in rows
        )
        (self.root.parent / "sessions.txt").write_text(listed)
        with contextlib.suppress(FileNotFoundError):
            (self.root / ".git/leak-names").unlink()


@pytest.fixture
def guard_repo(tmp_path: Path) -> GuardRepo:
    root = tmp_path / "repo"
    root.mkdir()
    for relative in GUARD_SCRIPTS:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / relative, destination)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_gitleaks = fake_bin / "gitleaks"
    fake_gitleaks.write_text("#!/bin/sh\nexit 0\n")
    fake_gitleaks.chmod(0o755)
    # The real one would answer with the folders of whoever runs the tests.
    listing = fake_bin / "session-browser"
    listing.write_text(
        f"#!/bin/sh\necho asked >> '{tmp_path}/asked'\ncat '{tmp_path}/sessions.txt'\n"
    )
    listing.chmod(0o755)
    env = os.environ.copy()
    env.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "Guard Test",
            "GIT_AUTHOR_EMAIL": "guard@example.test",
            "GIT_COMMITTER_NAME": "Guard Test",
            "GIT_COMMITTER_EMAIL": "guard@example.test",
            "HOME": "/Users/rowan",
            "LC_ALL": "C",
            "PATH": os.pathsep.join((str(fake_bin), env["PATH"])),
        }
    )
    repo = GuardRepo(root, env)
    repo.git("init", "--quiet")
    repo.git("config", "user.name", "Guard Test")
    repo.git("config", "user.email", "guard@example.test")
    repo.git("add", "scripts")
    repo.git("commit", "--quiet", "-m", "Add publication guards")
    return repo


def test_staged_content_and_path_are_refused(guard_repo: GuardRepo) -> None:
    guard_repo.configure_marker()
    exposed = guard_repo.write("exposed.txt", f"contains {MARKER}\n")
    guard_repo.git("add", exposed.name)

    content = guard_repo.script("scripts/hooks/leak-guard")

    assert content.returncode == 1
    assert f"{exposed.name}:1  contains '{MARKER}'" in content.stderr

    guard_repo.git("reset", "--quiet", "HEAD", "--", exposed.name)
    exposed.unlink()
    named = guard_repo.write(f"notes-{MARKER.upper()}.txt", "clean contents\n")
    guard_repo.git("add", named.name)

    path = guard_repo.script("scripts/hooks/leak-guard")

    assert path.returncode == 1
    assert f"{named.name}  (filename) contains '{MARKER}'" in path.stderr


def test_staged_guard_ignores_an_untouched_tracked_hit(guard_repo: GuardRepo) -> None:
    guard_repo.write("untouched.txt", f"contains {MARKER}\n")
    guard_repo.git("add", "untouched.txt")
    guard_repo.git("commit", "--quiet", "-m", "Add archived fixture")
    guard_repo.configure_marker()
    guard_repo.write("changed.txt", "clean staged contents\n")
    guard_repo.git("add", "changed.txt")

    result = guard_repo.script("scripts/hooks/leak-guard")

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("message", "blocked_line"),
    [
        (f"{MARKER} in subject\n", 1),
        (f"Clean subject\n\n{MARKER} in body\n", 3),
        (f"Clean subject\n# {MARKER} in comment\n", 2),
        ("Clean subject\n\nClean body\n", None),
        (f"Clean subject\n{SCISSORS}\n{MARKER} in diff\n", None),
    ],
)
def test_commit_message_guard_respects_scissors_and_checks_all_other_lines(
    guard_repo: GuardRepo, message: str, blocked_line: int | None
) -> None:
    guard_repo.configure_marker()
    message_file = guard_repo.write(".git/COMMIT_EDITMSG", message)

    result = guard_repo.script("scripts/hooks/leak-guard-msg", str(message_file))

    if blocked_line is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1
        assert f"message line {blocked_line}  contains '{MARKER}'" in result.stderr


def test_hooks_are_inert_without_clone_patterns(guard_repo: GuardRepo) -> None:
    guard_repo.write("staged.txt", f"contains {MARKER}\n")
    guard_repo.git("add", "staged.txt")
    message_file = guard_repo.write(".git/COMMIT_EDITMSG", f"mentions {MARKER}\n")

    staged = guard_repo.script("scripts/hooks/leak-guard")
    message = guard_repo.script("scripts/hooks/leak-guard-msg", str(message_file))

    assert staged.returncode == 0, staged.stderr
    assert message.returncode == 0, message.stderr


SESSION = "0f9d2c44-7b1e-4a53-9c08-2f6d1e7ab390"


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ('CWD = "/Users/someone/Projects/quiet-harbour"', "quiet-harbour"),
        ("cd ~/Projects/Quiet-Harbour/web", "quiet-harbour"),
        ("see quiet-harbour.", "quiet-harbour"),
        ("it ran in Paper Boats, a folder with a space", "paper boats"),
        (f"session-browser get codex:{SESSION}", SESSION),
        ("/Users/rowan/Library", "rowan"),
        ("read on C:\\\\Users\\\\rowan", "rowan"),
        ("a worktree of it, brisk-otter-41", "brisk-otter-41"),
    ],
)
def test_a_name_only_this_machine_knows_is_refused(
    guard_repo: GuardRepo, text: str, name: str
) -> None:
    guard_repo.knows(
        (f"codex:{SESSION}", "/Users/rowan/quiet-harbour/brisk-otter-41"),
        ("pi:01", "C:\\Users\\Rowan\\Paper Boats"),
    )
    guard_repo.write("fixture file.py", f"ONE = 1\n{text}\n")
    guard_repo.git("add", "fixture file.py")
    message = guard_repo.write(".git/COMMIT_EDITMSG", f"fix: a subject\n\n{text}\n")

    staged = guard_repo.script("scripts/hooks/leak-guard")
    said = guard_repo.script("scripts/hooks/leak-guard-msg", str(message))

    assert (staged.returncode, said.returncode) == (1, 1)
    assert f"  fixture file.py:2  names '{name}'\n" in staged.stderr
    assert f"  message line 3  names '{name}'\n" in said.stderr
    assert "hooks.leakallow" in staged.stderr

    guard_repo.git("config", "--add", "hooks.leakallow", name.title())
    assert guard_repo.script("scripts/hooks/leak-guard").returncode == 0
    allowed = guard_repo.script("scripts/hooks/leak-guard-msg", str(message))
    assert allowed.returncode == 0, allowed.stderr


def test_a_new_file_named_after_a_folder_here_is_refused(guard_repo: GuardRepo) -> None:
    guard_repo.knows(("pi:01", "/Users/rowan/quiet-harbour"))
    guard_repo.write("docs/quiet-harbour/notes.txt", "nothing to see\n")
    guard_repo.git("add", "docs")

    refused = guard_repo.script("scripts/hooks/leak-guard")

    assert refused.returncode == 1
    assert "notes.txt  (filename)  names 'quiet-harbour'" in refused.stderr


def test_what_is_no_news_to_the_repository_passes(guard_repo: GuardRepo) -> None:
    """An ordinary word is often a folder too, and so is a date."""
    guard_repo.write("notes.txt", "the workshop is where it is made\n")
    guard_repo.git("add", "notes.txt")
    guard_repo.git("commit", "--quiet", "-m", "Add notes")
    guard_repo.knows(
        ("pi:01", "/Users/rowan/workshop/2027-01-04/.scratch/abc"),
        ("pi:02", "/private/tmp/kitchen"),
    )
    text = "Workshop, 2027-01-04, .scratch, abc, kitchen and the workshopping\n"
    guard_repo.write("notes.txt", text)
    guard_repo.git("add", "notes.txt")
    message = guard_repo.write(".git/COMMIT_EDITMSG", text)

    staged = guard_repo.script("scripts/hooks/leak-guard")
    said = guard_repo.script("scripts/hooks/leak-guard-msg", str(message))

    assert (staged.returncode, staged.stderr) == (0, "")
    assert (said.returncode, said.stderr) == (0, "")


def test_the_names_are_asked_for_once_an_hour(guard_repo: GuardRepo) -> None:
    guard_repo.knows(("pi:01", "/Users/rowan/quiet-harbour"))
    message = guard_repo.write(".git/COMMIT_EDITMSG", "about quiet-harbour\n")
    asked = guard_repo.root.parent / "asked"

    def refused() -> bool:
        guard = guard_repo.script("scripts/hooks/leak-guard-msg", str(message))
        return guard.returncode == 1

    assert refused()
    assert refused()
    assert asked.read_text().count("asked") == 1

    # An hour on, and the command cannot answer: the last list still stands.
    kept = guard_repo.root / ".git/leak-names"
    os.utime(kept, (0, 0))
    (guard_repo.root.parent / "sessions.txt").unlink()
    assert refused()
    assert asked.read_text().count("asked") == 2
    assert list(kept.parent.glob("leak-names*")) == [kept]


TIDY = "import os\n\nHERE = os.getcwd()\n"
UNUSED = "import os\n\nHERE = 1\n"
UNFORMATTED = "import os\n\nHERE  =  os.getcwd()\n"
UNFINISHED = "import os\n\nHERE = (\n"


@pytest.fixture
def linted_repo(guard_repo: GuardRepo) -> GuardRepo:
    """A checkout with this one's ruff in its environment, and the hooks installed."""
    ruff = Path(sys.executable).with_name("ruff")
    if not ruff.exists():
        pytest.skip("ruff is not beside the Python running the tests")
    environment = guard_repo.root / ".venv/bin"
    environment.mkdir(parents=True)
    (environment / "ruff").symlink_to(ruff)
    guard_repo.write(".git/info/exclude", ".venv\n")
    guard_repo.git("add", "scripts")
    assert guard_repo.script("scripts/install-hooks.sh").returncode == 0
    return guard_repo


@pytest.mark.parametrize(
    ("staged", "beside_it", "said"),
    [
        (UNUSED, None, "a module.py:1:8: F401"),
        (UNFORMATTED, None, "a module.py is not formatted"),
        (UNFINISHED, None, "invalid-syntax"),
        (UNFORMATTED, TIDY, "a module.py is not formatted"),
        (TIDY, None, None),
        (TIDY, UNFINISHED, None),
    ],
)
def test_a_commit_ci_would_fail_is_refused_on_what_is_staged(
    linted_repo: GuardRepo, staged: str, beside_it: str | None, said: str | None
) -> None:
    linted_repo.write("a module.py", staged)
    linted_repo.git("add", "a module.py")
    if beside_it is not None:
        linted_repo.write("a module.py", beside_it)

    done = linted_repo.git("commit", "--quiet", "-m", "Add a module", check=False)

    if said is None:
        assert (done.returncode, done.stderr) == (0, "")
    else:
        assert done.returncode == 1
        assert said in done.stderr
        assert ".venv/bin/ruff format <file>" in done.stderr


def test_a_linked_worktree_is_linted_with_the_main_checkouts_ruff(
    linted_repo: GuardRepo, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    linted_repo.git("worktree", "add", "--quiet", "-b", "side", str(other))
    (other / "module.py").write_text(UNFORMATTED)
    linted_repo.git("-C", str(other), "add", "module.py")

    refused = linted_repo.git("-C", str(other), "commit", "-m", "Add", check=False)

    assert refused.returncode == 1
    assert "module.py is not formatted" in refused.stderr


def test_a_checkout_without_ruff_is_told_and_not_stopped(guard_repo: GuardRepo) -> None:
    guard_repo.write("module.py", UNFORMATTED)
    guard_repo.git("add", "module.py")

    passed = guard_repo.script("scripts/hooks/lint-guard")

    assert passed.returncode == 0
    assert "nothing was linted" in passed.stderr


def test_installer_keeps_public_clones_on_standard_git_hooks(
    guard_repo: GuardRepo,
) -> None:
    installed = guard_repo.script("scripts/install-hooks.sh")
    checked = guard_repo.script("scripts/install-hooks.sh", "--check")

    assert installed.returncode == 0, installed.stderr
    assert checked.returncode == 0, checked.stderr
    assert guard_repo.git("config", "--get", "core.hooksPath", check=False).stdout == ""
    assert "BEGIN LEAK-GUARD" in (guard_repo.root / ".git/hooks/pre-commit").read_text()
    assert (
        "BEGIN LEAK-GUARD-MSG"
        in (guard_repo.root / ".git/hooks/commit-msg").read_text()
    )


def test_installer_follows_core_hookspath_and_preserves_other_sections(
    guard_repo: GuardRepo,
) -> None:
    """The guards must land in the directory git really runs hooks from.

    Resolving that by looking for a marker directory on disk, rather than by
    asking git, once put the guards in one directory while git ran another --
    and made --check report a hook as missing while the hook git actually ran
    carried it. core.hooksPath is the only answer that binds.
    """
    elsewhere = guard_repo.root / "hooks-elsewhere"
    elsewhere.mkdir()
    guard_repo.git("config", "core.hooksPath", str(elsewhere))
    guard_repo.configure_marker()

    # A section owned by some other tool, already in the hook the installer is
    # about to write to. It must survive, markers and body alike.
    other_begin = "# --- BEGIN OTHER TOOL ---"
    other_end = "# --- END OTHER TOOL ---"
    pre_commit = elsewhere / "pre-commit"
    pre_commit.write_text(
        f"#!/bin/sh\n{other_begin}\n: # owned by something else\n{other_end}\n"
    )
    pre_commit.chmod(0o755)

    first = guard_repo.script("scripts/install-hooks.sh")
    assert first.returncode == 0, first.stderr

    # Written to core.hooksPath, not to .git/hooks.
    assert not (guard_repo.root / ".git/hooks/commit-msg").exists()
    assert "BEGIN LEAK-GUARD-MSG" in (elsewhere / "commit-msg").read_text()

    first_pre_commit = pre_commit.read_text()
    assert other_begin in first_pre_commit
    assert "BEGIN LEAK-GUARD" in first_pre_commit
    assert first_pre_commit.index(other_end) < first_pre_commit.index(
        "BEGIN LEAK-GUARD"
    )

    # The other tool regenerates its own section; ours must not be duplicated or
    # lost when the installer runs again over the rewritten file.
    other_start = first_pre_commit.index(other_begin)
    other_stop = first_pre_commit.index("\n", first_pre_commit.index(other_end)) + 1
    pre_commit.write_text(
        first_pre_commit[:other_start]
        + f"{other_begin}\n: # regenerated by the other tool\n{other_end}\n"
        + first_pre_commit[other_stop:]
    )

    second = guard_repo.script("scripts/install-hooks.sh")
    checked = guard_repo.script("scripts/install-hooks.sh", "--check")
    assert second.returncode == 0, second.stderr
    assert checked.returncode == 0, checked.stderr

    # --check names the directory it inspected, so a disagreement is settleable.
    assert "hook path    hooks-elsewhere" in checked.stdout
    assert "other sections present and preserved" in checked.stdout

    refreshed = pre_commit.read_text()
    assert "regenerated by the other tool" in refreshed
    assert refreshed.count("BEGIN LEAK-GUARD (") == 1
    assert refreshed.count("BEGIN LINT-GUARD (") == 1

    # Both halves still fire, from the directory git is using.
    guard_repo.write("staged.txt", f"contains {MARKER}\n")
    guard_repo.git("add", "staged.txt")
    message_file = guard_repo.write(".git/COMMIT_EDITMSG", f"mentions {MARKER}\n")

    staged = guard_repo.script("hooks-elsewhere/pre-commit")
    message = guard_repo.script("hooks-elsewhere/commit-msg", str(message_file))

    assert staged.returncode == 1
    assert f"staged.txt:1  contains '{MARKER}'" in staged.stderr
    assert message.returncode == 1
    assert f"message line 1  contains '{MARKER}'" in message.stderr


def test_preflight_reports_every_history_object_under_one_failure(
    guard_repo: GuardRepo,
) -> None:
    guard_repo.configure_marker()
    guard_repo.write("archived.txt", f"contains {MARKER}\n")
    guard_repo.git("add", "archived.txt")
    guard_repo.git("commit", "--quiet", "-m", "Add archived text")
    (guard_repo.root / "archived.txt").unlink()
    guard_repo.git("add", "--update")
    guard_repo.git("commit", "--quiet", "-m", "Remove archived text")

    message_commit = guard_repo.git(
        "commit",
        "--quiet",
        "--allow-empty",
        "-m",
        "Document a clean change",
        "-m",
        f"History mentions {MARKER}",
    )
    assert message_commit.returncode == 0
    message_rev = guard_repo.git("rev-parse", "--short", "HEAD").stdout.strip()
    guard_repo.git("tag", "-a", "annotated-test", "-m", f"release {MARKER}")
    noted_rev = guard_repo.git("rev-parse", "HEAD").stdout.strip()
    noted_short = guard_repo.git("rev-parse", "--short", noted_rev).stdout.strip()
    guard_repo.git("notes", "add", "-m", f"review {MARKER}", noted_rev)
    guard_repo.git("notes", "remove", noted_rev)

    result = guard_repo.script("scripts/preflight-public.sh")

    assert result.returncode == 1
    assert "PASS  no identifiers in the working tree" in result.stdout
    assert result.stdout.count("FAIL  identifiers present in history") == 1
    assert f"archived.txt  contains '{MARKER}'" in result.stdout
    assert f"{message_rev}  (message) contains '{MARKER}'" in result.stdout
    assert f"annotated-test  (tag message) contains '{MARKER}'" in result.stdout
    assert f"{noted_short}  (note) contains '{MARKER}'" in result.stdout


def test_preflight_accepts_clean_history_and_a_lightweight_tag(
    guard_repo: GuardRepo,
) -> None:
    guard_repo.configure_marker()
    guard_repo.git("tag", "lightweight-test")

    result = guard_repo.script("scripts/preflight-public.sh")

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "PASS  no identifiers in history — blobs, messages, tag messages or notes"
        in result.stdout
    )
    assert "(tag message)" not in result.stdout


def test_preflight_refuses_to_certify_when_no_patterns_exist(
    guard_repo: GuardRepo,
) -> None:
    result = guard_repo.script("scripts/preflight-public.sh")

    assert result.returncode == 1
    assert "FAIL  no identifiers configured — nothing was checked for" in result.stdout
    assert "FAIL  history identifier check could not run either" in result.stdout


@pytest.mark.parametrize(
    ("ref_kind", "ref_name", "label", "inspect_command"),
    [
        ("branch", f"topic/{MARKER}", "branch", "git branch --points-at"),
        ("lightweight", f"light-{MARKER}", "tag", "git tag --points-at"),
        ("annotated", f"annotated-{MARKER}", "tag", "git tag --points-at"),
    ],
)
def test_preflight_refuses_local_ref_names_without_echoing_them(
    guard_repo: GuardRepo,
    ref_kind: str,
    ref_name: str,
    label: str,
    inspect_command: str,
) -> None:
    guard_repo.configure_marker()
    if ref_kind == "branch":
        guard_repo.git("branch", ref_name)
        ref = f"refs/heads/{ref_name}"
    elif ref_kind == "lightweight":
        guard_repo.git("tag", ref_name)
        ref = f"refs/tags/{ref_name}"
    else:
        guard_repo.git("tag", "-a", ref_name, "-m", "Clean release notes")
        ref = f"refs/tags/{ref_name}"
    object_id = guard_repo.git("rev-parse", "--short", ref).stdout.strip()

    result = guard_repo.script("scripts/preflight-public.sh")

    assert result.returncode == 1
    assert "FAIL  local branch or tag names contain configured identifiers" in (
        result.stdout
    )
    assert f"{object_id}  (local {label} name)" in result.stdout
    assert f"{inspect_command} {object_id}" in result.stdout
    assert ref_name not in result.stdout + result.stderr
    assert MARKER not in result.stdout + result.stderr


def test_preflight_accepts_clean_local_ref_names_and_tag_body(
    guard_repo: GuardRepo,
) -> None:
    guard_repo.configure_marker()
    guard_repo.git("branch", "topic/clean-name")
    guard_repo.git("tag", "clean-lightweight")
    guard_repo.git("tag", "-a", "clean-annotated", "-m", "Clean release notes")

    result = guard_repo.script("scripts/preflight-public.sh")

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "SKIP  local branch and tag names are clean; no --remote was given"
        in result.stdout
    )
    assert "local branch or tag names contain" not in result.stdout


def test_forbiddenref_remains_a_remote_only_topology_rule(
    guard_repo: GuardRepo, tmp_path: Path
) -> None:
    guard_repo.configure_marker()
    ref_name = "generated/preview-state"
    guard_repo.git("branch", ref_name)
    guard_repo.git("config", "--add", "hooks.forbiddenref", ref_name)

    local_only = guard_repo.script("scripts/preflight-public.sh")

    assert local_only.returncode == 0, local_only.stdout + local_only.stderr

    remote = tmp_path / "remote.git"
    guard_repo.run("git", "init", "--bare", "--quiet", str(remote), check=True)
    guard_repo.git(
        "push",
        "--quiet",
        str(remote),
        f"refs/heads/{ref_name}:refs/heads/{ref_name}",
    )

    with_remote = guard_repo.script(
        "scripts/preflight-public.sh", "--remote", str(remote)
    )

    assert with_remote.returncode == 1
    assert "FAIL  remote carries refs it should not" in with_remote.stdout
    assert f"refs/heads/{ref_name}" in with_remote.stdout
    assert f"git push {remote} --delete <ref>" in with_remote.stdout


@pytest.mark.parametrize(
    ("script", "args", "expected_code"),
    [
        ("scripts/hooks/leak-guard", (), 1),
        ("scripts/hooks/leak-guard-msg", (".git/COMMIT_EDITMSG",), 1),
        ("scripts/preflight-public.sh", (), 2),
    ],
)
def test_every_guard_refuses_when_the_pattern_loader_is_unavailable(
    guard_repo: GuardRepo,
    script: str,
    args: tuple[str, ...],
    expected_code: int,
) -> None:
    guard_repo.configure_marker()
    guard_repo.write(".git/COMMIT_EDITMSG", "Clean message\n")
    (guard_repo.root / "scripts/hooks/leak-patterns.sh").unlink()

    result = guard_repo.script(script, *args)

    assert result.returncode == expected_code
    assert "cannot read" in result.stderr
    if script == "scripts/preflight-public.sh":
        assert result.stdout == ""
