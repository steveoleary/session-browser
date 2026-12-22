"""Deleting a session from its provider's store, and the TUI path to it."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from session_browser import compressed, deletion, live, paths
from session_browser.deletion import DeleteFailed, DeleteRefused
from session_browser.discovery import Session, scan_claude

CODEX_ID = "01a13ec3-2559-7c02-bf0a-4c0ad05c0177"


@pytest.fixture
def home(tmp_path):
    with patch("session_browser.discovery.Path.home", return_value=tmp_path):
        yield tmp_path


def _claude_session(home: Path, sid: str = "abc-123") -> Session:
    """A top-level Claude session with everything a real interactive one
    leaves behind: subagents and tool output beside the transcript, plus
    session-env and file-history under ~/.claude."""
    project = home / ".claude" / "projects" / "-Users-test"
    project.mkdir(parents=True, exist_ok=True)
    line = {
        "type": "user",
        "message": {"role": "user", "content": "Fix the login page"},
        "cwd": "/Users/test/project",
        "timestamp": "2026-04-14T10:00:00Z",
    }
    (project / f"{sid}.jsonl").write_text(json.dumps(line) + "\n")
    agents = project / sid / "subagents"
    agents.mkdir(parents=True)
    (agents / "agent-a1.jsonl").write_text(json.dumps(line) + "\n")
    (agents / "agent-a1.meta.json").write_text('{"agentType": "Explore"}')
    (project / sid / "tool-results").mkdir()
    (home / ".claude" / "session-env" / sid).mkdir(parents=True)
    (home / ".claude" / "file-history" / sid).mkdir(parents=True)
    (home / ".claude" / "file-history" / sid / "x@v1").write_text("old")
    return next(s for s in scan_claude() if s.id == sid)


class TestClaudeDelete:
    def test_removes_every_per_session_trace_and_nothing_shared(self, home):
        session = _claude_session(home)
        other = _claude_session(home, "keep-me")
        history = home / ".claude" / "history.jsonl"
        history.write_text(json.dumps({"sessionId": session.id}) + "\n")

        plan = deletion.plan_delete(session, scan_claude())
        assert plan.subagents == 1
        # Transcript last, so a failure part-way leaves the session listed.
        assert plan.paths[-1] == Path(session.content_path)
        deletion.delete_session(plan)

        claude = home / ".claude"
        project = Path(session.content_path).parent
        assert not (project / f"{session.id}.jsonl").exists()
        assert not (project / session.id).exists()
        assert not (claude / "session-env" / session.id).exists()
        assert not (claude / "file-history" / session.id).exists()
        # Shared state another running claude appends to is not ours to edit.
        assert history.read_text().strip()
        assert Path(other.content_path).exists()
        assert (project / other.id / "subagents").is_dir()
        assert [s.id for s in scan_claude() if not s.subagent_kind] == ["keep-me"]

    def test_a_session_with_no_auxiliary_state_is_just_its_transcript(self, home):
        project = home / ".claude" / "projects" / "-Users-test"
        project.mkdir(parents=True)
        (project / "bare.jsonl").write_text(
            json.dumps({"type": "user", "message": {"content": "hi"}}) + "\n"
        )
        session = next(iter(scan_claude()))

        plan = deletion.plan_delete(session, [session])

        assert plan.paths == (project / "bare.jsonl",)
        assert plan.subagents == 0

    def test_what_lies_too_deep_for_windows_goes_too(self, home):
        """Windows stops at 260 characters by default and Claude Code does not."""
        session = _claude_session(home)
        beside = Path(session.content_path).with_suffix("")
        deep = beside / "subagents" / ("burrow-" * 20) / ("wombat-" * 20)
        there = Path(paths.verbatim(str(deep)))
        there.mkdir(parents=True)
        (there / "agent-b2.jsonl").write_text("{}\n")
        deletion.delete_session(deletion.plan_delete(session, []))
        assert not beside.exists()
        assert not Path(session.content_path).exists()

    def test_a_subagent_is_refused(self, home):
        _claude_session(home)
        child = next(s for s in scan_claude() if s.subagent_kind)
        with pytest.raises(DeleteRefused, match="subagent"):
            deletion.plan_delete(child, [])

    def test_a_running_session_is_refused(self, home):
        session = _claude_session(home)
        markers = home / ".claude" / "sessions"
        markers.mkdir()
        (markers / f"{os.getpid()}.json").write_text(
            json.dumps({"pid": os.getpid(), "sessionId": session.id})
        )
        with pytest.raises(DeleteRefused, match="still running"):
            deletion.plan_delete(session, [])

    def test_a_marker_left_by_a_dead_process_does_not_block(self, home):
        session = _claude_session(home)
        dead = subprocess.Popen([sys.executable, "-c", ""])
        dead.wait()
        markers = home / ".claude" / "sessions"
        markers.mkdir()
        (markers / f"{dead.pid}.json").write_text(
            json.dumps({"pid": dead.pid, "sessionId": session.id})
        )
        assert deletion.plan_delete(session, []).paths

    def test_a_transcript_outside_the_projects_tree_is_refused(self, home):
        stray = Session(
            id="abc", provider="claude", content_path=str(home / "elsewhere/abc.jsonl")
        )
        with pytest.raises(DeleteRefused, match="Unexpected transcript location"):
            deletion.plan_delete(stray, [])


def _fake_cli(bindir: Path, name: str, body: str) -> None:
    """A command *name* in *bindir* that runs *body*, which is Python: a
    script on macOS and Linux, and on Windows the kind of ``.cmd`` npm makes."""
    bindir.mkdir()
    if sys.platform == "win32":
        (bindir / f"{name}.py").write_text(body)
        (bindir / f"{name}.cmd").write_text(
            f'@"{sys.executable}" "%~dp0{name}.py" %*\n'
        )
        return
    script = bindir / name
    script.write_text(f"#!{sys.executable}\n{body}")
    script.chmod(0o755)


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    """A ``codex`` on PATH that records its argv and does what the real one
    was measured to do to the rollout file, steered by environment."""
    bindir = tmp_path / "bin"
    log = tmp_path / "codex-argv"
    _fake_cli(
        bindir,
        "codex",
        "import os, sys\n"
        f"print(*sys.argv[1:], file=open({str(log)!r}, 'a'))\n"
        "if (free := os.environ.get('FAKE_CODEX_HANG')):\n"
        "    import time\n"
        "    end = time.monotonic() + 30\n"
        "    while not os.path.exists(free) and time.monotonic() < end:\n"
        "        time.sleep(0.05)\n"
        "    sys.exit()\n"
        "if os.environ.get('FAKE_CODEX_FAIL'):\n"
        "    sys.exit('no such thread')\n"
        "if not os.environ.get('FAKE_CODEX_KEEP'):\n"
        "    os.unlink(os.environ['FAKE_CODEX_ROLLOUT'])\n"
        "print('Deleted session ' + sys.argv[3] + '.')\n",
    )
    monkeypatch.setenv("PATH", str(bindir))
    rollout = tmp_path / "rollout.jsonl"
    rollout.write_text("{}\n")
    monkeypatch.setenv("FAKE_CODEX_ROLLOUT", str(rollout))
    session = Session(id=CODEX_ID, provider="codex", content_path=str(rollout))
    return session, log


class TestCodexDelete:
    def test_hands_the_whole_job_to_codex_delete(self, fake_codex):
        session, log = fake_codex
        plan = deletion.plan_delete(session, [session])

        assert plan.paths == ()
        message = deletion.delete_session(plan)

        assert log.read_text().split() == ["delete", "--force", CODEX_ID]
        assert not Path(session.content_path).exists()
        assert CODEX_ID in message

    def test_a_failed_codex_delete_says_why(self, fake_codex, monkeypatch):
        session, _log = fake_codex
        monkeypatch.setenv("FAKE_CODEX_FAIL", "1")
        with pytest.raises(DeleteFailed, match="exited 1: no such thread"):
            deletion.delete_session(deletion.plan_delete(session, []))

    def test_one_that_hangs_is_given_up_on(self, fake_codex, tmp_path, monkeypatch):
        """On Windows npm's .cmd is stopped and the program behind it is not:
        it still runs here when the delete has been reported as failed."""
        session, _log = fake_codex
        free = tmp_path / "free"
        monkeypatch.setenv("FAKE_CODEX_HANG", str(free))
        monkeypatch.setattr(deletion, "_DELETE_SECONDS", 0.5)
        began = time.monotonic()
        try:
            with pytest.raises(DeleteFailed, match=r"codex delete had not .* 0\.5 sec"):
                deletion.delete_session(deletion.plan_delete(session, []))
            assert time.monotonic() - began < 20
        finally:
            free.touch()

    def test_success_with_the_rollout_still_on_disk_is_a_failure(
        self, fake_codex, monkeypatch
    ):
        session, _log = fake_codex
        monkeypatch.setenv("FAKE_CODEX_KEEP", "1")
        with pytest.raises(DeleteFailed, match="remains"):
            deletion.delete_session(deletion.plan_delete(session, []))

    def test_a_compressed_rollout_takes_its_decompressed_copy_with_it(
        self, fake_codex, tmp_path, monkeypatch
    ):
        session, _log = fake_codex
        rollout = tmp_path / "rollout.jsonl.zst"
        rollout.write_bytes(compressed.zstd.compress(b"{}\n"))
        monkeypatch.setenv("FAKE_CODEX_ROLLOUT", str(rollout))
        session.content_path = str(rollout)
        copy = compressed.readable(rollout)

        deletion.delete_session(deletion.plan_delete(session, []))

        assert not rollout.exists()
        assert not copy.exists()

    def test_a_rewound_thread_is_every_one_of_its_files(self, fake_codex, tmp_path):
        # codex delete removes all of a rewound thread's rollouts; one left
        # behind would come back as a session on the next discovery.
        session, _log = fake_codex
        earlier = tmp_path / "rollout-earlier.jsonl"
        earlier.write_text("{}\n")
        session.segments = (str(earlier),)
        plan = deletion.plan_delete(session, [])
        assert [r.value for r in plan.removes if r.label == "rollout"] == [
            str(earlier),
            session.content_path,
        ]
        # The fake removes only the newest file, so the earlier one remains.
        with pytest.raises(DeleteFailed, match=r"rollout-earlier\.jsonl remains"):
            deletion.delete_session(plan)

    def test_no_codex_on_path_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))
        session = Session(id=CODEX_ID, provider="codex")
        with pytest.raises(DeleteRefused, match="codex CLI"):
            deletion.plan_delete(session, [])

    def test_an_id_that_is_not_a_uuid_is_never_passed_as_a_name(self, fake_codex):
        _session, log = fake_codex
        with pytest.raises(DeleteRefused, match="Not a Codex thread id"):
            deletion.plan_delete(Session(id="my-thread", provider="codex"), [])
        assert not log.exists()

    def test_counts_spawned_subagents_at_every_depth(self, fake_codex):
        session, _log = fake_codex
        child = Session(id="c1", provider="codex", parent_id=CODEX_ID)
        grandchild = Session(id="c2", provider="codex", parent_id="c1")
        unrelated = Session(id="c3", provider="codex", parent_id="other")
        plan = deletion.plan_delete(session, [session, child, grandchild, unrelated])
        assert plan.subagents == 2

    def test_a_spawned_subagent_is_refused(self, fake_codex):
        child = Session(id=CODEX_ID, provider="codex", parent_id="p")
        with pytest.raises(DeleteRefused, match="subagent"):
            deletion.plan_delete(child, [])


OPENCODE_ID = "ses_e6912efd2ffe3UsWZKvr7Xx1Km"


GROK_ID = "01a1d169-6a61-7cc1-b039-9190e4a53e3f"


@pytest.fixture
def fake_grok(home, monkeypatch):
    """A ``grok`` on PATH that records its argv and, like grok 1.0.92's
    ``sessions delete``, removes the session's directory."""
    bindir = home / "bin"
    log = home / "grok-argv"
    folder = home / ".grok" / "sessions" / "%2FUsers%2Ftest%2Fproj" / GROK_ID
    folder.mkdir(parents=True)
    (folder / "updates.jsonl").write_text("{}\n")
    neighbour = folder.with_name("01a1d169-0000-7000-8000-000000000001")
    neighbour.mkdir()
    _fake_cli(
        bindir,
        "grok",
        "import os, shutil, sys\n"
        f"print(*sys.argv[1:], file=open({str(log)!r}, 'a'))\n"
        "if os.environ.get('FAKE_GROK_FAIL'):\n"
        "    sys.exit('no such session')\n"
        "if not os.environ.get('FAKE_GROK_KEEP'):\n"
        f"    shutil.rmtree({str(folder)!r})\n"
        "print('Deleted session ' + sys.argv[3])\n",
    )
    monkeypatch.setenv("PATH", str(bindir))
    session = Session(
        id=GROK_ID, provider="grok", content_path=str(folder / "updates.jsonl")
    )
    return session, log, neighbour


class TestGrokDelete:
    def test_hands_the_whole_job_to_grok_sessions_delete(self, fake_grok):
        session, log, neighbour = fake_grok
        plan = deletion.plan_delete(session, [session])
        assert plan.paths == ()
        assert [r.label for r in plan.removes] == ["session dir", "index"]

        message = deletion.delete_session(plan)

        assert log.read_text().split() == ["sessions", "delete", GROK_ID]
        assert not Path(session.content_path).parent.exists()
        assert neighbour.exists()
        assert GROK_ID in message

    def test_a_failed_grok_delete_says_why(self, fake_grok, monkeypatch):
        session, _log, _ = fake_grok
        monkeypatch.setenv("FAKE_GROK_FAIL", "1")
        with pytest.raises(DeleteFailed, match="exited 1: no such session"):
            deletion.delete_session(deletion.plan_delete(session, []))

    def test_success_with_the_directory_still_there_is_a_failure(
        self, fake_grok, monkeypatch
    ):
        session, _log, _ = fake_grok
        monkeypatch.setenv("FAKE_GROK_KEEP", "1")
        with pytest.raises(DeleteFailed, match="remains"):
            deletion.delete_session(deletion.plan_delete(session, []))

    def test_a_session_outside_grok_s_tree_is_refused(self, fake_grok, tmp_path):
        stray = Session(
            id=GROK_ID,
            provider="grok",
            content_path=str(tmp_path / "elsewhere" / GROK_ID / "updates.jsonl"),
        )
        with pytest.raises(DeleteRefused, match="Unexpected session location"):
            deletion.plan_delete(stray, [])

    def test_a_live_grok_session_is_refused(self, fake_grok):
        session, _log, _ = fake_grok
        registry = Path(session.content_path).parents[3] / "active_sessions.json"
        registry.write_text(json.dumps([{"session_id": GROK_ID, "pid": os.getpid()}]))
        with pytest.raises(DeleteRefused, match="still running"):
            deletion.plan_delete(session, [])


@pytest.fixture
def fake_opencode(tmp_path, monkeypatch):
    """An ``opencode`` on PATH that records its argv and does what the real
    2.x one was measured to do -- remove the session row and its children --
    steered by environment, over a v2 database in a fake home."""
    from session_browser.test_transcript import make_opencode_v2_db

    db = make_opencode_v2_db(
        tmp_path,
        {
            OPENCODE_ID: {"messages": [("user", {"text": "hello"})]},
            "ses_child": {"parent_id": OPENCODE_ID},
            "ses_keep": {},
        },
    )
    bindir = tmp_path / "bin"
    log = tmp_path / "opencode-argv"
    _fake_cli(
        bindir,
        "opencode",
        "import os, sqlite3, sys\n"
        f"open({str(log)!r}, 'a').write(' '.join(sys.argv[1:]))\n"
        "if os.environ.get('FAKE_OPENCODE_FAIL'):\n"
        "    print('Session not found: ' + sys.argv[3], file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "if not os.environ.get('FAKE_OPENCODE_KEEP'):\n"
        f"    c = sqlite3.connect({str(db)!r})\n"
        "    c.execute('DELETE FROM session_v2 WHERE id = ? OR parent_id = ?',\n"
        "              (sys.argv[3], sys.argv[3]))\n"
        "    c.commit()\n"
        "print('Session ' + sys.argv[3] + ' deleted')\n",
    )
    monkeypatch.setenv("PATH", str(bindir))
    with patch("session_browser.discovery.Path.home", return_value=tmp_path):
        yield Session(id=OPENCODE_ID, provider="opencode"), log, db


class TestOpencodeDelete:
    def test_hands_the_whole_job_to_opencode_session_delete(self, fake_opencode):
        session, log, db = fake_opencode
        child = Session(id="ses_child", provider="opencode", parent_id=OPENCODE_ID)
        plan = deletion.plan_delete(session, [session, child])

        assert (plan.paths, plan.subagents) == ((), 1)
        assert plan.command[1:] == ("session", "delete", OPENCODE_ID)
        message = deletion.delete_session(plan)

        assert log.read_text() == f"session delete {OPENCODE_ID}"
        assert OPENCODE_ID in message
        left = sqlite3.connect(db).execute("SELECT id FROM session_v2").fetchall()
        assert left == [("ses_keep",)]

    def test_a_failed_delete_says_why(self, fake_opencode, monkeypatch):
        session, _log, _db = fake_opencode
        monkeypatch.setenv("FAKE_OPENCODE_FAIL", "1")
        with pytest.raises(DeleteFailed, match="opencode session exited 1: Session"):
            deletion.delete_session(deletion.plan_delete(session, []))

    def test_success_with_the_session_still_there_is_a_failure(
        self, fake_opencode, monkeypatch
    ):
        session, _log, _db = fake_opencode
        monkeypatch.setenv("FAKE_OPENCODE_KEEP", "1")
        with pytest.raises(DeleteFailed, match="still there"):
            deletion.delete_session(deletion.plan_delete(session, []))

    def test_an_id_that_is_not_a_session_id_never_reaches_argv(self, fake_opencode):
        _session, log, _db = fake_opencode
        for bad in ("--help", "ses_../x", "not-a-session"):
            with pytest.raises(DeleteRefused, match="Not an OpenCode session id"):
                deletion.plan_delete(Session(id=bad, provider="opencode"), [])
        assert not log.exists()

    def test_a_session_opencode_does_not_hold_is_refused(self, fake_opencode):
        with pytest.raises(DeleteRefused, match="no session ses_gone"):
            deletion.plan_delete(Session(id="ses_gone", provider="opencode"), [])

    def test_a_1x_database_is_refused(self, fake_opencode):
        session, log, db = fake_opencode
        db.unlink()
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE session (id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO session VALUES (?)", (OPENCODE_ID,))
        conn.commit()
        conn.close()
        with pytest.raises(DeleteRefused, match=r"predates 2\.x"):
            deletion.plan_delete(session, [])
        assert not log.exists()

    def test_no_opencode_on_path_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))
        session = Session(id=OPENCODE_ID, provider="opencode")
        with pytest.raises(DeleteRefused, match="opencode CLI"):
            deletion.plan_delete(session, [])


PI_ID = "01a196f8-a776-76f7-9f00-4a7342c8d2cb"


def _pi_session(home: Path, sid: str = PI_ID) -> Session:
    from session_browser.discovery import scan_pi

    project = home / ".pi" / "agent" / "sessions" / "--Users-test-project--"
    project.mkdir(parents=True, exist_ok=True)
    lines = [
        {
            "type": "session",
            "id": sid,
            "cwd": "/Users/test/project",
            "timestamp": "2026-11-01T11:57:20.630Z",
        },
        {"type": "message", "message": {"role": "user", "content": "hello"}},
    ]
    (project / f"2026-11-01T11-57-20-630Z_{sid}.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines) + "\n"
    )
    return next(s for s in scan_pi() if s.id == sid)


class TestPiDelete:
    @pytest.fixture(autouse=True)
    def _nothing_running(self, monkeypatch):
        monkeypatch.setattr(deletion, "_pi_running_in", lambda cwd: False)

    def test_removes_the_transcript_and_extension_state_named_for_it(self, home):
        session = _pi_session(home)
        other = _pi_session(home, "01a196f8-f2f9-742d-8b88-c8635725ebb4")
        ext = home / ".pi" / "agent" / "pi-blackhole"
        ext.mkdir(parents=True)
        mine = [ext / f"{PI_ID}-pending.json", ext / f"{PI_ID}-pending.stale.json"]
        theirs = ext / f"{other.id}-pending.json"
        shared = ext / "pi-blackhole-config.json"
        for f in (*mine, theirs, shared):
            f.write_text("{}")

        plan = deletion.plan_delete(session, [session, other])

        assert plan.paths[-1] == Path(session.content_path)  # transcript last
        assert sorted(plan.paths[:-1]) == sorted(mine)
        assert [r.label for r in plan.removes] == [
            "transcript",
            "extension",
            "extension",
        ]
        deletion.delete_session(plan)
        assert not Path(session.content_path).exists()
        assert not any(f.exists() for f in mine)
        assert Path(other.content_path).exists()
        assert theirs.exists() and shared.exists()

    def test_a_running_pi_in_its_directory_refuses(self, home, monkeypatch):
        session = _pi_session(home)
        seen = []
        monkeypatch.setattr(
            deletion, "_pi_running_in", lambda cwd: seen.append(cwd) or True
        )
        with pytest.raises(DeleteRefused, match="pi is running"):
            deletion.plan_delete(session, [])
        assert seen == ["/Users/test/project"]

    def test_one_opened_while_the_question_was_up_is_kept(self, home, monkeypatch):
        session = _pi_session(home)
        plan = deletion.plan_delete(session, [session])
        monkeypatch.setattr(deletion, "_pi_running_in", lambda cwd: True)
        with pytest.raises(DeleteRefused, match="pi is running"):
            deletion.delete_session(plan)
        assert Path(session.content_path).exists()

    def test_a_transcript_outside_the_sessions_tree_is_refused(self, home):
        stray = Session(
            id=PI_ID,
            provider="pi",
            content_path=str(home / "elsewhere" / f"x_{PI_ID}.jsonl"),
        )
        with pytest.raises(DeleteRefused, match="Unexpected transcript location"):
            deletion.plan_delete(stray, [])

    def test_an_id_that_is_not_a_uuid_is_refused(self, home):
        """The extension sweep matches names by the id's prefix, so an id
        that could be a prefix of something else never gets that far."""
        with pytest.raises(DeleteRefused, match="Not a Pi session id"):
            deletion.plan_delete(Session(id="01", provider="pi"), [])


def test_a_pi_in_the_folder_or_nobody_knows_where_may_have_the_session(
    monkeypatch, tmp_path
):
    running = [live.AgentProcess(8, "pi", ("node", "pi"))]
    running.append(live.AgentProcess(12, "opencode", ("opencode",)))
    here = live._realpath(str(tmp_path))
    places = {8: (here, 0.0), 12: (here + "-other", 0.0)}
    monkeypatch.setattr(live, "agent_processes", lambda: running)
    monkeypatch.setattr(
        live,
        "_process_places",
        lambda pids: {p: places[p] for p in pids if p in places},
    )
    # By the place itself, however its path is written.
    assert deletion._pi_running_in(str(tmp_path / "a" / ".."))
    assert not deletion._pi_running_in(str(tmp_path) + "-other")
    places[8] = None  # it is running, and does not say where
    assert deletion._pi_running_in(str(tmp_path) + "-other")
    del places[8]  # it has ended
    assert not deletion._pi_running_in(str(tmp_path))


# ---------------------------------------------------------------------------
# TUI
# ---------------------------------------------------------------------------

try:
    from session_browser.app import ConfirmDelete, SessionBrowser

    _HAS_TEXTUAL = True
except ImportError:
    _HAS_TEXTUAL = False


@pytest.mark.skipif(not _HAS_TEXTUAL, reason="textual not installed")
@pytest.mark.asyncio
class TestDeleteKey:
    async def _open_confirm(self, app, pilot):
        await app.workers.wait_for_complete()
        await pilot.pause()
        app.query_one("#session-table").focus()
        await pilot.pause()
        await pilot.press("D")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmDelete)

    async def test_any_key_but_y_cancels_and_deletes_nothing(self, home):
        session = _claude_session(home)
        app = SessionBrowser()
        async with app.run_test() as pilot:
            await self._open_confirm(app, pilot)
            await pilot.press("enter")
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmDelete)
        assert Path(session.content_path).exists()

    async def test_y_deletes_and_the_list_no_longer_has_it(self, home):
        session = _claude_session(home)
        app = SessionBrowser()
        async with app.run_test() as pilot:
            await self._open_confirm(app, pilot)
            await pilot.press("y")
            await app.workers.wait_for_complete()
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert not Path(session.content_path).exists()
            assert app._discovered == []
            # The confirmation outlives the reload the delete triggers.
            assert "Deleted claude session abc-123" in str(app._status.render())

    async def test_a_refusal_is_reported_without_a_prompt(self, home):
        _claude_session(home)
        markers = home / ".claude" / "sessions"
        markers.mkdir()
        (markers / "1.json").write_text(
            json.dumps({"pid": os.getpid(), "sessionId": "abc-123"})
        )
        app = SessionBrowser()
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            app.query_one("#session-table").focus()
            await pilot.press("D")
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmDelete)
            assert "still running" in str(app._status.render())


@pytest.mark.skipif(not _HAS_TEXTUAL, reason="textual not installed")
def test_the_confirmation_names_each_folder_once_and_never_wraps_a_name(home):
    """A wall of wrapped absolute paths was the complaint: the long part of
    every path is its folder, so each folder is written once and the entries
    under it carry only their names, which then fit on a line."""
    import io

    from rich.console import Console

    session = _claude_session(home, "3f2a8c1e-9b7d-4e2f-a1c3-5d6e7f8a9b0c")
    plan = deletion.plan_delete(session, scan_claude())
    out = io.StringIO()
    # The modal is 100 wide less border and padding; 94 is what is left.
    Console(file=out, width=94).print(ConfirmDelete(plan)._removals())
    lines = [ln.replace(os.sep, "/") for ln in out.getvalue().splitlines()]

    project = "~/.claude/projects/-Users-test/"
    assert [ln for ln in lines if not ln.startswith(" ")] == [
        project,
        "~/.claude/session-env/",
        "~/.claude/file-history/",
        "and its 1 subagent, which goes with it",
    ]
    entries = [ln.split() for ln in lines if ln.startswith("  ")]
    assert [e[:2] for e in entries] == [
        ["transcript", f"{session.id}.jsonl"],
        ["session", "dir"],
        ["state", session.id],
        ["state", session.id],
    ]
    assert entries[1][2:] == [session.id, "subagents,", "tool", "output"]
