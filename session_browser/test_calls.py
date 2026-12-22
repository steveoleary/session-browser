"""``calls`` by command and by session. ``calls PATTERN`` is in test_cli.py."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from session_browser.cli import run_cli
from session_browser.discovery import Session


def _jsonl(path, records) -> str:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return str(path)


def _claude(path, calls) -> str:
    """A Claude transcript of (tool, input, output, failed)."""
    records = [{"type": "user", "message": {"content": "use frob"}}]
    for i, (tool, given, output, failed) in enumerate(calls):
        use = {"type": "tool_use", "id": f"toolu_{i}", "name": tool, "input": given}
        result = {
            "type": "tool_result",
            "tool_use_id": f"toolu_{i}",
            "content": output,
            "is_error": failed,
        }
        records += [
            {"type": "assistant", "message": {"content": [use]}},
            {"type": "user", "message": {"content": [result]}},
        ]
    return _jsonl(path, records)


def _exec(call_id, javascript) -> dict:
    return {
        "type": "response_item",
        "payload": {
            "type": "custom_tool_call",
            "name": "exec",
            "call_id": call_id,
            "input": javascript,
        },
    }


def _completed(call_id) -> dict:
    return {
        "type": "response_item",
        "payload": {
            "type": "custom_tool_call_output",
            "call_id": call_id,
            "output": "Script completed",
        },
    }


def _failed(script, code, output) -> dict:
    return {
        "type": "event_msg",
        "payload": {
            "type": "item_completed",
            "item": {
                "type": "CommandExecution",
                "command": ["/bin/zsh", "-lc", script],
                "status": "failed",
                "exit_code": code,
                "aggregated_output": output,
            },
        },
    }


def _bash(command, output="done", failed=False):
    return ("Bash", {"command": command}, output, failed)


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    claude = _claude(
        tmp_path / "a.jsonl",
        [
            _bash("cd /p && frob list --all | head; echo frob"),
            _bash(
                "frobnicate; rg frob notes.md; cat > frob.sh <<'EOF'\nfrob list\nEOF"
            ),
            _bash("~/bin/frob add 'frob list'\nFROB list; timeout 9 frob", "no", True),
            ("Read", {"file_path": "/p/frob"}, "text", False),
            _bash("git -C /p log -3; git --no-pager log; git status"),
        ],
    )
    codex = _jsonl(
        tmp_path / "b.jsonl",
        [
            _exec(
                "c1",
                "const cmds = ['frob list', 'frob add x; ls', 'frob list'];\n"
                "await Promise.all(cmds.map(cmd => tools.exec_command({cmd})))",
            ),
            _failed("frob add x; ls", 3, "no such x"),
            _completed("c1"),
            _exec("c2", "await tools.exec_command({cmd: `frob show ${id} --all`})"),
            _failed("cd /p; frob show 7 --all", 4, "no such id"),
            _completed("c2"),
        ],
    )
    sessions = [
        Session(
            id=name,
            provider=provider,
            cwd="/p",
            updated_at=f"2026-06-05T10:00:0{9 - n}+00:00",
            content_path=path,
        )
        for n, (name, provider, path) in enumerate(
            [("ses_claude", "claude", claude), ("ses_codex", "codex", codex)]
        )
    ]
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sessions)

    def run(*argv, code=0):
        assert run_cli(["calls", *argv]) == code
        captured = capsys.readouterr()
        if code:
            return json.loads(captured.err)["error"]
        return captured.out if "text" in argv else json.loads(captured.out)

    return run


def commands(payload, provider="") -> list[str]:
    return [c["command"] for c in payload["calls"] if c["id"].startswith(provider)]


class TestCommand:
    def test_one_record_per_command_that_ran_it(self, cli):
        payload = cli("--command", "frob")
        assert commands(payload) == [
            "frob list --all",
            "~/bin/frob add 'frob list'",
            "timeout 9 frob",
            "frob list",
            "frob add x",
            "frob list",
            "frob show ${id} --all",
        ]
        assert payload["command"] == "frob"
        assert payload["pattern"] is None
        first, second, third = payload["calls"][:3]
        assert first["input"].startswith('Bash({"command": "cd /p && frob list')
        assert first["result"] == "done"
        assert second["entry_index"] == third["entry_index"]

    def test_case_and_the_whole_name_count(self, cli):
        assert commands(cli("--command", "FROB")) == ["FROB list"]
        assert commands(cli("--command", "fro")) == []

    def test_the_words_after_it_can_be_named_too(self, cli):
        assert commands(cli("--command", "/opt/bin/frob list")) == [
            "frob list --all",
            "frob list",
            "frob list",
        ]
        assert len(commands(cli("--command", "git log"))) == 2

    def test_a_wrapper_can_be_asked_for(self, cli):
        for name in ("timeout", "timeout 9", "timeout frob", "timeout 9 frob"):
            assert commands(cli("--command", name)) == ["timeout 9 frob"]

    def test_pattern_narrows_by_the_commands_own_text(self, cli):
        # "head" is in the call that ran frob, and not in the frob command.
        assert commands(cli("head", "--command", "frob")) == []
        assert commands(cli("LIST", "--command", "frob", "--tool", "bash")) == [
            "frob list --all",
            "~/bin/frob add 'frob list'",
        ]

    def test_a_codex_script_that_failed_fails_alone(self, cli):
        batch = cli("--command", "frob", "--tool", "exec")["calls"]
        assert [(c["is_error"], c["exit_code"], c["result"]) for c in batch] == [
            (False, None, "Script completed"),
            (True, 3, "frob add x; ls [exit 3]\nno such x"),
            (False, None, "Script completed"),
            (True, 4, "cd /p; frob show 7 --all [exit 4]\nno such id"),
        ]
        assert batch[1]["result_index"] == batch[0]["entry_index"] + 1

    def test_errors_keeps_the_commands_that_failed(self, cli):
        assert commands(cli("--command", "frob", "--errors")) == [
            "~/bin/frob add 'frob list'",
            "timeout 9 frob",
            "frob add x",
            "frob show ${id} --all",
        ]

    def test_count_by_counts_commands_by_their_next_word(self, cli):
        assert cli("--command", "frob", "--count-by")["counts"] == [
            {"word": "list", "count": 3},
            {"word": "add", "count": 2},
            {"word": "(none)", "count": 1},
            {"word": "show", "count": 1},
        ]
        assert cli("--command", "git", "--count-by")["counts"] == [
            {"word": "log", "count": 2},
            {"word": "status", "count": 1},
        ]

    def test_text_shows_the_command(self, cli):
        out = cli("--command", "frob", "--limit", "1", "--format", "text")
        # The first column is the timestamp, which this transcript lacks.
        assert out == "\tclaude:ses_claude\t1\tBash\tfrob list --all\n  -> done\n"

    def test_clip_and_limit(self, cli):
        payload = cli("--command", "frob", "--clip", "9", "--limit", "2")
        assert len(payload["calls"]) == 2
        assert payload["calls"][0]["command"].startswith("frob list…")
        assert "kept 2 of 7 commands" in " ".join(payload["warnings"])
        assert cli("frob", "--limit", "-1", code=1)["code"] == "invalid_filter"

    def test_a_table_cut_short_says_so(self, cli, capsys):
        for asked in (["--command", "frob"], ["frob"]):
            whole = cli(*asked, "--count-by")
            assert whole["warnings"] == []
            total = len(whole["counts"])
            payload = cli(*asked, "--count-by", "--limit", "1")
            assert payload["counts"] == whole["counts"][:1]
            (warning,) = payload["warnings"]
            assert f"kept 1 of {total} words" in warning
        assert (
            run_cli(["calls", "frob", "--count-by", "--limit=1", "--format=text"]) == 0
        )
        assert "kept 1 of" in capsys.readouterr().err

    def test_clip_leaves_the_counted_words_whole(self, cli):
        # Clipped first, words of one length that start alike became one row.
        clipped = cli("--command", "git", "--count-by", "--clip", "1")
        assert clipped["counts"] == cli("--command", "git", "--count-by")["counts"]

    @pytest.mark.parametrize("pattern", ["*", "`", "**"])
    def test_a_pattern_of_dropped_characters_matches_nothing(self, cli, pattern):
        """The matcher drops them from both sides, as it reads Markdown."""
        assert cli(pattern)["calls"] == []
        assert cli(pattern, "--command", "frob")["calls"] == []
        # Beside others they are only dropped.
        assert len(cli(f"{pattern}add", "--command", "frob")["calls"]) == 2

    @pytest.mark.parametrize("name", ["", "  ", "/", "''"])
    def test_a_name_is_needed(self, cli, name):
        assert cli("--command", name, code=1)["code"] == "invalid_query"

    def test_no_other_command_pays_for_the_splitter(self):
        code = (
            "import sys, session_browser.cli\n"
            "sys.exit('session_browser.shell_commands' in sys.modules)"
        )
        assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0

    def test_sessions_come_newest_first_unless_asked_otherwise(self, cli):
        def order(*argv):
            calls = cli("--command", "frob list", *argv)["calls"]
            return list(dict.fromkeys(c["id"] for c in calls))

        assert order() == ["claude:ses_claude", "codex:ses_codex"]
        assert order("--sort", "oldest") == ["codex:ses_codex", "claude:ses_claude"]

    def test_an_option_can_come_before_the_pattern(self, cli):
        payload = cli("--tool", "Read", "frob", "--errors")
        assert payload["pattern"] == "frob"
        assert "command" not in payload


class TestCodexFailures:
    """Which of the scripts Codex ran a failure belongs to. The entry that
    records one names its text, and neither the call nor the batch."""

    @pytest.fixture
    def failed(self, tmp_path, monkeypatch, capsys):
        def run(*steps):
            """Each step is a call's scripts, as JavaScript, or a failure's
            (script, exit code). Returns (which call, command, exit code)
            for each command marked failed."""
            records = []
            for n, step in enumerate(steps):
                if isinstance(step, tuple):
                    records.append(_failed(*step, "boom"))
                    continue
                runs = (f"await tools.exec_command({{cmd: {js}}});" for js in step)
                records += [_exec(f"c{n}", " ".join(runs)), _completed(f"c{n}")]
            path = _jsonl(tmp_path / "c.jsonl", records)
            session = Session(id="ses_c", provider="codex", content_path=path)
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: [session]
            )
            assert run_cli(["calls", "--command", "frob"]) == 0
            calls = json.loads(capsys.readouterr().out)["calls"]
            order = sorted({c["entry_index"] for c in calls})
            return [
                (order.index(c["entry_index"]), c["command"], c["exit_code"])
                for c in calls
                if c["is_error"]
            ]

        return run

    def test_the_call_it_follows_comes_before_an_older_one_of_the_same_text(
        self, failed
    ):
        # The first call ran this very text, and it went well.
        assert failed(["'frob show 7'"], ["`frob show ${id}`"], ("frob show 7", 4)) == [
            (1, "frob show ${id}", 4)
        ]

    def test_of_two_calls_that_ran_it_the_later_one_failed(self, failed):
        assert failed(["'frob a'"], ["'frob a'"], ("frob a", 2)) == [(1, "frob a", 2)]

    def test_so_it_is_when_neither_is_the_call_it_follows(self, failed):
        steps = (["'frob a'"], ["'frob a'"], ["'frob b'"], ("frob a", 2))
        assert failed(*steps) == [(1, "frob a", 2)]

    def test_it_can_outlive_the_call_after_it(self, failed):
        steps = (["'frob serve'"], ["'frob a'", "`frob show ${id}`"])
        assert failed(*steps, ("frob serve", 9)) == [(0, "frob serve", 9)]

    def test_two_of_one_batch_can_fail(self, failed):
        batch = ["`frob show ${a}`", "`frob show ${b}`"]
        assert failed(batch, ("frob show 1", 1), ("frob show 2", 2)) == [
            (0, "frob show ${a}", 1),
            (0, "frob show ${b}", 2),
        ]

    def test_the_same_text_can_fail_twice(self, failed):
        steps = (["'frob a'"], ["'frob a'"], ("frob a", 1), ("frob a", 2))
        assert failed(*steps) == [(0, "frob a", 2), (1, "frob a", 1)]

    def test_one_without_an_exit_code_failed_too(self, failed):
        assert failed(["'frob a'"], ("frob a", None)) == [(0, "frob a", None)]

    @pytest.mark.parametrize(
        ("script", "recorded"),
        [
            ("`frob show ${id} --all`", "frob show 7 --brief"),
            ("`frob show ${id}`", "frob list 7"),
            ("'frob show'", "frob show 7"),
        ],
    )
    def test_text_it_could_not_have_become_is_not_its_failure(
        self, failed, script, recorded
    ):
        assert failed([script], (recorded, 1)) == []

    def test_text_left_to_code_is_no_evidence_further_back(self, failed):
        assert failed(["`frob show ${id}`"], ["'frob a'"], ("frob show 7", 1)) == []


class TestSession:
    def test_every_call_of_a_named_session_without_a_pattern(self, cli):
        payload = cli("--session", "ses_cl", "--tool", "bash")
        assert [c["entry_index"] for c in payload["calls"]] == [1, 3, 5, 9]
        assert payload["session"] == ["claude:ses_claude"]
        assert payload["pattern"] is None
        assert "command" not in payload
        assert payload["calls"][2]["is_error"] is True
        assert "session" not in cli("frob")

    def test_the_rest_narrows_it(self, cli):
        assert len(cli("notes", "--session", "ses_claude")["calls"]) == 1
        assert commands(cli("--command", "frob show", "--session", "ses_codex")) == [
            "frob show ${id} --all"
        ]
        assert commands(cli("--command", "frob show", "--session", "ses_claude")) == []
        assert [
            c["exit_code"]
            for c in cli("--session", "ses_codex", "--command", "ls")["calls"]
        ] == [3]

    def test_it_repeats_and_names_each_session_once(self, cli):
        payload = cli(
            *("--session", "codex:ses_codex", "--session", "ses_cl"),
            *("--session", "claude:ses_claude"),
        )
        assert payload["session"] == ["codex:ses_codex", "claude:ses_claude"]
        assert {c["id"] for c in payload["calls"]} == set(payload["session"])

    def test_your_own_session_is_read_when_named(self, cli, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "ses_claude")
        assert commands(cli("--command", "FROB")) == []
        payload = cli("--command", "FROB", "--session", "ses_claude")
        assert commands(payload) == ["FROB list"]
        assert payload["warnings"] == []
        assert payload["filters"]["include_current"] is False

    def test_an_ignored_session_is_read_when_named(self, cli, monkeypatch, tmp_path):
        (tmp_path / "session-browser").mkdir()
        (tmp_path / "session-browser" / "ignore").write_text("/p\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        assert cli("frob")["calls"] == []
        assert len(cli("--session", "ses_claude")["calls"]) == 5

    def test_a_filter_that_drops_a_named_session_says_so(self, cli):
        payload = cli("--session", "ses_claude", "--provider", "codex")
        assert payload["calls"] == []
        assert payload["session"] == ["claude:ses_claude"]
        assert "dropped claude:ses_claude" in payload["warnings"][0]

    def test_from_one_of_its_entries_on(self, cli, tmp_path):
        path = tmp_path / "a.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for minute, record in enumerate(records):
            record["timestamp"] = f"2026-06-05T09:{minute:02}:00Z"
        _jsonl(path, records)
        payload = cli("--session", "ses_claude", "--after", "ses_claude:5")
        # Entry 5's own output, entry 6, is no call; the next calls keep theirs.
        assert [(c["entry_index"], c["result_index"]) for c in payload["calls"]] == [
            (7, 8),
            (9, 10),
        ]
        assert payload["warnings"] == []
        after = ("--after", "claude:ses_claude:5")
        assert commands(cli("--command", "frob", *after, "--session", "ses_cl")) == []
        assert len(commands(cli("--command", "git", *after))) == 3

    def test_an_anchor_need_not_be_a_session_it_names(self, cli):
        named = ("--session", "claude:ses_claude")
        assert len(cli(*named, "--after", "codex:ses_codex")["calls"]) == 5
        payload = cli(*named, "--before", "codex:ses_codex")
        assert payload["calls"] == []
        assert "dropped claude:ses_claude" in payload["warnings"][0]

    def test_an_unreadable_session_is_reported(self, cli, tmp_path):
        (tmp_path / "a.jsonl").unlink()
        payload = cli("--session", "ses_claude")
        assert payload["calls"] == []
        assert [s["id"] for s in payload["skipped"]] == ["claude:ses_claude"]

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            ((), "invalid_query"),
            (("--tool", "Bash"), "invalid_query"),
            (("--session", "ses_claude", "--count-by"), "invalid_query"),
            (("--session", "ses_claude", "--around", "ses_codex"), "invalid_filter"),
            (("--session", "ses_"), "ambiguous_session"),
            (("--session", "nowhere"), "unknown_session"),
        ],
    )
    def test_what_is_refused(self, cli, argv, expected):
        assert cli(*argv, code=1)["code"] == expected


class TestPatternThatIsAnId:
    @pytest.mark.parametrize(
        ("pattern", "named"),
        [
            ("ses_claude", "the id of claude:ses_claude,"),
            ("claude:ses_claude", "the id of claude:ses_claude,"),
            ("ses_cl", "the start of the id of claude:ses_claude,"),
            ("codex:ses_c", "the start of the id of codex:ses_codex,"),
            ("ses_co ", "the start of the id of codex:ses_codex,"),
        ],
    )
    def test_it_says_so_and_what_to_run_instead(self, cli, pattern, named):
        payload = cli(pattern, "--tool", "exec")
        assert payload["calls"] == []
        (warning,) = payload["warnings"]
        assert named in warning
        session = named.split()[-1].rstrip(",")
        assert warning.endswith(
            f"session-browser calls --session {session} --tool exec"
        )

    def test_what_to_run_instead_keeps_the_command_asked_for(self, cli):
        (warning,) = cli("ses_claude", "--command", "frob list")["warnings"]
        assert warning.endswith("--session claude:ses_claude --command 'frob list'")

    def test_text_says_it_on_stderr(self, cli, capsys):
        assert run_cli(["calls", "ses_codex", "--format", "text"]) == 0
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "calls --session codex:ses_codex" in captured.err

    @pytest.mark.parametrize("pattern", ["frob list", "ses_c", "claude:", "SES_CLAUDE"])
    def test_other_patterns_are_left_alone(self, cli, pattern):
        assert cli(pattern)["warnings"] == []

    def test_the_start_of_many_ids_is_only_a_word(self, cli, monkeypatch):
        many = [Session(id=f"worker-{n}", provider="pi") for n in range(9)]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: many)
        assert cli("worker-")["warnings"] == []
        del many[6:]
        assert cli("worker-")["warnings"] == []
        del many[5:]
        assert len(cli("worker-")["warnings"]) == 1
        assert len(cli("worker-3")["warnings"]) == 1

    def test_a_pattern_for_a_named_session_is_what_it_says(self, cli):
        payload = cli("ses_codex", "--session", "ses_claude")
        assert payload["warnings"] == []
