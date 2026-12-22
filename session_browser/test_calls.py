"""``calls`` by command and by session. ``calls PATTERN`` is in test_cli.py."""

from __future__ import annotations

import json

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
        assert commands(cli("--command", "timeout")) == ["timeout 9 frob"]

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

    @pytest.mark.parametrize("name", ["", "  ", "/", "''"])
    def test_a_name_is_needed(self, cli, name):
        assert cli("--command", name, code=1)["code"] == "invalid_query"

    def test_an_option_can_come_before_the_pattern(self, cli):
        payload = cli("--tool", "Read", "frob", "--errors")
        assert payload["pattern"] == "frob"
        assert "command" not in payload
