"""``messages``: every message in a window, across sessions."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from itertools import pairwise

import pytest

from session_browser import launch
from session_browser.cli import run_cli
from session_browser.discovery import Session
from session_browser.test_cli import _help_contract, _key_union, _text_columns


def _day(clock: str) -> str:
    """'05T10:00' as a time in June 2026; '' for none."""
    return f"2026-06-{clock}:00.000Z" if clock else ""


def _write(path, said, provider="claude") -> str:
    """A transcript of (role, clock, text)."""
    records = []
    for role, clock, text in said:
        message = {"role": role, "content": [{"type": "text", "text": text}]}
        record = {"type": role, "timestamp": _day(clock), "message": message}
        if provider == "pi":
            record["type"] = "message"
        elif role == "recap":
            record = {
                "type": "system",
                "subtype": "away_summary",
                "timestamp": _day(clock),
                "content": text,
            }
        records.append(record)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return str(path)


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    """The command over ``run.sessions``, which a test adds to with ``add``."""
    sessions: list[Session] = []
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sessions)

    def add(sid, said, provider="claude", start=None, end=None, **fields):
        """Its start and last activity are its first and last message's,
        unless given; its file was last written then too."""
        path = tmp_path / f"{provider}-{sid}.jsonl"
        clocks = [clock for _, clock, _ in said if clock]
        start = _day(clocks[0]) if start is None and clocks else start or ""
        end = _day(clocks[-1]) if end is None and clocks else end or ""
        fields = {"cwd": "/p", "repository": "wombat", "subagent_kind": "", **fields}
        session = Session(
            id=sid,
            provider=provider,
            created_at=start,
            updated_at=end,
            content_path=_write(path, said, provider),
            **fields,
        )
        os.utime(path, (0, 0))
        sessions.append(session)
        return session

    def run(*argv, code=0):
        assert run_cli(["messages", *argv]) == code
        captured = capsys.readouterr()
        run.err = captured.err
        if code:
            return json.loads(captured.err)["error"]
        return captured.out if "--format" in argv else json.loads(captured.out)

    run.sessions, run.add, run.path = sessions, add, tmp_path
    return run


@pytest.fixture
def talks(cli):
    """Three sessions that overlap: ``long`` runs from the 1st to the 9th
    around ``early`` and ``late``."""
    cli.add(
        "long",
        [
            ("user", "01T10:00", "one"),
            ("assistant", "01T10:01", "aye"),
            ("user", "05T10:00", "two"),
            ("user", "05T10:00", "two b"),
            ("assistant", "05T10:05", "aye aye"),
            ("user", "09T10:00", "three"),
        ],
    )
    cli.add("early", [("user", "02T10:00", "four"), ("user", "04T10:00", "five")])
    cli.add(
        "late",
        [("user", "06T10:00", "six"), ("user", "08T10:00", "seven")],
        provider="pi",
        subagent_kind=None,
    )
    return cli


def texts(payload) -> list[str]:
    return [m["text"] for m in payload["messages"]]


class TestWindow:
    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            ((), "three seven six two+b two five four one"),
            # long began before this and went on after it; both ends are cut.
            (("--since", "2026-06-05"), "three seven six two+b two"),
            (("--until", "2026-06-05"), "two+b two five four one"),
            (("--since", "2026-06-04", "--until", "2026-06-06"), "six two+b two five"),
            # Nothing was said that day, though long was open.
            (("--since", "2026-06-03", "--until", "2026-06-03"), ""),
            # A session as the anchor: from its last activity, or up to it,
            # with its own messages left out.
            (("--after", "early"), "three seven six two+b two"),
            (("--before", "early"), "one"),
            (("--before", "late"), "two+b two five four one"),
            (("--after", "early", "--before", "late"), "two+b two"),
            (("--around", "early", "--window", "1d"), "two+b two"),
            # An entry of one: its own messages on the other side are in, by
            # their place, since entries 2 and 3 share a time.
            (("--after", "long:2"), "three seven six two+b"),
            (("--before", "long:3"), "two five four one"),
            (("--after", "long:0", "--before", "long:3"), "two five four"),
            (("--after", "long:5"), ""),
            # The tighter bound wins inside the anchor's session as well.
            (("--after", "long:0", "--since", "2026-06-06"), "three seven six"),
            (("--before", "long:5", "--until", "2026-06-02"), "four one"),
        ],
    )
    def test_the_window_is_on_each_message(self, talks, argv, expected):
        want = [t.replace("+", " ") for t in expected.split()]
        found = talks(*argv)
        assert texts(found) == want
        assert texts(talks(*argv, "--sort", "oldest")) == want[::-1]
        assert not [w for w in found["warnings"] if "no session can" not in w]

    def test_an_entry_stamped_out_of_order_is_placed_by_its_place(self, cli):
        cli.add(
            "a",
            [
                ("user", "05T10:00", "first"),
                ("user", "05T10:09", "anchor"),
                ("user", "05T10:08", "next"),
            ],
        )
        assert texts(cli("--after", "a:1")) == ["next"]
        assert texts(cli("--before", "a:1")) == ["first"]

    def test_what_the_harness_wrote_after_the_last_message_is_found(self, cli):
        """A recap comes after a session's last activity, so that alone does
        not say the session has nothing later."""
        s = cli.add(
            "a", [("user", "05T10:00", "hi"), ("recap", "05T11:00", "where we are")]
        )
        s.updated_at = _day("05T10:00")
        os.utime(s.content_path, (4e9, 4e9))
        argv = ("--role", "system", "--since", "2026-06-05T10:30")
        assert texts(cli(*argv)) == ["where we are"]

    @pytest.mark.parametrize(
        "argv",
        [("--since", "2026-06-06"), ("--until", "2026-06-04"), ("--after", "b")],
    )
    def test_a_session_that_cannot_hold_one_is_not_read(self, cli, argv):
        gone = cli.add("a", [("user", "05T10:00", "hi")])
        cli.add("b", [("user", "05T12:00", "last")])
        os.unlink(gone.content_path)
        assert cli(*argv)["skipped"] == []
        assert [s["id"] for s in cli()["skipped"]] == ["claude:a"]

    def test_a_grok_message_is_stamped_to_the_second(self, cli):
        """Its session's start is not, and so can be later than its first
        message."""
        cli.add("a", [("user", "05T10:00", "hi")], start="2026-06-05T10:00:00.900Z")
        assert texts(cli("--until", "2026-06-05T10:00:00Z")) == ["hi"]

    def test_a_message_with_no_time_goes_by_its_sessions_last_activity(self, cli):
        cli.add(
            "a", [("user", "", "when?"), ("user", "05T10:00", "hi")], start=_day("")
        )
        found = cli("--since", "2026-06-05")
        assert [(m["text"], m["timestamp"]) for m in found["messages"]] == [
            ("hi", _day("05T10:00")),
            ("when?", None),
        ]
        [warning] = found["warnings"]
        assert warning.startswith("1 message(s) have no time of their own")
        assert cli("--since", "2026-06-06")["warnings"] == []

    @pytest.mark.parametrize("stamp", [1780740000000, ["x"], {"a": 1}, "teatime"])
    def test_a_stamp_that_is_no_time_is_none(self, cli, stamp):
        s = cli.add("a", [("user", "05T10:00", "hi")])
        with open(s.content_path, "a") as fh:
            message = {"role": "user", "content": "when?"}
            record = {"type": "user", "timestamp": stamp, "message": message}
            fh.write(json.dumps(record) + "\n")
        found = cli()
        assert {m["text"]: m["timestamp"] for m in found["messages"]} == {
            "hi": _day("05T10:00"),
            "when?": None,
        }
        assert "-\tclaude:a\t1\tuser\twhen?" in cli("--format", "text").splitlines()

    def test_nor_its_session_is_in_no_window(self, cli):
        cli.add("a", [("user", "", "when?")])
        assert texts(cli()) == ["when?"]
        found = cli("--since", "2026-06-05")
        assert found["messages"] == []
        [warning] = found["warnings"]
        assert "excluded 1 message(s) with no time" in warning


class TestCopies:
    """A message several sessions hold is reported from the first."""

    @pytest.fixture
    def resumed(self, cli):
        """``new`` goes on from ``old`` in a file that starts with its copy."""
        said = [("user", "05T10:00", "one"), ("user", "05T11:00", "two")]
        old = cli.add("old", said, cwd="/old")
        new = cli.add("new", [*said, ("user", "05T12:00", "three")], cwd="/new")
        old.continued_in, new.continued_from = new.id, old.id
        cli.sessions.reverse()
        return cli

    def places(self, payload) -> list[str]:
        return [f"{m['id'].split(':')[1]} {m['text']}" for m in payload["messages"]]

    def test_a_resumed_conversation_is_told_once(self, resumed):
        found = resumed()
        assert self.places(found) == ["new three", "old two", "old one"]
        [warning] = found["warnings"]
        assert warning.startswith("left out 2 copies")
        # Counted within the window only.
        found = resumed("--since", "2026-06-05T10:30")
        assert found["warnings"][0].startswith("left out 1 copies")

    def test_the_old_file_is_first_even_when_it_was_written_to_last(self, resumed):
        resumed.sessions[-1].updated_at = _day("06T10:00")
        assert self.places(resumed())[1:] == ["old two", "old one"]

    def test_the_copy_answers_when_the_first_is_filtered_out(self, resumed):
        assert self.places(resumed("--cwd", "/new")) == [
            "new three",
            "new two",
            "new one",
        ]

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            (("--after", "old"), ["new three"]),
            (("--after", "old:1"), ["new three"]),
            (("--after", "old:0"), ["new three", "old two"]),
            (("--before", "old"), []),
            (("--before", "old:1"), ["old one"]),
            (("--around", "old"), ["new three"]),
            # The same when the filters leave the anchor's session out, and
            # what is on the near side of it is then the copy's to give.
            (("--after", "old", "--cwd", "/new"), ["new three"]),
            (("--after", "old:1", "--cwd", "/new"), ["new three"]),
            (("--after", "old:0", "--cwd", "/new"), ["new three", "new two"]),
            (("--before", "old:1", "--cwd", "/new"), ["new one"]),
            # And when the anchor is the copy.
            (("--after", "new:1"), ["new three"]),
            (("--after", "new:2"), []),
            (("--before", "new:1"), ["old one"]),
        ],
    )
    def test_an_anchors_own_words_do_not_come_back_as_a_copy(
        self, resumed, argv, expected
    ):
        """They share the anchor's time, so the window alone would let in the
        copy of the very message it starts after."""
        assert self.places(resumed(*argv)) == expected

    def test_nor_when_the_anchor_is_the_last_of_a_copy(self, resumed):
        """Resumed, and nothing said since: the anchor's session has nothing
        after it, but the file it copied has the same words at that time."""
        _write(
            resumed.path / "claude-new.jsonl",
            [("user", "05T10:00", "one"), ("user", "05T11:00", "two")],
        )
        assert self.places(resumed("--after", "new:1")) == []
        assert self.places(resumed("--after", "new:0")) == ["old two"]

    def test_a_person_said_it_before_a_subagent_did(self, cli):
        said = [("user", "05T10:00", "review the wombat")]
        cli.add("reviewer", said, subagent_kind="review")
        assert self.places(cli()) == ["reviewer review the wombat"]
        # Started together, and the reviewer's comes first by every other rule.
        cli.add("root", [("user", "05T10:01", "hi"), *said], start=_day("05T10:00"))
        assert self.places(cli()) == ["root hi", "root review the wombat"]
        cli.add("a", [("user", "05T10:02", "go")], subagent_kind="builder")
        cli.add("b", [("user", "05T10:02", "go")], subagent_kind="builder")
        assert self.places(cli())[0] == "a go"

    def test_what_only_looks_like_a_copy_is_not_one(self, cli):
        cli.add("a", [("user", "05T10:00", "go"), ("user", "05T10:00", "go")])
        cli.add("b", [("user", "05T10:01", "go"), ("assistant", "05T10:00", "go")])
        # No time to share.
        cli.add("c", [("user", "", "go")], end=_day("05T10:00"))
        cli.add("d", [("user", "", "go")], end=_day("05T10:00"))
        found = cli("--role", "user,assistant")
        assert len(found["messages"]) == 6
        assert not [w for w in found["warnings"] if "copies" in w]

    def test_what_two_sessions_were_each_told_is_not_a_copy(self, cli):
        """Started together, each can get the same reply in the same
        millisecond, and it may be all the answer that session has."""
        said = [
            ("user", "05T10:00", "look at the wombat"),
            ("assistant", "05T10:01", "limit reached"),
        ]
        cli.add("a", said, cwd="/a")
        cli.add("b", said, cwd="/b")
        found = cli("--role", "assistant")
        assert self.places(found) == ["b limit reached", "a limit reached"]
        assert found["warnings"] == []
        # What a person typed is one message, however many it was sent to.
        assert self.places(cli()) == ["a look at the wombat"]

    @pytest.mark.parametrize("hidden", [(), ("--exclude-cwd", "/two")])
    def test_a_reply_is_a_copy_in_every_file_of_its_conversation(self, cli, hidden):
        """The link names the file before only, and the filters may have left
        that one out."""
        said = [("user", "05T10:00", "go"), ("assistant", "05T10:01", "gone")]
        files = [cli.add(sid, said, cwd=f"/{sid}") for sid in ("one", "two", "three")]
        for old, new in pairwise(files):
            old.continued_in, new.continued_from = new.id, old.id
        assert self.places(cli("--role", "assistant", *hidden)) == ["one gone"]
        # Two files that each name the other are not followed for ever.
        files[0].continued_from = "three"
        assert cli("--role", "assistant", *hidden)["messages"]

    def test_an_anchor_that_cannot_be_read_is_not_part_of_the_answer(self, resumed):
        os.unlink(resumed.sessions[-1].content_path)
        found = resumed("--after", "old")
        assert found["skipped"] == []
        assert self.places(found) == ["new three", "new two"]


class TestRecords:
    def test_a_record_says_where_and_by_whom(self, talks):
        talks.add(
            "kid",
            [("user", "07T10:00", "do the thing")],
            cwd="/q",
            subagent_kind="builder",
        )
        found = talks("--since", "2026-06-07", "--until", "2026-06-07")
        assert found["messages"] == [
            {
                "id": "claude:kid",
                "provider": "claude",
                "cwd": "/q",
                "repository": "wombat",
                "subagent_kind": "builder",
                "entry_index": 0,
                "role": "user",
                "timestamp": _day("07T10:00"),
                "text": "do the thing",
                "text_chars": 12,
            }
        ]
        assert "do the thing" not in texts(talks("--no-subagents"))
        assert {m["subagent_kind"] for m in talks()["messages"]} == {
            "",
            None,
            "builder",
        }

    def test_roles(self, talks):
        assert texts(talks("--role", "assistant")) == ["aye aye", "aye"]
        both = talks("--role", "user,assistant", "--until", "2026-06-01")
        assert texts(both) == ["aye", "one"]
        assert both["roles"] == ["user", "assistant"]
        assert talks("--role", "nobody", code=1)["code"] == "invalid_role"

    def test_limit_counts_messages_and_says_what_it_dropped(self, talks):
        found = talks("--limit", "2")
        assert texts(found) == ["three", "seven"]
        [warning] = found["warnings"]
        assert warning.startswith("--limit 2 kept 2 of 8 messages")
        assert texts(talks("--limit", "2", "--sort", "oldest")) == ["one", "four"]
        assert talks("--limit", "8")["warnings"] == []
        assert talks("--limit", "-1", code=1)["code"] == "invalid_filter"

    def test_a_skill_expansion_is_what_was_typed(self, cli):
        body = '<skill name="frob" location="/s/frob">\nA long file.\n</skill>'
        cli.add(
            "a",
            [
                ("user", "05T10:00", f"{body}\n\nfix the gate  "),
                ("user", "05T10:01", body),
                ("assistant", "05T10:02", body),
            ],
            provider="pi",
        )
        found = cli("--role", "user,assistant")
        assert texts(found) == [body, "/skill:frob", "/skill:frob fix the gate"]
        assert [m["text_chars"] for m in found["messages"]] == [len(body), 11, 24]
        assert texts(cli("--no-commands")) == ["/skill:frob fix the gate"]

    def test_no_commands_keeps_a_command_that_asks_for_something(self, cli):
        def command(name, args=""):
            return f"<command-name>/{name}</command-name><command-args>{args}</command-args>"

        cli.add(
            "a",
            [
                ("user", "05T10:00", command("clear")),
                ("user", "05T10:01", "<local-command-stdout>ok</local-command-stdout>"),
                ("user", "05T10:02", command("goal", "ship the wombat")),
                ("user", "05T10:03", "hello"),
            ],
        )
        assert len(cli()["messages"]) == 4
        found = cli("--no-commands")
        assert [m["entry_index"] for m in found["messages"]] == [3, 2]
        assert found["no_commands"] is True


class TestOutput:
    def test_clip_is_4000_to_stdout_and_off_to_a_file(self, cli):
        cli.add("a", [("user", "05T10:00", "x" * 5000)])
        [m] = cli()["messages"]
        assert m["text"].startswith("x" * 4000 + "\n… [clipped 1000 chars")
        assert m["text_chars"] == 5000
        assert cli("--clip", "0")["messages"][0]["text"] == "x" * 5000
        out = cli.path / "out.json"
        done = cli("--output", str(out))
        assert done == {
            "written": str(out),
            "records": 1,
            "skipped": [],
            "warnings": [],
        }
        assert json.loads(out.read_text())["messages"][0]["text"] == "x" * 5000
        assert cli("--output", str(out), code=1)["code"] == "exists"
        assert cli("--output", str(out), "--overwrite", "--clip", "9")["records"] == 1
        assert "[clipped 4991 chars" in out.read_text()
        assert len(cli("--output", "-")["messages"]) == 1

    def test_jsonl_is_the_envelope_then_a_message_a_line(self, talks):
        first, *rest = talks("--format", "jsonl").splitlines()
        envelope = json.loads(first)
        assert envelope["records"] == len(rest) == 8
        assert [json.loads(line) for line in rest] == talks()["messages"]
        out = talks.path / "out.jsonl"
        assert json.loads(talks("--format", "jsonl", "--output", str(out)))
        assert out.read_text().splitlines()[1:] == rest

    def test_text_is_one_line_a_message(self, cli, capsys):
        cli.add("a", [("user", "05T10:00", "two\n\tlines"), ("user", "", "when?")])
        out = cli("--format", "text")
        assert out.splitlines() == [
            "-\tclaude:a\t1\tuser\twhen?",
            f"{_day('05T10:00')}\tclaude:a\t0\tuser\ttwo lines",
        ]
        assert "no time of their own" in cli.err
        path = cli.path / "out.txt"
        assert cli("--format", "text", "--output", str(path)) == f"wrote {path}\n"
        assert path.read_text() == out
        assert cli("--format", "text", "--provider", "pi") == ""
        assert "no messages matched" in cli.err
        columns = _text_columns(_help_contract("messages", capsys)[1], "messages")
        assert all(len(row.split("\t")) == len(columns) for row in out.splitlines())

    def test_half_a_surrogate_pair_does_not_end_the_answer(
        self, cli, monkeypatch, capsys
    ):
        """No encoding can write one, and a transcript can hold one. Every
        command that prints text shares the cure."""
        cli.add("a", [("user", "05T10:00", "bad \ud83d wombat")])
        assert texts(cli()) == ["bad \ud83d wombat"]
        path = cli.path / "out.txt"
        cli("--format", "text", "--output", str(path))
        assert path.read_text(encoding="utf-8").endswith("\tbad \\ud83d wombat\n")
        for argv in (["messages"], ["get", "claude:a"], ["search", "wombat"]):
            command = ["session-browser", *argv, "--format", "text"]
            monkeypatch.setattr("sys.argv", command)
            with pytest.raises(SystemExit) as done:
                launch.main()
            assert not done.value.code
            assert "bad \\ud83d wombat" in capsys.readouterr().out

    def test_an_unreadable_session_is_skipped_and_named(self, talks):
        talks.sessions.append(
            replace(talks.sessions[0], id="gone", content_path="/nonexistent")
        )
        found = talks()
        assert len(found["messages"]) == 8
        assert [s["id"] for s in found["skipped"]] == ["claude:gone"]
        talks("--format", "text")
        assert "skipped claude:gone" in talks.err

    def test_a_session_that_parses_in_part_is_named(self, talks):
        """What the bad line held may be a message, and it has no time to say
        whether the window wanted it."""
        cut = '{"type": "user", "message": {"role": "user", "content": "lost'
        with open(talks.sessions[1].content_path, "a") as fh:
            fh.write(cut + "\n")
        found = talks()
        assert len(found["messages"]) == 8
        [warning] = found["warnings"]
        assert warning.startswith("1 session(s) did not parse whole")
        assert warning.endswith(": claude:early")
        talks("--format", "text")
        assert "did not parse whole" in talks.err
        # Not of a session that is no part of the answer.
        assert talks("--after", "early")["warnings"] == []

    def test_help_contract_matches_runtime(self, talks, capsys):
        talks.sessions.append(
            replace(talks.sessions[0], id="gone", content_path="/nonexistent")
        )
        payloads = [talks(), talks("--limit", "1", "--no-commands")]
        confirmation = talks("--output", str(talks.path / "out.json"))
        contract, help_text = _help_contract("messages", capsys)
        assert contract["envelope"] == _key_union(payloads)
        assert contract["message"] == _key_union(
            m for p in payloads for m in p["messages"]
        )
        assert contract["filters"] == _key_union(p["filters"] for p in payloads)
        assert contract["skipped"] == _key_union(payloads[0]["skipped"])
        assert contract["output_confirmation"] == set(confirmation)
        flat = " ".join(help_text.split())
        assert "The window is on the message, not the session." in flat
        assert "--no-subagents leaves them out, for what a person typed" in flat
        # No flag of this command still claims to go by last activity.
        assert "lower bound on last activity" not in flat
        assert "keep sessions whose last activity" not in flat
        # Nor promises the warning --limit gives elsewhere.
        assert "says how many of how many were kept" in flat
        assert "date range" not in flat


@pytest.mark.parametrize("cache", ["0", "1"])
def test_the_same_with_the_cache_off(talks, monkeypatch, cache):
    monkeypatch.setenv("SESSION_BROWSER_CACHE", cache)
    assert texts(talks("--role", "user,assistant", "--sort", "oldest")) == (
        [
            "one",
            "aye",
            "four",
            "five",
            "two",
            "two b",
            "aye aye",
            "six",
            "seven",
            "three",
        ]
    )
