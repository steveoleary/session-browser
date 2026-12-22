"""Tests for the shared transcript service."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

import session_browser.transcript as transcript_mod
from session_browser.discovery import Session
from session_browser.transcript import (
    ContentSearchCache,
    SessionSearchResult,
    Transcript,
    TranscriptEntry,
    TranscriptUnreadable,
    _opencode_part_entries,
    canonical_id,
    entry_matches_roles,
    find_entry_matches,
    find_text_spans,
    is_command_noise,
    is_slash_command,
    lineage_ids,
    load_session_content,
    load_transcript,
    make_snippet,
    pi_skill_invocation,
    render_markdown,
    render_text,
    search_session,
    search_session_contents,
    search_session_hits,
    search_sessions,
    session_to_dict,
    transcript_to_dict,
)


def write_claude_jsonl(path: Path, lines: list[dict | str]) -> None:
    out = []
    for line in lines:
        out.append(line if isinstance(line, str) else json.dumps(line))
    path.write_text("\n".join(out) + "\n")


def claude_session(path: Path) -> Session:
    return Session(id="cl-1", provider="claude", content_path=str(path))


def pi_session(path: Path) -> Session:
    return Session(id="pi-1", provider="pi", content_path=str(path))


def pi_message(role: str, content, ts: str = "", **extra) -> dict:
    """One pi transcript line: the envelope carries the timestamp, the
    message carries the role and content."""
    return {
        "type": "message",
        "id": "m1",
        "parentId": None,
        "timestamp": ts,
        "message": {"role": role, "content": content, **extra},
    }


class TestClaudeParser:
    def test_string_user_and_assistant_messages(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {"content": "fix the login page"},
                    "timestamp": "2026-06-01T10:00:00Z",
                },
                {
                    "type": "assistant",
                    "message": {"content": "on it"},
                    "timestamp": "2026-06-01T10:00:05Z",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("user", "fix the login page"),
            ("assistant", "on it"),
        ]
        assert t.entries[0].timestamp == "2026-06-01T10:00:00Z"
        assert t.warnings == []

    def test_assistant_list_content_text_and_tool_use(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "text", "text": "let me check"},
                            {
                                "type": "tool_use",
                                "name": "Bash",
                                "input": {"command": "ls -la /tmp"},
                            },
                        ]
                    },
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert t.entries[0] == TranscriptEntry("assistant", "let me check")
        tool = t.entries[1]
        assert tool.role == "tool"
        assert tool.metadata == {"kind": "call", "tool": "Bash"}
        assert "ls -la /tmp" in tool.text and tool.text.startswith("Bash(")

    def test_user_tool_result_blocks_become_tool_entries(self, tmp_path):
        """Previously-unrendered tool_result content must now be recoverable."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {"type": "tool_result", "content": "total 0 drwxr-xr-x"},
                            {
                                "type": "tool_result",
                                "content": [
                                    {"type": "text", "text": "part one"},
                                    {"type": "text", "text": "part two"},
                                ],
                            },
                        ]
                    },
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.role for e in t.entries] == ["tool", "tool"]
        assert t.entries[0].text == "total 0 drwxr-xr-x"
        assert t.entries[0].metadata == {"kind": "output"}
        assert t.entries[1].text == "part one\npart two"

    def test_tool_result_error_flag_captured(self, tmp_path):
        """is_error on a tool_result must survive into entry metadata so
        the error pseudo-role filter can find failed calls."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {
                                "type": "tool_result",
                                "content": "boom",
                                "is_error": True,
                            },
                            {"type": "tool_result", "content": "fine"},
                        ]
                    },
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert t.entries[0].metadata == {"kind": "output", "is_error": True}
        assert t.entries[1].metadata == {"kind": "output"}

    def test_meta_and_protocol_lines_skipped(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "isMeta": True, "message": {"content": "meta noise"}},
                {"type": "summary", "summary": "a summary line"},
                {"type": "user", "message": {"content": "real"}},
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["real"]

    def test_malformed_line_appends_warning_and_continues(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": "before"}},
                "{not json",
                {"type": "assistant", "message": {"content": "after"}},
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["before", "after"]
        assert len(t.warnings) == 1 and "line 2" in t.warnings[0]

    def test_jsonl_stays_bytes_until_native_json_decode(self, tmp_path):
        """Avoid a redundant TextIOWrapper decode of large JSONL records.

        The file must be opened in binary mode and each line decoded exactly
        once, by the parser itself, so a multi-megabyte record is not scanned
        twice. The seam is the JSON decoder: it must receive one already
        decoded ``str`` per line. (json.loads is no longer on the happy path
        at all -- ``_parse_jsonl`` defers to it only for the BOM and
        non-UTF-8 lines whose semantics it must reproduce exactly, and this
        fixture contains neither.)
        """
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": "café"}},
                {"type": "assistant", "message": {"content": "done"}},
            ],
        )
        modes: list[str] = []
        seen: list[type] = []
        real_open = open
        real_raw_decode = transcript_mod._JSON_DECODER.raw_decode

        def recording_open(file, mode="r", *args, **kwargs):
            modes.append(mode)
            return real_open(file, mode, *args, **kwargs)

        def recording_raw_decode(s, idx=0):
            seen.append(type(s))
            return real_raw_decode(s, idx)

        with (
            patch.object(transcript_mod, "open", recording_open, create=True),
            patch.object(
                transcript_mod._JSON_DECODER, "raw_decode", recording_raw_decode
            ),
        ):
            transcript = load_transcript(claude_session(f))
        assert [e.text for e in transcript.entries] == ["café", "done"]
        assert modes and all(m == "rb" for m in modes)
        assert seen == [str, str]

    def test_non_dict_jsonl_value_appends_warning_and_continues(self, tmp_path):
        """A syntactically valid JSONL line that is not a dict must be
        treated as a recoverable warning, not crash with AttributeError."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": "before"}},
                [1, 2],  # valid JSON but not a dict
                {"type": "assistant", "message": {"content": "after"}},
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["before", "after"]
        assert len(t.warnings) == 1 and "line 2" in t.warnings[0]

    def test_missing_content_path_raises_unreadable(self, tmp_path):
        s = Session(
            id="x", provider="claude", content_path=str(tmp_path / "nope.jsonl")
        )
        with pytest.raises(TranscriptUnreadable):
            load_transcript(s)
        s2 = Session(id="y", provider="claude", content_path="")
        with pytest.raises(TranscriptUnreadable):
            load_transcript(s2)

    def test_unsupported_provider_raises_unreadable(self, tmp_path):
        f = tmp_path / "s.jsonl"
        f.write_text("{}\n")
        with pytest.raises(TranscriptUnreadable):
            load_transcript(Session(id="x", provider="mystery", content_path=str(f)))

    # ------------------------------------------------------------------
    # Timestamp preservation
    # ------------------------------------------------------------------

    def test_tool_use_preserves_timestamp(self, tmp_path):
        """tool_use entry must preserve the assistant event timestamp."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {
                                "type": "tool_use",
                                "name": "Bash",
                                "input": {"command": "ls"},
                            },
                        ]
                    },
                    "timestamp": "2026-06-01T10:00:05Z",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert t.entries[0].timestamp == "2026-06-01T10:00:05Z"

    def test_tool_result_preserves_timestamp(self, tmp_path):
        """tool_result entry must preserve the user event timestamp."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {"type": "tool_result", "content": "some output"},
                        ]
                    },
                    "timestamp": "2026-06-01T10:00:10Z",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert t.entries[0].timestamp == "2026-06-01T10:00:10Z"

    # ------------------------------------------------------------------
    # Empty-content filtering
    # ------------------------------------------------------------------

    def test_empty_string_content_skipped(self, tmp_path):
        """Empty string user/assistant content should not yield entries."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {"content": ""},
                    "timestamp": "2026-06-01T10:00:00Z",
                },
                {
                    "type": "assistant",
                    "message": {"content": ""},
                    "timestamp": "2026-06-01T10:00:01Z",
                },
                {
                    "type": "user",
                    "message": {"content": "real"},
                    "timestamp": "2026-06-01T10:00:02Z",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["real"]

    def test_empty_list_text_blocks_skipped(self, tmp_path):
        """Empty text blocks in list content should not yield entries."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {"type": "text", "text": ""},
                            {"type": "text", "text": "real user text"},
                        ]
                    },
                    "timestamp": "t1",
                },
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "text", "text": ""},
                            {"type": "text", "text": "real assistant text"},
                        ]
                    },
                    "timestamp": "t2",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["real user text", "real assistant text"]

    def test_empty_tool_result_content_skipped(self, tmp_path):
        """Empty tool_result string/list content should not yield entries."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {"type": "tool_result", "content": ""},
                            {"type": "tool_result", "content": []},
                            {"type": "tool_result", "content": "real output"},
                        ]
                    },
                    "timestamp": "t1",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["real output"]

    # ------------------------------------------------------------------
    # Missing tool_use name
    # ------------------------------------------------------------------

    def test_tool_use_missing_name_defaults_to_question_mark(self, tmp_path):
        """Tool_use without a name should default to '?'."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "tool_use", "input": {"command": "ls"}},
                        ]
                    },
                    "timestamp": "t1",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert t.entries[0].text.startswith("?(")
        assert t.entries[0].metadata == {"kind": "call", "tool": "?"}

    # ------------------------------------------------------------------
    # Nested-field malformation hardening (Task 6)
    # ------------------------------------------------------------------

    def test_malformed_message_field_skipped_without_crash(self, tmp_path):
        """A non-dict 'message' field must be skipped, not crash."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": "before"}},
                {"type": "assistant", "message": None},
                {"type": "assistant", "message": {"content": "after"}},
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["before", "after"]

    # ------------------------------------------------------------------
    # Delivered queued commands
    # ------------------------------------------------------------------

    def test_queued_human_command_becomes_a_user_entry(self, tmp_path):
        """A prompt typed while the agent worked is a normal user turn.

        Claude records it as an ``attachment``, not a ``user`` message, so
        without this the prompt is absent from the conversation entirely.
        """
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {"content": "start the work"},
                    "timestamp": "t1",
                },
                {
                    "type": "queue-operation",
                    "operation": "enqueue",
                    "content": "also check the logs",
                    "timestamp": "t2",
                },
                {
                    "type": "queue-operation",
                    "operation": "remove",
                    "content": "also check the logs",
                    "timestamp": "t3",
                },
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "prompt": "also check the logs",
                        "commandMode": "prompt",
                        "origin": {"kind": "human"},
                        "timestamp": "t2",
                    },
                    "timestamp": "t2",
                },
                {
                    "type": "assistant",
                    "message": {"content": "checking"},
                    "timestamp": "t4",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("user", "start the work"),
            ("user", "also check the logs"),
            ("assistant", "checking"),
        ]

    def test_queued_command_emitted_once_not_per_queue_record(self, tmp_path):
        """Enqueue/remove records carry the same text; they must not duplicate it."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "queue-operation",
                    "operation": "enqueue",
                    "content": "one prompt",
                    "timestamp": "t1",
                },
                {
                    "type": "queue-operation",
                    "operation": "remove",
                    "content": "one prompt",
                    "timestamp": "t2",
                },
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "prompt": "one prompt",
                        "commandMode": "prompt",
                        "origin": {"kind": "human"},
                    },
                    "timestamp": "t1",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["one prompt"]

    def test_queued_command_without_queue_records_still_parsed(self, tmp_path):
        """Roughly a quarter of real delivered prompts have no enqueue/remove pair."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "prompt": "unpaired prompt",
                        "commandMode": "prompt",
                        "origin": {"kind": "human"},
                    },
                    "timestamp": "t1",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("user", "unpaired prompt"),
        ]

    def test_machine_task_notification_is_not_a_user_entry(self, tmp_path):
        """Over half of real queued_command records are machine notifications.

        They have no ``origin`` and ``commandMode == "task-notification"``.
        Emitting them would fabricate user turns the human never typed.
        """
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "prompt": "<task-notification>\n<task-id>abc</task-id>",
                        "commandMode": "task-notification",
                        "timestamp": "t1",
                    },
                    "timestamp": "t1",
                },
                {"type": "user", "message": {"content": "a real turn"}},
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["a real turn"]

    def test_queued_command_image_paste_keeps_text_drops_base64(self, tmp_path):
        """An image-paste prompt is a block list; base64 must never reach search."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "commandMode": "prompt",
                        "origin": {"kind": "human"},
                        "imagePasteIds": ["p1"],
                        "prompt": [
                            {"type": "text", "text": "[Image #1]\n\nmargin looks off"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "iVBORw0KGgoAAAANSUhEUg",
                                },
                            },
                        ],
                    },
                    "timestamp": "t1",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("user", "[Image #1]\n\nmargin looks off"),
        ]
        assert "iVBORw0KGgo" not in t.entries[0].text

    def test_other_attachment_kinds_are_ignored(self, tmp_path):
        """Skill listings, reminders and permission blobs are not user speech."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "task_reminder",
                        "content": "remember the tasks",
                    },
                    "timestamp": "t1",
                },
                {
                    "type": "attachment",
                    "attachment": {"type": "skill_listing", "skills": ["a", "b"]},
                    "timestamp": "t2",
                },
                {"type": "user", "message": {"content": "a real turn"}},
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["a real turn"]

    # ------------------------------------------------------------------
    # Injected content recorded as user turns
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "text,subtype",
        [
            (
                "<task-notification>\n<task-id>abc</task-id>\n</task-notification>",
                "task_notification",
            ),
            ("[Request interrupted by user]", "interrupted"),
            (
                (
                    "This session is being continued from a previous conversation that "
                    "ran out of context."
                ),
                "continuation",
            ),
        ],
    )
    def test_injected_user_records_become_system_entries(self, tmp_path, text, subtype):
        """Claude records harness-injected text as a user turn; it is not speech.

        16% of non-meta user records in a real corpus are these. Left as user
        entries they answer `get --role user` and literal search as though the
        human had typed them.
        """
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": text}, "timestamp": "t1"},
                {
                    "type": "user",
                    "message": {"content": "what I actually said"},
                    "timestamp": "t2",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [(e.role, e.metadata) for e in t.entries] == [
            ("system", {"kind": "injected", "subtype": subtype}),
            ("user", None),
        ]
        assert [e.text for e in t.entries if entry_matches_roles(e, {"user"})] == [
            "what I actually said"
        ]

    def test_injected_marker_mid_message_is_still_a_user_turn(self, tmp_path):
        """Only a leading marker reclassifies; quoting one must not."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {
                        "content": "why did this print [Request interrupted by user] twice?"
                    },
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert t.entries[0].role == "user"
        assert t.entries[0].metadata is None

    def test_injected_text_block_in_list_content_is_classified(self, tmp_path):
        """The marker check applies to block-list content, not just strings."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {"type": "text", "text": "[Request interrupted by user]"},
                        ]
                    },
                    "timestamp": "t1",
                },
            ],
        )
        t = load_transcript(claude_session(f))
        assert [(e.role, e.metadata) for e in t.entries] == [
            ("system", {"kind": "injected", "subtype": "interrupted"}),
        ]

    def test_malformed_queued_command_shapes_skipped_without_crash(self, tmp_path):
        """Unknown or broken attachment shapes must be skipped, never guessed."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "attachment", "attachment": None, "timestamp": "t1"},
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "prompt": "no origin at all",
                    },
                    "timestamp": "t2",
                },
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "prompt": "bad origin",
                        "origin": "human",
                    },
                    "timestamp": "t3",
                },
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "prompt": 42,
                        "origin": {"kind": "human"},
                    },
                    "timestamp": "t4",
                },
                {
                    "type": "attachment",
                    "attachment": {
                        "type": "queued_command",
                        "prompt": "",
                        "origin": {"kind": "human"},
                    },
                    "timestamp": "t5",
                },
                {"type": "user", "message": {"content": "survivor"}},
            ],
        )
        t = load_transcript(claude_session(f))
        assert [e.text for e in t.entries] == ["survivor"]


_RECAP_RECORD = {
    "type": "system",
    "subtype": "away_summary",
    "content": "The quokka migration is done and pushed. Next, review it. "
    "(disable recaps in /config)",
    "timestamp": "2026-11-22T20:03:48.618Z",
    "isMeta": False,
}


class TestClaudeRecapEntries:
    """Claude Code's recap is kept as a system entry, so search finds it."""

    def _write(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": "migrate the data"}},
                {"type": "assistant", "message": {"content": "done"}},
                {
                    "type": "system",
                    "subtype": "turn_duration",
                    "durationMs": 1200,
                    "timestamp": "2026-11-22T20:00:00Z",
                },
                _RECAP_RECORD,
            ],
        )
        return f

    def test_a_recap_is_a_system_entry_and_other_system_records_are_not(self, tmp_path):
        t = load_transcript(claude_session(self._write(tmp_path)))
        assert [(e.role, e.metadata) for e in t.entries] == [
            ("user", None),
            ("assistant", None),
            ("system", {"kind": "recap"}),
        ]
        recap = t.entries[-1]
        assert recap.text == "The quokka migration is done and pushed. Next, review it."
        assert recap.timestamp == "2026-11-22T20:03:48.618Z"

    def test_search_finds_words_only_the_recap_holds(self, tmp_path):
        s = claude_session(self._write(tmp_path))
        r = search_session(s, "quokka migration")
        assert r.match_count == 1
        assert r.matches[0].entry.role == "system"

    def test_session_dict_and_header_label_the_recap(self, tmp_path):
        s = claude_session(self._write(tmp_path))
        s.summary = "The quokka migration is done and pushed."
        s.summary_is_recap = True
        assert session_to_dict(s)["summary_is_recap"] is True
        header = render_markdown(load_transcript(s))
        assert "- Recap: The quokka migration is done and pushed." in header
        s.summary_is_recap = False
        assert "- Summary: The quokka" in render_markdown(load_transcript(s))


class TestCodexCommandFailures:
    """A failed Codex command is structured data, not just prose in an
    output, so get --format json can count it as it counts Claude's
    is_error."""

    def _entries(self, tmp_path, records):
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(f, records)
        s = Session(id="cx-1", provider="codex", content_path=str(f))
        return load_transcript(s).entries

    @staticmethod
    def _item(status, code, cmd, out="", **extra):
        return {
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "item": {
                    "type": "CommandExecution",
                    "command": cmd,
                    "status": status,
                    "exit_code": code,
                    "aggregated_output": out,
                    **extra,
                },
            },
        }

    def test_a_failed_command_inside_a_script_is_its_own_entry(self, tmp_path):
        """Code mode runs many commands per tool call and its output says only
        "Script completed": per-command items are the only record of which
        one failed. A command that succeeded adds no entry."""
        entries = self._entries(
            tmp_path,
            [
                self._item("completed", 0, ["/bin/zsh", "-lc", "ls"], "a\n"),
                self._item("failed", 2, ["/bin/zsh", "-lc", "herdr pane"], "usage\n"),
                self._item("failed", None, "make check"),
                self._item(
                    "failed", 1, [r"C:\bin\pwsh.exe", "-NoProfile", "-Command", "rg x"]
                ),
                {
                    "type": "response_item",
                    "payload": {
                        "type": "custom_tool_call_output",
                        "output": [{"type": "input_text", "text": "Script completed"}],
                    },
                },
            ],
        )
        assert [(e.text, e.metadata) for e in entries[:2]] == [
            (
                "herdr pane [exit 2]\nusage",
                {"kind": "command", "is_error": True, "exit_code": 2},
            ),
            ("make check [failed]", {"kind": "command", "is_error": True}),
        ]
        assert entries[2].text == "rg x [exit 1]"
        assert entries[3].metadata == {"kind": "output"}
        assert len(entries) == 4

    def test_a_listed_output_reads_as_its_text_not_its_json(self, tmp_path):
        """Code-mode outputs are lists of content items. Serialized whole they
        read as JSON -- literal backslash-n wherever the tool printed a line
        break, in every snippet. An image item must not reach the text."""
        entries = self._entries(
            tmp_path,
            [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "function_call_output",
                        "output": [
                            {
                                "type": "input_text",
                                "text": "Script completed\nOutput:\n",
                            },
                            {"type": "input_image", "image_url": "data:image/png;AAAA"},
                            {"type": "input_text", "text": "line one\nline two\n"},
                        ],
                    },
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "custom_tool_call_output",
                        "output": {"unexpected": "shape"},
                    },
                },
            ],
        )
        assert [e.text for e in entries] == [
            "Script completed\nOutput:\nline one\nline two\n",
            '{"unexpected": "shape"}',
        ]

    @pytest.mark.parametrize(
        ("output", "meta"),
        [
            (
                "Exit code: 2\nWall time: 0 seconds\nOutput:\nboom",
                {"kind": "output", "exit_code": 2, "is_error": True},
            ),
            (
                "Exit code: 0\nWall time: 0 seconds\nOutput:\nfine",
                {"kind": "output", "exit_code": 0},
            ),
            (
                (
                    "Chunk ID: 9\nWall time: 0.8 seconds\nProcess exited with code 1\n"
                    "Original token count: 3\nOutput:\nnope"
                ),
                {"kind": "output", "exit_code": 1, "is_error": True},
            ),
            (
                (
                    "Command: /bin/zsh -lc 'make'\nChunk ID: 9\nWall time: 0\n"
                    "Process exited with code 127\nOutput:\n"
                ),
                {"kind": "output", "exit_code": 127, "is_error": True},
            ),
            (
                # The body may print the phrase too; only the header counts.
                (
                    "Chunk ID: 9\nWall time: 0\nProcess exited with code 0\n"
                    "Output:\nProcess exited with code 5"
                ),
                {"kind": "output", "exit_code": 0},
            ),
            (
                # Still running: no exit code yet, so none is claimed.
                (
                    "Chunk ID: 9\nWall time: 0\nProcess running with session ID 3\n"
                    "Output:\n"
                ),
                {"kind": "output"},
            ),
            (
                json.dumps(
                    {
                        "output": '"exit_code":0 in the text',
                        "metadata": {"exit_code": 1, "duration_seconds": 0.1},
                    }
                ),
                {"kind": "output", "exit_code": 1, "is_error": True},
            ),
            (
                # Code mode, when it is the script that failed: here over a
                # command, as every non-zero exit does it on Windows.
                (
                    "Script failed\nWall time 0.4 seconds\nOutput:\nScript error:\n"
                    "Exit code: 3\nWall time: 0.3 seconds\nOutput:\nboom"
                ),
                {"kind": "output", "exit_code": 3, "is_error": True},
            ),
            (
                "Script failed\nWall time 0 seconds\nOutput:\nScript error:\nno such x",
                {"kind": "output", "is_error": True},
            ),
            (
                # What it printed first need not end its line.
                (
                    "Script failed\nWall time 0 seconds\nOutput:\ndone"
                    "Script error:\nExit code: 3\nWall time: 0 seconds\nOutput:\n"
                ),
                {"kind": "output", "exit_code": 3, "is_error": True},
            ),
            ("Script completed\nOutput:\nExit code: 3", {"kind": "output"}),
            (
                # Python will not read a number of over 4,300 digits.
                "Exit code: " + "1" * 5000,
                {"kind": "output", "exit_code": 1111111111, "is_error": True},
            ),
            ("plain file contents", {"kind": "output"}),
        ],
    )
    def test_a_single_command_output_carries_its_exit_code(
        self, tmp_path, output, meta
    ):
        """Older tool outputs ran one command each, so the output's exit code
        is the command's and a boolean on it is accurate."""
        (entry,) = self._entries(
            tmp_path,
            [
                {
                    "type": "response_item",
                    "payload": {"type": "function_call_output", "output": output},
                }
            ],
        )
        assert entry.metadata == meta


class TestCodexCopiedHistory:
    """A spawned child's rollout opens with its spawner's history. Only the
    child's own turns are its transcript; the end-to-end case is pinned by
    the subagents fixture."""

    SPAWN = "2026-09-13T20:48:43.124Z"  # 1789332523

    def _rollout(self, tmp_path, *, marker=True, own_started=1789332523, ts=SPAWN):
        meta = {"id": "child", "timestamp": ts}
        if marker:
            meta["subagent_history_start_ordinal"] = 20
        records = [
            {"type": "session_meta", "payload": meta},
            {"type": "session_meta", "payload": {"id": "spawner"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "task_started",
                    "turn_id": "t-old",
                    "started_at": 1789332515,
                },
            },
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "the root's prompt"},
            },
            {
                "type": "event_msg",
                "payload": {"type": "task_started", "turn_id": "t-own"}
                | ({"started_at": own_started} if own_started is not None else {}),
            },
            {
                "type": "event_msg",
                "payload": {"type": "agent_message", "message": "the child's answer"},
            },
        ]
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(f, records)
        return f

    def _texts(self, f, kind="thread_spawn"):
        s = Session(
            id="child", provider="codex", content_path=str(f), subagent_kind=kind
        )
        return [e.text for e in load_transcript(s).entries]

    def test_only_the_childs_own_turns_are_its_transcript(self, tmp_path):
        assert self._texts(self._rollout(tmp_path)) == ["the child's answer"]

    def test_a_child_without_the_marker_reads_whole(self, tmp_path):
        """Older children copy nothing; the field is what says a copy exists."""
        f = self._rollout(tmp_path, marker=False)
        assert self._texts(f) == ["the root's prompt", "the child's answer"]

    def test_only_spawned_children_are_filtered(self, tmp_path):
        f = self._rollout(tmp_path)
        assert self._texts(f, kind="") == ["the root's prompt", "the child's answer"]

    @pytest.mark.parametrize(
        ("own_started", "ts"),
        [(None, SPAWN), (1789332523, "not a time")],
    )
    def test_an_unreadable_boundary_keeps_text_rather_than_losing_it(
        self, tmp_path, own_started, ts
    ):
        """A task_started without started_at, or a creation time that will not
        parse, ends the skip at once: the copy shows, as it did before, and
        the child's own turns are never the ones lost."""
        texts = self._texts(self._rollout(tmp_path, own_started=own_started, ts=ts))
        assert texts[-1] == "the child's answer"

    def test_a_guardians_quoted_prompt_is_system_not_user(self, tmp_path):
        """A Guardian review thread's prompt quotes its parent's history; it
        must not read as the guardian's user saying the parent's words."""
        f = tmp_path / "g.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "quoted ask"}],
                    },
                },
                {
                    "type": "event_msg",
                    "payload": {"type": "agent_message", "message": "allow"},
                },
            ],
        )
        s = Session(id="g", provider="codex", content_path=str(f))
        s.subagent_kind = "guardian"
        assert [(e.role, e.text) for e in load_transcript(s).entries] == [
            ("system", "quoted ask"),
            ("assistant", "allow"),
        ]
        s.subagent_kind = ""
        assert load_transcript(s).entries[0].role == "user"

    def test_a_naive_creation_time_is_utc(self):
        assert transcript_mod._epoch_second("2026-09-13T20:48:43.124") == 1789332523
        assert transcript_mod._epoch_second(self.SPAWN) == 1789332523


class TestCodexParser:
    def codex_session(self, path: Path) -> Session:
        return Session(id="cx-1", provider="codex", content_path=str(path))

    def test_event_msg_envelope_and_bare_messages(self, tmp_path):
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "event_msg",
                    "timestamp": "2026-06-01T09:00:00Z",
                    "payload": {"type": "user_message", "message": "hello codex"},
                },
                {
                    "type": "event_msg",
                    "payload": {"type": "agent_message", "message": "hello user"},
                },
                {
                    "type": "user_message",
                    "content": [{"type": "input_text", "text": "bare event"}],
                },
                {"type": "agent_message", "message": "bare reply"},
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("user", "hello codex"),
            ("assistant", "hello user"),
            ("user", "bare event"),
            ("assistant", "bare reply"),
        ]
        assert t.entries[0].timestamp == "2026-06-01T09:00:00Z"

    def test_response_item_assistant_message_and_tools(self, tmp_path):
        f = tmp_path / "r.jsonl"
        long_args = json.dumps({"cmd": "x" * 600})
        long_output = "y" * 1200 + " NEEDLE-OUT"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "answer text"}],
                    },
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "function_call",
                        "name": "shell",
                        "arguments": long_args,
                    },
                },
                {
                    "type": "response_item",
                    "payload": {"type": "function_call_output", "output": long_output},
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "custom_tool_call",
                        "name": "apply_patch",
                        "input": "patch body",
                    },
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "custom_tool_call_output",
                        "output": "patched ok",
                    },
                },
                {
                    "type": "response_item",
                    "payload": {"type": "reasoning", "encrypted_content": "opaque"},
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        roles = [e.role for e in t.entries]
        assert roles == ["assistant", "tool", "tool", "tool", "tool"]
        # Completeness regression: the old renderer cut args at 300 and
        # output at 500 chars — the service must keep everything.
        assert t.entries[1].text == f"shell({long_args})"
        assert t.entries[2].text == long_output
        assert t.entries[1].metadata["kind"] == "call"
        assert t.entries[2].metadata == {"kind": "output"}
        assert t.entries[3].text == "apply_patch(patch body)"
        assert t.entries[4].text == "patched ok"

    def test_agent_message_response_item_pair_deduped(self, tmp_path):
        """Codex records each assistant turn twice (event_msg agent_message
        + response_item message, ms apart); only one entry must survive."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "event_msg",
                    "timestamp": "2026-06-08T15:51:59.689Z",
                    "payload": {"type": "agent_message", "message": "the HUD was real"},
                },
                {
                    "type": "response_item",
                    "timestamp": "2026-06-08T15:51:59.695Z",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "the HUD was real"}
                        ],
                    },
                },
                {
                    "type": "event_msg",
                    "payload": {"type": "user_message", "message": "thanks"},
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("assistant", "the HUD was real"),
            ("user", "thanks"),
        ]
        # The kept entry is the first of the pair (its timestamp wins).
        assert t.entries[0].timestamp == "2026-06-08T15:51:59.689Z"

    def test_identical_answers_across_turns_survive_dedup(self, tmp_path):
        """Only *adjacent* assistant repeats are duplicates; the same
        answer re-given after an intervening turn must be kept."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "event_msg",
                    "payload": {"type": "agent_message", "message": "Implemented."},
                },
                {
                    "type": "event_msg",
                    "payload": {"type": "user_message", "message": "again please"},
                },
                {
                    "type": "event_msg",
                    "payload": {"type": "agent_message", "message": "Implemented."},
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("assistant", "Implemented."),
            ("user", "again please"),
            ("assistant", "Implemented."),
        ]

    def test_dedup_applies_to_search_counts_and_indices(self, tmp_path):
        """search goes through the same entry stream: the duplicated turn
        must count once, and entry indices must match get's."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "event_msg",
                    "payload": {"type": "agent_message", "message": "rare gemsbok"},
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "rare gemsbok"}],
                    },
                },
            ],
        )
        r = search_session(self.codex_session(f), "gemsbok")
        assert r.match_count == 1
        assert r.total_entries == 1
        assert r.matches[0].entry_index == 0

    def test_legacy_output_item_done_and_patch_apply(self, tmp_path):
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "legacy text"}],
                    },
                },
                {"type": "patch_apply_end", "stdout": "Done it\n"},
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("assistant", "legacy text"),
            ("tool", "Done it"),
        ]
        assert t.entries[1].metadata == {"kind": "output"}

    def test_malformed_event_msg_payload_skipped_without_crash(self, tmp_path):
        """Null or non-dict event_msg.payload must be skipped, not crash."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "event_msg",
                    "timestamp": "t1",
                    "payload": {"type": "user_message", "message": "first good"},
                },
                {"type": "event_msg", "payload": None},
                {"type": "event_msg", "payload": "just a string"},
                {"type": "event_msg", "payload": 42},
                {
                    "type": "event_msg",
                    "timestamp": "t2",
                    "payload": {"type": "agent_message", "message": "second good"},
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("user", "first good"),
            ("assistant", "second good"),
        ]
        assert t.warnings == []
        assert t.entries[0].timestamp == "t1"
        assert t.entries[1].timestamp == "t2"

    # ------------------------------------------------------------------
    # The three eras of a Codex user turn. Which vocabulary a rollout uses
    # depends on its thread history mode, and no single one appears in every
    # file, so each is covered here on its own and in the pairings that occur.
    # ------------------------------------------------------------------

    def response_user(self, text: str) -> dict:
        return {
            "type": "response_item",
            "timestamp": "2026-06-01T09:00:00Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        }

    def item_completed_user(self, text: str) -> dict:
        return {
            "type": "event_msg",
            "timestamp": "2026-06-01T09:00:01Z",
            "payload": {
                "type": "item_completed",
                "item": {
                    "type": "UserMessage",
                    "id": "item-1",
                    "content": [{"type": "text", "text": text}],
                },
            },
        }

    def event_user(self, text: str) -> dict:
        return {
            "type": "event_msg",
            "timestamp": "2026-06-01T09:00:01Z",
            "payload": {"type": "user_message", "message": text},
        }

    def test_response_item_user_turn_is_the_only_record_in_a_paginated_rollout(
        self, tmp_path
    ):
        """A rollout with neither canonical vocabulary still yields its turns.

        128 of 784 real rollouts look like this. Before the response item was
        parsed, searching them for anything the user typed returned nothing.
        """
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                self.response_user("clean out any duplication from the fallback"),
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "will do"}],
                    },
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("user", "clean out any duplication from the fallback"),
            ("assistant", "will do"),
        ]
        assert t.entries[0].timestamp == "2026-06-01T09:00:00Z"

    def test_item_completed_user_turn(self, tmp_path):
        """The paginated vocabulary: a UserMessage TurnItem. Its ``skill``
        parts name an invoked skill and carry no prose, so they add nothing."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "event_msg",
                    "timestamp": "2026-06-01T09:00:01Z",
                    "payload": {
                        "type": "item_completed",
                        "item": {
                            "type": "UserMessage",
                            "id": "item-1",
                            "content": [
                                {"type": "text", "text": "use the herdr skill"},
                                {"type": "skill", "name": "herdr", "path": "/x/y.md"},
                            ],
                        },
                    },
                },
                # Only UserMessage is taken: an AgentMessage item repeats the
                # response item the model returned.
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "item_completed",
                        "item": {"type": "AgentMessage", "id": "item-2"},
                    },
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("user", "use the herdr skill")
        ]

    def test_paired_response_item_is_dropped_by_source_not_by_text(self, tmp_path):
        """The legacy pairing, with texts that differ.

        19 real pairs are not text-identical — the response item carries extra
        model-context wrapping — so pairing on equality would leak them. The
        canonical event wins, and its text is the one kept.
        """
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                self.response_user("# Context from my IDE setup:\n\nship it"),
                self.event_user("ship it"),
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [("user", "ship it")]

    def test_paired_response_item_is_dropped_in_the_paginated_era_too(self, tmp_path):
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                self.response_user("ship it"),
                self.item_completed_user("ship it"),
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [("user", "ship it")]

    def test_pairing_survives_an_intervening_lifecycle_record(self, tmp_path):
        """Upstream does not promise the two records are adjacent, and a
        record that yields no entry must not break the pair."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                self.response_user("ship it"),
                {"type": "event_msg", "payload": {"type": "token_count", "total": 7}},
                {"type": "turn_context", "payload": {"cwd": "/tmp"}},
                self.event_user("ship it"),
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [(e.role, e.text) for e in t.entries] == [("user", "ship it")]

    def test_repeated_canonical_user_turns_are_never_collapsed(self, tmp_path):
        """A retry after an aborted turn repeats the text verbatim, and 60 of
        those exist in the real corpus. Only response→canonical collapses."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                self.event_user("try again"),
                self.event_user("try again"),
                self.response_user("and again"),
                self.response_user("and again"),
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [e.text for e in t.entries] == [
            "try again",
            "try again",
            "and again",
            "and again",
        ]

    def test_injected_context_is_not_indexed(self, tmp_path):
        """Codex presents its own injected context as role=user. Indexing it
        would match every session in a repository on its AGENTS.md."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                self.response_user("# AGENTS.md instructions for /repo\n\nbe careful"),
                self.response_user("<environment_context>\n <cwd>/repo</cwd>"),
                self.response_user('<codex_internal_context source="goal">\ngoal'),
                # Not injected: the image prefix opens a real question, and
                # dropping it would lose the question with it.
                self.response_user("<image name=[Image #1]></image>why the dupes?"),
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [e.text for e in t.entries] == [
            "<image name=[Image #1]></image>why the dupes?"
        ]

    def test_injected_context_still_loses_to_a_canonical_record(self, tmp_path):
        """The filter is a fallback-path rule. A human who genuinely opens a
        message that way is recorded canonically, and that record wins."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                self.response_user("<environment_context>\n <cwd>/repo</cwd>"),
                self.event_user("<environment_context> is what I want to discuss"),
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [e.text for e in t.entries] == [
            "<environment_context> is what I want to discuss"
        ]

    def test_response_item_user_image_only_yields_no_text(self, tmp_path):
        """An image part carries no searchable text. The record still counts
        as activity for discovery, which is tested there, not here."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": "data:x"}],
                    },
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert t.entries == []

    def test_developer_response_item_is_skipped(self, tmp_path):
        """role=developer carries the system prompt, not a turn."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "developer",
                        "content": [{"type": "input_text", "text": "<permissions>"}],
                    },
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "valid assistant"}],
                    },
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [e.role for e in t.entries] == ["assistant"]
        assert t.entries[0].text == "valid assistant"

    # ------------------------------------------------------------------
    # Edge-case hardening (Task 2)
    # ------------------------------------------------------------------

    def test_response_item_null_and_scalar_payload_skipped(self, tmp_path):
        """response_item with null or non-dict payload must not crash."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "before"}],
                    },
                },
                {"type": "response_item", "payload": None},
                {"type": "response_item", "payload": "scalar string"},
                {"type": "response_item", "payload": 99},
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "after"}],
                    },
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [e.text for e in t.entries] == ["before", "after"]

    def test_patch_apply_end_non_string_stdout(self, tmp_path):
        """patch_apply_end with non-string stdout must not crash and must
        skip entries for non-string truthy values."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "patch_apply_end", "stdout": "valid output\n"},
                {"type": "patch_apply_end", "stdout": 42},
                {"type": "patch_apply_end", "stdout": ["list", "output"]},
                {"type": "patch_apply_end", "stdout": {"key": "val"}},
                {"type": "patch_apply_end", "stdout": ""},
                {
                    "type": "user_message",
                    "content": [{"type": "input_text", "text": "still alive"}],
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [e.text for e in t.entries] == ["valid output", "still alive"]

    def test_function_call_output_null_output_skipped(self, tmp_path):
        """function_call_output / custom_tool_call_output with null output
        must not yield a bogus 'null' string entry."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "function_call",
                        "name": "fn1",
                        "arguments": "{}",
                    },
                },
                {
                    "type": "response_item",
                    "payload": {"type": "function_call_output", "output": None},
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "function_call_output",
                        "output": "real result",
                    },
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "custom_tool_call",
                        "name": "tool1",
                        "input": "{}",
                    },
                },
                {
                    "type": "response_item",
                    "payload": {"type": "custom_tool_call_output", "output": None},
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "custom_tool_call_output",
                        "output": "real output",
                    },
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        # Should have tool calls and their real outputs, but no bogus "null" entries
        texts = [e.text for e in t.entries]
        assert "null" not in texts
        assert texts == ["fn1({})", "real result", "tool1({})", "real output"]

    # ------------------------------------------------------------------
    # Nested-field malformation hardening (Task 6)
    # ------------------------------------------------------------------

    def test_legacy_output_item_done_null_item_skipped(self, tmp_path):
        """response.output_item.done with null or scalar item must not crash."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "before"}],
                    },
                },
                {"type": "response.output_item.done", "item": None},
                {"type": "response.output_item.done", "item": "just a string"},
                {"type": "response.output_item.done", "item": 42},
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "after"}],
                    },
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [e.text for e in t.entries] == ["before", "after"]

    def test_response_item_assistant_null_content_skipped(self, tmp_path):
        """response_item assistant message with null/scalar content must
        not crash, and surrounding valid events still parse."""
        f = tmp_path / "r.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "before"}],
                    },
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": None,
                    },
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": "a scalar string",
                    },
                },
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "after"}],
                    },
                },
            ],
        )
        t = load_transcript(self.codex_session(f))
        assert [e.text for e in t.entries] == ["before", "after"]


def make_opencode_db(home: Path) -> Path:
    """Create a minimal opencode DB with one session and rich parts."""
    import sqlite3

    db_path = home / ".local" / "share" / "opencode" / "opencode.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, "
        "time_created INTEGER, time_updated INTEGER, data TEXT)"
    )
    conn.execute(
        "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, "
        "session_id TEXT, time_created INTEGER, time_updated INTEGER, "
        "data TEXT)"
    )
    long_out = "v" * 800 + " END"
    rows = [
        (
            "m1",
            "ses_1",
            1,
            json.dumps({"role": "user"}),
            "p1",
            json.dumps({"type": "text", "text": "please fix auth"}),
        ),
        (
            "m2",
            "ses_1",
            2,
            json.dumps({"role": "assistant"}),
            "p2",
            json.dumps({"type": "text", "text": "fixing now"}),
        ),
        (
            "m3",
            "ses_1",
            3,
            json.dumps({"role": "assistant"}),
            "p3",
            json.dumps(
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "pytest -q"},
                        "output": long_out,
                    },
                }
            ),
        ),
        (
            "m4",
            "ses_1",
            4,
            json.dumps({"role": "assistant"}),
            "p4",
            json.dumps({"type": "step-start", "snapshot": "SECRET-SNAP"}),
        ),
    ]
    for mid, sid, ts, mdata, pid, pdata in rows:
        conn.execute(
            "INSERT INTO message VALUES (?, ?, ?, ?, ?)", (mid, sid, ts, ts, mdata)
        )
        conn.execute(
            "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)", (pid, mid, sid, ts, ts, pdata)
        )
    conn.commit()
    conn.close()
    return db_path


class TestOpencodeParser:
    def test_text_and_tool_parts_complete(self, tmp_path):
        make_opencode_db(tmp_path)
        s = Session(id="ses_1", provider="opencode")
        with (
            patch("session_browser.transcript.Path.home", return_value=tmp_path),
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
        ):
            t = load_transcript(s)
        assert [(e.role, e.text) for e in t.entries[:2]] == [
            ("user", "please fix auth"),
            ("assistant", "fixing now"),
        ]
        call, output = t.entries[2:4]
        assert (call.role, call.text) == ("tool", 'bash({"command": "pytest -q"})')
        # Never cut: truncation is a display-level concern.
        assert (output.role, output.text) == ("tool", "v" * 800 + " END")
        # step-start parts are internal state: never an entry.
        assert len(t.entries) == 4
        assert all("SECRET-SNAP" not in e.text for e in t.entries)

    def test_missing_db_is_unreadable(self, tmp_path):
        s = Session(id="ses_1", provider="opencode")
        with (
            patch(
                "session_browser.discovery.Path.home", return_value=tmp_path / "void"
            ),
            pytest.raises(TranscriptUnreadable),
        ):
            load_transcript(s)

    # ------------------------------------------------------------------
    # Non-dict JSON guard gap (Task 6)
    # ------------------------------------------------------------------

    def test_non_dict_msg_data_falls_back_to_system_role(self, tmp_path):
        """message.data that is valid JSON but not a dict must not crash
        and should fall back to role='system'."""
        db_path = tmp_path / ".local" / "share" / "opencode" / "opencode.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, "
            "time_created INTEGER, time_updated INTEGER, data TEXT)"
        )
        conn.execute(
            "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, "
            "session_id TEXT, time_created INTEGER, time_updated INTEGER, "
            "data TEXT)"
        )
        # msg_data is a JSON string (valid JSON but not a dict)
        conn.execute(
            "INSERT INTO message VALUES ('m1', 'ses_nd1', 1, 1, ?)",
            (json.dumps("not a dict"),),
        )
        conn.execute(
            "INSERT INTO part VALUES ('p1', 'm1', 'ses_nd1', 1, 1, ?)",
            (json.dumps({"type": "text", "text": "hello from non-dict msg"}),),
        )
        conn.commit()
        conn.close()
        s = Session(id="ses_nd1", provider="opencode")
        with (
            patch("session_browser.transcript.Path.home", return_value=tmp_path),
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
        ):
            t = load_transcript(s)
        assert len(t.entries) == 1
        assert t.entries[0].role == "system"
        assert t.entries[0].text == "hello from non-dict msg"

    def test_unparseable_msg_data_falls_back_to_system_role(self, tmp_path):
        """message.data that cannot be parsed at all must fall back to
        role='system', never to a speaking role.

        Covers the ``except (JSONDecodeError, TypeError)`` arm, which the
        non-dict test above does not reach: that one parses successfully and
        fails the isinstance check. Both arms exist, and both must land on
        'system'.

        The role matters more than the recovery. ``--role user`` is documented
        as human speech only, so a corrupt message row surfacing as a user turn
        would put words that nobody typed into the intent trail — the exact
        misclassification shape behind 3bc9bc7 and 529f179.
        """
        db_path = tmp_path / ".local" / "share" / "opencode" / "opencode.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, "
            "time_created INTEGER, time_updated INTEGER, data TEXT)"
        )
        conn.execute(
            "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, "
            "session_id TEXT, time_created INTEGER, time_updated INTEGER, "
            "data TEXT)"
        )
        # Truncated JSON — json.loads raises JSONDecodeError.
        conn.execute(
            "INSERT INTO message VALUES ('m1', 'ses_bad', 1, 1, ?)",
            ('{"role": "user"',),
        )
        conn.execute(
            "INSERT INTO part VALUES ('p1', 'm1', 'ses_bad', 1, 1, ?)",
            (json.dumps({"type": "text", "text": "from truncated msg"}),),
        )
        # NULL data — json.loads(None) raises TypeError.
        conn.execute("INSERT INTO message VALUES ('m2', 'ses_bad', 2, 2, NULL)")
        conn.execute(
            "INSERT INTO part VALUES ('p2', 'm2', 'ses_bad', 2, 2, ?)",
            (json.dumps({"type": "text", "text": "from null msg"}),),
        )
        conn.commit()
        conn.close()
        s = Session(id="ses_bad", provider="opencode")
        with (
            patch("session_browser.transcript.Path.home", return_value=tmp_path),
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
        ):
            t = load_transcript(s)
        assert [(e.role, e.text) for e in t.entries] == [
            ("system", "from truncated msg"),
            ("system", "from null msg"),
        ]

    def test_non_dict_part_data_skipped_gracefully(self, tmp_path):
        """part.data that is valid JSON but not a dict must be skipped
        without crashing; surrounding valid content still parsed."""
        db_path = tmp_path / ".local" / "share" / "opencode" / "opencode.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, "
            "time_created INTEGER, time_updated INTEGER, data TEXT)"
        )
        conn.execute(
            "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, "
            "session_id TEXT, time_created INTEGER, time_updated INTEGER, "
            "data TEXT)"
        )
        conn.execute(
            "INSERT INTO message VALUES ('m1', 'ses_nd2', 1, 1, ?)",
            (json.dumps({"role": "user"}),),
        )
        # valid part before the bad one
        conn.execute(
            "INSERT INTO part VALUES ('p1', 'm1', 'ses_nd2', 1, 1, ?)",
            (json.dumps({"type": "text", "text": "before"}),),
        )
        # part.data is a JSON array (valid JSON but not a dict)
        conn.execute(
            "INSERT INTO part VALUES ('p2', 'm1', 'ses_nd2', 2, 2, ?)",
            (json.dumps(["not", "a", "dict"]),),
        )
        # valid part after the bad one
        conn.execute(
            "INSERT INTO part VALUES ('p3', 'm1', 'ses_nd2', 3, 3, ?)",
            (json.dumps({"type": "text", "text": "after"}),),
        )
        conn.commit()
        conn.close()
        s = Session(id="ses_nd2", provider="opencode")
        with (
            patch("session_browser.transcript.Path.home", return_value=tmp_path),
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
        ):
            t = load_transcript(s)
        assert [e.text for e in t.entries] == ["before", "after"]
        assert t.warnings == []


# When the first message of a make_opencode_v2_db session was written. Each
# message is a second after the last, and each piece of one 10 ms after that.
OC_T0 = 1792348000000


def make_opencode_v2_db(
    home: Path, sessions: dict[str, dict], *, part_table: bool = False
) -> Path:
    """An OpenCode v2 database: session_v2 + session_message, no v1 tables.

    *sessions* maps an id to ``{"messages": [(type, data), ...]}`` plus any
    session_v2 column to override (title, parent_id, fork_session_id, agent).
    The columns are the subset of the real 2.x schema that discovery reads;
    a real database carries thirty more, none of them consulted.

    With *part_table* it is a database that also has session_part, and a
    message may be ``(type, data, [piece, ...])``, each piece a row there.
    """
    db_path = home / ".local" / "share" / "opencode" / "opencode.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE project (id TEXT PRIMARY KEY, worktree TEXT NOT NULL, "
        "name TEXT, time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL, "
        "sandboxes TEXT NOT NULL DEFAULT '[]')"
    )
    conn.execute(
        "CREATE TABLE session_v2 (id TEXT PRIMARY KEY, project_id TEXT NOT NULL, "
        "parent_id TEXT, fork_session_id TEXT, slug TEXT NOT NULL, "
        "directory TEXT NOT NULL, title TEXT, version TEXT NOT NULL, agent TEXT, "
        "time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT "
        "NOT NULL, type TEXT NOT NULL, seq INTEGER NOT NULL, time_created "
        "INTEGER NOT NULL, time_updated INTEGER NOT NULL, data TEXT NOT NULL)"
    )
    if part_table:
        conn.execute(
            "CREATE TABLE session_part (message_id TEXT NOT NULL, session_id TEXT "
            "NOT NULL, ordinal INTEGER NOT NULL, type TEXT NOT NULL, call_id TEXT, "
            "time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL, "
            "data TEXT NOT NULL, PRIMARY KEY (message_id, ordinal))"
        )
    conn.execute(
        "INSERT INTO project VALUES ('p1', '/Users/test/proj', NULL, 1, 1, '[]')"
    )
    for n, (sid, spec) in enumerate(sessions.items()):
        conn.execute(
            "INSERT INTO session_v2 (id, project_id, parent_id, fork_session_id, "
            "slug, directory, title, version, agent, time_created, time_updated) "
            "VALUES (?, 'p1', ?, ?, ?, '/Users/test/proj', ?, '2.2.4', ?, ?, ?)",
            (
                sid,
                spec.get("parent_id"),
                spec.get("fork_session_id"),
                f"slug-{n}",
                spec.get("title", f"title {sid}"),
                spec.get("agent", "build"),
                OC_T0 + n,
                OC_T0 + 100000 + n,
            ),
        )
        # Out of seq order on purpose: seq, not rowid, is the order.
        msgs = list(enumerate(spec.get("messages", []), start=1))
        for seq, (mtype, data, *parts) in reversed(msgs):
            mid, at = f"{sid}-{seq}", OC_T0 + seq * 1000
            conn.execute(
                "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?, ?)",
                (mid, sid, mtype, seq, at, at, json.dumps(data)),
            )
            for ordinal, piece in reversed(list(enumerate(*parts or [()]))):
                conn.execute(
                    "INSERT INTO session_part VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        mid,
                        sid,
                        ordinal,
                        piece["type"],
                        piece.get("id"),
                        at + ordinal * 10,
                        at + ordinal * 10 + 5,
                        json.dumps(piece),
                    ),
                )
    conn.commit()
    conn.close()
    return db_path


def make_opencode_v1_db(home: Path, messages: list[tuple[dict, list[dict]]]) -> None:
    """An OpenCode 1.x database holding one session, ses_1, of *messages*:
    each a message's data and the data of its parts, timed as
    make_opencode_v2_db times them."""
    db_path = home / ".local" / "share" / "opencode" / "opencode.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, "
        "time_created INTEGER, time_updated INTEGER, data TEXT)"
    )
    conn.execute(
        "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, "
        "session_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT)"
    )
    for seq, (data, parts) in enumerate(messages, start=1):
        mid, at = f"m{seq}", OC_T0 + seq * 1000
        conn.execute(
            "INSERT INTO message VALUES (?, 'ses_1', ?, ?, ?)",
            (mid, at, at, json.dumps(data)),
        )
        for n, part in enumerate(parts):
            conn.execute(
                "INSERT INTO part VALUES (?, ?, 'ses_1', ?, ?, ?)",
                (f"{mid}-p{n}", mid, at + n * 10, at + n * 10 + 5, json.dumps(part)),
            )
    conn.commit()
    conn.close()


def _v1_tool(name: str, status: str, call_id: str = "", **state) -> dict:
    return {
        "type": "tool",
        "tool": name,
        "callID": call_id or f"call_{name}",
        "state": {"status": status, **state},
    }


def _v2_tool(name: str, status: str, time: dict | None = None, **state) -> dict:
    piece = {
        "type": "tool",
        "id": f"call_{name}",
        "name": name,
        "executed": False,
        "state": {"status": status, **state},
    }
    if time is not None:
        piece["time"] = time
    return piece


# The three ways a database has kept a conversation. Whatever a test writes
# through _opencode_in must read the same from each.
OPENCODE_SHAPES = ("v1", "v2 inline", "v2 parts")


def _opencode_in(shape: str, home: Path, prompt: str, reply: list[dict]) -> Session:
    """ses_1 stored as *shape*: *prompt*, then one reply made of *reply*'s
    pieces, spelled as v2 spells them."""
    if shape == "v1":
        parts = []
        for piece in reply:
            if piece["type"] == "tool":
                state = dict(piece["state"])
                blocks = state.pop("content", None)
                if blocks is not None:
                    state["output"] = "".join(b["text"] for b in blocks)
                if "error" in state:
                    state["error"] = state["error"]["message"]
                if "time" in piece:
                    ran = piece["time"]
                    state["time"] = {"start": ran["created"]}
                    if "completed" in ran:
                        state["time"]["end"] = ran["completed"]
                piece = _v1_tool(piece["name"], call_id=piece["id"], **state)
            parts.append(piece)
        make_opencode_v1_db(
            home,
            [
                ({"role": "user"}, [{"type": "text", "text": prompt}]),
                ({"role": "assistant"}, parts),
            ],
        )
    elif shape == "v2 inline":
        messages = [("user", {"text": prompt}), ("assistant", {"content": reply})]
        make_opencode_v2_db(home, {"ses_1": {"messages": messages}})
    else:
        messages = [("user", {"text": prompt}), ("assistant", {"content": []}, reply)]
        make_opencode_v2_db(home, {"ses_1": {"messages": messages}}, part_table=True)
    return Session(id="ses_1", provider="opencode")


def _oc_iso(ms: int) -> str:
    """*ms* after OC_T0 as an OpenCode entry spells it."""
    return datetime.fromtimestamp((OC_T0 + ms) / 1000, tz=UTC).isoformat()


def test_opencode_entries_of_one_minute_cost_one_calendar_date(monkeypatch):
    """Every search formats all of them again. The loop probe cannot hold this:
    the date is worked out in C, so doing it per entry is fewer opcodes."""
    stamps = [OC_T0 // 60_000 * 60_000 + ms for ms in (0, 7, 1000, 59_999)]
    dated = []
    convert = transcript_mod._epoch_ms_to_iso
    monkeypatch.setattr(
        transcript_mod, "_epoch_ms_to_iso", lambda ms: dated.append(ms) or convert(ms)
    )
    transcript_mod._opencode_minute.cache_clear()
    assert [transcript_mod._opencode_time(ms) for ms in stamps] == [
        convert(ms) for ms in stamps
    ]
    assert len(dated) == 1
    assert transcript_mod._opencode_time(10**20, OC_T0) == ""  # no such year
    assert transcript_mod._opencode_time(None, 0, OC_T0) == _oc_iso(0)
    assert transcript_mod._opencode_time(-1) == convert(-1)


def _text_blocks(*texts: str) -> list[dict]:
    return [{"type": "text", "text": text} for text in texts]


@pytest.mark.parametrize("shape", OPENCODE_SHAPES)
@pytest.mark.parametrize(
    ("tool", "outputs"),
    [
        (
            _v2_tool("read", "completed", input={}, content=_text_blocks("ok")),
            [("ok", {})],
        ),
        # The shell finishes "completed" whatever its command returned.
        (
            _v2_tool(
                "shell",
                "completed",
                input={},
                content=_text_blocks("fine"),
                metadata={"exit": 0},
            ),
            [("fine", {"exit_code": 0})],
        ),
        (
            _v2_tool(
                "shell",
                "completed",
                input={},
                content=_text_blocks("no such pen"),
                metadata={"exit": 2},
            ),
            [("no such pen", {"exit_code": 2, "is_error": True})],
        ),
        # A silent failure: the mark has nowhere else to live.
        (
            _v2_tool("shell", "completed", input={}, content=[], metadata={"exit": 1}),
            [("", {"exit_code": 1, "is_error": True})],
        ),
        # A silent success: finished, which a lone call would not say.
        (
            _v2_tool("shell", "completed", input={}, content=[], metadata={"exit": 0}),
            [("", {"exit_code": 0})],
        ),
        # No text and no mark: nothing for an entry to hold.
        (_v2_tool("glob", "completed", input={}, content=[]), []),
        (
            _v2_tool(
                "edit",
                "error",
                input={},
                error={"type": "tool.execution", "message": "old text not found"},
            ),
            [("old text not found", {"is_error": True})],
        ),
        # A code-mode script that failed: only its metadata says so.
        (
            _v2_tool(
                "execute",
                "completed",
                input={},
                content=_text_blocks("Error: no wombat"),
                metadata={"error": True},
            ),
            [("Error: no wombat", {"is_error": True})],
        ),
        # Never finished, even where it had printed something by then.
        (_v2_tool("shell", "pending", input={}), []),
        (
            _v2_tool("shell", "running", input={}, content=_text_blocks("half")),
            [],
        ),
        (
            _v2_tool("shell", "streaming", input={}, content=_text_blocks("ha")),
            [],
        ),
    ],
)
def test_opencode_splits_a_tool_call_from_its_output(tmp_path, shape, tool, outputs):
    """The same pair, or lone call, from every shape a database has kept."""
    session = _opencode_in(shape, tmp_path, "go", [tool])
    with (
        patch("session_browser.transcript.Path.home", return_value=tmp_path),
        patch("session_browser.discovery.Path.home", return_value=tmp_path),
    ):
        entries = load_transcript(session).entries[1:]
    name, call_id = tool["name"], tool["id"]
    assert [(e.role, e.text, e.metadata) for e in entries] == [
        ("tool", f"{name}({{}})", {"kind": "call", "tool": name, "id": call_id}),
        *(
            ("tool", text, {"kind": "output", "call_id": call_id, **extra})
            for text, extra in outputs
        ),
    ]


def test_an_opencode_output_of_two_texts_is_two_entries():
    # Joined, they would match a phrase that is in neither, and that the raw
    # prefilter would have ruled out.
    piece = _v2_tool(
        "shell",
        "completed",
        input={"command": "frob"},
        content=[
            *_text_blocks("no such pen"),
            {"type": "file", "uri": "data:image/png;base64,SECRET", "mime": "x"},
            *_text_blocks("Exit code: 3"),
        ],
        metadata={"exit": 3},
    )
    call, *outputs = transcript_mod._opencode_v2_piece_entries(piece)
    assert call.text == 'shell({"command": "frob"})'
    assert [e.text for e in outputs] == ["no such pen", "Exit code: 3"]
    assert all(e.metadata["is_error"] for e in outputs)


def test_an_opencode_1_part_that_is_not_an_object_yields_nothing():
    for raw in ("[1]", "not json", None, json.dumps({"type": "step-finish"})):
        assert list(_opencode_part_entries(raw, "assistant")) == []
    # A tool part with nothing in it is still a call.
    (call,) = _opencode_part_entries(json.dumps({"type": "tool"}), "assistant")
    assert (call.text, call.metadata) == ("?({})", {"kind": "call", "tool": "?"})


def test_an_opencode_1_part_with_no_time_takes_its_messages():
    part = json.dumps({"type": "text", "text": "three wombats"})
    message = ("ses_1", "m1", json.dumps({"role": "assistant"}), OC_T0 + 1000)
    entries = transcript_mod._opencode_entries_from_rows(
        [(*message, part, None), (*message, part, OC_T0 + 1010)]
    )
    assert [e.timestamp for e in entries] == [_oc_iso(1000), _oc_iso(1010)]


@pytest.mark.parametrize("shape", OPENCODE_SHAPES)
def test_opencode_entries_carry_their_times(tmp_path, shape):
    session = _opencode_in(
        shape,
        tmp_path,
        "count the wombats",
        [
            {"type": "text", "text": "looking"},
            _v2_tool(
                "read",
                "completed",
                time={"created": OC_T0 + 2300, "completed": OC_T0 + 2900},
                input={"path": "pen.txt"},
                content=[{"type": "text", "text": "three"}],
            ),
            # No end recorded: the output is as late as the call, at least.
            _v2_tool(
                "grep",
                "completed",
                time={"created": OC_T0 + 2950},
                input={},
                content=[{"type": "text", "text": "pen 4"}],
            ),
            # Recorded with no time of its own: its row's, or its message's.
            _v2_tool("glob", "pending", input={"pattern": "*"}),
        ],
    )
    with (
        patch("session_browser.transcript.Path.home", return_value=tmp_path),
        patch("session_browser.discovery.Path.home", return_value=tmp_path),
    ):
        t = load_transcript(session)
    # Pieces with no row of their own share the time of their message.
    row = 0 if shape == "v2 inline" else 10
    assert [(e.text.split("(")[0], e.timestamp) for e in t.entries] == [
        ("count the wombats", _oc_iso(1000)),
        ("looking", _oc_iso(2000)),
        ("read", _oc_iso(2300)),
        ("three", _oc_iso(2900)),
        ("grep", _oc_iso(2950)),
        ("pen 4", _oc_iso(2950)),
        ("glob", _oc_iso(2000 + row * 3)),
    ]
    text = render_text(t, timestamps=True)
    assert text.startswith("2026-")
    assert "Z Assistant: looking" in text


# A v2 session shaped like the real 2.x records it was taken from: a user
# prompt, an assistant turn that reasons, calls a tool that succeeds and one
# that fails, then answers, and the idle row that closes the turn.
V2_TURN = [
    (
        "user",
        {"time": {"created": 1}, "text": "please fix auth", "files": [], "agents": []},
    ),
    (
        "assistant",
        {
            "agent": "build",
            "content": [
                {"type": "reasoning", "text": "SECRET-REASONING", "state": {}},
                _v2_tool(
                    "read",
                    "completed",
                    input={"path": "auth.py"},
                    content=[{"type": "text", "text": "def login(): ..."}],
                ),
                _v2_tool(
                    "read",
                    "error",
                    input={"offset": 99, "path": "auth.py"},
                    error={"type": "unknown", "message": "Offset 99 is out of range"},
                ),
                {"type": "text", "text": "fixed the login check"},
            ],
        },
    ),
    ("idle", {"time": {"created": 9}, "outcome": "succeeded"}),
]


# A later 2.x keeps the pieces of a message as session_part rows, and the
# messages written before that as they were: both kinds in one database.
V2_MIXED = [
    ("user", {"text": "count the wombats"}),
    ("assistant", {"content": [{"type": "text", "text": "an old reply"}]}),
    ("user", {"text": "and now"}),
    (
        "assistant",
        {"content": []},
        [
            {"type": "reasoning", "text": "SECRET-REASONING quokka"},
            {"type": "text", "text": "looking for a numbat"},
            _v2_tool(
                "read",
                "completed",
                input={"path": "pen.txt"},
                content=[{"type": "text", "text": "three bilbies"}],
            ),
            {"type": "text", "text": "there are three"},
        ],
    ),
    # Never seen, and the rule if it ever is: the rows win.
    (
        "assistant",
        {"content": [{"type": "text", "text": "a stale list"}]},
        [{"type": "text", "text": "the rows"}],
    ),
    # A turn that failed before it said anything has neither.
    ("assistant", {"content": []}),
]


def _v2_rows(messages) -> list[tuple]:
    """(type, data) messages as _OPENCODE_ROWS_SQL reads them from a v2
    database with no part rows; data that is a string is taken as it is."""
    return [
        (
            "ses_1",
            f"m{n}",
            d if isinstance(d, str) else json.dumps(d),
            OC_T0 + n * 1000,
            None,
            None,
            mtype,
        )
        for n, (mtype, d) in enumerate(messages)
    ]


class TestOpencodeV2:
    """OpenCode 2.x replaced session / message / part with session_v2 and
    session_message. Every reader tries v1 and falls back to v2 on a missing
    table, so a v1 database runs exactly the statements it always did."""

    def _home(self, tmp_path):
        return (
            patch("session_browser.transcript.Path.home", return_value=tmp_path),
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
        )

    def test_the_model_is_spelled_as_opencode_takes_it(self, tmp_path):
        from session_browser.discovery import scan_opencode

        db = make_opencode_v2_db(
            tmp_path, {"ses_a": {}, "ses_b": {}, "ses_c": {}, "ses_d": {}}
        )
        conn = sqlite3.connect(str(db))
        conn.execute("ALTER TABLE session_v2 ADD COLUMN model TEXT")
        for sid, model in (
            ("ses_a", {"id": "deepseek-v4.1-flash-free", "providerID": "opencode"}),
            ("ses_b", {"id": "local-model"}),  # no provider recorded
            ("ses_c", "not json"),
        ):
            value = model if isinstance(model, str) else json.dumps(model)
            conn.execute("UPDATE session_v2 SET model = ? WHERE id = ?", (value, sid))
        conn.commit()
        conn.close()
        h1, h2 = self._home(tmp_path)
        with h1, h2:
            found = {s.id: s.model for s in scan_opencode()}
        assert found == {
            "ses_a": "opencode/deepseek-v4.1-flash-free",
            "ses_b": "local-model",
            "ses_c": None,
            "ses_d": None,
        }

    def test_an_install_from_before_the_model_column_keeps_its_sessions(self, tmp_path):
        # make_opencode_v2_db has no model column, as older 2.x installs.
        from session_browser.discovery import scan_opencode

        make_opencode_v2_db(tmp_path, {"ses_a": {}, "ses_b": {}})
        h1, h2 = self._home(tmp_path)
        with h1, h2:
            found = {s.id: s.model for s in scan_opencode()}
        assert found == {"ses_a": None, "ses_b": None}

    def test_discovery_reads_session_v2(self, tmp_path):
        from session_browser.discovery import scan_opencode

        make_opencode_v2_db(
            tmp_path,
            {
                "ses_root": {"title": "Root work", "messages": V2_TURN},
                "ses_child": {"parent_id": "ses_root", "agent": "general"},
                # A fork carries fork_session_id, never parent_id. Reading the
                # one as the other would file a continuation as a subagent.
                "ses_fork": {"fork_session_id": "ses_root"},
            },
        )
        h1, h2 = self._home(tmp_path)
        with h1, h2:
            found = {s.id: s for s in scan_opencode()}
        assert set(found) == {"ses_root", "ses_child", "ses_fork"}
        root = found["ses_root"]
        assert (root.summary, root.cwd, root.repository) == (
            "Root work",
            "/Users/test/proj",
            "proj",
        )
        assert (root.parent_id, root.subagent_kind) == ("", "")
        assert (found["ses_child"].parent_id, found["ses_child"].subagent_kind) == (
            "ses_root",
            "general",
        )
        assert (found["ses_fork"].parent_id, found["ses_fork"].subagent_kind) == (
            "",
            "",
        )

    def test_transcript_renders_the_pieces_v1_rendered(self, tmp_path):
        make_opencode_v2_db(tmp_path, {"ses_1": {"messages": V2_TURN}})
        h1, h2 = self._home(tmp_path)
        with h1, h2:
            t = load_transcript(Session(id="ses_1", provider="opencode"))
        assert [(e.role, e.text, e.metadata) for e in t.entries] == [
            ("user", "please fix auth", None),
            (
                "tool",
                'read({"path": "auth.py"})',
                {"kind": "call", "tool": "read", "id": "call_read"},
            ),
            (
                "tool",
                "def login(): ...",
                {"kind": "output", "call_id": "call_read"},
            ),
            (
                "tool",
                'read({"offset": 99, "path": "auth.py"})',
                {"kind": "call", "tool": "read", "id": "call_read"},
            ),
            (
                "tool",
                "Offset 99 is out of range",
                {"kind": "output", "call_id": "call_read", "is_error": True},
            ),
            ("assistant", "fixed the login check", None),
        ]
        # Reasoning and the idle row are bookkeeping, as v1's step parts are.
        assert all("SECRET-REASONING" not in e.text for e in t.entries)

    def test_unknown_rows_and_malformed_data_are_skipped(self):
        rows = _v2_rows(
            [
                ("user", "not json"),
                ("assistant", {"content": "not a list"}),
                ("assistant", "[1, 2]"),
                ("compaction", {"text": "SECRET-COMPACTION"}),
                ("user", {"text": "kept"}),
            ]
        )
        out = list(transcript_mod._opencode_v2_entries_from_rows(rows))
        assert [(e.role, e.text) for e in out] == [("user", "kept")]

    def test_a_background_subagents_result_reaches_its_parent(self):
        # OpenCode 2.3: the subagent tool returns at once, and the child's
        # answer arrives later in the parent as a 'synthetic' row.
        result = (
            '<subagent sessionID="ses_child" state="completed" '
            'description="count wombats">three wombats</subagent>'
        )
        rows = _v2_rows(
            [
                ("user", {"text": "count the wombats"}),
                ("assistant", {"content": [{"type": "text", "text": "spawned"}]}),
                (
                    "synthetic",
                    {
                        "text": result,
                        "metadata": {
                            "source": "subagent",
                            "childID": "ses_child",
                            "agent": "general",
                            "state": "completed",
                        },
                    },
                ),
                (
                    "assistant",
                    {"content": [{"type": "text", "text": "it found three"}]},
                ),
                ("idle", {"outcome": "succeeded"}),
            ]
        )
        out = list(transcript_mod._opencode_v2_entries_from_rows(rows))
        assert [(e.role, e.text) for e in out] == [
            ("user", "count the wombats"),
            ("assistant", "spawned"),
            ("system", result),
            ("assistant", "it found three"),
        ]
        assert out[2].metadata == {
            "kind": "injected",
            "subtype": "task_notification",
            "child_id": "ses_child",
        }
        assert out[2].timestamp == _oc_iso(2000)

    def _stored(self, tmp_path, messages, part_table, query="wombat"):
        """*messages* as ses_1's entries, checked against the bulk search's."""
        make_opencode_v2_db(
            tmp_path, {"ses_1": {"messages": messages}}, part_table=part_table
        )
        session = Session(id="ses_1", provider="opencode")
        h1, h2 = self._home(tmp_path)
        with h1, h2:
            entries = load_transcript(session).entries
            (found,) = search_sessions([session], query, keep_entries=True)
        assert found.entries == entries
        return entries

    @pytest.mark.parametrize("part_table", [False, True])
    def test_a_failed_turn_says_why(self, tmp_path, part_table):
        # The session has no reply, and without this did not say why. The
        # phrase searched for is only in the error, so the raw scan sees it.
        error = {
            "type": "provider.limit",
            "message": "The wombat allowance is used up.",
            "status": 429,
        }
        closed = {"created": OC_T0 + 2000, "completed": OC_T0 + 2400}
        entries = self._stored(
            tmp_path,
            [
                ("user", {"text": "count them"}),
                ("assistant", {"content": [], "error": error, "time": closed}),
                # The idle row repeats the error, which is one failure.
                ("idle", {"outcome": "failed", "error": error}),
            ],
            part_table,
        )
        assert [(e.role, e.text) for e in entries] == [
            ("user", "count them"),
            ("system", "The wombat allowance is used up."),
        ]
        assert entries[1].metadata == {
            "kind": "error",
            "is_error": True,
            "type": "provider.limit",
        }
        assert entries[1].timestamp == _oc_iso(2400)
        assert entry_matches_roles(entries[1], {"error"})

    def test_an_error_follows_what_the_message_had_said(self, tmp_path):
        said = [{"type": "text", "text": "counting"}]
        entries = self._stored(
            tmp_path,
            [
                ("assistant", {"content": [], "error": {"type": "wombat"}}, said),
                ("assistant", {"content": said, "error": {"message": "stopped"}}),
                ("assistant", {"content": said, "error": {}}),
                ("assistant", {"content": said, "error": "not an object"}),
            ],
            part_table=True,
        )
        # With no message the type is all there is to say, and vice versa.
        assert [e.text for e in entries] == [
            "counting",
            "wombat",
            "counting",
            "stopped",
            "counting",
            "counting",
        ]
        assert entries[3].metadata == {"kind": "error", "is_error": True}

    def test_a_turn_the_person_cancelled_is_not_an_error(self, tmp_path):
        # Its session's ending says interrupted, and Claude's own marker of a
        # cancel is not a failure either.
        error = {"type": "aborted", "message": "Step interrupted"}
        said = [{"type": "text", "text": "counting"}]
        _, entry = self._stored(
            tmp_path,
            [("assistant", {"content": [], "error": error}, said)],
            part_table=True,
            query="interrupted",
        )
        assert (entry.role, entry.text) == ("system", "Step interrupted")
        assert entry.metadata == {"kind": "injected", "subtype": "interrupted"}
        assert not entry_matches_roles(entry, {"error"})

    def test_a_background_shells_result_and_a_nudge_are_kept(self, tmp_path):
        result = (
            '<background-result kind="shell" id="sh_1" state="completed" '
            'command="frob --count">\nthree wombats\n</background-result>'
        )
        entries = self._stored(
            tmp_path,
            [
                (
                    "synthetic",
                    {
                        "text": result,
                        "description": "frob --count",
                        "metadata": {"source": "shell", "shellID": "sh_1", "exit": 0},
                    },
                ),
                ("synthetic", {"text": "Break the work into smaller pieces."}),
                ("synthetic", {"text": "", "metadata": {"source": "shell"}}),
                ("synthetic", {"metadata": {"source": "shell"}}),
            ],
            part_table=True,
        )
        assert [(e.role, e.text, e.metadata) for e in entries] == [
            (
                "system",
                result,
                {"kind": "injected", "subtype": "task_notification"},
            ),
            (
                "system",
                "Break the work into smaller pieces.",
                {"kind": "injected", "subtype": "system_reminder"},
            ),
        ]

    def test_a_finished_compactions_summary_is_kept(self, tmp_path):
        entries = self._stored(
            tmp_path,
            [
                (
                    "compaction",
                    {"status": "running", "reason": "auto", "summary": "half a wo"},
                ),
                (
                    "compaction",
                    {
                        "status": "completed",
                        "reason": "auto",
                        "summary": "Three wombats were counted.",
                    },
                ),
            ],
            part_table=True,
        )
        (entry,) = entries
        assert (entry.role, entry.text) == ("system", "Three wombats were counted.")
        assert entry.metadata == {"kind": "injected", "subtype": "continuation"}
        assert entry.timestamp == _oc_iso(2000)

    def test_skill_bodies_and_notices_are_not_what_anyone_said(self, tmp_path):
        entries = self._stored(
            tmp_path,
            [
                (
                    "user",
                    {
                        "text": "count wombats",
                        "skills": [{"name": "counting", "text": "SECRET-SKILL"}],
                    },
                ),
                ("system", {"text": "SECRET-NOTICE: skills changed"}),
            ],
            part_table=True,
        )
        assert [e.text for e in entries] == ["count wombats"]

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            # Prefilter-safe: the raw scan over session_message rules oc2 out.
            ("wombat", [("oc1", 1), ("oc2", 0), ("oc3", 2)]),
            # Non-ASCII forces the canonical scan of every session.
            ("café", [("oc1", 0), ("oc2", 1), ("oc3", 0)]),
        ],
    )
    def test_bulk_search(self, tmp_path, query, expected):
        def turn(text):
            return [("user", {"text": text}), ("idle", {"outcome": "succeeded"})]

        make_opencode_v2_db(
            tmp_path,
            {
                "oc1": {"messages": turn("alpha wombat")},
                "oc2": {"messages": turn("a café miss")},
                "oc3": {
                    "messages": [
                        ("user", {"text": "wombat?"}),
                        (
                            "assistant",
                            {"content": [{"type": "text", "text": "a wombat"}]},
                        ),
                    ]
                },
            },
        )
        sessions = [Session(id=s, provider="opencode") for s in ("oc1", "oc2", "oc3")]
        h1, h2 = self._home(tmp_path)
        with h1, h2:
            results = search_sessions(sessions, query, keep_entries=True)
        assert [(r.session.id, r.match_count) for r in results] == expected
        assert not any(r.unreadable for r in results)

    def test_pieces_come_from_their_rows_or_from_the_message(self, tmp_path):
        make_opencode_v2_db(
            tmp_path, {"ses_1": {"messages": V2_MIXED}}, part_table=True
        )
        session = Session(id="ses_1", provider="opencode")
        h1, h2 = self._home(tmp_path)
        with h1, h2:
            entries = load_transcript(session).entries
            (found,) = search_sessions([session], "the", keep_entries=True)
        spoken = [e.text for e in entries if e.role != "tool"]
        assert spoken == [
            "count the wombats",
            "an old reply",
            "and now",
            "looking for a numbat",
            "there are three",
            "the rows",
        ]
        tool = [e.text for e in entries if e.role == "tool"]
        assert tool == ['read({"path": "pen.txt"})', "three bilbies"]
        # The bulk search reads the same rows, so it holds the same entries.
        assert found.entries == entries

    @pytest.mark.parametrize("query", ["numbat", "bilbies", "old reply", "and now"])
    def test_a_phrase_in_one_table_is_not_ruled_out(self, tmp_path, query):
        # The raw scan must see both tables: with session_message alone it
        # passed over every reply written since the pieces moved.
        plain = [("user", {"text": "nothing here"})]
        make_opencode_v2_db(
            tmp_path,
            {"ses_1": {"messages": V2_MIXED}, "ses_2": {"messages": plain}},
            part_table=True,
        )
        sessions = [Session(id=s, provider="opencode") for s in ("ses_1", "ses_2")]
        parsed = []
        reader = transcript_mod._opencode_v2_entries_from_rows
        h1, h2 = self._home(tmp_path)
        with (
            h1,
            h2,
            patch.object(
                transcript_mod,
                "_opencode_v2_entries_from_rows",
                lambda rows: parsed.append(rows[0][0]) or reader(rows),
            ),
        ):
            results = search_sessions(sessions, query)
        assert [(r.session.id, r.match_count) for r in results] == [
            ("ses_1", 1),
            ("ses_2", 0),
        ]
        assert parsed == ["ses_1"]

    def test_reasoning_neither_matches_nor_costs_a_parse(self, tmp_path):
        make_opencode_v2_db(
            tmp_path, {"ses_1": {"messages": V2_MIXED}}, part_table=True
        )
        h1, h2 = self._home(tmp_path)
        with (
            h1,
            h2,
            patch.object(
                transcript_mod,
                "_opencode_v2_entries_from_rows",
                side_effect=AssertionError("parsed for its reasoning"),
            ),
        ):
            (result,) = search_sessions(
                [Session(id="ses_1", provider="opencode")], "quokka"
            )
        assert result.match_count == 0

    def test_reasoning_is_never_read_for_a_session_that_does_match(self, tmp_path):
        # The entries come out the same if the join lets it through, only
        # slower, so what is held here is the rows and not the answer.
        make_opencode_v2_db(
            tmp_path, {"ses_1": {"messages": V2_MIXED}}, part_table=True
        )
        session = Session(id="ses_1", provider="opencode")
        read = []
        reader = transcript_mod._opencode_v2_entries_from_rows
        h1, h2 = self._home(tmp_path)
        with (
            h1,
            h2,
            patch.object(
                transcript_mod,
                "_opencode_v2_entries_from_rows",
                lambda rows: read.append(rows) or reader(rows),
            ),
        ):
            (found,) = search_sessions([session], "numbat")
            load_transcript(session)
        assert found.match_count == 1
        bulk, single = read
        assert bulk == single
        pieces = [json.loads(row[4])["type"] for row in bulk if row[4]]
        assert pieces == ["text", "tool", "text", "text"]

    def test_a_message_is_decoded_once_however_many_pieces_it_has(self, tmp_path):
        reply = {"content": [], "cost": 7}
        pieces = [{"type": "text", "text": f"line {n}"} for n in range(6)]
        make_opencode_v2_db(
            tmp_path,
            {"ses_1": {"messages": [("assistant", reply, pieces)]}},
            part_table=True,
        )
        decoded = []
        loads = json.loads
        h1, h2 = self._home(tmp_path)
        with (
            h1,
            h2,
            patch.object(
                transcript_mod.json,
                "loads",
                lambda raw: decoded.append(raw) or loads(raw),
            ),
        ):
            t = load_transcript(Session(id="ses_1", provider="opencode"))
        assert len(t.entries) == 6
        assert decoded.count(json.dumps(reply)) == 1

    def test_a_database_with_neither_schema_is_unreadable_not_empty(self, tmp_path):
        db_path = tmp_path / ".local" / "share" / "opencode" / "opencode.db"
        db_path.parent.mkdir(parents=True)
        sqlite3.connect(str(db_path)).execute("CREATE TABLE unrelated (x)").close()
        h1, h2 = self._home(tmp_path)
        with h1, h2:
            with pytest.raises(TranscriptUnreadable, match="session_message"):
                load_transcript(Session(id="oc1", provider="opencode"))
            (result,) = search_sessions(
                [Session(id="oc1", provider="opencode")], "anything"
            )
        assert result.unreadable


class TestPiParser:
    def test_user_and_assistant_text_parts(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "session",
                    "version": 3,
                    "id": "01a01601",
                    "timestamp": "2026-08-18T17:52:48.324Z",
                    "cwd": "/Users/test/Projects/game",
                },
                pi_message(
                    "user",
                    [{"type": "text", "text": "fix the reverse gear"}],
                    "2026-08-18T17:53:00.000Z",
                ),
                pi_message(
                    "assistant",
                    [{"type": "text", "text": "on it"}],
                    "2026-08-18T17:53:05.000Z",
                ),
            ],
        )
        t = load_transcript(pi_session(f))
        assert [(e.role, e.text) for e in t.entries] == [
            ("user", "fix the reverse gear"),
            ("assistant", "on it"),
        ]
        assert t.entries[0].timestamp == "2026-08-18T17:53:00.000Z"
        assert t.warnings == []

    def test_missing_envelope_timestamp_stays_a_string(self, tmp_path):
        """The nested ``message.timestamp`` is epoch milliseconds as an int,
        so it is never a fallback for the envelope's ISO string: an int here
        reaches _relative_time, which slices it and raises."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "session", "version": 3, "id": "x", "cwd": "/p"},
                pi_message("user", "hi", "", timestamp=1787161218866),
            ],
        )
        t = load_transcript(pi_session(f))
        assert [e.text for e in t.entries] == ["hi"]
        assert t.entries[0].timestamp == ""

    def test_session_and_bookkeeping_lines_yield_nothing(self, tmp_path):
        """session / model_change / thinking_level_change / compaction /
        custom are pi's bookkeeping records, not turns."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "session", "version": 3, "id": "x", "cwd": "/p"},
                {"type": "model_change", "provider": "anthropic", "modelId": "m"},
                {"type": "thinking_level_change", "thinkingLevel": "medium"},
                {"type": "compaction", "summary": "earlier work", "tokensBefore": 90},
                {"type": "custom", "customType": "web-search-results", "data": {}},
            ],
        )
        t = load_transcript(pi_session(f))
        assert t.entries == []

    def test_tool_call_becomes_a_tool_entry(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                pi_message(
                    "assistant",
                    [
                        {"type": "text", "text": "let me look"},
                        {
                            "type": "toolCall",
                            "id": "call-1",
                            "name": "bash",
                            "arguments": {"command": "ls -la /tmp"},
                        },
                    ],
                )
            ],
        )
        t = load_transcript(pi_session(f))
        assert t.entries[0] == TranscriptEntry("assistant", "let me look")
        tool = t.entries[1]
        assert tool.role == "tool"
        assert tool.metadata == {"kind": "call", "tool": "bash"}
        assert tool.text.startswith("bash(") and "ls -la /tmp" in tool.text

    def test_tool_result_is_its_own_message(self, tmp_path):
        """pi writes the output as a separate line with role toolResult,
        rather than folding it into the next user turn as claude does."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                pi_message(
                    "toolResult",
                    [{"type": "text", "text": "total 0"}],
                    "2026-08-18T17:54:00.000Z",
                    toolName="bash",
                    toolCallId="call-1",
                    isError=False,
                )
            ],
        )
        t = load_transcript(pi_session(f))
        assert t.entries == [
            TranscriptEntry(
                "tool",
                "total 0",
                "2026-08-18T17:54:00.000Z",
                {"kind": "output", "tool": "bash"},
            )
        ]

    def test_failed_tool_result_is_flagged(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                pi_message(
                    "toolResult",
                    [{"type": "text", "text": "command not found"}],
                    toolName="bash",
                    isError=True,
                )
            ],
        )
        t = load_transcript(pi_session(f))
        assert t.entries[0].metadata == {
            "kind": "output",
            "tool": "bash",
            "is_error": True,
        }
        assert entry_matches_roles(t.entries[0], {"error"})

    def test_multi_part_output_stays_split_never_joined(self, tmp_path):
        """A joined entry would match text that appears nowhere contiguously
        in the raw file, and the byte prefilter would then skip a file that
        canonically matches -- the trap codex needs a second rg pass for."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                pi_message(
                    "toolResult",
                    [
                        {"type": "text", "text": "first half"},
                        {"type": "text", "text": "second half"},
                    ],
                    toolName="bash",
                )
            ],
        )
        t = load_transcript(pi_session(f))
        assert [e.text for e in t.entries] == ["first half", "second half"]

    def test_thinking_and_image_parts_are_skipped(self, tmp_path):
        """Reasoning is dropped for every provider here, and an image part
        carries base64 bytes rather than anything readable."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                pi_message(
                    "assistant",
                    [
                        {
                            "type": "thinking",
                            "thinking": "hmm",
                            "thinkingSignature": "s",
                        },
                        {"type": "text", "text": "here goes"},
                    ],
                ),
                pi_message(
                    "toolResult",
                    [{"type": "image", "data": "AAAA", "mimeType": "image/png"}],
                    toolName="screenshot",
                ),
            ],
        )
        t = load_transcript(pi_session(f))
        assert [(e.role, e.text) for e in t.entries] == [("assistant", "here goes")]

    def test_string_content_is_accepted(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(f, [pi_message("user", "plain string content")])
        t = load_transcript(pi_session(f))
        assert t.entries == [TranscriptEntry("user", "plain string content")]

    def test_malformed_and_foreign_shapes_are_skipped(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                "{not json",
                {"type": "message", "message": "not a dict"},
                pi_message("wizard", [{"type": "text", "text": "unknown role"}]),
                pi_message("user", [{"type": "text", "text": ""}]),
                pi_message("user", ["not a dict part"]),
                pi_message("user", [{"type": "text", "text": "survivor"}]),
            ],
        )
        t = load_transcript(pi_session(f))
        assert [e.text for e in t.entries] == ["survivor"]

    def test_missing_file_raises(self, tmp_path):
        s = pi_session(tmp_path / "gone.jsonl")
        with pytest.raises(TranscriptUnreadable):
            load_transcript(s)

    def test_content_search_finds_text_in_a_pi_transcript(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                pi_message("user", [{"type": "text", "text": "the kookaburra sings"}]),
                pi_message("assistant", [{"type": "text", "text": "so it does"}]),
            ],
        )
        s = pi_session(f)
        assert search_session_contents([s], "kookaburra") == {s.id}
        result = search_session(s, "kookaburra")
        assert result is not None
        assert result.match_count == 1


class TestRendering:
    def test_timestamps_are_utc_and_dated_when_the_day_changes(self):
        t = Transcript(
            Session(id="t", provider="claude"),
            [
                TranscriptEntry("user", "late ask", "2026-06-01T23:59:58+01:00"),
                TranscriptEntry("assistant", "same day", "2026-06-01T22:59:59Z"),
                TranscriptEntry("tool", "untimed"),
                TranscriptEntry("assistant", "next day", "2026-06-02T00:00:01Z"),
            ],
        )
        assert render_text(t, timestamps=True).split("\n\n") == [
            "2026-06-01 22:59:58Z User: late ask",
            "22:59:59Z Assistant: same day",
            "Tool: untimed",
            "2026-06-02 00:00:01Z Assistant: next day",
        ]
        # Off unless asked for: the TUI places highlights by label length.
        assert render_text(t).startswith("User: late ask")

    def _transcript(self) -> Transcript:
        s = Session(
            id="abc",
            provider="claude",
            summary="Fix auth",
            cwd="/home/u/proj",
            branch="main",
            created_at="2026-06-01T10:00:00Z",
            updated_at="2026-06-02T10:00:00Z",
        )
        return Transcript(
            s,
            [
                TranscriptEntry("user", "please fix"),
                TranscriptEntry("assistant", "done"),
                TranscriptEntry(
                    "tool", "Bash({})", metadata={"kind": "call", "tool": "Bash"}
                ),
                TranscriptEntry("tool", "ok", metadata={"kind": "output"}),
                TranscriptEntry("tool", "merged", metadata={"tool": "x"}),
                TranscriptEntry("system", "note"),
            ],
            warnings=["line 9: invalid JSON, skipped"],
        )

    def test_render_text_labels_and_separation(self):
        text = render_text(self._transcript())
        assert text.split("\n\n") == [
            "User: please fix",
            "Assistant: done",
            "Tool call: Bash({})",
            "Tool output: ok",
            "Tool: merged",
            "System: note",
        ]

    def test_render_text_empty(self):
        t = Transcript(Session(id="x", provider="claude"), [])
        assert render_text(t) == "(empty session)"

    def test_render_markdown_has_header_and_body(self):
        md = render_markdown(self._transcript())
        assert md.startswith("# Session claude:abc\n")
        assert "- Provider: claude" in md
        assert "- Summary: Fix auth" in md
        assert "- Parse warnings: 1" in md
        assert "\n---\n" in md
        assert "User: please fix" in md

    def test_serialization_shapes(self):
        t = self._transcript()
        d = transcript_to_dict(t)
        assert d["session"] == session_to_dict(t.session)
        assert d["session"]["id"] == "claude:abc"
        assert d["session"]["session_id"] == "abc"
        assert d["entries"][0] == {
            "entry_index": 0,
            "role": "user",
            "text": "please fix",
            "timestamp": None,
            "metadata": None,
        }
        assert d["entries"][2]["metadata"] == {"kind": "call", "tool": "Bash"}
        assert d["warnings"] == ["line 9: invalid JSON, skipped"]
        json.dumps(d)  # must be JSON-serializable

    def test_error_entries_labelled(self):
        t = Transcript(
            Session(id="x", provider="claude"),
            [
                TranscriptEntry(
                    "tool", "boom", metadata={"kind": "output", "is_error": True}
                ),
                TranscriptEntry(
                    "tool", "make: exit 2", metadata={"tool": "bash", "is_error": True}
                ),
            ],
        )
        assert render_text(t).split("\n\n") == [
            "Tool output (error): boom",
            "Tool (error): make: exit 2",
        ]

    def test_entry_matches_roles_with_error_pseudo_role(self):
        err = TranscriptEntry(
            "tool", "boom", metadata={"kind": "output", "is_error": True}
        )
        ok = TranscriptEntry("tool", "fine", metadata={"kind": "output"})
        plain = TranscriptEntry("assistant", "hi")
        assert entry_matches_roles(err, {"error"})
        assert not entry_matches_roles(ok, {"error"})
        assert not entry_matches_roles(plain, {"error"})
        assert entry_matches_roles(ok, {"tool"})
        assert entry_matches_roles(plain, {"assistant", "error"})

    def test_is_slash_command_matches_the_leading_marker_only(self):
        """Every shape measured in the real corpus, and the false positive."""
        for text in (
            "<command-name>/clear</command-name>",
            "<command-message>goal</command-message>\n<command-name>/goal</command-name>",
            "<local-command-stdout>Goal set: ...</local-command-stdout>",
            "<local-command-stderr>Shell command failed</local-command-stderr>",
            "   \n<command-name>/model</command-name>",
        ):
            assert is_slash_command(TranscriptEntry("user", text)), text

    def test_is_slash_command_leaves_a_quoting_human_alone(self):
        quoting = TranscriptEntry(
            "user", "slash commands arrive as <command-name>/clear</command-name>"
        )
        assert not is_slash_command(quoting)

    def test_is_slash_command_is_about_user_entries(self):
        """The same text in tool output is a quotation the harness captured,
        not an invocation, and a role filter already decides its fate."""
        for role in ("assistant", "tool", "system"):
            entry = TranscriptEntry(role, "<command-name>/clear</command-name>")
            assert not is_slash_command(entry), role

    def test_pi_skill_invocation_names_the_skill_and_the_typed_text(self):
        text = '<skill name="goodbye" location="/s/SKILL.md">\nbody\n</skill>\n\nlater'
        name, offset = pi_skill_invocation(text)
        assert name == "goodbye"
        assert text[offset:].strip() == "later"

    def test_pi_skill_invocation_wants_the_marker_first_and_the_close(self):
        for text in (
            'I typed <skill name="goodbye"> then </skill> by hand',
            '<skill name="goodbye" location="/s/SKILL.md">\nno close tag',
            "<skill>\nbody\n</skill>",
        ):
            assert pi_skill_invocation(text) is None, text

    def test_command_noise_splits_on_what_was_typed(self):
        """A command with arguments is a request; without, it drives the
        harness -- in Claude's tag block and in Pi's skill expansion alike."""
        noise = (
            "<command-name>/clear</command-name>",
            "<local-command-stdout>Set model</local-command-stdout>",
            '<skill name="goodbye" location="/s">\nbody\n</skill>\n  \n',
        )
        request = (
            (
                "<command-name>/goal</command-name>\n"
                "<command-args>fix the login bug</command-args>"
            ),
            '<skill name="goodbye" location="/s">\nbody\n</skill>\n\nlater',
        )
        for text in noise:
            entry = TranscriptEntry("user", text)
            assert is_slash_command(entry) and is_command_noise(entry), text
        for text in request:
            entry = TranscriptEntry("user", text)
            assert is_slash_command(entry) and not is_command_noise(entry), text

    def test_render_text_with_indices_prefixes_blocks(self):
        t = Transcript(
            Session(id="x", provider="claude"),
            [
                TranscriptEntry("user", "please fix"),
                TranscriptEntry("user", "still broken"),
            ],
        )
        assert render_text(t, entry_indices=[0, 7]).split("\n\n") == [
            "[0] User: please fix",
            "[7] User: still broken",
        ]

    def test_render_markdown_role_filtered_header_and_empty_body(self):
        t = self._transcript()
        kept = Transcript(t.session, [t.entries[0]], t.warnings)
        md = render_markdown(kept, total_entries=6, entry_indices=[0], roles=["user"])
        assert "- Entries: 1 of 6 (roles: user)" in md
        assert "[0] User: please fix" in md
        empty = Transcript(t.session, [], t.warnings)
        md = render_markdown(
            empty,
            total_entries=6,
            entry_indices=[],
            roles=["system"],
            entry_range=(0, 2),
        )
        assert "- Entries: 0 of 6 (roles: system), within 0–2" in md
        assert "(no entries with roles: system)" in md

    def test_transcript_to_dict_with_indices(self):
        t = self._transcript()
        kept = Transcript(t.session, [t.entries[0], t.entries[5]], t.warnings)
        d = transcript_to_dict(kept, entry_indices=[0, 5])
        assert [(e["entry_index"], e["role"]) for e in d["entries"]] == [
            (0, "user"),
            (5, "system"),
        ]

    def test_canonical_id(self):
        assert canonical_id(Session(id="a-1", provider="codex")) == "codex:a-1"


class TestLoadSessionContent:
    def test_renders_readable_text(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(f, [{"type": "user", "message": {"content": "hi"}}])
        s = Session(id="x", provider="claude", content_path=str(f))
        assert load_session_content(s) == "User: hi"

    def test_unreadable_session_returns_message(self):
        s = Session(id="x", provider="claude", content_path="/nope/missing")
        out = load_session_content(s)
        assert out.startswith("(could not read session:")


class TestEntryMatching:
    def test_case_insensitive_offsets_per_entry(self):
        entries = [
            TranscriptEntry("user", "Wombat says wombat"),
            TranscriptEntry("assistant", "no marsupials here"),
            TranscriptEntry("tool", "WOMBAT"),
        ]
        matches = list(find_entry_matches(entries, "wombat"))
        assert [(m.entry_index, m.offsets) for m in matches] == [(0, [0, 12]), (2, [0])]
        assert matches[0].entry.role == "user"

    def test_blank_query_matches_nothing(self):
        entries = [TranscriptEntry("user", "anything")]
        assert list(find_entry_matches(entries, "")) == []
        assert list(find_entry_matches(entries, "   ")) == []

    def test_unicode_casefold_matching(self):
        """Unicode casefold matching: 'strasse' matches 'Straße'."""
        entries = [TranscriptEntry("user", "Straße")]
        matches = list(find_entry_matches(entries, "strasse"))
        assert len(matches) == 1
        assert matches[0].offsets == [0]

    def test_multiple_queries_or_in_one_pass(self):
        entries = [
            TranscriptEntry("user", "wombat here"),
            TranscriptEntry("assistant", "quokka there"),
            TranscriptEntry("tool", "both wombat and quokka"),
        ]
        matches = list(find_entry_matches(entries, ["wombat", "quokka"]))
        assert [(m.entry_index, m.query) for m in matches] == [
            (0, "wombat"),
            (1, "quokka"),
            (2, "wombat"),
            (2, "quokka"),
        ]

    def test_blank_queries_dropped_from_list(self):
        entries = [TranscriptEntry("user", "wombat")]
        matches = list(find_entry_matches(entries, ["  ", "wombat"]))
        assert [(m.entry_index, m.query) for m in matches] == [(0, "wombat")]


class TestMarkdownInsensitiveMatching:
    """Backticks/asterisks are formatting, not content: 'SELECT only'
    must find '`SELECT` only' (the exact miss that lost the May session
    in the 2026-07-17 retrieval experiment)."""

    def test_backticked_haystack_matches_plain_query(self):
        entries = [
            TranscriptEntry("assistant", "every SQL statement is `SELECT` only.")
        ]
        matches = list(find_entry_matches(entries, "select only"))
        assert len(matches) == 1
        # Offset maps back to the original text: the match starts at the
        # backtick-stripped "S", i.e. the character after the backtick.
        off = matches[0].offsets[0]
        assert entries[0].text[off] == "S"

    def test_bold_haystack_matches_plain_query(self):
        entries = [TranscriptEntry("user", "this is a **bold** claim")]
        matches = list(find_entry_matches(entries, "bold claim"))
        assert len(matches) == 1

    def test_markdown_in_query_matches_plain_haystack(self):
        entries = [TranscriptEntry("user", "select only statements")]
        matches = list(find_entry_matches(entries, "`select` only"))
        assert len(matches) == 1
        assert matches[0].offsets == [0]

    def test_fold_and_strip_length_cancellation(self):
        """One 'ß' (+1 char) and one '`' (-1 char) keep the length equal;
        identity must be decided by equality, not length, or offsets
        would silently be wrong."""
        entries = [TranscriptEntry("user", "ß`marker here")]
        matches = list(find_entry_matches(entries, "ssmarker"))
        assert len(matches) == 1
        assert matches[0].offsets == [0]

    def test_normalize_map_agrees_with_fast_path(self):
        cases = [
            "plain text",
            "`code` and **bold**",
            "Straße`x*",
            "ß`cancel",
            "",
            "```fence```",
            "*",
            "İstanbul `mix`",
        ]
        for text in cases:
            normalized, idx_map = transcript_mod._normalize_map(text)
            assert normalized == transcript_mod.normalize_match_text(text), text
            assert len(idx_map) == len(normalized), text

    def test_compact_offset_map_matches_full_map(self):
        """Compact maps must return every offset the canonical per-character
        map would, including markers and Unicode fold expansions."""
        cases = [
            "Alpha BETA",
            "`Alpha` and **BETA**",
            "***leading markers",
            "middle `**markers**` then tail",
            "Straße` expansion falls back",
            "ß`length cancellation falls back",
            "ﬃ` multiple **İ** expansions 🎉",
        ]
        for text in cases:
            folded, full = transcript_mod._normalize_map(text)
            compact = transcript_mod._offset_map(text, folded)
            actual = [
                transcript_mod._original_index(text, i, compact)
                for i in range(len(folded))
            ]
            assert actual == full, text

    def test_unicode_expansion_avoids_full_character_map(self):
        """One fold expansion in a large entry should remain a sparse map."""
        text = "A" * 20_000 + " Straße `Need**le` tail"
        folded = transcript_mod.normalize_match_text(text)
        with patch.object(
            transcript_mod,
            "_normalize_map",
            side_effect=AssertionError("full map built"),
        ):
            compact = transcript_mod._offset_map(text, folded)
            spans = find_text_spans(text, "needle", norm=(folded, compact))
        assert isinstance(compact, transcript_mod._SparseOffsetMap)
        assert text[slice(*spans[0])] == "Need**le"

    def test_marker_only_match_avoids_full_character_map(self):
        """Case changes and markdown deletion preserve a compact mapping;
        a large matched entry must not allocate an index per character."""
        text = "A" * 20_000 + " `Need**le` tail"
        with patch.object(
            transcript_mod,
            "_normalize_map",
            side_effect=AssertionError("full map built"),
        ):
            match = next(
                iter(find_entry_matches([TranscriptEntry("tool", text)], "needle"))
            )
            spans = find_text_spans(text, "needle")
        assert text[match.offsets[0] :].startswith("Need**le")
        assert text[slice(*spans[0])] == "Need**le"

    def test_marker_only_offsets_use_compact_position_map(self):
        """Frequent hits must not rescan the whole entry for each offset."""
        text = ("`g` " * 20_000) + "tail"
        folded = transcript_mod.normalize_match_text(text)
        compact = transcript_mod._offset_map(text, folded)

        assert isinstance(compact, transcript_mod._StrippedOffsetMap)
        assert transcript_mod._original_index(text, 0, compact) == 1
        assert (
            transcript_mod._original_index(text, len(folded) - 1, compact)
            == len(text) - 1
        )

    def test_cached_hit_maps_only_first_snippet_span(self):
        """A snippet must not map every occurrence in a broad-prefix hit."""
        text = "`g` " * 20_000
        cached = transcript_mod._CachedTranscript(
            fingerprint=None,
            texts=(text,),
            roles=("tool",),
            folded_texts=(transcript_mod.normalize_match_text(text),),
            size_bytes=0,
        )
        with patch.object(
            transcript_mod, "_original_index", wraps=transcript_mod._original_index
        ) as original:
            hit = transcript_mod._hit_from_cached(cached, "g", "g")

        assert hit is not None and hit.count == 20_000
        assert original.call_count == 2

    def test_snippet_from_mapped_offset_reads_naturally(self):
        text = "the review confirmed `SELECT` only across all files"
        entries = [TranscriptEntry("assistant", text)]
        m = next(iter(find_entry_matches(entries, "select only")))
        snip = make_snippet(text, m.offsets[0], len("select only"), 10)
        assert "SELECT` only" in snip


class TestSnippets:
    def test_window_with_ellipses(self):
        text = "a" * 50 + "NEEDLE" + "b" * 50
        snip = make_snippet(text, 50, 6, context=10)
        assert snip == "…" + "a" * 10 + "NEEDLE" + "b" * 10 + "…"

    def test_no_ellipses_at_text_edges(self):
        assert make_snippet("NEEDLE tail", 0, 6, context=20) == "NEEDLE tail"


class TestSearchSession:
    def test_counts_occurrences_and_keeps_matches(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": "adb devices then adb shell"}},
                {"type": "assistant", "message": {"content": "ok"}},
            ],
        )
        s = Session(id="x", provider="claude", content_path=str(f))
        r = search_session(s, "adb")
        assert r.match_count == 2 and not r.unreadable
        assert len(r.matches) == 1 and r.matches[0].entry.role == "user"
        assert r.entries is None  # not kept unless asked
        assert r.total_entries == 2  # counted even without keeping entries

    def test_keep_entries_only_when_matched(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(f, [{"type": "user", "message": {"content": "hello"}}])
        s = Session(id="x", provider="claude", content_path=str(f))
        hit = search_session(s, "hello", keep_entries=True)
        assert hit.entries is not None and hit.entries[0].text == "hello"
        miss = search_session(s, "absent", keep_entries=True)
        assert miss.match_count == 0 and miss.entries is None

    def test_unreadable_marks_result(self):
        s = Session(id="x", provider="claude", content_path="/nope")
        r = search_session(s, "q")
        assert r.unreadable and r.match_count == 0 and r.warnings


class TestSearchSessionContents:
    def test_matches_full_content_beyond_old_3mb_guard(self, tmp_path):
        """The old _jsonl_matches stopped reading after 3MB; the service
        must search the complete transcript."""
        f = tmp_path / "big.jsonl"
        filler = json.dumps({"type": "user", "message": {"content": "x" * 3_200_000}})
        tail = json.dumps(
            {"type": "user", "message": {"content": "the platypus appears"}}
        )
        f.write_text(filler + "\n" + tail + "\n")
        sessions = [Session(id="big", provider="claude", content_path=str(f))]
        assert search_session_contents(sessions, "platypus") == {"big"}

    def test_matches_previously_truncated_tool_output(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {
                                "type": "tool_result",
                                "content": "pad " * 200 + "kookaburra",
                            }
                        ]
                    },
                },
            ],
        )
        sessions = [Session(id="t1", provider="claude", content_path=str(f))]
        assert search_session_contents(sessions, "kookaburra") == {"t1"}

    def test_blank_query_and_unreadable_sessions(self, tmp_path):
        sessions = [Session(id="x", provider="claude", content_path="/nope")]
        assert search_session_contents(sessions, "") == set()
        assert search_session_contents(sessions, "q") == set()

    def test_cache_reuses_parse_and_preserves_hit_parity(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": "Alpha platypus"}},
                {"type": "assistant", "message": {"content": "Straße"}},
            ],
        )
        sessions = [Session(id="s", provider="claude", content_path=str(f))]
        cache = ContentSearchCache()
        expected = {
            query: search_session_contents(sessions, query)
            for query in ("alpha", "platypus", "STRASSE", "absent")
        }
        with patch.object(
            transcript_mod, "iter_entries", wraps=transcript_mod.iter_entries
        ) as spy:
            for query, baseline in expected.items():
                cached = search_session_contents(sessions, query, cache=cache)
                assert cached == baseline
            assert spy.call_count == 1

    def test_cache_invalidates_when_transcript_changes(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": "first phrase"}},
            ],
        )
        sessions = [Session(id="s", provider="claude", content_path=str(f))]
        cache = ContentSearchCache()
        assert search_session_contents(sessions, "second", cache=cache) == set()
        with f.open("a", encoding="utf-8", newline="\n") as out:
            out.write(
                json.dumps({"type": "user", "message": {"content": "second phrase"}})
                + "\n"
            )
        assert search_session_contents(sessions, "second", cache=cache) == {"s"}

    def test_cache_stays_within_memory_budget(self, tmp_path):
        sessions = []
        for i in range(3):
            f = tmp_path / f"s{i}.jsonl"
            write_claude_jsonl(
                f, [{"type": "user", "message": {"content": "needle " + "x" * 500}}]
            )
            sessions.append(Session(id=f"s{i}", provider="claude", content_path=str(f)))
        cache = ContentSearchCache(max_bytes=700)
        assert search_session_contents(sessions, "needle", cache=cache) == {
            "s0",
            "s1",
            "s2",
        }
        assert cache.size_bytes <= 700
        assert cache.entry_count < len(sessions)

    def test_cache_declines_oversize_entry_before_folding(self):
        """A full cache must not normalize text it cannot possibly admit."""
        cache = ContentSearchCache(max_bytes=64)
        session = Session(id="large", provider="claude")
        with patch.object(
            transcript_mod,
            "normalize_match_text",
            wraps=transcript_mod.normalize_match_text,
        ) as fold:
            admitted = cache._admit(session, ("needle " + "x" * 500,), ("user",))
        assert admitted is None
        assert fold.call_count == 0
        assert cache.entry_count == 0


class TestFindTextSpans:
    def test_plain_spans(self):
        assert find_text_spans("alpha beta alpha", "alpha") == [(0, 5), (11, 16)]

    def test_case_insensitive(self):
        assert find_text_spans("Alpha", "ALPHA") == [(0, 5)]

    def test_markdown_span_covers_original_extent(self):
        text = "We should use `SELECT` only here"
        spans = find_text_spans(text, "select only")
        assert len(spans) == 1
        start, end = spans[0]
        assert text[start:end] == "SELECT` only"

    def test_blank_query_or_text(self):
        assert find_text_spans("text", "   ") == []
        assert find_text_spans("", "q") == []

    def test_precomputed_norm_gives_same_spans(self):
        text = "use `prompt grab` twice: prompt grab"
        norm = transcript_mod._normalize_map(text)
        assert find_text_spans(text, "prompt grab", norm) == find_text_spans(
            text, "prompt grab"
        )


class TestSearchSessionHits:
    def _sessions(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f,
            [
                {"type": "user", "message": {"content": "run the prompt grab command"}},
                {
                    "type": "assistant",
                    "message": {"content": "prompt grab noted; prompt grab again"},
                },
            ],
        )
        return [Session(id="s", provider="claude", content_path=str(f))]

    def test_counts_all_matches_and_prefers_user_evidence(self, tmp_path):
        hit = search_session_hits(self._sessions(tmp_path), "prompt grab")["s"]
        assert hit.count == 3
        assert hit.role == "user"
        assert hit.match == "prompt grab"
        assert hit.before.endswith("run the ")
        assert hit.after.startswith(" command")

    def test_absent_or_blank_query_yields_no_hits(self, tmp_path):
        sessions = self._sessions(tmp_path)
        assert search_session_hits(sessions, "wombat") == {}
        assert search_session_hits(sessions, "   ") == {}

    def test_cached_hits_agree_with_uncached(self, tmp_path):
        sessions = self._sessions(tmp_path)
        cold = search_session_hits(sessions, "prompt grab")
        cache = ContentSearchCache()
        first = search_session_hits(sessions, "prompt grab", cache=cache)
        with patch.object(
            transcript_mod, "iter_entries", wraps=transcript_mod.iter_entries
        ) as spy:
            warm = search_session_hits(sessions, "prompt grab", cache=cache)
            assert spy.call_count == 0
        assert cold == first == warm

    def test_markdown_formatted_match_keeps_original_snippet(self, tmp_path):
        f = tmp_path / "md.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "assistant",
                    "message": {"content": "use the **prompt grab** helper"},
                },
            ],
        )
        sessions = [Session(id="md", provider="claude", content_path=str(f))]
        hit = search_session_hits(sessions, "prompt grab")["md"]
        assert hit.count == 1
        assert hit.role == "assistant"
        assert "prompt grab" in hit.match


# ---------------------------------------------------------------------------
# Bulk search (search_sessions): provider-aware retrieval + raw prefilter
# ---------------------------------------------------------------------------


def make_opencode_db_multi(home: Path, texts_by_session: dict[str, list[str]]) -> None:
    """opencode DB with one user text part per string, per session."""
    db_path = home / ".local" / "share" / "opencode" / "opencode.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, "
        "time_created INTEGER, time_updated INTEGER, data TEXT)"
    )
    conn.execute(
        "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, "
        "session_id TEXT, time_created INTEGER, time_updated INTEGER, "
        "data TEXT)"
    )
    n = 0
    for sid, texts in texts_by_session.items():
        for text in texts:
            n += 1
            conn.execute(
                "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
                (f"m{n}", sid, n, n, json.dumps({"role": "user"})),
            )
            conn.execute(
                "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
                (
                    f"p{n}",
                    f"m{n}",
                    sid,
                    n,
                    n,
                    json.dumps({"type": "text", "text": text}),
                ),
            )
    conn.commit()
    conn.close()


def _result_view(r: SessionSearchResult):
    return (
        r.session.id,
        r.unreadable,
        r.match_count,
        r.total_entries,
        [(m.entry_index, m.query, m.offsets) for m in r.matches],
        None if r.entries is None else [e.text for e in r.entries],
    )


class TestPrefilterSafety:
    def test_safe_phrases_fold_to_needles(self):
        pf = transcript_mod._prefilter_needles
        assert pf("Hello World") == ["hello world"]
        assert pf(["alpha", " Beta Gamma "]) == ["alpha", "beta gamma"]
        # Markdown markers are stripped before the safety check, matching
        # canonical normalization.
        assert pf("semi;colons_and*stars") == ["semi;colons_andstars"]
        assert pf("`select` only") == ["select only"]

    def test_raw_scan_tolerates_markdown_interruptions(self):
        rm = transcript_mod._raw_text_may_match
        assert rm('{"t": "is `SELECT` only"}', ["select only"])
        assert rm('{"t": "**bold** claim"}', ["bold claim"])
        assert not rm('{"t": "select nothing"}', ["select only"])

    def test_file_scan_tolerates_markdown_interruptions(self, tmp_path):
        f = tmp_path / "raw.jsonl"
        f.write_text('{"t": "statement is `SELECT` only here"}\n')
        assert transcript_mod._file_may_match(f, ["select only"], "claude")
        f2 = tmp_path / "raw2.jsonl"
        f2.write_text('{"t": "select something else entirely"}\n')
        assert not transcript_mod._file_may_match(f2, ["select only"], "claude")

    def test_unsafe_phrases_force_full_scan(self):
        pf = transcript_mod._prefilter_needles
        unsafe = [
            "error 404",  # digits: json.dumps reformats numbers (1e2 -> 100.0)
            "a.b",
            "x+y",
            "v,w",
            "k: v",  # float repr / dumps separators
            'quo"te',
            "back\\slash",  # JSON string escaping
            "call(",
            "state[",
            "obj{",  # formatter/structural synthesis
            "who?",  # "?" placeholder for missing names
            "café",  # non-ASCII: may be \uXXXX-escaped raw
            "tab\tchar",
            "new\nline",  # control chars are escaped raw
            "init",
            "inf",
            "e",  # inside "Infinity" / float repr "e"
        ]
        for phrase in unsafe:
            assert pf(phrase) is None, phrase
        # one unsafe phrase disables prefiltering for the whole set
        assert pf(["fine", "err 12"]) is None
        assert pf(["", "  "]) is None

    def test_fold_risk_chars_exhaustive(self):
        """_FOLD_RISK_CHARS must be exactly the codepoints whose casefold
        contains ASCII, for the Unicode tables this Python ships."""
        risky = {
            chr(cp)
            for cp in range(0x80, 0x110000)
            if any(c.isascii() for c in chr(cp).casefold())
        }
        assert set(transcript_mod._FOLD_RISK_CHARS) == risky

    @pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep unavailable")
    def test_ripgrep_folds_onto_ascii_exactly_as_casefold_does(self, tmp_path):
        """A cached session's scan is trusted as an answer, not a hint: a
        limited search reports it as a match without loading it. That holds
        only if ripgrep's case-insensitive match of a needle character admits
        no codepoint whose casefold is something else -- its tables and
        Python's are separate copies of Unicode, and either can move.

        Every codepoint, one per line, against the production pattern of
        each character a normalized needle can hold. One scan for all of
        them finds every codepoint any of them admits; one scan each then
        says which, over those few."""
        lines = [chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]
        lines = [c for c in lines if c not in "\n\r"]
        everything = tmp_path / "every-codepoint.txt"
        everything.write_text("\n".join(lines) + "\n", encoding="utf-8")
        needle_chars = sorted(
            {
                transcript_mod.normalize_match_text(chr(cp))
                for cp in range(32, 127)
                if transcript_mod.normalize_match_text(chr(cp))
            }
        )

        def admitted(patterns: list[str], path: Path) -> set[str]:
            out = subprocess.run(
                ["rg", "--no-config", "--text", "--line-regexp"]
                + [arg for p in patterns for arg in ("--regexp", p)]
                + ["--", str(path)],
                capture_output=True,
                check=False,
            )
            assert out.returncode in (0, 1), out.stderr
            return {line for line in out.stdout.decode("utf-8").split("\n") if line}

        pattern = transcript_mod._entry_text_pattern
        some = admitted([pattern(c) for c in needle_chars], everything)
        assert set(needle_chars) <= some  # the scan ran and saw them
        # ... and folds past ASCII, or every check below passes vacuously:
        # the Kelvin sign and the long s really are k and s to both.
        assert {"K", "ſ"} <= some
        few = tmp_path / "admitted.txt"
        few.write_text("\n".join(sorted(some)) + "\n", encoding="utf-8")
        wrong = {
            (c, hex(ord(hit)))
            for c in needle_chars
            for hit in admitted([pattern(c)], few)
            if transcript_mod.normalize_match_text(hit) != c
        }
        assert not wrong


class TestSearchSessionsBulk:
    def _mixed_sessions(self, tmp_path) -> list[Session]:
        """One searchable corpus per provider path (file, DB, unreadable)."""
        claude_hit = tmp_path / "c1.jsonl"
        write_claude_jsonl(
            claude_hit,
            [
                {"type": "user", "message": {"content": "the kangaroo hops"}},
                {"type": "assistant", "message": {"content": "noted"}},
            ],
        )
        claude_miss = tmp_path / "c2.jsonl"
        write_claude_jsonl(
            claude_miss,
            [
                {"type": "user", "message": {"content": "nothing relevant"}},
            ],
        )
        codex = tmp_path / "x1.jsonl"
        write_claude_jsonl(
            codex,
            [
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "user_message",
                        "message": "codex kangaroo question",
                    },
                },
            ],
        )
        make_opencode_db_multi(
            tmp_path,
            {
                "oc1": ["opencode kangaroo kangaroo", "second entry"],
                "oc2": ["no marsupials here"],
            },
        )
        return [
            Session(id="cl-hit", provider="claude", content_path=str(claude_hit)),
            Session(id="oc1", provider="opencode"),
            Session(id="cl-miss", provider="claude", content_path=str(claude_miss)),
            Session(id="xc1", provider="codex", content_path=str(codex)),
            Session(id="oc2", provider="opencode"),
            Session(id="oc-absent", provider="opencode"),
            Session(id="cl-gone", provider="claude", content_path="/nope"),
            Session(id="odd", provider="mystery", content_path=""),
        ]

    @pytest.mark.parametrize(
        "query",
        [
            "kangaroo",  # prefilter-safe hit
            "zz-never-present",  # prefilter-safe miss
            ["kangaroo", "marsupials"],  # multi-phrase OR
            "error 404",  # unsafe -> full canonical scan
        ],
    )
    def test_matches_per_session_semantics(self, tmp_path, query):
        """search_sessions == search_session applied per session, in order."""
        sessions = self._mixed_sessions(tmp_path)
        with (
            patch("session_browser.transcript.Path.home", return_value=tmp_path),
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
        ):
            for keep in (False, True):
                bulk = search_sessions(sessions, query, keep_entries=keep)
                single = [search_session(s, query, keep_entries=keep) for s in sessions]
                bulk_view = [_result_view(r) for r in bulk]
                single_view = [_result_view(r) for r in single]
                # Prefiltered-out sessions may skip the entry count, but only
                # when they have no matches at all (they never reach output).
                for b, s in zip(bulk_view, single_view, strict=True):
                    assert b[:3] == s[:3]
                    if b[2] > 0 or b[1]:
                        assert b == s
        assert [r.session.id for r in bulk] == [s.id for s in sessions]

    def test_progress_reports_scanning_then_reading(self, tmp_path):
        """Two phases, and the reading denominator counts only the sessions
        the prefilter could not rule out — a bar over the whole corpus would
        jump to nearly full instantly and then look stuck.
        """
        sessions = self._mixed_sessions(tmp_path)
        seen: list[tuple[str, int, int]] = []
        with (
            patch("session_browser.transcript.Path.home", return_value=tmp_path),
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
        ):
            cache = ContentSearchCache()
            hits = cache.search_hits(
                sessions, "kangaroo", progress=lambda *a: seen.append(a)
            )
        assert hits, "fixture must produce hits for the phases to mean anything"
        assert seen[0] == ("scanning", 0, len(sessions))
        reading = [s for s in seen if s[0] == "reading"]
        assert reading, "the reading phase must be reported"
        total = reading[0][2]
        assert reading[0][1] == 0
        # Monotonic, never past the denominator.
        counts = [done for _, done, _ in reading]
        assert counts == sorted(counts)
        assert counts[-1] <= total

    def test_progress_is_off_by_default(self, tmp_path):
        """The CLI must pay nothing for a display it does not have. With no
        callback the search takes exactly the same path and answer.
        """
        sessions = self._mixed_sessions(tmp_path)
        with (
            patch("session_browser.transcript.Path.home", return_value=tmp_path),
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
        ):
            plain = search_sessions(sessions, "kangaroo")
            noted: list = []
            watched = search_sessions(
                sessions, "kangaroo", progress=lambda *a: noted.append(a)
            )
        assert [_result_view(r) for r in plain] == [_result_view(r) for r in watched]
        assert noted, "the watched run should have reported something"

    def test_opencode_uses_single_connection(self, tmp_path):
        make_opencode_db_multi(
            tmp_path,
            {"oc1": ["alpha wombat"], "oc2": ["beta"], "oc3": ["gamma wombat"]},
        )
        sessions = [Session(id=f"oc{i}", provider="opencode") for i in (1, 2, 3)]
        real_connect = sqlite3.connect
        calls: list = []

        def counting(*a, **k):
            calls.append(a)
            return real_connect(*a, **k)

        with (
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
            patch("session_browser.transcript.sqlite3.connect", side_effect=counting),
        ):
            results = search_sessions(sessions, "wombat")
        assert len(calls) == 1
        assert [(r.session.id, r.match_count) for r in results] == [
            ("oc1", 1),
            ("oc2", 0),
            ("oc3", 1),
        ]

    def test_opencode_prefilter_keeps_database_text_as_bytes(self, tmp_path):
        """The broad part scan must not decode every JSON row to str before
        it can reject an ASCII miss."""
        make_opencode_db_multi(
            tmp_path, {"oc1": ["alpha wombat"], "oc2": ["plain miss"]}
        )
        sessions = [
            Session(id="oc1", provider="opencode"),
            Session(id="oc2", provider="opencode"),
        ]
        seen: list[type] = []
        real_scan = transcript_mod._raw_bytes_may_match

        def checking(raw, needles):
            seen.append(type(raw))
            return real_scan(raw, needles)

        with (
            patch("session_browser.discovery.Path.home", return_value=tmp_path),
            patch.object(transcript_mod, "_raw_bytes_may_match", side_effect=checking),
        ):
            results = search_sessions(sessions, "notpresent")
        assert seen and set(seen) == {bytes}
        assert [r.match_count for r in results] == [0, 0]

    def test_missing_databases_reported_unreadable(self, tmp_path):
        sessions = [Session(id="oc1", provider="opencode")]
        with (
            patch(
                "session_browser.transcript.Path.home", return_value=tmp_path / "void"
            ),
            patch(
                "session_browser.discovery.Path.home", return_value=tmp_path / "void"
            ),
        ):
            results = search_sessions(sessions, "anything")
        assert all(r.unreadable for r in results)
        assert results[0].warnings == ["opencode database not found"]

    def test_prefilter_skips_canonical_parse_on_definite_miss(self, tmp_path):
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f, [{"type": "user", "message": {"content": "only pangolins here"}}]
        )
        s = Session(id="cl", provider="claude", content_path=str(f))
        with patch.object(
            transcript_mod, "search_session", wraps=transcript_mod.search_session
        ) as spy:
            miss = search_sessions([s], "kangaroo")
            assert spy.call_count == 0  # ruled out from raw bytes
            hit = search_sessions([s], "pangolins")
            assert spy.call_count == 1  # candidate -> canonical parse
        assert miss[0].match_count == 0 and not miss[0].unreadable
        assert hit[0].match_count == 1

    @pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep unavailable")
    def test_ripgrep_candidates_preserve_escape_and_casefold_hits(self, tmp_path):
        files = []
        for name, raw in [
            ("plain.jsonl", '{"message":{"content":"needle"}}\n'),
            ("escaped.jsonl", '{"message":{"content":"\\u006eeedle"}}\n'),
            ("folded.jsonl", '{"message":{"content":"NEEDLE and Straße"}}\n'),
            ("miss.jsonl", '{"message":{"content":"haystack"}}\n'),
        ]:
            path = tmp_path / name
            path.write_text(raw)
            files.append(Session(id=name, provider="claude", content_path=str(path)))

        candidates = transcript_mod._rg_candidate_paths(files, ["needle"])
        assert candidates is not None
        assert {p.name for p in candidates} == {
            "plain.jsonl",
            "escaped.jsonl",
            "folded.jsonl",
        }

    @pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep unavailable")
    def test_ripgrep_ignores_irrelevant_escapes(self, tmp_path):
        """Escapes decoding to characters that cannot take part in a match
        (ANSI, emoji surrogates, accented letters) must not flag a file;
        escapes decoding to needle or markdown-marker characters must."""
        files = []
        for name, raw in [
            ("ansi.jsonl", '{"message":{"content":"\\u001b[31mred herring"}}\n'),
            ("emoji.jsonl", '{"message":{"content":"\\ud83c\\udf89 party"}}\n'),
            ("accent.jsonl", '{"message":{"content":"caf\\u00e9 stop"}}\n'),
            ("escaped-hit.jsonl", '{"message":{"content":"\\u004eEEDLE"}}\n'),
            ("escaped-tick.jsonl", '{"message":{"content":"nee\\u0060dle"}}\n'),
        ]:
            path = tmp_path / name
            path.write_text(raw)
            files.append(Session(id=name, provider="claude", content_path=str(path)))
        candidates = transcript_mod._rg_candidate_paths(files, ["needle"])
        assert candidates is not None
        assert {p.name for p in candidates} == {
            "escaped-hit.jsonl",
            "escaped-tick.jsonl",
        }

    def test_irrelevant_escapes_skip_parse_without_ripgrep(self, tmp_path):
        """The in-process prefilter must rule out a file whose only escapes
        are irrelevant without a canonical parse, and still find matches
        hidden behind needle-character or marker-character escapes."""
        ansi = tmp_path / "ansi.jsonl"
        ansi.write_text(
            '{"type": "user", "message": {"content": "\\u001b[0m plain miss"}}\n'
        )
        ticked = tmp_path / "ticked.jsonl"
        ticked.write_text(
            '{"type": "user", "message": {"content": "the nee\\u0060dle hides"}}\n'
        )
        sessions = [
            Session(id="ansi", provider="claude", content_path=str(ansi)),
            Session(id="ticked", provider="claude", content_path=str(ticked)),
        ]
        with (
            patch.object(transcript_mod, "_rg_candidate_paths", return_value=None),
            patch.object(
                transcript_mod, "search_session", wraps=transcript_mod.search_session
            ) as spy,
        ):
            results = search_sessions(sessions, "needle")
        assert [(r.session.id, r.match_count) for r in results] == [
            ("ansi", 0),
            ("ticked", 1),
        ]
        assert spy.call_count == 1

    def test_escaped_fold_risk_char_still_matches(self, tmp_path):
        """'strasse' must match raw 'Stra\\u00dfe': the ß exists only after
        escape decoding, so the escape marker must keep the file — on both
        the ripgrep path and the in-process fallback."""
        f = tmp_path / "s.jsonl"
        f.write_text('{"type": "user", "message": {"content": "Stra\\u00dfe statt"}}\n')
        s = Session(id="cl", provider="claude", content_path=str(f))
        results = search_sessions([s], "strasse")
        assert results[0].match_count == 1
        with patch.object(transcript_mod, "_rg_candidate_paths", return_value=None):
            results = search_sessions([s], "strasse")
        assert results[0].match_count == 1

    def test_ripgrep_failure_falls_back_to_python_prefilter(
        self, tmp_path, monkeypatch
    ):
        # The raw prefilter is the stateless path's; with the entry cache on
        # the scan reads cached text instead (see test_entry_cache.py).
        monkeypatch.setenv("SESSION_BROWSER_CACHE", "0")
        path = tmp_path / "hit.jsonl"
        write_claude_jsonl(
            path, [{"type": "user", "message": {"content": "a wombat appears"}}]
        )
        session = Session(id="hit", provider="claude", content_path=str(path))
        with (
            patch.object(transcript_mod, "_rg_candidate_paths", return_value=None),
            patch.object(
                transcript_mod, "_file_may_match", wraps=transcript_mod._file_may_match
            ) as fallback,
        ):
            assert search_sessions([session], "wombat")[0].match_count == 1
            assert fallback.call_count == 1

    def test_unsafe_query_always_scans_canonically(self, tmp_path, monkeypatch):
        # Stateless only: over cached entry text a digit is an ordinary
        # character and this query is ruled out by the scan.
        monkeypatch.setenv("SESSION_BROWSER_CACHE", "0")
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f, [{"type": "user", "message": {"content": "only pangolins here"}}]
        )
        s = Session(id="cl", provider="claude", content_path=str(f))
        with patch.object(
            transcript_mod, "search_session", wraps=transcript_mod.search_session
        ) as spy:
            search_sessions([s], "kangaroo 42")  # digits: prefilter unsafe
            assert spy.call_count == 1

    def test_dumps_respacing_found_despite_compact_raw(self, tmp_path):
        """Tool-call text is json.dumps-formatted ('": "'), while the raw file
        is compact ('":"'); an unsafe query matching only the formatted text
        must still be found via the full-scan fallback."""
        f = tmp_path / "s.jsonl"
        f.write_text(
            '{"type":"assistant","message":{"content":[{"type":'
            '"tool_use","name":"Bash","input":{"command":"ls"}}]}}\n'
        )
        s = Session(id="cl", provider="claude", content_path=str(f))
        results = search_sessions([s], '"command": "ls"')
        assert results[0].match_count == 1
        assert results[0].matches[0].entry.text == 'Bash({"command": "ls"})'

    def test_escaped_unicode_raw_still_matches(self, tmp_path):
        """\\uXXXX-escaped raw text must not be prefiltered away."""
        f = tmp_path / "s.jsonl"
        f.write_text(
            '{"type": "user", "message": {"content": "the z\\u0065bra runs"}}\n'
        )
        s = Session(id="cl", provider="claude", content_path=str(f))
        results = search_sessions([s], "zebra runs")
        assert results[0].match_count == 1

    def test_literal_backslash_u_text_still_matches(self, tmp_path):
        """Text containing a literal backslash-u sequence must still be
        found: the escape-decoded haystack alone would destroy it."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f, [{"type": "user", "message": {"content": "see the \\uface marker"}}]
        )
        s = Session(id="cl", provider="claude", content_path=str(f))
        results = search_sessions([s], "uface marker")
        assert results[0].match_count == 1

    def test_codex_output_text_join_spans_parts(self, tmp_path):
        """Codex joins a message's output_text parts with no separator, so a
        phrase spanning two parts never appears contiguously in the raw."""
        f = tmp_path / "x.jsonl"
        write_claude_jsonl(
            f,
            [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "KANGA"},
                            {"type": "output_text", "text": "roo"},
                        ],
                    },
                },
            ],
        )
        s = Session(id="xc", provider="codex", content_path=str(f))
        results = search_sessions([s], "kangaroo")
        assert results[0].match_count == 1
        assert results[0].matches[0].entry.text == "KANGAroo"

    def test_fold_risk_chars_survive_prefilter(self, tmp_path):
        """'strasse' must match raw 'Straße': ß is invisible to the ASCII
        byte scan and needs the fold-risk fallback."""
        f = tmp_path / "s.jsonl"
        write_claude_jsonl(
            f, [{"type": "user", "message": {"content": "Straße statt"}}]
        )
        s = Session(id="cl", provider="claude", content_path=str(f))
        results = search_sessions([s], "strasse")
        assert results[0].match_count == 1
        assert results[0].matches[0].offsets == [0]

    def test_opencode_part_prefilter_skips_parse_but_not_hits(self, tmp_path):
        make_opencode_db_multi(
            tmp_path, {"oc1": ["one Straße part"], "oc2": ["plain miss"]}
        )
        sessions = [
            Session(id="oc1", provider="opencode"),
            Session(id="oc2", provider="opencode"),
        ]
        with patch("session_browser.discovery.Path.home", return_value=tmp_path):
            results = search_sessions(sessions, "strasse")
        assert [(r.session.id, r.match_count) for r in results] == [
            ("oc1", 1),
            ("oc2", 0),
        ]

    def test_opencode_markdown_interrupted_match_survives_prefilter(self, tmp_path):
        """DB-backed rows go through _raw_text_may_match: a backticked
        phrase must not be ruled out from the raw part JSON."""
        make_opencode_db_multi(
            tmp_path,
            {
                "oc1": ["statement is `SELECT` only here"],
                "oc2": ["select nothing relevant"],
            },
        )
        sessions = [
            Session(id="oc1", provider="opencode"),
            Session(id="oc2", provider="opencode"),
        ]
        with patch("session_browser.discovery.Path.home", return_value=tmp_path):
            results = search_sessions(sessions, "select only")
        assert [(r.session.id, r.match_count) for r in results] == [
            ("oc1", 1),
            ("oc2", 0),
        ]

    @pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep unavailable")
    def test_ripgrep_candidates_tolerate_markdown_interruptions(self, tmp_path):
        """The rg query pattern must keep files where markdown markers
        interrupt the phrase, and still exclude genuine misses."""
        files = []
        for name, raw in [
            ("ticked.jsonl", '{"message":{"content":"is `SELECT` only"}}\n'),
            ("bold.jsonl", '{"message":{"content":"**SELECT** only"}}\n'),
            ("plain.jsonl", '{"message":{"content":"select only"}}\n'),
            ("miss.jsonl", '{"message":{"content":"select nothing"}}\n'),
        ]:
            path = tmp_path / name
            path.write_text(raw)
            files.append(Session(id=name, provider="claude", content_path=str(path)))
        candidates = transcript_mod._rg_candidate_paths(files, ["select only"])
        assert candidates is not None
        assert {p.name for p in candidates} == {
            "ticked.jsonl",
            "bold.jsonl",
            "plain.jsonl",
        }

    def test_markdown_interrupted_match_without_ripgrep(self, tmp_path):
        """Force the in-process fallback: a backticked phrase must still be
        found end-to-end when rg is unavailable."""
        f = tmp_path / "md.jsonl"
        write_claude_jsonl(
            f, [{"type": "user", "message": {"content": "statement is `SELECT` only."}}]
        )
        s = Session(id="md", provider="claude", content_path=str(f))
        with patch.object(transcript_mod, "_rg_candidate_paths", return_value=None):
            results = search_sessions([s], "select only")
        assert results[0].match_count == 1


# ---------------------------------------------------------------------------
# Parse phase in worker processes
# ---------------------------------------------------------------------------


class TestProcessPoolParse:
    """The process path must be an optimisation only: identical results, the
    same cancellation contract, and a silent fall back to threads wherever
    worker processes cannot be used."""

    def _corpus(self, tmp_path, n=6) -> list[Session]:
        sessions = []
        for i in range(n):
            path = tmp_path / f"p{i}.jsonl"
            write_claude_jsonl(
                path,
                [
                    {
                        "type": "user",
                        "message": {
                            "content": (
                                "a wombat appears" if i % 2 == 0 else "nothing relevant"
                            )
                        },
                    },
                    {"type": "assistant", "message": {"content": f"reply {i}"}},
                ],
            )
            sessions.append(
                Session(id=f"s{i}", provider="claude", content_path=str(path))
            )
        return sessions

    def test_a_worker_reads_a_session_as_its_kind_says(self, tmp_path):
        """The worker gets the whole Session, not id, provider and path.

        A guardian's prompt quotes its parent and is relabelled system; a
        worker that rebuilt the Session from three fields lost the kind and
        credited the guardian with saying the parent's words."""
        path = tmp_path / "guardian.jsonl"
        path.write_text(
            json.dumps(
                {
                    "type": "event_msg",
                    "payload": {"type": "user_message", "message": "a quoted wombat"},
                }
            )
            + "\n"
        )
        guardian = Session(
            id="g1", provider="codex", content_path=str(path), subagent_kind="guardian"
        )
        count, matches, _w, _u, _t = transcript_mod._parse_worker((guardian, "wombat"))
        in_thread = search_session(guardian, "wombat")
        assert count == in_thread.match_count == 1
        assert matches[0].entry.role == in_thread.matches[0].entry.role == "system"

    @pytest.mark.usefixtures("worker_processes")
    def test_process_results_identical_to_threads(self, tmp_path):
        """Real worker processes, compared against the thread path."""
        sessions = self._corpus(tmp_path)
        real = transcript_mod._probe_in_processes
        seen: list[object] = []

        def recording(*a, **k):
            out = real(*a, **k)
            seen.append(out)
            return out

        with (
            patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", 2),
            patch.object(transcript_mod, "_probe_in_processes", recording),
        ):
            via_procs = search_sessions(sessions, "wombat")
        assert len(seen) == 1, "process path was not taken"
        assert seen[0] is not transcript_mod._PROC_FALLBACK, (
            "worker processes were unusable here, so this test compared the "
            "thread path against itself and proved nothing"
        )
        via_threads = search_sessions(sessions, "wombat")
        assert [_result_view(r) for r in via_procs] == [
            _result_view(r) for r in via_threads
        ]
        assert [r.session is s for r, s in zip(via_procs, sessions, strict=True)] == [
            True
        ] * len(sessions), "caller's Session object must survive"

    @pytest.mark.usefixtures("worker_processes")
    def test_entries_never_returned_by_process_path(self, tmp_path):
        """keep_entries=False is the only shape sent to processes, so no
        result may come back carrying entries."""
        sessions = self._corpus(tmp_path)
        with patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", 2):
            results = search_sessions(sessions, "wombat")
        assert all(r.entries is None for r in results)

    @pytest.mark.usefixtures("worker_processes")
    def test_keep_entries_stays_on_threads(self, tmp_path):
        sessions = self._corpus(tmp_path)
        with (
            patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", 2),
            patch.object(transcript_mod, "_probe_in_processes") as spy,
        ):
            results = search_sessions(sessions, "wombat", keep_entries=True)
        spy.assert_not_called()
        assert any(r.entries for r in results)

    def test_below_threshold_stays_on_threads(self, tmp_path):
        sessions = self._corpus(tmp_path)
        with (
            patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", len(sessions) + 1),
            patch.object(transcript_mod, "_probe_in_processes") as spy,
        ):
            assert search_sessions(sessions, "wombat")[0].match_count == 1
        spy.assert_not_called()

    @pytest.mark.parametrize("cache", ["0", "1"])
    def test_missing_candidate_scan_stays_on_threads(
        self, tmp_path, monkeypatch, cache
    ):
        """Without ripgrep the parent would have to run the expensive
        in-process prefilter serially to partition, so threads keep the job.
        True of either scan: the raw files' or the cached entry text's."""
        monkeypatch.setenv("SESSION_BROWSER_CACHE", cache)
        sessions = self._corpus(tmp_path)
        with (
            patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", 2),
            patch.object(transcript_mod, "_rg_candidate_paths", return_value=None),
            patch.object(
                transcript_mod, "_rg_entry_text_candidates", return_value=None
            ),
            patch.object(transcript_mod, "_store_in_processes") as build_spy,
            patch.object(transcript_mod, "_probe_in_processes") as spy,
        ):
            build_spy.return_value = transcript_mod._PROC_FALLBACK
            results = search_sessions(sessions, "wombat")
        spy.assert_not_called()
        assert sum(r.match_count for r in results) == 3

    def test_a_phrase_no_scan_can_take_still_goes_to_processes(
        self, tmp_path, monkeypatch
    ):
        """A phrase the raw prefilter cannot take makes every session a
        candidate, and deciding that reads nothing -- so above the threshold
        the parse belongs in worker processes like any other. It used to stay
        on threads: 14.7 s for a query with a dot in it over 2,574 sessions,
        against 4.6 s once routed (2026-11-14)."""
        monkeypatch.setenv("SESSION_BROWSER_CACHE", "0")
        sessions = self._corpus(tmp_path)
        with (
            patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", 2),
            patch.object(transcript_mod, "_probe_in_processes") as spy,
        ):
            spy.return_value = transcript_mod._PROC_FALLBACK
            results = search_sessions(sessions, "reply 2")
        assert len(spy.call_args.args[0]) == len(sessions)
        assert sum(r.match_count for r in results) == 1

    def test_unusable_pool_falls_back_silently(self, tmp_path):
        """An environment that cannot spawn must still answer, via threads."""
        sessions = self._corpus(tmp_path)
        expected = [_result_view(r) for r in search_sessions(sessions, "wombat")]
        with (
            patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", 2),
            patch.object(transcript_mod, "_process_pool_usable", return_value=False),
        ):
            got = search_sessions(sessions, "wombat")
        assert [_result_view(r) for r in got] == expected

    @pytest.mark.usefixtures("worker_processes")
    def test_broken_pool_falls_back_to_threads(self, tmp_path):
        sessions = self._corpus(tmp_path)
        expected = [_result_view(r) for r in search_sessions(sessions, "wombat")]
        with (
            patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", 2),
            patch.object(
                transcript_mod,
                "ProcessPoolExecutor",
                side_effect=OSError("no processes for you"),
            ) as pool,
        ):
            got = search_sessions(sessions, "wombat")
        assert pool.called, "the thread path was compared against itself"
        assert [_result_view(r) for r in got] == expected

    def test_pool_rejected_when_main_module_is_not_a_file(self):
        """Both start methods re-import __main__ in the child, so a __main__
        that is not a readable file would kill every worker."""
        import sys

        main = sys.modules["__main__"]
        original = getattr(main, "__file__", None)
        try:
            main.__file__ = "<stdin>"
            assert transcript_mod._process_pool_usable() is False
            del main.__file__
            assert transcript_mod._process_pool_usable() is False
        finally:
            if original is None:
                if hasattr(main, "__file__"):
                    del main.__file__
            else:
                main.__file__ = original

    def test_cancelled_process_search_reports_every_session(self, tmp_path):
        """Cancellation after classification must still yield one result per
        input session — the thread path's contract — not a short list."""
        sessions = self._corpus(tmp_path)
        calls = {"n": 0}

        def cancelled() -> bool:
            # False through the classification loop, True once parsing starts.
            calls["n"] += 1
            return calls["n"] > len(sessions)

        with patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", 2):
            results = search_sessions(sessions, "wombat", cancelled=cancelled)
        assert len(results) == len(sessions)
        assert [r.session.id for r in results] == [s.id for s in sessions]
        # Whatever did complete must agree with the uncancelled answer; a
        # session is parsed whole or reported empty, never partially counted.
        truth = {
            r.session.id: r.match_count for r in search_sessions(sessions, "wombat")
        }
        for r in results:
            assert r.match_count in (0, truth[r.session.id])

    @pytest.mark.usefixtures("worker_processes")
    def test_unreadable_sessions_report_identically_via_processes(self, tmp_path):
        """A worker must reproduce the thread path's unreadable warnings
        verbatim: same flag, same message text."""
        sessions = self._corpus(tmp_path)
        broken = [
            Session(id="gone", provider="claude", content_path="/nope.jsonl"),
            Session(id="nopath", provider="claude", content_path=""),
            Session(id="dir", provider="codex", content_path=str(tmp_path)),
        ]
        corpus = sessions + broken
        with patch.object(transcript_mod, "_PROC_MIN_CANDIDATES", 2):
            via_procs = search_sessions(corpus, "wombat")
        via_threads = search_sessions(corpus, "wombat")
        assert [(r.session.id, r.unreadable, r.warnings) for r in via_procs] == [
            (r.session.id, r.unreadable, r.warnings) for r in via_threads
        ]
        assert [r.unreadable for r in via_procs][-3:] == [True, True, True]


class TestLineageIds:
    """A conversation's ids across resume forks. Both multiplexer
    integrations recognise a live terminal by these, so they live here rather
    than beside either one."""

    def test_no_transcript_returns_just_the_selected_id(self):
        assert lineage_ids("claude", "abc", "") == {"abc"}
        assert lineage_ids("claude", "abc", "/nonexistent/file.jsonl") == {"abc"}

    def test_collects_top_level_ancestor_ids(self, tmp_path):
        f = tmp_path / "s.jsonl"
        f.write_text(
            '{"type":"assistant","sessionId":"new","session_id":"old"}\n'
            '{"type":"assistant","sessionId":"new","session_id":"older"}\n'
            '{"type":"user","sessionId":"new"}\n'
        )
        assert lineage_ids("claude", "new", str(f)) == {"new", "old", "older"}

    def test_ignores_ids_mentioned_inside_message_content(self, tmp_path):
        # A conversation *talking about* another session id (e.g. a pasted
        # resume command) must not make that conversation look related.
        f = tmp_path / "s.jsonl"
        f.write_text(
            '{"type":"user","sessionId":"new","message":'
            '{"content":"run claude --resume other, '
            'its \\"session_id\\" is other"}}\n'
        )
        assert lineage_ids("claude", "new", str(f)) == {"new"}

    def test_tolerates_malformed_lines(self, tmp_path):
        f = tmp_path / "s.jsonl"
        f.write_text(
            'not json "session_id" here\n'
            '{"session_id":"old"}\n'
            '["session_id","list-not-dict"]\n'
        )
        assert lineage_ids("claude", "new", str(f)) == {"new", "old"}

    def test_opencode_content_path_is_never_read(self, tmp_path, monkeypatch):
        """Opencode's ``content_path`` is the shared multi-gigabyte
        ``opencode.db``, not this session's transcript. Reading it froze the
        ``t`` handoff for seconds, so the file must not be opened at all —
        asserted by making any open fail rather than by checking the result,
        which a short fixture would satisfy either way."""
        db = tmp_path / "opencode.db"
        db.write_text('{"session_id":"old"}\n')

        def explode(*args, **kwargs):
            raise AssertionError("opencode content_path must not be opened")

        monkeypatch.setattr("builtins.open", explode)
        assert lineage_ids("opencode", "new", str(db)) == {"new"}

    def test_codex_transcript_is_still_scanned(self, tmp_path):
        """Codex keeps a per-session JSONL, so it stays on the scanned side of
        the guard and its behaviour is unchanged."""
        f = tmp_path / "rollout.jsonl"
        f.write_text('{"session_id":"old"}\n')
        assert lineage_ids("codex", "new", str(f)) == {"new", "old"}
