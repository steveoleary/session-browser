"""End-to-end CLI tests: argument parsing, exit codes, stdout/stderr shapes."""

from __future__ import annotations

import errno
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from datetime import UTC
from pathlib import Path
from unittest.mock import patch

import pytest

from session_browser import launch
from session_browser.cli import run_cli
from session_browser.discovery import Session
from session_browser.test_transcript import make_opencode_v2_db

# The time get --format text puts before each role: dated when the day changes.
_STAMP = r"(?:\d{4}-\d\d-\d\d )?\d\d:\d\d:\d\dZ "


def write_claude(path: Path, texts: list[str]) -> None:
    lines = [
        json.dumps(
            {
                "type": "user",
                "message": {"content": t},
                "timestamp": "2026-06-01T10:00:00Z",
            }
        )
        for t in texts
    ]
    path.write_text("\n".join(lines) + "\n")


def write_codex(path: Path, texts: list[str]) -> None:
    lines = [
        json.dumps(
            {"type": "user_message", "message": t, "timestamp": "2026-06-05T10:00:00Z"}
        )
        for t in texts
    ]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def sessions(tmp_path):
    fa = tmp_path / "aaa.jsonl"
    write_claude(fa, ["alpha wombat message", "second wombat"])
    fb = tmp_path / "bbb.jsonl"
    write_codex(fb, ["beta quokka message"])
    fc = tmp_path / "ccc.jsonl"
    write_claude(fc, ["gamma wombat note"])
    return [
        Session(
            id="aaa",
            provider="claude",
            summary="alpha",
            cwd="/home/u/projA",
            repository="org/alpha",
            branch="main",
            updated_at="2026-06-01T10:00:00+00:00",
            content_path=str(fa),
        ),
        Session(
            id="bbb",
            provider="codex",
            summary="beta",
            cwd="/home/u/projB",
            repository="org/beta",
            branch="dev",
            updated_at="2026-06-05T10:00:00+00:00",
            content_path=str(fb),
        ),
        Session(
            id="ccc",
            provider="claude",
            summary="gamma",
            cwd="/home/u/projC",
            repository="org/gamma",
            branch="main",
            created_at="2026-06-09T08:00:00+00:00",
            updated_at="2026-06-09T10:00:00+00:00",
            content_path=str(fc),
        ),
    ]


@pytest.fixture
def cli(monkeypatch, capsys, sessions):
    """Run the CLI against the fixture sessions; returns (code, stdout, stderr)."""

    def run(*argv: str):
        monkeypatch.setattr(
            "session_browser.cli.discover_all", lambda *a, **k: sessions
        )
        code = run_cli(list(argv))
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return run


def _help_contract(command: str, capsys) -> tuple[dict[str, set[str]], str]:
    """Read the key declarations from the same --help output users see."""
    with pytest.raises(SystemExit) as exc:
        run_cli([command, "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    groups = {}
    for line in help_text.splitlines():
        if not line.startswith("JSON keys ["):
            continue
        label, values = line.removeprefix("JSON keys [").split("]: ", 1)
        groups[label] = set(values.split(", "))
    return groups, help_text


def _key_union(objects) -> set[str]:
    return {key for item in objects for key in item}


def _text_columns(help_text: str, label: str) -> list[str]:
    """The declared text columns, read back out of rendered help."""
    prefix = f"Text columns [{label}]: "
    for line in help_text.splitlines():
        if line.startswith(prefix):
            return line.removeprefix(prefix).split(", ")
    raise AssertionError(f"no text-column contract for {label!r}")


_BRIEFER = "b53fbc05-5851-4b5f-af07-cebfb9a1d4f2"
_SCRATCHPAD_BRIEF = (
    f"/private/tmp/claude-501/-Users-u-Projects-harrier/{_BRIEFER}"
    "/scratchpad/exp/judge-brief.md"
)


def _codex_fork_pair(tmp_path: Path) -> tuple[Session, Session]:
    """A Codex source and a fork of it, shaped as Codex writes them: the
    fork's first line names the source and the byte boundary in the source's
    rollout where the fork's history ends."""

    def line(obj) -> str:
        return json.dumps(obj) + "\n"

    def said(kind, text):
        return line({"type": "event_msg", "payload": {"type": kind, "message": text}})

    head = line({"type": "session_meta", "payload": {"id": "src1", "cwd": "/p"}})
    shared = said("user_message", "first ask") + said("agent_message", "first answer")
    after = said("user_message", "only in the source, after the fork")
    src = tmp_path / "rollout-src1.jsonl"
    src.write_text(head + shared + after)
    meta = {
        "id": "fork1",
        "cwd": "/p",
        "forked_from_id": "src1",
        "history_base": {
            "thread_id": "src1",
            "end_byte_offset": len((head + shared).encode()),
        },
    }
    fork = tmp_path / "rollout-fork1.jsonl"
    fork.write_text(
        line({"type": "session_meta", "payload": meta})
        + said("user_message", "continuing in the fork")
    )
    return (
        Session(id="src1", provider="codex", content_path=str(src), subagent_kind=""),
        Session(id="fork1", provider="codex", content_path=str(fork), subagent_kind=""),
    )


class TestHelpOutputContracts:
    """The discoverable contracts must be exact unions of runtime variants.

    These tests intentionally parse rendered help rather than importing the
    constants used to build it. A key added only to help, or only to an emitted
    object, therefore fails instead of allowing two descriptions to drift.
    """

    def test_list_contract_matches_runtime(self, cli, capsys):
        payloads = []
        for argv in (
            ("list",),
            ("list", "--around", "codex:bbb", "--window", "1w"),
            ("list", "--cwd", "projAA"),
            ("list", "--preview", "ending"),
        ):
            code, out, _ = cli(*argv)
            assert code == 0
            payloads.append(json.loads(out))

        contract, help_text = _help_contract("list", capsys)
        assert "Default format: json." in help_text
        compact_help = " ".join(help_text.split())
        assert (
            "Codex and Grok use the final segment of their recorded git origin"
            in compact_help
        )
        assert "Claude and Pi expose neither a project root nor origin" in compact_help
        assert contract["envelope"] == _key_union(payloads)
        assert contract["session"] == _key_union(
            row for payload in payloads for row in payload["sessions"]
        )
        assert contract["counts"] == _key_union(
            payload["counts"] for payload in payloads
        )
        previews = [e for row in payloads[-1]["sessions"] for e in row["preview"]]
        assert previews
        assert contract["preview_entry"] == _key_union(previews)

    def test_list_text_columns_match_what_text_actually_emits(self, cli, capsys):
        """The columns are declared in one tuple and checked against a run.

        Parsed out of rendered help rather than imported, for the same reason
        the JSON contracts are: a column renamed in only one of the two places
        has to fail rather than leave help quietly describing the old shape.
        """
        code, out, _ = cli("list", "--format", "text")
        assert code == 0
        rows = [line for line in out.splitlines() if line]
        assert rows, "no text rows to check the contract against"
        _, help_text = _help_contract("list", capsys)
        columns = _text_columns(help_text, "list")
        assert columns[0] == "id"
        for row in rows:
            assert len(row.split("\t")) == len(columns), row
        # The conditional column is declared as conditional, and appears.
        code, out, _ = cli(
            "list", "--around", "codex:bbb", "--window", "1w", "--format", "text"
        )
        assert code == 0
        around_rows = [line for line in out.splitlines() if line]
        assert around_rows
        for row in around_rows:
            assert len(row.split("\t")) == len(columns) + 1, row
        assert "an offset column follows updated" in " ".join(help_text.split())

    def test_search_text_headers_match_the_declared_columns(self, cli, capsys):
        """search text is NOT one record per line, and says so.

        A header line is a record; the indented snippet lines under it are
        not. An agent piping this into cut needs that stated, because the
        shape looks tabular until the first snippet.
        """
        code, out, _ = cli("search", "alpha", "--mode", "ids", "--format", "text")
        assert code == 0
        rows = [line for line in out.splitlines() if line]
        assert rows
        _, help_text = _help_contract("search", capsys)
        columns = _text_columns(help_text, "search")
        for row in rows:
            assert not row.startswith("  ")
            cols = row.split("\t")
            # The one documented conditional: a summary-only hit appends a tag.
            if len(cols) == len(columns) + 1:
                assert cols[-1] == "[summary match]", row
            else:
                assert len(cols) == len(columns), row
        assert "appends a [summary match] column" in " ".join(help_text.split())
        code, out, _ = cli("search", "alpha", "--mode", "snippets", "--format", "text")
        assert code == 0
        assert any(line.startswith("  [") for line in out.splitlines()), (
            "expected indented snippet continuation lines"
        )
        assert "INDENTED" in help_text

    def test_get_contract_matches_single_batch_and_output_runtime(
        self, cli, sessions, tmp_path, capsys
    ):
        sessions.append(
            Session(
                id="broken",
                provider="claude",
                content_path=str(tmp_path / "missing.jsonl"),
            )
        )
        sessions.extend(_codex_fork_pair(tmp_path))
        briefed = tmp_path / "briefed.jsonl"
        write_claude(briefed, [f"Read the brief at {_SCRATCHPAD_BRIEF} and do it"])
        sessions.append(
            Session(id="briefed", provider="claude", content_path=str(briefed))
        )
        singles = []
        for argv in (
            ("get", "codex:fork1", "--format", "json"),
            ("get", "claude:briefed", "--format", "json"),
            ("get", "claude:aaa", "--format", "json"),
            ("get", "claude:aaa", "--entries", "0", "--format", "json"),
            ("get", "claude:aaa", "--role", "user", "--format", "json"),
            ("get", "claude:aaa", "--brief", "1:1", "--format", "json"),
            ("get", "claude:aaa", "--recent", "--budget", "5", "--format", "json"),
        ):
            code, out, _ = cli(*argv)
            assert code == 0
            singles.append(json.loads(out))
        code, out, _ = cli("get", "claude:aaa", "claude:broken", "--format", "json")
        assert code == 0
        batch = json.loads(out)
        target = tmp_path / "session.json"
        code, out, _ = cli(
            "get",
            "claude:aaa",
            "--format",
            "json",
            "--output",
            str(target),
        )
        assert code == 0
        confirmation = json.loads(out)
        code, _, err = cli("get", "claude:aaa", "--entries", "99", "--format", "json")
        assert code == 1
        error_payload = json.loads(err)

        contract, help_text = _help_contract("get", capsys)
        assert "Default format: text (Markdown)." in help_text
        assert "Single JSON example:" in help_text
        assert "Batch JSON example:" in help_text
        assert contract["single"] == _key_union(singles)
        assert contract["batch"] == set(batch)
        assert contract["session"] == _key_union(
            payload["session"] for payload in singles
        )
        assert contract["brief"] == _key_union(
            payload["brief"] for payload in singles if "brief" in payload
        )
        receipt = singles[-1]["budget"]
        assert contract["budget"] == set(receipt)
        assert receipt["omitted"]
        assert contract["omitted_entry"] == _key_union(receipt["omitted"])
        assert contract["entry"] == _key_union(
            entry for payload in singles for entry in payload["entries"]
        )
        assert contract["entry_range"] == set(singles[3]["entry_range"])
        assert contract["forked_from"] == set(singles[0]["forked_from"])
        assert contract["briefed_by"] == set(singles[1]["briefed_by"])
        assert contract["skipped"] == set(batch["skipped"][0])
        assert contract["output_confirmation"] == set(confirmation)
        assert contract["error_envelope"] == set(error_payload)
        assert contract["error"] == set(error_payload["error"])

    def test_search_contract_matches_modes_and_artifacts(
        self, cli, sessions, tmp_path, capsys
    ):
        path = Path(sessions[0].content_path)
        path.write_text(path.read_text() + "{malformed\n")
        sessions.append(
            Session(
                id="broken",
                provider="claude",
                content_path=str(tmp_path / "missing.jsonl"),
            )
        )
        payloads = []
        for argv in (
            ("search", "wombat", "--max-snippets", "1"),
            ("search", "wombat", "quokka"),
            ("search", "quokka", "--mode", "full"),
            (
                "search",
                "gamma",
                "--around",
                "codex:bbb",
                "--window",
                "1w",
            ),
            ("search", "wombat", "--cwd", "projAA"),
            ("search", "wombat", "--role", "user"),
        ):
            code, out, _ = cli(*argv)
            assert code == 0
            payloads.append(json.loads(out))

        manifests = []
        confirmations = []
        for name, argv in (
            ("full", ("search", "quokka", "--mode", "full")),
            ("warning", ("search", "wombat", "--cwd", "projAA")),
            ("roles", ("search", "wombat", "--role", "user", "--mode", "ids")),
        ):
            out_dir = tmp_path / name
            code, out, _ = cli(*argv, "--output-dir", str(out_dir))
            assert code == 0
            confirmations.append(json.loads(out))
            manifests.append(json.loads((out_dir / "manifest.json").read_text()))

        contract, help_text = _help_contract("search", capsys)
        assert "Default format: json; default mode: snippets." in help_text
        assert contract["envelope"] == _key_union(payloads)
        assert contract["filters"] == _key_union(
            payload["filters"] for payload in payloads
        )
        all_results = [
            row for payload in [*payloads, *manifests] for row in payload["results"]
        ]
        assert contract["result"] == _key_union(all_results)
        assert contract["snippet"] == _key_union(
            snippet for row in all_results for snippet in row.get("snippets", [])
        )
        assert contract["entry"] == _key_union(
            entry for row in all_results for entry in row.get("entries", [])
        )
        assert contract["skipped"] == _key_union(
            skipped for payload in payloads for skipped in payload.get("skipped", [])
        )
        assert contract["artifact_confirmation"] == _key_union(confirmations)
        assert contract["artifact_manifest"] == _key_union(manifests)

    def test_stats_contract_matches_runtime(self, cli, capsys):
        payloads = []
        for argv in (
            ("stats", "--format", "json"),
            ("stats", "--cwd", "projAA", "--format", "json"),
        ):
            code, out, _ = cli(*argv)
            assert code == 0
            payloads.append(json.loads(out))

        contract, help_text = _help_contract("stats", capsys)
        assert "Default format: text (human dashboard)." in help_text
        assert contract["envelope"] == _key_union(payloads)
        assert contract["filters"] == _key_union(
            payload["filters"] for payload in payloads
        )
        assert contract["activity"] == _key_union(
            payload["activity"] for payload in payloads
        )
        assert contract["provider"] == _key_union(
            row for payload in payloads for row in payload["providers"]
        )
        assert contract["top_cwd"] == _key_union(
            row for payload in payloads for row in payload["top_cwds"]
        )
        assert contract["subagents"] == _key_union(
            payload["subagents"] for payload in payloads
        )
        projects = [row for payload in payloads for row in payload["projects"]]
        assert projects, "the fixture must emit projects for this to check anything"
        assert contract["project"] == _key_union(projects)

    def test_stats_projects_fold_worktrees_and_split_providers(
        self, monkeypatch, capsys, tmp_path
    ):
        """Which projects had work, ranked, with which providers -- one call.

        Grouped by the inferred project name, so worktree directories named
        for the same repository count as one project, where top_cwds sees
        them as many."""
        f = tmp_path / "s.jsonl"
        write_claude(f, ["work"])

        def session(sid, provider, cwd, repo, when, kind=None):
            return Session(
                id=sid,
                provider=provider,
                cwd=cwd,
                repository=repo,
                updated_at=f"2026-06-0{when}T10:00:00+00:00",
                content_path=str(f),
                subagent_kind=kind,
            )

        corpus = [
            session("a", "pi", "/w/111/ships", "ships", 1),
            session("b", "pi", "/w/222/ships", "ships", 2),
            session("c", "codex", "/w/333/ships", "ships", 3, kind=""),
            session("d", "claude", "/p/harrier", "harrier", 4, kind=""),
            session("e", "claude", "/p/harrier", "harrier", 5, kind="ideator"),
            session("f", "claude", "/tmp", "", 6, kind=""),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: corpus)

        assert run_cli(["stats", "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["projects"] == [
            {
                "repository": "ships",
                "count": 3,
                "subagents": 0,
                "providers": {"pi": 2, "codex": 1},
                "updated_at": "2026-06-03T10:00:00+00:00",
            },
            {
                "repository": "harrier",
                "count": 2,
                "subagents": 1,
                "providers": {"claude": 2},
                "updated_at": "2026-06-05T10:00:00+00:00",
            },
        ]
        # The same three sessions are three directories to top_cwds.
        assert {d["cwd"] for d in payload["top_cwds"]} >= {"/w/111/ships"}

        assert run_cli(["stats", "--format", "text"]) == 0
        out = capsys.readouterr().out
        assert "top projects" in out
        assert "2 pi · 1 codex" in out
        assert "(1 subagent)" in out

    def test_no_subagents_keeps_what_people_started(
        self, monkeypatch, capsys, tmp_path
    ):
        """Drops sessions known to be subagents, from every command, before
        --limit. A session whose provider exposes no link is not known to be
        one, so it stays."""
        f = tmp_path / "s.jsonl"
        write_claude(f, ["wombat"])
        corpus = [
            Session(
                id=sid,
                provider="claude",
                summary=sid,
                updated_at=f"2026-06-0{i}T10:00:00+00:00",
                content_path=str(f),
                subagent_kind=kind,
            )
            for i, (sid, kind) in enumerate(
                [("root", ""), ("unknown", None), ("child", "ideator")], start=1
            )
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: corpus)

        assert run_cli(["list", "--no-subagents", "--limit", "1"]) == 0
        assert [s["id"] for s in json.loads(capsys.readouterr().out)["sessions"]] == [
            "claude:unknown"
        ]
        assert run_cli(["search", "wombat", "--no-subagents", "--mode", "ids"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert {r["id"] for r in data["results"]} == {"claude:root", "claude:unknown"}
        assert data["filters"]["no_subagents"] is True
        assert run_cli(["stats", "--no-subagents", "--format", "json"]) == 0
        stats = json.loads(capsys.readouterr().out)
        assert stats["total"] == 2
        assert stats["subagents"]["total"] == 0

    def test_model_filter_and_its_unknowns(self, monkeypatch, capsys, tmp_path):
        """--model matches the model's spelling as a substring. A session
        that records none is not known to have run on anything, so it never
        matches -- and when that leaves nothing, the warning says so rather
        than letting "no such model" stand."""
        f = tmp_path / "s.jsonl"
        write_claude(f, ["work"])
        corpus = [
            Session(
                id="cx", provider="codex", model="gpt-6.1-sol", content_path=str(f)
            ),
            Session(
                id="pi",
                provider="pi",
                model="opencode-go/deepseek-v4.1-flash",
                content_path=str(f),
            ),
            Session(id="cl", provider="claude", content_path=str(f)),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: corpus)

        assert run_cli(["list", "--model", "DeepSeek"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert [(r["id"], r["model"]) for r in data["sessions"]] == [
            ("pi:pi", "opencode-go/deepseek-v4.1-flash")
        ]

        assert run_cli(["list", "--model", "opus"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["sessions"] == []
        (warning,) = data["warnings"]
        assert "1 session(s) record no model" in warning
        # 2.x does record one, and is found by it.
        assert "Claude and OpenCode 1.x never do" in warning

    def test_stats_counts_subagents_and_declares_their_shape(
        self, monkeypatch, capsys, sessions, tmp_path
    ):
        """The kinds group needs a corpus that actually has one.

        Declared-but-never-produced is exactly what the contract tests exist
        to catch, so this runs stats over a corpus carrying a linked child,
        an unlinked one, and a provider that exposes no link at all.
        """
        f = tmp_path / "sub.jsonl"
        write_claude(f, ["some work"])
        corpus = [
            Session(
                id="root",
                provider="codex",
                content_path=str(f),
                updated_at="2026-06-01T10:00:00+00:00",
                parent_id="",
                subagent_kind="",
            ),
            Session(
                id="child",
                provider="codex",
                content_path=str(f),
                updated_at="2026-06-01T10:01:00+00:00",
                parent_id="root",
                subagent_kind="thread_spawn",
            ),
            Session(
                id="loner",
                provider="codex",
                content_path=str(f),
                updated_at="2026-06-01T10:02:00+00:00",
                parent_id="",
                subagent_kind="guardian",
            ),
            # Pi exposes no link at all: neither known to be a subagent nor
            # known not to be, and it must not be counted as either.
            Session(
                id="opaque",
                provider="pi",
                content_path=str(f),
                updated_at="2026-06-01T10:03:00+00:00",
            ),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: corpus)
        assert run_cli(["stats", "--format", "json"]) == 0
        payload = json.loads(capsys.readouterr().out)

        block = payload["subagents"]
        assert block["total"] == 2
        assert block["linked"] == 1
        assert block["unlinked"] == 1
        assert block["unknown"] == 1
        assert block["kinds"] == [
            {"kind": "guardian", "count": 1},
            {"kind": "thread_spawn", "count": 1},
        ]
        # total is not double counted: linked + unlinked are subagents, and
        # unknown is a separate class, so neither is a share of the other.
        assert block["linked"] + block["unlinked"] == block["total"]

        contract, _ = _help_contract("stats", capsys)
        assert contract["subagents"] == set(block)
        assert contract["subagent_kind"] == _key_union(block["kinds"])

    def test_the_text_dashboard_names_the_subagents(
        self, monkeypatch, capsys, tmp_path
    ):
        f = tmp_path / "sub.jsonl"
        write_claude(f, ["some work"])
        corpus = [
            Session(
                id="root",
                provider="codex",
                content_path=str(f),
                updated_at="2026-06-01T10:00:00+00:00",
                parent_id="",
                subagent_kind="",
            ),
            Session(
                id="child",
                provider="codex",
                content_path=str(f),
                updated_at="2026-06-01T10:01:00+00:00",
                parent_id="root",
                subagent_kind="thread_spawn",
            ),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: corpus)
        assert run_cli(["stats"]) == 0
        out = capsys.readouterr().out
        assert "subagents · 1 of 2" in out
        assert "1 linked to a parent" in out
        assert "1 thread_spawn" in out

    def test_no_subagents_means_no_dashboard_section(self, cli):
        code, out, _ = cli("stats")
        assert code == 0
        assert "subagents" not in out


class TestList:
    def test_json_default_most_recent_first(self, cli):
        code, out, err = cli("list")
        assert code == 0 and err == ""
        data = json.loads(out)
        assert [s["id"] for s in data["sessions"]] == [
            "claude:ccc",
            "codex:bbb",
            "claude:aaa",
        ]
        first = data["sessions"][0]
        assert first["provider"] == "claude"
        assert first["session_id"] == "ccc"
        assert first["cwd"] == "/home/u/projC"
        assert first["updated_at"] == "2026-06-09T10:00:00+00:00"

    def test_provider_filter(self, cli):
        _, out, _ = cli("list", "--provider", "claude")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "claude:aaa",
        ]

    def test_provider_filter_restricts_discovery(self, sessions, monkeypatch, capsys):
        hints = []

        def fake(providers=None):
            hints.append(providers)
            return sessions

        monkeypatch.setattr("session_browser.cli.discover_all", fake)
        assert run_cli(["list", "--provider", "claude"]) == 0
        capsys.readouterr()
        assert hints == [["claude"]]

    def test_repo_and_cwd_substring_filters_case_insensitive(self, cli):
        _, out, _ = cli("list", "--repo", "ALPHA")
        assert [s["id"] for s in json.loads(out)["sessions"]] == ["claude:aaa"]
        _, out, _ = cli("list", "--cwd", "projb")
        assert [s["id"] for s in json.loads(out)["sessions"]] == ["codex:bbb"]

    def test_repo_miss_with_unpopulated_sessions_warns(self, cli, sessions):
        """An empty result and an empty *field* must not look alike.

        This flag returned an empty set for every input for as long as it
        existed, because no scanner ever populated the field it reads. A
        caller cannot tell that apart from "no sessions in that repo", so a
        session with nothing to match against says so.
        """
        sessions[0].repository = ""
        _, out, _ = cli("list", "--repo", "nosuchproject")
        data = json.loads(out)
        assert data["sessions"] == []
        warning = next(w for w in data["warnings"] if "--repo matched nothing" in w)
        assert "1 session(s) have no recorded project name" in warning
        assert "--cwd" in warning

    def test_repo_miss_with_every_session_populated_stays_quiet(self, cli):
        """No blanks means the empty result is the real answer."""
        _, out, _ = cli("list", "--repo", "nosuchproject")
        data = json.loads(out)
        assert data["sessions"] == []
        assert not any(
            "no recorded project name" in w for w in data.get("warnings", [])
        )

    @pytest.mark.parametrize(
        ("flag", "typo", "expected"),
        [
            ("--repo", "org/alpa", "org/alpha"),
            ("--cwd", "projAA", "/home/u/projA"),
        ],
    )
    def test_free_text_filter_near_miss_is_suggested_not_applied(
        self, cli, flag, typo, expected
    ):
        _, out, _ = cli("list", flag, typo)
        data = json.loads(out)
        assert data["sessions"] == []
        warning = next(w for w in data["warnings"] if "did you mean" in w)
        assert expected in warning
        assert "filter was not changed" in warning

    def test_cwd_miss_with_unpopulated_sessions_warns(self, cli, sessions):
        sessions[0].cwd = ""
        _, out, _ = cli("list", "--cwd", "nosuchdirectory")
        data = json.loads(out)
        assert data["sessions"] == []
        assert any("no recorded working directory" in w for w in data["warnings"])

    def test_date_filters_inclusive_boundaries(self, cli):
        _, out, _ = cli("list", "--since", "2026-06-05")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "codex:bbb",
        ]
        _, out, _ = cli("list", "--until", "2026-06-05")  # whole day included
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "codex:bbb",
            "claude:aaa",
        ]
        _, out, _ = cli("list", "--since", "2026-06-02", "--until", "2026-06-08")
        assert [s["id"] for s in json.loads(out)["sessions"]] == ["codex:bbb"]

    def test_date_filter_reports_sessions_it_cannot_place(self, cli, sessions):
        sessions[0].updated_at = ""
        _, out, _ = cli("list", "--since", "2026-06-01")
        data = json.loads(out)
        assert "claude:aaa" not in [s["id"] for s in data["sessions"]]
        assert any(
            "1 session(s) with no parseable last-activity timestamp" in w
            for w in data["warnings"]
        )

    def test_limit(self, cli):
        _, out, _ = cli("list", "--limit", "1")
        assert [s["id"] for s in json.loads(out)["sessions"]] == ["claude:ccc"]

    def test_text_format(self, cli):
        code, out, _ = cli("list", "--format", "text", "--limit", "1")
        assert code == 0
        assert out.splitlines()[0].startswith("claude:ccc\t")

    def test_invalid_date_errors_structured(self, cli):
        code, out, err = cli("list", "--since", "junk")
        assert code == 1 and out == ""
        assert json.loads(err)["error"]["code"] == "invalid_date"

    def test_entry_count_and_duration_triage_signals(self, cli):
        _, out, _ = cli("list")
        data = json.loads(out)
        by_id = {s["id"]: s for s in data["sessions"]}
        assert by_id["claude:aaa"]["total_entries"] == 2
        assert by_id["codex:bbb"]["total_entries"] == 1
        assert by_id["claude:ccc"]["duration_seconds"] == 7200
        # No created_at recorded: the span cannot be derived.
        assert by_id["claude:aaa"]["duration_seconds"] is None
        assert data["counts"] == {
            "returned": 3,
            "readable": 3,
            "empty": 0,
            "unreadable": 0,
        }

    def test_unreadable_transcript_counts_null(self, sessions, monkeypatch, capsys):
        sessions.append(
            Session(
                id="zzz",
                provider="claude",
                updated_at="2026-06-10T10:00:00+00:00",
                content_path="/nonexistent/zzz.jsonl",
            )
        )
        monkeypatch.setattr(
            "session_browser.cli.discover_all", lambda *a, **k: sessions
        )
        assert run_cli(["list"]) == 0
        out = capsys.readouterr().out
        by_id = {s["id"]: s for s in json.loads(out)["sessions"]}
        assert by_id["claude:zzz"]["total_entries"] is None
        assert by_id["claude:aaa"]["total_entries"] == 2

    def test_text_format_carries_entries_and_duration_columns(self, cli):
        _, out, _ = cli("list", "--format", "text", "--limit", "1")
        fields = out.splitlines()[0].split("\t")
        assert fields[0] == "claude:ccc"
        assert fields[2] == "1"  # entry count
        assert fields[3] == "2h00m"  # duration
        assert fields[4] == "/home/u/projC"


class TestAround:
    def test_window_filters_excludes_anchor_sorts_nearest_first(self, cli):
        code, out, _err = cli("list", "--around", "codex:bbb", "--window", "1w")
        assert code == 0
        data = json.loads(out)
        # aaa and ccc are both 4d from bbb — the tie breaks by recency; the
        # anchor itself is excluded.
        assert [s["id"] for s in data["sessions"]] == ["claude:ccc", "claude:aaa"]
        assert {s["id"]: s["offset"] for s in data["sessions"]} == {
            "claude:ccc": "+4d00h",
            "claude:aaa": "-4d00h",
        }

    def test_default_window_is_one_day(self, cli):
        _, out, _ = cli("list", "--around", "codex:bbb")
        assert json.loads(out)["sessions"] == []

    def test_window_accepts_leading_dash(self, cli):
        _, out, _ = cli("list", "--around", "codex:bbb", "--window", "-1w")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "claude:aaa",
        ]

    @pytest.mark.parametrize("window", ["999999d", "99999999999999d"])
    def test_a_window_longer_than_dates_go_is_an_error(self, cli, window):
        code, _, err = cli("list", "--around", "codex:bbb", "--window", window)
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_window"

    def test_an_anchor_at_the_edge_of_the_calendar_is_what_is_blamed(
        self, cli, sessions
    ):
        """No --window was given, so none can have been invalid."""
        sessions[0].updated_at = "0001-01-01T00:00:00Z"
        code, _, err = cli("list", "--around", "claude:aaa")
        assert code == 1
        message = json.loads(err)["error"]["message"]
        assert "--window 1d around 0001-01-01T00:00:00+00:00" in message

    @pytest.mark.parametrize("moment", ["2026-06-05T09:30", "2026-06-05 09:30"])
    def test_until_a_moment_is_not_until_the_end_of_its_day(
        self, cli, sessions, moment
    ):
        for s, clock in zip(sessions, ("09:29", "09:31", "23:00"), strict=True):
            s.updated_at = f"2026-06-05T{clock}:00Z"
        _, out, _ = cli("list", "--until", moment)
        assert _ids(out) == ["claude:aaa"]
        _, out, _ = cli("list", "--until", "2026-06-05")
        assert len(_ids(out)) == 3

    def test_until_the_last_day_there_is_means_no_end(self, cli):
        """9999-12-31 has no next day for "that whole day" to end at."""
        _, everything, _ = cli("list")
        code, out, _ = cli("list", "--until", "9999-12-31")
        assert code == 0
        assert json.loads(out)["sessions"] == json.loads(everything)["sessions"]

    def test_composes_with_provider_filter(self, cli):
        _, out, _ = cli(
            "list", "--around", "codex:bbb", "--window", "1w", "--provider", "claude"
        )
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "claude:aaa",
        ]

    def test_anchor_provider_joins_discovery_hint(self, sessions, monkeypatch, capsys):
        hints = []

        def fake(providers=None):
            hints.append(providers)
            return sessions

        monkeypatch.setattr("session_browser.cli.discover_all", fake)
        assert (
            run_cli(
                [
                    "list",
                    "--provider",
                    "claude",
                    "--around",
                    "codex:bbb",
                    "--window",
                    "1w",
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert hints == [["claude", "codex"]]

    def test_anchor_prefix_resolves(self, cli):
        _, out, _ = cli("list", "--around", "bb", "--window", "1w")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "claude:aaa",
        ]

    def test_text_format_carries_offset_column(self, cli):
        _, out, _ = cli(
            "list", "--around", "codex:bbb", "--window", "1w", "--format", "text"
        )
        first = out.splitlines()[0].split("\t")
        assert first[0] == "claude:ccc"
        assert first[2] == "+4d00h"

    def test_search_composes_and_results_carry_offset(self, cli):
        _, out, _ = cli(
            "search",
            "wombat",
            "--around",
            "codex:bbb",
            "--window",
            "1w",
            "--mode",
            "ids",
        )
        data = json.loads(out)
        assert data["filters"]["around"] == "codex:bbb"
        assert data["filters"]["window"] == "1w"
        assert [r["id"] for r in data["results"]] == ["claude:ccc", "claude:aaa"]
        assert [r["offset"] for r in data["results"]] == ["+4d00h", "-4d00h"]

    def test_window_without_around_errors(self, cli):
        code, _, err = cli("list", "--window", "1d")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_filter"

    def test_around_with_since_errors(self, cli):
        code, _, err = cli("list", "--around", "codex:bbb", "--since", "-1d")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_filter"

    def test_invalid_window_errors(self, cli):
        code, _, err = cli("list", "--around", "codex:bbb", "--window", "junk")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_window"

    def test_unknown_anchor_errors(self, cli):
        code, _, err = cli("list", "--around", "zzz")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "unknown_session"


class TestAfterBefore:
    """--after/--before: bounds taken from a session instead of typed."""

    def test_after_keeps_what_came_later_and_leaves_the_anchor_out(self, cli):
        code, out, _ = cli("list", "--after", "codex:bbb")
        assert code == 0
        assert _ids(out) == ["claude:ccc"]

    def test_before_is_the_mirror(self, cli):
        _, out, _ = cli("list", "--before", "codex:bbb")
        assert _ids(out) == ["claude:aaa"]

    def test_a_later_session_of_the_same_day_is_found(self, cli, sessions):
        """The case the flag is for: the next day typed into --since misses
        the session that reopened the question two hours later."""
        sessions.append(
            replace(sessions[1], id="ddd", updated_at="2026-06-05T12:00:00+00:00")
        )
        _, out, _ = cli("list", "--since", "2026-06-06")
        assert _ids(out) == ["claude:ccc"]
        _, out, _ = cli("list", "--after", "codex:bbb")
        assert _ids(out) == ["claude:ccc", "codex:ddd"]

    def test_the_bound_is_inclusive_on_both_sides(self, cli, sessions):
        """A session last active at the very same instant is not the anchor,
        and nothing says which of the two came first."""
        sessions.append(replace(sessions[1], id="twin"))
        for flag in ("--after", "--before"):
            _, out, _ = cli("list", flag, "codex:bbb")
            assert "codex:twin" in _ids(out)
            assert "codex:bbb" not in _ids(out)

    @pytest.mark.parametrize("ident", ["codex:bbb", "bbb", "codex:b", "bb"])
    def test_every_id_form_get_takes(self, cli, ident):
        _, out, _ = cli("list", "--after", ident)
        assert _ids(out) == ["claude:ccc"]
        _, out, _ = cli("list", "--before", ident)
        assert _ids(out) == ["claude:aaa"]

    def test_both_give_the_span_between_two_sessions(self, cli):
        _, out, _ = cli("list", "--after", "claude:aaa", "--before", "claude:ccc")
        assert _ids(out) == ["codex:bbb"]
        assert "warnings" not in json.loads(out)

    def test_anchors_the_wrong_way_round_say_so(self, cli):
        code, out, _ = cli("list", "--after", "claude:ccc", "--before", "claude:aaa")
        assert code == 0
        data = json.loads(out)
        assert data["sessions"] == []
        [warning] = data["warnings"]
        assert warning == (
            "no session can match: --after claude:ccc starts the window at "
            "2026-06-09T10:00:00+00:00 and --before claude:aaa ends it at "
            "2026-06-01T10:00:00+00:00"
        )

    @pytest.mark.parametrize(
        "argv",
        [
            ("--after", "claude:ccc", "--until", "2026-06-05"),
            ("--since", "2026-06-05", "--before", "claude:aaa"),
            # --until's day ends at the instant --since's begins, so the one
            # moment they share is outside the window.
            ("--since", "2026-06-05", "--until", "2026-06-04"),
        ],
    )
    def test_any_window_that_ends_before_it_starts_says_so(self, cli, argv):
        _, out, _ = cli("search", "wombat", *argv)
        data = json.loads(out)
        assert data["results"] == []
        assert [w for w in data["warnings"] if "no session can match" in w]
        _, out, _ = cli("calls", "wombat", *argv)
        data = json.loads(out)
        assert data["calls"] == []
        assert [w for w in data["warnings"] if "no session can match" in w]
        _, out, _ = cli("stats", "--format", "json", *argv)
        data = json.loads(out)
        assert data["total"] == 0
        assert len(data["warnings"]) == 1

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            # The date is the later lower bound, then the anchor is.
            (("--after", "claude:aaa", "--since", "2026-06-06"), ["claude:ccc"]),
            (("--after", "codex:bbb", "--since", "2026-06-01"), ["claude:ccc"]),
            # Likewise for the earlier upper bound.
            (("--before", "claude:ccc", "--until", "2026-06-02"), ["claude:aaa"]),
            (("--before", "codex:bbb", "--until", "2026-06-30"), ["claude:aaa"]),
            # A date-only --until still takes in its whole day.
            (("--after", "claude:aaa", "--until", "2026-06-05"), ["codex:bbb"]),
        ],
    )
    def test_the_tighter_of_an_anchor_and_a_date_wins(self, cli, argv, expected):
        _, out, _ = cli("list", *argv)
        assert _ids(out) == expected

    def test_at_one_instant_the_day_that_ended_is_tighter(self, cli, sessions):
        """--until's day stops short of the midnight --before takes in."""
        for sid in ("midnight", "twin"):
            sessions.append(
                replace(sessions[1], id=sid, updated_at="2026-06-05T00:00:00+00:00")
            )
        before = ("--before", "codex:midnight")
        _, out, _ = cli("list", *before)
        assert _ids(out) == ["codex:twin", "claude:aaa"]
        _, out, _ = cli("list", *before, "--until", "2026-06-04")
        assert _ids(out) == ["claude:aaa"]

    @pytest.mark.parametrize("flag", ["--after", "--before"])
    def test_around_is_refused(self, cli, flag):
        code, _, err = cli("list", "--around", "codex:bbb", flag, "claude:aaa")
        assert code == 1
        error = json.loads(err)["error"]
        assert error["code"] == "invalid_filter"
        assert "--after/--before" in error["message"]

    @pytest.mark.parametrize(
        ("argv", "hint"),
        [
            # Another provider's anchor is scanned for as well.
            (("--after", "codex:bbb"), [["claude", "codex"]]),
            (("--after", "claude:aaa"), [["claude"]]),
            (("--after", "codex:bbb", "--before", "pi:x"), [["claude", "codex", "pi"]]),
            # An id that names no provider may be under any of them.
            (("--after", "bbb"), [None]),
            (("--after", "codex:bbb", "--before", "ccc"), [None]),
        ],
    )
    def test_the_anchors_provider_is_discovered_too(
        self, sessions, monkeypatch, capsys, argv, hint
    ):
        hints = []

        def fake(providers=None):
            hints.append(providers)
            return [*sessions, replace(sessions[2], id="x", provider="pi")]

        monkeypatch.setattr("session_browser.cli.discover_all", fake)
        assert run_cli(["list", "--provider", "claude", *argv]) == 0
        assert {i.partition(":")[0] for i in _ids(capsys.readouterr().out)} <= {
            "claude"
        }
        assert hints == hint

    def test_an_anchor_of_another_provider_bounds_the_one_asked_for(self, cli):
        _, out, _ = cli("list", "--provider", "claude", "--after", "codex:bbb")
        assert _ids(out) == ["claude:ccc"]

    @pytest.mark.parametrize(
        "argv",
        [
            ("--cwd", "projC"),
            ("--repo", "gamma"),
            ("--exclude-cwd", "projB"),
            ("--provider", "claude"),
        ],
    )
    def test_filters_that_drop_the_anchor_do_not_lose_the_bound(self, cli, argv):
        code, out, _ = cli("list", "--after", "codex:bbb", *argv)
        assert code == 0
        assert _ids(out) == ["claude:ccc"]

    def test_an_ignored_session_still_anchors(self, cli, ignore_file):
        ignore_file("projB/\n")
        code, out, _ = cli("list", "--after", "codex:bbb")
        assert code == 0
        assert _ids(out) == ["claude:ccc"]

    def test_the_callers_own_session_anchors_without_a_word_about_it(
        self, cli, monkeypatch
    ):
        monkeypatch.setenv("CODEX_THREAD_ID", "bbb")
        _, out, _ = cli("list", "--after", "codex:bbb")
        data = json.loads(out)
        assert _ids(out) == ["claude:ccc"]
        assert "warnings" not in data

    def test_every_filtering_command_takes_them_and_echoes_them(self, cli):
        argv = ("--after", "claude:aaa", "--before", "claude:ccc")
        _, out, _ = cli("search", "quokka", "wombat", "--mode", "ids", *argv)
        data = json.loads(out)
        assert _ids(out, "results") == ["codex:bbb"]
        echoed = [data["filters"]]
        _, out, _ = cli("stats", "--format", "json", *argv)
        data = json.loads(out)
        assert data["total"] == 1
        echoed.append(data["filters"])
        _, out, _ = cli("calls", "wombat", *argv)
        echoed.append(json.loads(out)["filters"])
        for filters in echoed:
            assert filters["after"] == "claude:aaa"
            assert filters["before"] == "claude:ccc"

    def test_unknown_ambiguous_and_untimed_anchors_are_errors(self, cli, sessions):
        sessions.append(replace(sessions[1], id="bbc", updated_at=""))
        for ident, code_ in (
            ("claude:zzz", "unknown_session"),
            ("bb", "ambiguous_session"),
            ("codex:bbc", "invalid_filter"),
        ):
            code, _, err = cli("list", "--after", ident)
            assert code == 1
            assert json.loads(err)["error"]["code"] == code_

    @pytest.mark.parametrize("value", ["2026-06-05", "yesterday", "-1d"])
    def test_a_date_is_answered_with_the_flag_that_takes_one(self, cli, value):
        """git log --after takes a date, so this one will be given them."""
        code, _, err = cli("list", "--after", value)
        assert code == 1
        assert f"use --since {value}" in json.loads(err)["error"]["message"]
        code, _, err = cli("list", "--before", value)
        assert f"use --until {value}" in json.loads(err)["error"]["message"]

    @pytest.mark.parametrize("flag", ["--after", "--before"])
    @pytest.mark.parametrize(
        "argv",
        [
            ("list",),
            ("search", "wombat"),
            ("stats",),
            ("calls", "wombat"),
            ("messages",),
            ("list", "--provider", "claude"),
            ("list", "--around", "codex:bbb"),
        ],
    )
    def test_an_empty_id_is_refused(self, cli, argv, flag):
        """A script's unset variable. Taken as no bound, every session there
        is was listed as having come after it."""
        for value in ("", "  "):
            code, out, err = cli(*argv, flag, value)
            assert (code, out) == (1, "")
            # stats answers in text unless asked otherwise.
            assert f"{flag} needs a session id" in err

    @pytest.mark.parametrize("value", ["", "  "])
    def test_so_is_an_empty_around(self, cli, value):
        code, out, err = cli("list", "--around", value)
        assert (code, out) == (1, "")
        assert "--around needs a session id" in err

    def test_given_twice_is_refused(self, cli):
        with pytest.raises(SystemExit):
            cli("list", "--after", "claude:aaa", "--after", "codex:bbb")


class TestEntryAnchor:
    """--after/--before SESSION:ENTRY: bounded by the moment something was
    said, because a long session can reverse itself before it ends."""

    @pytest.fixture
    def talks(self, monkeypatch, capsys, tmp_path):
        """One long session and four short ones around the middle of it."""

        def said(role, clock, text):
            return {
                "type": role,
                "timestamp": f"2026-06-05T{clock}:00Z" if clock else "",
                "message": {"content": [{"type": "text", "text": text}]},
            }

        def call(clock, n, command):
            use = {
                "type": "tool_use",
                "id": f"toolu_{n}",
                "name": "Bash",
                "input": {"command": command},
            }
            return {
                "type": "assistant",
                "timestamp": f"2026-06-05T{clock}:00Z",
                "message": {"content": [use]},
            }

        def output(clock, n, text):
            result = {
                "type": "tool_result",
                "tool_use_id": f"toolu_{n}",
                "content": text,
            }
            return {
                "type": "user",
                "timestamp": f"2026-06-05T{clock}:00Z",
                "message": {"content": [result]},
            }

        transcripts = {
            "long1": [
                said("user", "10:00", "should the numbat count be cached?"),  # 0
                call("10:01", 1, "frob numbat --before"),  # 1
                output("10:02", 1, "numbat numbat numbat"),  # 2
                said("assistant", "10:03", "decided: cache the numbat count"),  # 3
                said("user", "", "carry on"),  # 4, and nothing says when
                call("12:00", 2, "frob numbat --later"),  # 5
                output("12:01", 2, "a numbat, uncached"),  # 6
                said("user", "12:30", "no: do not cache the numbat"),  # 7
                said("assistant", "12:31", "reverted, and the bilby too"),  # 8
            ],
            "earlier": [said("user", "09:00", "a numbat at breakfast")],
            "between": [said("user", "11:00", "numbat numbat, meanwhile")],
            "later": [said("user", "13:00", "the numbat, afterwards")],
        }
        updated = {
            "long1": "2026-06-05T12:31:00+00:00",
            "earlier": "2026-06-05T09:00:00+00:00",
            "between": "2026-06-05T11:00:00+00:00",
            "later": "2026-06-05T13:00:00+00:00",
        }
        sessions = []
        for sid, records in transcripts.items():
            f = tmp_path / f"{sid}.jsonl"
            f.write_text("".join(json.dumps(r) + "\n" for r in records))
            sessions.append(
                Session(
                    id=sid,
                    provider="claude",
                    # Only the anchor's title holds a phrase of its own.
                    summary="numbat plans" if sid == "long1" else sid,
                    updated_at=updated[sid],
                    content_path=str(f),
                )
            )

        def run(*argv: str):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: sessions
            )
            code = run_cli(list(argv))
            captured = capsys.readouterr()
            return code, captured.out, captured.err

        run.sessions = sessions
        run.path = tmp_path
        return run

    def _search(self, talks, *argv):
        code, out, err = talks("search", *argv)
        assert code == 0, err
        return {r["session_id"]: r for r in json.loads(out)["results"]}

    # -- the bound ---------------------------------------------------------

    def test_the_bound_is_when_the_entry_was_written(self, talks):
        _, out, _ = talks("list", "--after", "claude:long1")
        assert _ids(out) == ["claude:later"]
        _, out, _ = talks("list", "--after", "claude:long1:3")
        assert _ids(out) == ["claude:later", "claude:long1", "claude:between"]

    def test_stats_counts_the_anchor_too(self, talks):
        _, out, _ = talks("stats", "--format", "json", "--after", "claude:long1:3")
        data = json.loads(out)
        assert data["total"] == 3
        assert data["filters"]["after"] == "claude:long1:3"

    def test_before_an_entry_leaves_the_session_out(self, talks):
        _, out, _ = talks("list", "--before", "claude:long1:7")
        assert _ids(out) == ["claude:between", "claude:earlier"]
        # Its last entry is its last activity, which an inclusive bound holds.
        _, out, _ = talks("list", "--before", "claude:long1:8")
        assert _ids(out) == ["claude:between", "claude:earlier"]

    def test_the_last_entry_has_nothing_after_it(self, talks):
        _, out, _ = talks("list", "--after", "claude:long1:8")
        assert _ids(out) == ["claude:later"]

    def test_a_span_inside_one_session(self, talks):
        argv = ("--after", "claude:long1:3", "--before", "claude:long1:7")
        _, out, _ = talks("list", *argv)
        assert _ids(out) == ["claude:between"]
        assert "warnings" not in json.loads(out)
        argv = ("--after", "claude:long1:7", "--before", "claude:long1:3")
        _, out, _ = talks("list", *argv)
        assert _ids(out) == []
        [warning] = json.loads(out)["warnings"]
        assert "--after claude:long1:7 starts the window" in warning

    def test_other_bounds_still_apply_to_the_anchor(self, talks):
        """What it said after the entry keeps it past --after, not past a
        later --since or an --until it outlived."""
        after = ("--after", "claude:long1:3")
        _, out, _ = talks("list", *after, "--since", "2026-06-05T12:45:00Z")
        assert _ids(out) == ["claude:later"]
        _, out, _ = talks("list", *after, "--until", "2026-06-05T12:00:00Z")
        assert _ids(out) == ["claude:between"]

    def test_the_anchor_stays_when_its_last_activity_is_before_the_entry(self, talks):
        """Discovery's last activity is the last message; a tool result or a
        recap can be written after it, and so be the entry that was named."""
        anchor = next(s for s in talks.sessions if s.id == "long1")
        anchor.updated_at = "2026-06-05T12:00:30+00:00"
        _, out, _ = talks("list", "--after", "claude:long1:7")
        assert _ids(out) == ["claude:later", "claude:long1"]
        anchor.updated_at = ""
        _, out, _ = talks("list", "--after", "claude:long1:7")
        assert set(_ids(out)) == {"claude:later", "claude:long1"}
        assert "warnings" not in json.loads(out)

    def test_the_callers_own_session_is_left_out_as_ever(self, talks, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "long1")
        argv = ("list", "--after", "claude:long1:3")
        _, out, _ = talks(*argv)
        data = json.loads(out)
        assert _ids(out) == ["claude:later", "claude:between"]
        assert "--include-current" in data["warnings"][0]
        _, out, _ = talks(*argv, "--include-current")
        assert _ids(out) == ["claude:later", "claude:long1", "claude:between"]

    # -- which entry of which session --------------------------------------

    @pytest.mark.parametrize(
        "ident", ["claude:long1:3", "long1:3", "claude:lo:3", "lo:3", "lo:003"]
    )
    def test_every_id_form_takes_an_entry(self, talks, ident):
        _, out, _ = talks("list", "--after", ident)
        assert _ids(out) == ["claude:later", "claude:long1", "claude:between"]

    def test_digits_after_a_provider_are_an_id_prefix(self, talks):
        """claude:7645 is a session, never entry 7645 of one called claude."""
        code, _, err = talks("list", "--after", "claude:3")
        assert code == 1
        error = json.loads(err)["error"]
        assert error["code"] == "unknown_session"
        assert "claude:3" in error["message"]
        talks.sessions[1].id = "3d0c"
        _, out, _ = talks("list", "--after", "claude:3")
        assert _ids(out) == ["claude:later", "claude:long1", "claude:between"]

    @pytest.mark.parametrize("ident", ["claude:long1:3", "long1:3"])
    def test_an_id_that_resolves_whole_wins(self, talks, ident):
        """No provider writes an id with a colon in it today; one that did
        must not be unreachable."""
        later = next(s for s in talks.sessions if s.id == "later")
        later.id = "long1:3"
        _, out, _ = talks("list", "--before", ident)
        assert _ids(out) == ["claude:long1", "claude:between", "claude:earlier"]

    @pytest.mark.parametrize(
        ("ident", "code_", "says"),
        [
            ("claude:long1:9", "invalid_range", "has 9 entries (indices 0..8)"),
            ("claude:long1:4", "invalid_filter", "no recorded time"),
            ("claude:wrong:3", "unknown_session", "unknown session id: claude:wrong"),
            ("wrong:3", "unknown_session", "unknown session id: wrong"),
            ("l:3", "ambiguous_session", "claude:later, claude:long1"),
            # Not an entry's number, so these are ids, and nobody's.
            ("claude:long1:", "unknown_session", "claude:long1:"),
            ("claude:long1:-1", "unknown_session", "claude:long1:-1"),
            ("claude:long1:last", "unknown_session", "claude:long1:last"),
            ("claude:long1:3:4", "unknown_session", "claude:long1:3"),
            ("claude:long1:" + "9" * 5000, "unknown_session", "claude:long1:9"),
            (":3", "unknown_session", ":3"),
            # The last colon of a time is not one either.
            ("2026-06-05T10:03", "invalid_filter", "takes a session, not a date"),
        ],
    )
    @pytest.mark.parametrize("flag", ["--after", "--before"])
    def test_what_does_not_name_an_entry_is_an_error(
        self, talks, flag, ident, code_, says
    ):
        code, _, err = talks("list", flag, ident)
        assert code == 1
        error = json.loads(err)["error"]
        assert error["code"] == code_
        assert says in error["message"]

    def test_a_stamp_that_is_not_text_is_no_time_at_all(self, talks):
        """A record can hold a JSON number where the time should be. That is
        an entry with no recorded time, to whatever reads one."""
        path = Path(talks.sessions[0].content_path)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records[3]["timestamp"] = 1780653720
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        for flag in ("--after", "--before"):
            code, _, err = talks("list", flag, "claude:long1:3")
            assert code == 1
            assert "no recorded time" in json.loads(err)["error"]["message"]
        code, out, _ = talks("get", "claude:long1", "--format", "text")
        assert code == 0
        assert "decided: cache the numbat count" in out
        # Untimed, so last of those --sort first-said puts in order.
        found = self._search(talks, "decided", "breakfast", "--sort", "first-said")
        assert list(found) == ["earlier", "long1"]

    @pytest.mark.parametrize("stamp", [1780653720000, None, ["2026"], {"at": 1}])
    def test_nor_does_one_stop_what_shows_it(self, talks, stamp):
        path = Path(talks.sessions[0].content_path)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for record in records:
            record["timestamp"] = stamp
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        code, out, _ = talks("calls", "frob", "--format", "text")
        assert code == 0
        assert out.startswith("\tclaude:long1\t1\tBash\t")
        _, out, _ = talks("calls", "frob")
        assert {c["timestamp"] for c in json.loads(out)["calls"]} == {""}
        _, out, _ = talks("get", "claude:long1", "--format", "json")
        assert {e["timestamp"] for e in json.loads(out)["entries"]} == {None}
        assert self._search(talks, "decided")["long1"]["first_said_at"] is None

    @pytest.mark.parametrize(
        "stamp",
        [
            "0001-01-01T00:00:00Z",
            "0001-01-01T00:00:00+14:00",  # in the year 0, by UTC
            "9999-12-31T23:59:59-12:00",
        ],
    )
    def test_a_time_at_the_edge_of_the_calendar_stops_nothing(self, talks, stamp):
        path = Path(talks.sessions[0].content_path)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for record in records:
            record["timestamp"] = stamp
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        talks.sessions[0].created_at = talks.sessions[0].updated_at = stamp
        for argv in (
            ("list", "--format", "text"),
            ("get", "claude:long1"),
            ("calls", "frob", "--format", "text"),
        ):
            assert talks(*argv)[0] == 0
        code, out, _ = talks("stats", "--format", "json")
        assert code == 0
        # Counted, though no day of the window is its own.
        assert json.loads(out)["total"] == len(talks.sessions)

    def test_an_unreadable_or_empty_anchor_is_an_error(self, talks):
        path = Path(talks.sessions[0].content_path)
        path.write_text("")
        code, _, err = talks("list", "--after", "claude:long1:0")
        assert code == 1
        assert "has 0 entries" in json.loads(err)["error"]["message"]
        path.unlink()
        code, _, err = talks("list", "--after", "claude:long1:0")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "unreadable_session"
        # Its last activity is discovery's, and needs no transcript.
        code, _, _ = talks("stats", "--after", "claude:long1")
        assert code == 0

    def test_the_anchors_provider_is_discovered_too(self, talks, monkeypatch, capsys):
        hints = []

        def fake(providers=None):
            hints.append(providers)
            return talks.sessions

        monkeypatch.setattr("session_browser.cli.discover_all", fake)
        for ident in ("claude:long1:3", "long1:3"):
            assert run_cli(["list", "--provider", "pi", "--after", ident]) == 0
        capsys.readouterr()
        assert hints == [["pi", "claude"], None]

    # -- what is reported from the session itself --------------------------

    @pytest.mark.parametrize("limit", [(), ("--limit", "5"), ("--limit", "2")])
    @pytest.mark.parametrize("sort", ["recent", "matches", "first-said"])
    def test_search_reports_only_what_the_anchor_said_later(self, talks, limit, sort):
        whole = self._search(talks, "numbat")["long1"]
        assert (whole["match_count"], whole["first_match"]) == (9, 0)
        found = self._search(
            talks, "numbat", "--after", "claude:long1:3", "--sort", sort, *limit
        )
        long1 = found["long1"]
        assert long1["match_count"] == 3
        assert (long1["first_match"], long1["last_match"]) == (5, 7)
        assert long1["match_roles"] == {"tool": 2, "user": 1}
        assert long1["first_authored_match"] == 7
        assert long1["first_said_at"] == "2026-06-05T12:30:00Z"
        assert [s["entry_index"] for s in long1["snippets"]] == [5, 6, 7]
        # How long the session is does not depend on where it was entered.
        assert long1["total_entries"] == 9

    def test_every_sort_orders_by_what_came_after(self, talks):
        """Counted whole the long session has the most matches and said it
        first; after entry 6 it has one, said last but one."""
        after = ("--after", "claude:long1:6")
        orders = {
            sort: list(self._search(talks, "numbat", *after, "--sort", sort))
            for sort in ("recent", "oldest", "matches", "first-said")
        }
        assert orders == {
            "recent": ["later", "long1"],
            "oldest": ["long1", "later"],
            "matches": ["later", "long1"],  # one each, so by recency
            "first-said": ["long1", "later"],
        }
        assert list(
            self._search(
                talks, "numbat", "--after", "claude:long1:3", "--sort", "first-said"
            )
        ) == ["between", "long1", "later"]

    @pytest.mark.parametrize("limit", [(), ("--limit", "5"), ("--limit", "1")])
    def test_matches_up_to_the_entry_do_not_bring_the_anchor_in(self, talks, limit):
        """Neither the entry itself nor its title: the title has no place
        among the entries, so it cannot have come after one of them."""
        found = self._search(talks, "numbat", "--after", "claude:long1:7", *limit)
        assert list(found) == ["later"]
        assert "long1" in self._search(talks, "plans")
        for query in ("plans", "decided"):
            argv = (query, "--after", "claude:long1:3", *limit)
            assert self._search(talks, *argv) == {}

    def test_a_title_match_is_still_named_beside_a_later_one(self, talks):
        found = self._search(talks, "numbat", "--after", "claude:long1:3")
        assert found["long1"]["summary_matches"] == ["numbat"]

    @pytest.mark.parametrize(
        ("role", "expected"),
        [("user", (1, 7)), ("tool", (2, 5)), ("assistant", None)],
    )
    @pytest.mark.parametrize("limit", [(), ("--limit", "5")])
    def test_role_composes(self, talks, role, expected, limit):
        found = self._search(
            talks, "numbat", "--after", "claude:long1:3", "--role", role, *limit
        )
        got = found.get("long1")
        assert (got and (got["match_count"], got["first_match"])) == expected

    @pytest.mark.parametrize("limit", [(), ("--limit", "5")])
    def test_match_all_needs_every_phrase_after_the_entry(self, talks, limit):
        after = ("--match-all", "--after", "claude:long1:3", *limit)
        assert list(self._search(talks, "numbat", "bilby", *after)) == ["long1"]
        # Said before it, and in the title, which counts for no phrase here.
        assert self._search(talks, "bilby", "decided", *after) == {}
        assert self._search(talks, "bilby", "plans", *after) == {}

    def test_full_mode_carries_the_entries_after_it(self, talks):
        argv = ("search", "numbat", "--mode", "full", "--after", "claude:long1:3")
        _, out, _ = talks(*argv)
        found = {r["session_id"]: r for r in json.loads(out)["results"]}
        assert [e["entry_index"] for e in found["long1"]["entries"]] == [4, 5, 6, 7, 8]
        assert found["long1"]["entries"][3]["text"] == "no: do not cache the numbat"
        assert [e["entry_index"] for e in found["later"]["entries"]] == [0]
        _, out, _ = talks(*argv, "--format", "text")
        assert "- Entries: 4–8 of 9" in out
        assert "decided: cache" not in out
        assert "- Entries: 1\n" in out
        out_dir = talks.path / "out"
        code, _, _ = talks(*argv, "--output-dir", str(out_dir))
        assert code == 0
        assert "- Entries: 4–8 of 9" in (out_dir / "claude-long1.md").read_text()

    def test_calls_lists_only_the_calls_after_it(self, talks):
        _, out, _ = talks("calls", "frob")
        assert [c["entry_index"] for c in json.loads(out)["calls"]] == [1, 5]
        _, out, _ = talks("calls", "frob", "--after", "claude:long1:3")
        [call] = json.loads(out)["calls"]
        # Still paired with its output, by its place in the whole session.
        assert (call["entry_index"], call["result_index"]) == (5, 6)
        assert call["result"] == "a numbat, uncached"
        _, out, _ = talks("calls", "frob numbat", "--after", "long1:3", "--count-by")
        assert json.loads(out)["counts"] == [{"word": "--later", "count": 1}]
        # The output came after entry 1; the call it answers did not.
        _, out, _ = talks("calls", "numbat --before", "--after", "long1:1")
        assert json.loads(out)["calls"] == []


class TestListSortAndTruncation:
    def test_sort_oldest_reverses_recency(self, cli):
        _, out, _ = cli("list", "--sort", "oldest")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:aaa",
            "codex:bbb",
            "claude:ccc",
        ]

    def test_limit_truncation_is_loud(self, cli):
        _, out, _ = cli("list", "--limit", "1")
        data = json.loads(out)
        assert [s["id"] for s in data["sessions"]] == ["claude:ccc"]
        w = [w for w in data["warnings"] if "--limit 1 dropped" in w]
        assert len(w) == 1
        assert "dropped 2 session(s)" in w[0]
        assert "2026-06-01" in w[0]  # oldest dropped session's date
        assert "oldest sessions were dropped first" in w[0]

    def test_hint_names_only_sorts_list_actually_has(self, cli):
        """The bug this warning exists to prevent: pointing the reader at
        `--sort matches`, which only `search` accepts."""
        _, out, _ = cli("list", "--limit", "1")
        w = next(w for w in json.loads(out)["warnings"] if "dropped" in w)
        assert "--sort oldest" in w
        assert "--sort matches" not in w

    def test_no_truncation_no_warning(self, cli):
        _, out, _ = cli("list", "--limit", "5")
        assert not any("dropped" in w for w in json.loads(out).get("warnings", []))

    def test_truncation_warning_reaches_stderr_in_text_mode(self, cli):
        _, _out, err = cli("list", "--limit", "1", "--format", "text")
        assert "--limit 1 dropped 2 session(s)" in err

    def test_around_keeps_nearest_first_over_sort(self, cli):
        """--around answers "what was next to this", so its nearest-first
        order outranks --sort rather than being reversed by it."""
        ids = []
        for order in ("recent", "oldest"):
            _, out, _ = cli("list", "--around", "claude:ccc", "--sort", order)
            ids.append([s["id"] for s in json.loads(out)["sessions"]])
        assert ids[0] == ids[1]

    def test_limit_applied_before_entry_counts(self, cli, monkeypatch):
        """Deferring the limit must not widen the I/O: a listing reads
        exactly as many transcripts as it prints."""
        # Local import: the module-level name `cli` is the fixture.
        from session_browser import cli as cli_module

        counted = []
        real = cli_module._entry_count
        monkeypatch.setattr(
            "session_browser.cli._entry_count",
            lambda s: (counted.append(s.id), real(s))[1],
        )
        cli("list", "--limit", "1")
        assert counted == ["ccc"]


class TestExcludeCwd:
    """--exclude-cwd: the only negative metadata filter. Opt-in, repeatable,
    and applied before --limit so scratch sessions cannot eat the budget."""

    def test_absent_flag_changes_nothing(self, cli):
        """The not-default guarantee: silently dropping results is the failure
        this filter is written to avoid, so exclusion never happens
        uninvited."""
        _, out, _ = cli("list")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "codex:bbb",
            "claude:aaa",
        ]

    def test_repeatable_case_insensitive_and_ored(self, cli):
        _, out, _ = cli("list", "--exclude-cwd", "projA", "--exclude-cwd", "PROJC")
        assert [s["id"] for s in json.loads(out)["sessions"]] == ["codex:bbb"]

    def test_composes_with_positive_cwd_as_intersection(self, cli):
        """--cwd narrows, --exclude-cwd then subtracts; not a union, not an
        override."""
        _, out, _ = cli("list", "--cwd", "/home/u", "--exclude-cwd", "projA")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "codex:bbb",
        ]

    def test_applied_before_limit_and_entry_count_io(self, cli, monkeypatch):
        """The whole point of the issue. If exclusion ran after --limit, the
        noise would still consume the budget and the feature would look
        implemented while doing nothing. Also pins that excluded rows never
        have their transcripts opened."""
        from session_browser import cli as cli_module

        counted = []
        real = cli_module._entry_count
        monkeypatch.setattr(
            "session_browser.cli._entry_count",
            lambda s: (counted.append(s.id), real(s))[1],
        )
        _, out, _ = cli("list", "--exclude-cwd", "projC", "--limit", "1")
        assert [s["id"] for s in json.loads(out)["sessions"]] == ["codex:bbb"]
        assert counted == ["bbb"]

    def test_search_excludes_candidates_before_the_scan(self, cli, monkeypatch):
        """Excluded sessions must not reach the transcript scan — that is
        where search's cost lives, so this is the perf property."""
        from session_browser import cli as cli_module

        seen = []
        real = cli_module.search_sessions

        def spy(candidates, queries, **kw):
            seen.extend(s.id for s in candidates)
            return real(candidates, queries, **kw)

        monkeypatch.setattr("session_browser.cli.search_sessions", spy)
        cli("search", "wombat", "--mode", "ids", "--exclude-cwd", "projA")
        assert "aaa" not in seen and "ccc" in seen

    def test_missing_cwd_is_retained(self, sessions, monkeypatch, capsys):
        """A session with no recorded cwd has nothing to match against, so a
        non-empty pattern never removes it. --here is the flag that drops
        those, and it says so."""
        rows = sessions + [
            Session(
                id="nocwd",
                provider="claude",
                updated_at="2026-06-10T10:00:00+00:00",
            )
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: rows)
        run_cli(["list", "--exclude-cwd", "projA"])
        out = capsys.readouterr().out
        assert "claude:nocwd" in [s["id"] for s in json.loads(out)["sessions"]]

    def test_around_anchor_resolves_even_when_excluded(self, cli):
        """Anchor lookup reads the unfiltered discovery set, so excluding the
        anchor's own cwd must not make it unfindable."""
        code, out, _ = cli(
            "list",
            "--around",
            "claude:aaa",
            "--window",
            "30d",
            "--exclude-cwd",
            "projA",
        )
        assert code == 0
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "codex:bbb",
            "claude:ccc",
        ]

    @pytest.mark.parametrize("value", ["", "   "])
    @pytest.mark.parametrize("command", ["list", "search", "stats"])
    def test_blank_pattern_is_a_structured_error(self, cli, command, value):
        """An empty substring is contained in every string, so a silent no-op
        here would return an empty corpus and read as 'nothing matched'."""
        argv = [command] + (["wombat"] if command == "search" else [])
        # stats defaults to text; ask all three for json so one assertion holds.
        code, _, err = cli(*argv, "--format", "json", "--exclude-cwd", value)
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_filter"

    def test_warns_with_count_and_patterns(self, cli):
        _, out, _ = cli("list", "--exclude-cwd", "projA")
        warnings = json.loads(out)["warnings"]
        assert any("removed 1 session(s) matching proja" in w for w in warnings)

    def test_count_is_measured_against_the_filtered_view(self, cli):
        """Regression: the block first sat above --since, so it counted
        sessions the caller was never going to see — reporting `removed 2` on
        a listing that lost 1. Membership was right, the number was not, and
        an overstated warning misleads exactly like a silent one."""
        _, out, _ = cli(
            "list", "--since", "2026-06-04", "--exclude-cwd", "/home/u/proj"
        )
        data = json.loads(out)
        # aaa (06-01) is outside the window; only bbb and ccc were on offer.
        assert data["sessions"] == []
        assert any("removed 2 session(s)" in w for w in data["warnings"])

    def test_no_warning_when_nothing_matched(self, cli):
        _, out, _ = cli("list", "--exclude-cwd", "nosuchdir")
        assert "warnings" not in json.loads(out)

    def test_filters_echo_records_the_patterns(self, cli):
        """search/stats JSON echo every filter; an omitted key would make the
        artifact misreport what actually ran."""
        _, out, _ = cli("search", "wombat", "--mode", "ids", "--exclude-cwd", "projA")
        assert json.loads(out)["filters"]["exclude_cwd"] == ["projA"]


@pytest.fixture
def ignore_file(tmp_path, monkeypatch):
    """Write the user's ignore file into an isolated config home."""
    home = tmp_path / "config-home"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))

    def write(text: str) -> Path:
        path = home / "session-browser" / "ignore"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    return write


def _ids(out: str, key: str = "sessions") -> list[str]:
    return [s["id"] for s in json.loads(out)[key]]


class TestIgnoreFile:
    """The ignore file, on the ripgrep model: silent, --no-ignore to reach
    past it, and anything named explicitly is never ignored."""

    def test_ignored_sessions_leave_list_silently(self, cli, ignore_file):
        ignore_file("# loop runs\n/home/u/projA/\n")
        _, out, _ = cli("list")
        assert _ids(out) == ["claude:ccc", "codex:bbb"]
        assert "warnings" not in json.loads(out)

    def test_no_ignore_restores_them_and_is_echoed(self, cli, ignore_file):
        ignore_file("projA/\n")
        _, out, _ = cli("search", "wombat", "--mode", "ids", "--no-ignore")
        data = json.loads(out)
        assert data["filters"]["no_ignore"] is True
        assert {r["id"] for r in data["results"]} == {"claude:aaa", "claude:ccc"}

    def test_search_and_stats_respect_it(self, cli, ignore_file):
        ignore_file("projA/\n")
        _, out, _ = cli("search", "wombat", "--mode", "ids")
        assert [r["id"] for r in json.loads(out)["results"]] == ["claude:ccc"]
        _, out, _ = cli("stats", "--format", "json")
        assert json.loads(out)["total"] == 2

    def test_get_by_id_is_never_ignored(self, cli, ignore_file):
        """rg searches a file you name even when it is ignored; so does get."""
        ignore_file("projA/\n")
        code, out, _ = cli("get", "claude:aaa", "--format", "json")
        assert code == 0
        assert json.loads(out)["session"]["id"] == "claude:aaa"

    def test_around_anchor_resolves_inside_ignored_territory(self, cli, ignore_file):
        ignore_file("projA/\n")
        code, out, _ = cli("list", "--around", "claude:aaa", "--window", "30d")
        assert code == 0
        assert _ids(out) == ["codex:bbb", "claude:ccc"]

    def test_empty_result_names_what_the_ignore_file_hid(self, cli, ignore_file):
        """ripgrep's 'No files were searched' case: the one time the ignore
        file speaks, because silence here would read as 'no such history'."""
        ignore_file("projA/\n")
        _, out, _ = cli("list", "--cwd", "projA")
        data = json.loads(out)
        assert data["sessions"] == []
        assert any(
            "1 that would have are hidden by the ignore file" in w
            and "--no-ignore" in w
            for w in data["warnings"]
        )

    def test_empty_result_unrelated_to_ignore_stays_quiet_about_it(
        self, cli, ignore_file
    ):
        ignore_file("projA/\n")
        _, out, _ = cli("list", "--provider", "codex", "--cwd", "projC")
        assert not any("ignore file" in w for w in json.loads(out).get("warnings", []))

    def test_negation_and_home_expansion(self, cli, ignore_file, monkeypatch):
        monkeypatch.setattr("session_browser.config.Path.home", lambda: Path("/home/u"))
        ignore_file("~/\n!~/projC/\n")
        _, out, _ = cli("list")
        assert _ids(out) == ["claude:ccc"]

    def test_invalid_pattern_is_a_structured_error_naming_the_line(
        self, cli, ignore_file
    ):
        """A pattern skipped silently would leave noise showing while the user
        believes it hidden."""
        path = ignore_file("projA/\n\\\n")
        code, _, err = cli("list", "--format", "json")
        assert code == 1
        error = json.loads(err)["error"]
        assert error["code"] == "invalid_config"
        assert f"{path}:2:" in error["message"]


class TestConfigLoading:
    def test_absent_comment_only_and_non_directory_homes_ignore_nothing(
        self, tmp_path, monkeypatch
    ):
        from session_browser import config

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "missing"))
        assert config.load_ignore() is None
        # The comparator's "read no config" setting.
        monkeypatch.setenv("XDG_CONFIG_HOME", os.devnull)
        assert config.load_ignore() is None
        assert config.load_tui_settings() == {"ignored_notice": True}
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        (tmp_path / "session-browser").mkdir()
        (tmp_path / "session-browser" / "ignore").write_text("# nothing yet\n\n")
        assert config.load_ignore() is None

    def test_falls_back_to_dot_config_under_home(self, tmp_path, monkeypatch):
        from session_browser import config

        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        monkeypatch.setattr("session_browser.config.Path.home", lambda: tmp_path)
        assert config.ignore_path() == tmp_path / ".config/session-browser/ignore"

    def test_rules_match_directories_and_everything_below(self, tmp_path, monkeypatch):
        from session_browser import config

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        (tmp_path / "session-browser").mkdir()
        (tmp_path / "session-browser" / "ignore").write_text("dogfood/\n")
        rules = config.load_ignore()
        assert rules.ignores("/Users/x/Projects/dogfood")
        assert rules.ignores("/Users/x/Projects/dogfood/armA")
        assert not rules.ignores("/Users/x/Projects/dogfood-notes")
        assert not rules.ignores(None)
        assert not rules.ignores("")

    @pytest.mark.parametrize(
        ("toml", "expected"),
        [
            ("", True),
            ("[tui]\nignored_notice = false\n", False),
            ("[other]\nx = 1\n", True),
        ],
    )
    def test_tui_notice_setting(self, tmp_path, monkeypatch, toml, expected):
        from session_browser import config

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        (tmp_path / "session-browser").mkdir()
        (tmp_path / "session-browser" / "config.toml").write_text(toml)
        assert config.load_tui_settings()["ignored_notice"] is expected

    @pytest.mark.parametrize("toml", ["[tui]\nignored_notice = 'no'\n", "[tui\n"])
    def test_bad_settings_are_errors(self, tmp_path, monkeypatch, toml):
        from session_browser import config

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        (tmp_path / "session-browser").mkdir()
        (tmp_path / "session-browser" / "config.toml").write_text(toml)
        with pytest.raises(config.ConfigError, match=r"config\.toml"):
            config.load_tui_settings()


class TestListDiagnostics:
    def test_unreadable_and_empty_rows_flagged_in_warnings(
        self, sessions, tmp_path, monkeypatch, capsys
    ):
        hollow_file = tmp_path / "hollow.jsonl"
        hollow_file.write_text("")
        rows = sessions + [
            Session(
                id="bad",
                provider="claude",
                updated_at="2026-06-07T10:00:00+00:00",
                content_path="/nonexistent/bad.jsonl",
            ),
            Session(
                id="hollow",
                provider="claude",
                updated_at="2026-06-08T10:00:00+00:00",
                content_path=str(hollow_file),
            ),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: rows)
        assert run_cli(["list"]) == 0
        data = json.loads(capsys.readouterr().out)
        warns = " ".join(data["warnings"])
        assert "claude:bad" in warns and "unreadable" in warns
        assert "claude:hollow" in warns and "zero entries" in warns
        assert data["counts"] == {
            "returned": 5,
            "readable": 3,
            "empty": 1,
            "unreadable": 1,
        }

    def test_healthy_sessions_produce_no_diagnostics(self, cli):
        _, out, err = cli("list")
        assert "warnings" not in json.loads(out) and err == ""


class TestGetBatch:
    def test_json_wraps_sessions_in_order(self, cli):
        code, out, _ = cli("get", "claude:aaa", "codex:bbb", "--format", "json")
        assert code == 0
        data = json.loads(out)
        assert [p["session"]["id"] for p in data["sessions"]] == [
            "claude:aaa",
            "codex:bbb",
        ]
        assert "skipped" not in data

    def test_single_id_keeps_flat_shape(self, cli):
        _, out, _ = cli("get", "claude:aaa", "--format", "json")
        assert json.loads(out)["session"]["id"] == "claude:aaa"

    def test_text_concatenates_with_separator(self, cli):
        _, out, _ = cli("get", "claude:aaa", "codex:bbb")
        assert "# Session claude:aaa" in out
        assert "# Session codex:bbb" in out
        assert "\n---\n" in out

    def test_duplicate_ids_dedupe(self, cli):
        _, out, _ = cli("get", "claude:aaa", "aaa", "--format", "json")
        data = json.loads(out)
        assert [p["session"]["id"] for p in data["sessions"]] == ["claude:aaa"]

    def test_output_with_multiple_ids_errors(self, cli, tmp_path):
        code, _, err = cli(
            "get", "claude:aaa", "codex:bbb", "--output", str(tmp_path / "x.md")
        )
        assert code == 1 and "single transcript" in err

    def test_batch_skips_unreadable_and_continues(self, sessions, monkeypatch, capsys):
        broken = sessions + [
            Session(id="ddd", provider="claude", content_path="/nonexistent/ddd.jsonl")
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: broken)
        code = run_cli(["get", "claude:aaa", "claude:ddd", "--format", "json"])
        data = json.loads(capsys.readouterr().out)
        assert code == 0
        assert [p["session"]["id"] for p in data["sessions"]] == ["claude:aaa"]
        assert data["skipped"][0]["id"] == "claude:ddd"

    def test_all_unreadable_is_error(self, sessions, monkeypatch, capsys):
        broken = sessions + [
            Session(id="ddd", provider="claude", content_path="/nonexistent/1.jsonl"),
            Session(id="eee", provider="claude", content_path="/nonexistent/2.jsonl"),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: broken)
        code = run_cli(["get", "ddd", "eee"])
        err = capsys.readouterr().err
        assert code == 1 and "no readable sessions" in err


class TestNearMissSuggestions:
    REAL = "d753769a-f162-4b2d-afd3-42d257893e57"
    TYPO = "d753769a-f162-4b2d-af62-42d257893e57"

    @pytest.fixture
    def longcli(self, sessions, tmp_path, monkeypatch, capsys):
        f = tmp_path / "long.jsonl"
        write_claude(f, ["hello"])
        rows = sessions + [
            Session(
                id=self.REAL,
                provider="claude",
                updated_at="2026-06-11T10:00:00+00:00",
                content_path=str(f),
            )
        ]

        def run(*argv: str):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: rows
            )
            code = run_cli(list(argv))
            cap = capsys.readouterr()
            return code, cap.out, cap.err

        return run

    def test_mistyped_full_id_suggests_near_match(self, longcli):
        code, _, err = longcli("get", f"claude:{self.TYPO}", "--format", "json")
        assert code == 1
        error = json.loads(err)["error"]
        assert error["code"] == "unknown_session"
        assert f"claude:{self.REAL}" in error["message"]
        assert error["details"]["suggestions"] == [f"claude:{self.REAL}"]

    def test_short_unknown_id_gets_no_suggestions(self, longcli):
        code, _, err = longcli("get", "zzz", "--format", "json")
        error = json.loads(err)["error"]
        assert code == 1 and "did you mean" not in error["message"]

    def test_unrelated_long_id_gets_no_suggestions(self, longcli):
        code, _, err = longcli(
            "get", "claude:ffffffff-0000-1111-2222", "--format", "json"
        )
        error = json.loads(err)["error"]
        assert code == 1 and "did you mean" not in error["message"]


class TestClip:
    @pytest.fixture
    def bigcli(self, tmp_path, monkeypatch, capsys):
        f = tmp_path / "big.jsonl"
        write_claude(f, ["small entry", "B" * 10000])
        ss = [
            Session(
                id="big",
                provider="claude",
                summary="big",
                cwd="/x",
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            )
        ]

        def run(*argv: str):
            monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: ss)
            code = run_cli(list(argv))
            cap = capsys.readouterr()
            return code, cap.out, cap.err

        return run

    def test_stdout_clips_by_default_with_marker(self, bigcli):
        code, out, _ = bigcli("get", "claude:big")
        assert code == 0
        assert "B" * 4000 in out
        assert "B" * 4001 not in out
        assert "clipped 6000 chars" in out
        assert "small entry" in out  # short entries untouched

    def test_clip_zero_disables(self, bigcli):
        _, out, _ = bigcli("get", "claude:big", "--clip", "0")
        assert "B" * 10000 in out and "clipped" not in out

    def test_json_carries_clip_and_clipped_text(self, bigcli):
        _, out, _ = bigcli("get", "claude:big", "--format", "json")
        data = json.loads(out)
        assert data["clip"] == 4000
        assert len(data["entries"][1]["text"]) < 4100

    def test_output_file_complete_by_default(self, bigcli, tmp_path):
        dest = tmp_path / "full.md"
        code, _, _ = bigcli("get", "claude:big", "--output", str(dest))
        assert code == 0
        assert "B" * 10000 in dest.read_text()

    def test_explicit_clip_applies_even_with_output(self, bigcli, tmp_path):
        dest = tmp_path / "clipped.md"
        bigcli("get", "claude:big", "--output", str(dest), "--clip", "100")
        text = dest.read_text()
        assert "clipped 9900 chars" in text and "B" * 101 not in text

    def test_negative_clip_errors(self, bigcli):
        code, _, err = bigcli("get", "claude:big", "--clip", "-5")
        assert code == 1 and "--clip must be >= 0" in err


class TestRoleWindowComposition:
    @pytest.fixture
    def mixedcli(self, tmp_path, monkeypatch, capsys):
        f = tmp_path / "mixed.jsonl"
        lines = []
        for i in range(3):
            lines.append(
                json.dumps(
                    {
                        "type": "user",
                        "message": {"content": f"user {i}"},
                        "timestamp": "2026-06-01T10:00:00Z",
                    }
                )
            )
            lines.append(
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {"content": f"reply {i}"},
                        "timestamp": "2026-06-01T10:00:01Z",
                    }
                )
            )
        f.write_text("\n".join(lines) + "\n")
        ss = [
            Session(
                id="mix",
                provider="claude",
                summary="mix",
                cwd="/x",
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            )
        ]

        def run(*argv: str):
            monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: ss)
            code = run_cli(list(argv))
            cap = capsys.readouterr()
            return code, cap.out, cap.err

        return run

    def test_tail_bounds_kept_roles(self, mixedcli):
        # The last raw entry is "reply 2"; --role user --tail 1 must return
        # the last *user* turn, not an empty window.
        _, out, _ = mixedcli(
            "get", "claude:mix", "--role", "user", "--tail", "1", "--format", "json"
        )
        data = json.loads(out)
        assert [e["text"] for e in data["entries"]] == ["user 2"]
        assert data["entries"][0]["entry_index"] == 4
        assert "entry_range" not in data

    def test_head_bounds_kept_roles(self, mixedcli):
        _, out, _ = mixedcli(
            "get",
            "claude:mix",
            "--role",
            "assistant",
            "--head",
            "2",
            "--format",
            "json",
        )
        data = json.loads(out)
        assert [e["text"] for e in data["entries"]] == ["reply 0", "reply 1"]
        assert [e["entry_index"] for e in data["entries"]] == [1, 3]

    def test_entries_stays_absolute_with_role(self, mixedcli):
        _, out, _ = mixedcli(
            "get",
            "claude:mix",
            "--role",
            "user",
            "--entries",
            "2:5",
            "--format",
            "json",
        )
        data = json.loads(out)
        assert [e["entry_index"] for e in data["entries"]] == [2, 4]
        assert data["entry_range"] == {"start": 2, "end": 5}


class TestMainDispatch:
    @pytest.mark.parametrize(
        ("argv", "statuses"),
        [
            (["list"], {launch.READER_GONE}),
            # Before Python 3.14 argparse keeps it to itself that its help
            # could not be written.
            (["search", "--help"], {launch.READER_GONE, 0}),
        ],
    )
    def test_a_reader_that_leaves_is_no_error(self, argv, statuses, tmp_path):
        """What ``| head`` does once it has its lines, and at once here: the
        end of the pipe is gone before the first of them."""
        home = {"HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
        run = subprocess.Popen(
            [sys.executable, "-m", "session_browser", *argv],
            cwd=Path(__file__).resolve().parent.parent,
            env={**os.environ, **home},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        run.stdout.close()
        with run.stderr:
            assert run.stderr.read() == b""
        assert run.wait() in statuses

    def test_any_other_failure_to_write_is_still_said(self, monkeypatch):
        def full(argv):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr("session_browser.cli.run_cli", full)
        monkeypatch.setattr("sys.argv", ["session-browser", "list"])
        with pytest.raises(OSError, match="No space"):
            launch.main()

    def test_bare_invocation_launches_tui(self, monkeypatch):
        from session_browser import app as app_mod

        launched = []
        monkeypatch.setattr(
            app_mod.SessionBrowser, "run", lambda self, *a, **k: launched.append(True)
        )
        monkeypatch.setattr("sys.argv", ["session-browser"])
        app_mod.main()
        assert launched == [True]

    def test_args_dispatch_to_cli_with_exit_code(self, monkeypatch):
        from session_browser import app as app_mod
        from session_browser import cli as cli_mod

        monkeypatch.setattr(cli_mod, "run_cli", lambda argv: 7)
        monkeypatch.setattr("sys.argv", ["session-browser", "list"])
        with pytest.raises(SystemExit) as exc:
            app_mod.main()
        assert exc.value.code == 7


class TestGet:
    def test_canonical_id_text_output_is_complete(self, cli):
        code, out, _err = cli("get", "claude:aaa")
        assert code == 0
        assert out.startswith("# Session claude:aaa")
        assert "User: alpha wombat message" in out
        assert "User: second wombat" in out

    def test_unique_raw_id_resolves(self, cli):
        code, out, _ = cli("get", "bbb")
        assert code == 0 and "# Session codex:bbb" in out

    def test_provider_qualified_id_restricts_discovery(
        self, sessions, monkeypatch, capsys
    ):
        hints = []

        def fake(providers=None):
            hints.append(providers)
            return [s for s in sessions if s.provider == "claude"]

        monkeypatch.setattr("session_browser.cli.discover_all", fake)
        assert run_cli(["get", "claude:aaa"]) == 0
        capsys.readouterr()
        assert hints == [["claude"]]

    def test_raw_id_scans_all_providers(self, sessions, monkeypatch, capsys):
        hints = []

        def fake(providers=None):
            hints.append(providers)
            return sessions

        monkeypatch.setattr("session_browser.cli.discover_all", fake)
        assert run_cli(["get", "bbb"]) == 0
        capsys.readouterr()
        assert hints == [None]

    def test_unknown_id_exits_nonzero(self, cli):
        code, _, err = cli("get", "zzz")
        assert code == 1 and "unknown session id" in err

    def test_unique_raw_prefix_resolves(self, cli):
        code, out, _ = cli("get", "bb")
        assert code == 0 and "# Session codex:bbb" in out

    def test_unique_provider_qualified_prefix_resolves(self, cli):
        code, out, _ = cli("get", "claude:aa")
        assert code == 0 and "# Session claude:aaa" in out

    def test_ambiguous_prefix_lists_candidates(self, sessions, monkeypatch, capsys):
        monkeypatch.setattr(
            "session_browser.cli.discover_all", lambda *a, **k: sessions
        )
        code = run_cli(["get", "claude:"])
        err = capsys.readouterr().err
        assert code == 1 and "unknown session id" in err
        # "aaa" and "ccc" share no prefix, but two same-provider ids that do:
        dup = sessions + [
            Session(id="aab", provider="claude", content_path=sessions[0].content_path)
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: dup)
        code = run_cli(["get", "claude:aa"])
        err = capsys.readouterr().err
        assert code == 1
        assert "ambiguous session id" in err
        assert "claude:aaa" in err and "claude:aab" in err

    def test_exact_id_wins_over_prefix_of_another(
        self, sessions, tmp_path, monkeypatch, capsys
    ):
        longer = tmp_path / "long.jsonl"
        write_claude(longer, ["longer twin"])
        twins = sessions + [
            Session(id="aaa-longer", provider="claude", content_path=str(longer))
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: twins)
        code = run_cli(["get", "claude:aaa"])
        out = capsys.readouterr().out
        assert code == 0 and "# Session claude:aaa\n" in out

    def test_ambiguous_raw_id_lists_all_candidates(
        self, sessions, tmp_path, monkeypatch, capsys
    ):
        dup = tmp_path / "dup.jsonl"
        write_claude(dup, ["dup content"])
        ambiguous = sessions + [
            Session(id="aaa", provider="codex", content_path=str(dup))
        ]
        monkeypatch.setattr(
            "session_browser.cli.discover_all", lambda *a, **k: ambiguous
        )
        code = run_cli(["get", "aaa"])
        err = capsys.readouterr().err
        assert code == 1
        assert "claude:aaa" in err and "codex:aaa" in err

    def test_canonical_id_still_works_when_raw_is_ambiguous(
        self, sessions, tmp_path, monkeypatch, capsys
    ):
        dup = tmp_path / "dup.jsonl"
        write_claude(dup, ["dup content"])
        ambiguous = sessions + [
            Session(id="aaa", provider="codex", content_path=str(dup))
        ]
        monkeypatch.setattr(
            "session_browser.cli.discover_all", lambda *a, **k: ambiguous
        )
        code = run_cli(["get", "codex:aaa"])
        out = capsys.readouterr().out
        assert code == 0 and "# Session codex:aaa" in out

    def test_json_format_structured_entries(self, cli):
        _code, out, _ = cli("get", "claude:aaa", "--format", "json")
        data = json.loads(out)
        assert data["session"]["id"] == "claude:aaa"
        assert data["entries"][0] == {
            "entry_index": 0,
            "role": "user",
            "text": "alpha wombat message",
            "timestamp": "2026-06-01T10:00:00Z",
            "metadata": None,
        }
        assert data["warnings"] == []

    def test_output_file_with_overwrite_protection(self, cli, tmp_path):
        target = tmp_path / "exports" / "session.md"
        code, out, _ = cli("get", "claude:aaa", "--output", str(target))
        assert code == 0
        assert str(target) in out  # confirmation contains the path
        assert "alpha wombat" not in out  # ...not the content
        assert "User: alpha wombat message" in target.read_text()
        code2, _, err2 = cli("get", "claude:aaa", "--output", str(target))
        assert code2 == 1 and "refusing to overwrite" in err2
        code3, _, _ = cli("get", "claude:aaa", "--output", str(target), "--overwrite")
        assert code3 == 0

    def test_output_dash_means_stdout_and_creates_no_file(
        self, cli, tmp_path, monkeypatch
    ):
        """'-' is the Unix convention for stdout, and was taken as a filename.

        The tool wrote a file literally called '-' into the working directory
        and reported 'wrote -'; running it again then failed with 'refusing to
        overwrite existing file: -', which reads as a tool error rather than
        the caller's own slip. Omitting --output already means stdout, so '-'
        now maps onto exactly that.
        """
        monkeypatch.chdir(tmp_path)
        code, out, _ = cli("get", "claude:aaa", "--output", "-")

        assert code == 0
        assert "User: alpha wombat message" in out  # the content, not "wrote -"
        assert "wrote" not in out
        assert not (tmp_path / "-").exists()

        # Repeatable: no file was left to collide with on the next run.
        code2, out2, _ = cli("get", "claude:aaa", "--output", "-")
        assert code2 == 0
        assert out2 == out

        # --format json gives the session, not the output_confirmation shape.
        code3, out3, _ = cli("get", "claude:aaa", "--output", "-", "--format", "json")
        assert code3 == 0
        assert "written" not in json.loads(out3)

        # A file really named '-' is still reachable by a path that says so.
        code4, _, _ = cli("get", "claude:aaa", "--output", "./-")
        assert code4 == 0
        assert (tmp_path / "-").is_file()

    def test_json_output_file_writes_structured_data(self, cli, tmp_path):
        target = tmp_path / "session.json"
        code, out, _ = cli(
            "get", "claude:aaa", "--format", "json", "--output", str(target)
        )
        assert code == 0
        confirmation = json.loads(out)
        assert confirmation["written"] == str(target)
        data = json.loads(target.read_text())
        assert data["session"]["id"] == "claude:aaa"

    def test_unreadable_session_is_an_error(self, sessions, monkeypatch, capsys):
        broken = sessions + [
            Session(id="ddd", provider="claude", content_path="/nope/missing")
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: broken)
        code = run_cli(["get", "ddd"])
        err = capsys.readouterr().err
        assert code == 1 and "could not read session" in err

    def test_partial_parse_succeeds_with_warnings(
        self, sessions, tmp_path, monkeypatch, capsys
    ):
        f = tmp_path / "part.jsonl"
        f.write_text(
            json.dumps({"type": "user", "message": {"content": "good line"}})
            + "\n{broken\n"
        )
        partial = sessions + [Session(id="eee", provider="claude", content_path=str(f))]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: partial)
        code = run_cli(["get", "eee", "--format", "json"])
        out = capsys.readouterr().out
        data = json.loads(out)
        assert code == 0  # partial parse is not an error
        assert data["entries"][0]["text"] == "good line"
        assert len(data["warnings"]) == 1

    def test_partial_parse_text_output_writes_file_and_warns_stderr(
        self, sessions, tmp_path, monkeypatch, capsys
    ):
        """Text mode --output with partial parse: file is written and warning
        is emitted to stderr (same as stdout path)."""
        f = tmp_path / "part.jsonl"
        f.write_text(
            json.dumps({"type": "user", "message": {"content": "good line"}})
            + "\n{broken\n"
        )
        partial = sessions + [Session(id="eee", provider="claude", content_path=str(f))]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: partial)
        target = tmp_path / "partial.txt"
        code = run_cli(["get", "eee", "--output", str(target)])
        out, err = capsys.readouterr()
        assert code == 0
        assert "good line" not in out  # confirmation message, not content
        assert "wrote" in out
        assert "User: good line" in target.read_text()
        assert "parse warning" in err.lower()

    def test_output_parent_is_file_errors_cleanly(self, tmp_path, monkeypatch, capsys):
        """When the parent of --output is a regular file, get a structured CLI
        error, not a raw traceback."""
        parent = tmp_path / "not-a-dir"
        parent.write_text("i am a file, not a directory")
        target = parent / "out.txt"
        f = tmp_path / "dummy.jsonl"
        f.write_text(
            json.dumps({"type": "user", "message": {"content": "hello"}}) + "\n"
        )
        session = Session(id="fff", provider="claude", content_path=str(f))
        monkeypatch.setattr(
            "session_browser.cli.discover_all", lambda *a, **k: [session]
        )
        code = run_cli(["get", "claude:fff", "--output", str(target)])
        _out, err = capsys.readouterr()
        assert code == 1
        assert "not a directory" in err or "could not write output" in err

    def test_atomic_write_helper(self, tmp_path):
        """_write_text_atomic writes final content, handles overwrite, and
        does not leave a temp file behind."""
        from session_browser.cli import _write_text_atomic

        target = tmp_path / "out.txt"
        _write_text_atomic(target, "hello")
        assert target.read_text() == "hello"
        # Overwrite
        _write_text_atomic(target, "world")
        assert target.read_text() == "world"
        # No temp files remain in the directory
        leftovers = [
            p for p in tmp_path.iterdir() if p.name.startswith(".") and p != tmp_path
        ]
        assert len(leftovers) == 0


class TestSearch:
    def test_ids_mode_counts_occurrences_in_recency_order(self, cli):
        code, out, _ = cli("search", "wombat", "--mode", "ids")
        assert code == 0
        data = json.loads(out)
        assert data["query"] == "wombat" and data["mode"] == "ids"
        assert [r["id"] for r in data["results"]] == ["claude:ccc", "claude:aaa"]
        assert {r["id"]: r["match_count"] for r in data["results"]} == {
            "claude:aaa": 2,
            "claude:ccc": 1,
        }
        assert "snippets" not in data["results"][0]
        assert "entries" not in data["results"][0]

    def test_free_text_near_miss_diagnostic_survives_search_envelope(self, cli):
        _, out, _ = cli("search", "wombat", "--cwd", "projAA", "--mode", "ids")
        data = json.loads(out)
        assert data["results"] == []
        assert any("/home/u/projA" in w for w in data["warnings"])

    def test_snippets_default_mode_respects_context(self, cli):
        _, out, _ = cli("search", "wombat", "--context", "6")
        data = json.loads(out)
        assert data["mode"] == "snippets"
        snips = {r["id"]: r["snippets"] for r in data["results"]}
        # "wombat" sits at offset 6 of "gamma wombat note": context 6 reaches
        # offset 0 on the left and the end of the text on the right, so the
        # snippet has no ellipsis on either side.
        assert snips["claude:ccc"] == [
            {"role": "user", "entry_index": 0, "text": "gamma wombat note"}
        ]
        assert len(snips["claude:aaa"]) == 2  # one snippet per occurrence
        # "alpha wombat message" truncates on the right: context 6 past the
        # match ends mid-word, so the snippet carries a trailing ellipsis.
        assert snips["claude:aaa"][0]["text"] == "alpha wombat messa…"

    def test_full_mode_embeds_complete_entries(self, cli):
        _, out, _ = cli("search", "quokka", "--mode", "full")
        data = json.loads(out)
        assert len(data["results"]) == 1
        entries = data["results"][0]["entries"]
        assert entries[0]["role"] == "user"
        assert entries[0]["text"] == "beta quokka message"
        # Same key as the snippets sitting beside them in this very payload,
        # and the same numbering. These are whole transcripts, so the
        # positions start at 0.
        assert [e["entry_index"] for e in entries] == list(range(len(entries)))
        assert entries[0]["entry_index"] == data["results"][0]["first_match"]

    def test_limit_bounds_results_not_candidates(self, cli):
        # 'alpha' only appears in the *oldest* session. A pre-search candidate
        # limit of 1 would scan only the newest session and find nothing.
        code, out, _ = cli("search", "alpha", "--limit", "1")
        assert code == 0
        assert [r["id"] for r in json.loads(out)["results"]] == ["claude:aaa"]

    def test_metadata_filters_compose_with_search(self, cli):
        _, out, _ = cli("search", "wombat", "--provider", "claude", "--cwd", "proja")
        assert [r["id"] for r in json.loads(out)["results"]] == ["claude:aaa"]

    def test_text_format_ids(self, cli):
        code, out, _ = cli("search", "quokka", "--mode", "ids", "--format", "text")
        assert code == 0
        assert out.splitlines()[0].startswith("codex:bbb\t1\t")

    def test_empty_query_is_an_error(self, cli):
        code, _, err = cli("search", "   ")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_query"

    def test_unreadable_sessions_reported_as_skipped(
        self, sessions, monkeypatch, capsys
    ):
        broken = sessions + [
            Session(id="bad", provider="claude", content_path="/nope/missing")
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: broken)
        code = run_cli(["search", "wombat"])
        data = json.loads(capsys.readouterr().out)
        assert code == 0  # other sessions still searched
        assert [s["id"] for s in data["skipped"]] == ["claude:bad"]
        assert [r["id"] for r in data["results"]] == ["claude:ccc", "claude:aaa"]

    def test_no_matches_is_empty_results_exit_zero(self, cli):
        code, out, _ = cli("search", "notthere")
        assert code == 0 and json.loads(out)["results"] == []

    # ── text-format branches ─────────────────────────────────────────────

    def test_text_format_snippets(self, cli):
        """Text mode with --mode snippets includes an indented snippet line."""
        code, out, _ = cli(
            "search",
            "wombat",
            "--format",
            "text",
            "--mode",
            "snippets",
            "--context",
            "6",
        )
        assert code == 0
        lines = out.splitlines()
        # Header line for claude:ccc (the newest match): canonical_id, count, date, summary
        assert any(l.startswith("claude:ccc\t1\t") for l in lines)
        # At least one indented snippet line for the match
        snippet_lines = [l for l in lines if l.startswith("  [0] user: ")]
        assert len(snippet_lines) > 0
        assert "wombat" in snippet_lines[0]

    def test_text_format_full(self, cli):
        """Text mode with --mode full includes a Markdown session header
        and full entry text on stdout."""
        code, out, _ = cli("search", "quokka", "--format", "text", "--mode", "full")
        assert code == 0
        assert "# Session codex:bbb" in out
        assert "beta quokka message" in out

    def test_text_format_skipped_on_stderr(self, sessions, monkeypatch, capsys):
        """Text format with an unreadable session emits the skipped session
        id and error to stderr while matched sessions still appear on stdout."""
        broken = sessions + [
            Session(id="bad", provider="claude", content_path="/nope/missing")
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: broken)
        code = run_cli(["search", "wombat", "--format", "text"])
        out, err = capsys.readouterr()
        assert code == 0
        # Matched sessions still on stdout
        assert "claude:ccc" in out and "claude:aaa" in out
        # Skipped session id on stderr
        assert "claude:bad" in err

    # ── context boundary behavior ────────────────────────────────────────

    def test_negative_context_error(self, cli):
        """Negative --context exits 1 with invalid_filter error code."""
        code, _, err = cli("search", "wombat", "--context", "-1")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_filter"

    def test_context_zero_is_valid(self, cli):
        """Context 0 produces snippets with only the matched text
        (ellipsized as appropriate)."""
        code, out, _ = cli("search", "wombat", "--context", "0")
        assert code == 0
        data = json.loads(out)
        # gamma wombat note: "wombat" at offset 6, match_len=6, context=0
        # → make_snippet returns "…wombat…" (ellipsis on both sides)
        ccc_snippets = [
            s for r in data["results"] if r["id"] == "claude:ccc" for s in r["snippets"]
        ]
        assert len(ccc_snippets) == 1
        assert ccc_snippets[0]["text"] == "…wombat…"


class TestSummaryMatch:
    """search scans summaries too: a session whose *title* names the topic
    must surface even when the transcript never repeats the phrase."""

    @pytest.fixture
    def summary_cli(self, monkeypatch, capsys, tmp_path):
        f = tmp_path / "sql.jsonl"
        write_claude(f, ["please adapt the scripts", "done, all read only"])
        g = tmp_path / "other.jsonl"
        write_claude(g, ["unrelated content"])
        sessions = [
            Session(
                id="sql",
                provider="claude",
                summary="Adapt SQL Scripts For Admin App",
                cwd="/home/u/app_v4",
                updated_at="2026-05-14T10:00:00+00:00",
                content_path=str(f),
            ),
            Session(
                id="oth",
                provider="claude",
                summary="Other Work",
                updated_at="2026-07-01T10:00:00+00:00",
                content_path=str(g),
            ),
        ]

        def run(*argv: str):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: sessions
            )
            code = run_cli(list(argv))
            captured = capsys.readouterr()
            return code, captured.out, captured.err

        return run

    def test_summary_only_match_surfaces_with_phrases(self, summary_cli):
        code, out, _ = summary_cli("search", "sql scripts", "--mode", "ids")
        assert code == 0
        results = json.loads(out)["results"]
        assert [r["id"] for r in results] == ["claude:sql"]
        assert results[0]["match_count"] == 0
        assert results[0]["summary_matches"] == ["sql scripts"]
        # Prefilter-skipped sessions were never parsed; the entry count
        # must be backfilled so the result doesn't look corrupt.
        assert results[0]["total_entries"] == 2

    def test_summary_match_is_markdown_and_case_insensitive(self, summary_cli):
        code, out, _ = summary_cli("search", "`admin` app", "--mode", "ids")
        assert code == 0
        assert [r["id"] for r in json.loads(out)["results"]] == ["claude:sql"]

    def test_content_match_reports_summary_hits_too(self, summary_cli):
        _, out, _ = summary_cli("search", "read only", "admin app", "--mode", "ids")
        results = json.loads(out)["results"]
        assert [r["id"] for r in results] == ["claude:sql"]
        assert results[0]["match_count"] == 1  # content: "read only"
        assert results[0]["summary_matches"] == ["admin app"]

    def test_match_all_satisfied_across_summary_and_content(self, summary_cli):
        _code, out, _ = summary_cli(
            "search", "read only", "admin app", "--match-all", "--mode", "ids"
        )
        assert [r["id"] for r in json.loads(out)["results"]] == ["claude:sql"]
        _code, out, _ = summary_cli(
            "search", "read only", "not anywhere", "--match-all", "--mode", "ids"
        )
        assert json.loads(out)["results"] == []

    def test_text_mode_tags_summary_matches(self, summary_cli):
        _, out, _ = summary_cli(
            "search", "sql scripts", "--mode", "ids", "--format", "text"
        )
        assert "[summary match]" in out.splitlines()[0]


class TestSearchSortAndTruncation:
    def test_sort_oldest_reverses_recency(self, cli):
        _, out, _ = cli("search", "wombat", "--mode", "ids", "--sort", "oldest")
        assert [r["id"] for r in json.loads(out)["results"]] == [
            "claude:aaa",
            "claude:ccc",
        ]

    def test_limit_truncation_is_loud(self, cli):
        _, out, _ = cli("search", "wombat", "--mode", "ids", "--limit", "1")
        data = json.loads(out)
        assert [r["id"] for r in data["results"]] == ["claude:ccc"]
        w = [w for w in data["warnings"] if "--limit 1 dropped" in w]
        assert len(w) == 1
        assert "2026-06-01" in w[0]  # dropped session's date
        assert "oldest matches were dropped first" in w[0]

    def test_no_truncation_no_warning(self, cli):
        _, out, _ = cli("search", "wombat", "--mode", "ids", "--limit", "5")
        assert not any("dropped" in w for w in json.loads(out).get("warnings", []))

    def test_truncation_warning_reaches_stderr_in_text_mode(self, cli):
        _, _out, err = cli(
            "search", "wombat", "--mode", "ids", "--limit", "1", "--format", "text"
        )
        assert "--limit 1 dropped 1 matched session(s)" in err


class TestSnippetCap:
    @pytest.fixture
    def dense_cli(self, monkeypatch, capsys, tmp_path):
        f = tmp_path / "dense.jsonl"
        # 25 occurrences in one entry, each in its own surroundings: windows
        # that were character-for-character identical would be shown once.
        write_claude(f, ["".join(f"tok {i:03d} {'x' * 500} " for i in range(25))])
        sessions = [
            Session(
                id="dense",
                provider="claude",
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            )
        ]

        def run(*argv: str):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: sessions
            )
            code = run_cli(list(argv))
            captured = capsys.readouterr()
            return code, captured.out, captured.err

        return run

    def test_default_cap_and_omitted_count(self, dense_cli):
        _, out, _ = dense_cli("search", "tok", "--context", "8")
        r = json.loads(out)["results"][0]
        assert r["match_count"] == 25
        assert len(r["snippets"]) == 20
        assert r["snippets_omitted"] == 5

    def test_explicit_cap(self, dense_cli):
        _, out, _ = dense_cli("search", "tok", "--max-snippets", "2")
        r = json.loads(out)["results"][0]
        assert len(r["snippets"]) == 2 and r["snippets_omitted"] == 23

    def test_zero_disables_cap(self, dense_cli):
        _, out, _ = dense_cli("search", "tok", "--max-snippets", "0")
        r = json.loads(out)["results"][0]
        assert len(r["snippets"]) == 25
        assert "snippets_omitted" not in r

    def test_negative_cap_is_error(self, dense_cli):
        code, _, err = dense_cli("search", "tok", "--max-snippets", "-1")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_filter"

    def test_text_mode_reports_omission(self, dense_cli):
        _, out, _ = dense_cli(
            "search", "tok", "--format", "text", "--max-snippets", "2", "--context", "8"
        )
        assert "23 more snippet(s) omitted" in out

    def test_a_passage_repeated_in_one_entry_is_shown_once(
        self, monkeypatch, capsys, tmp_path
    ):
        """A tool output that printed a file twice matches twice, and the two
        windows are identical. The repeat spends no slot of the cap and is
        counted as omitted; the same passage in another entry still shows."""
        # A whole block printed twice, so each window sees identical
        # surroundings, as when one file is read under two names.
        passage = "-" * 40 + "\nthe perf gate counts work and does not time anything\n"
        f = tmp_path / "twice.jsonl"
        write_claude(f, [passage * 2, passage])
        monkeypatch.setattr(
            "session_browser.cli.discover_all",
            lambda *a, **k: [
                Session(id="twice", provider="claude", content_path=str(f))
            ],
        )

        assert run_cli(["search", "perf gate", "--context", "20"]) == 0
        r = json.loads(capsys.readouterr().out)["results"][0]
        assert r["match_count"] == 3
        assert [s["entry_index"] for s in r["snippets"]] == [0, 1]
        assert r["snippets_omitted"] == 1

        assert run_cli(["search", "perf gate", "--format", "text"]) == 0
        out = capsys.readouterr().out
        assert out.count("] user: ") == 2
        assert "1 more snippet(s) omitted" in out

    def test_a_match_already_on_screen_is_not_shown_again(
        self, monkeypatch, capsys, tmp_path
    ):
        """Two phrases OR'd together, close in one entry: the second is inside
        the first's window, so its snippet would re-show the same passage. A
        match far enough away still gets its own."""
        f = tmp_path / "near.jsonl"
        write_claude(
            f,
            ["the SIM105 noqa stays: suppress measured 4.85x " + "x" * 300 + " 4.85x"],
        )
        monkeypatch.setattr(
            "session_browser.cli.discover_all",
            lambda *a, **k: [
                Session(id="near", provider="claude", content_path=str(f))
            ],
        )

        assert run_cli(["search", "SIM105", "4.85x", "--context", "60"]) == 0
        r = json.loads(capsys.readouterr().out)["results"][0]
        assert r["match_count"] == 3
        assert len(r["snippets"]) == 2
        assert r["snippets_omitted"] == 1

    def test_empty_text_output_says_so_on_stderr(self, cli):
        """No output at all read as success. stdout stays record-only."""
        for argv in (("search", "notthere"), ("list", "--cwd", "nowhere")):
            code, out, err = cli(*argv, "--format", "text")
            assert code == 0 and out == ""
            assert "no sessions matched" in err

    def test_cap_is_refused_where_there_are_no_snippets(self, dense_cli):
        """Accepted and ignored in --mode ids, it read as a bound on
        something. It bounds nothing there."""
        code, out, err = dense_cli(
            "search", "tok", "--mode", "ids", "--max-snippets", "5"
        )
        assert code == 1 and out == ""
        assert json.loads(err)["error"]["code"] == "invalid_filter"


class TestMarkdownInsensitiveCli:
    def test_plain_query_finds_backticked_text(self, monkeypatch, capsys, tmp_path):
        f = tmp_path / "md.jsonl"
        write_claude(f, ["every SQL statement is `SELECT` only."])
        sessions = [
            Session(
                id="md",
                provider="claude",
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            )
        ]
        monkeypatch.setattr(
            "session_browser.cli.discover_all", lambda *a, **k: sessions
        )
        assert run_cli(["search", "SELECT only", "--mode", "snippets"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert [r["id"] for r in data["results"]] == ["claude:md"]
        assert "`SELECT` only" in data["results"][0]["snippets"][0]["text"]


class TestGetEntryWindow:
    """`get --entries/--head/--tail` return a slice of the transcript so a
    matched region (or the ending) can be read without exporting the file."""

    def test_tail_returns_last_entries_with_slice_header(self, cli):
        code, out, _ = cli("get", "claude:aaa", "--tail", "1")
        assert code == 0
        assert "- Entries: 1–1 of 2" in out
        assert "User: second wombat" in out
        assert "alpha wombat message" not in out

    def test_head_clamps_to_total(self, cli):
        code, out, _ = cli("get", "claude:aaa", "--head", "99")
        assert code == 0
        assert "- Entries: 0–1 of 2" in out
        assert "alpha wombat message" in out and "second wombat" in out

    def test_entries_range_json_reports_slice(self, cli):
        code, out, _ = cli("get", "claude:aaa", "--format", "json", "--entries", "1:1")
        data = json.loads(out)
        assert code == 0
        assert data["total_entries"] == 2
        assert data["entry_range"] == {"start": 1, "end": 1}
        assert [e["text"] for e in data["entries"]] == ["second wombat"]

    def test_entries_open_ended_forms(self, cli):
        _, out, _ = cli("get", "claude:aaa", "--format", "json", "--entries", "1:")
        assert json.loads(out)["entry_range"] == {"start": 1, "end": 1}
        _, out, _ = cli("get", "claude:aaa", "--format", "json", "--entries", ":0")
        assert json.loads(out)["entry_range"] == {"start": 0, "end": 0}
        _, out, _ = cli("get", "claude:aaa", "--format", "json", "--entries", "0")
        assert json.loads(out)["entry_range"] == {"start": 0, "end": 0}

    def test_entries_end_clamped_to_last(self, cli):
        _, out, _ = cli("get", "claude:aaa", "--format", "json", "--entries", "0:99")
        assert json.loads(out)["entry_range"] == {"start": 0, "end": 1}

    def test_unwindowed_json_still_reports_total(self, cli):
        _, out, _ = cli("get", "claude:aaa", "--format", "json")
        data = json.loads(out)
        assert data["total_entries"] == 2 and "entry_range" not in data

    def test_start_beyond_end_is_structured_error(self, cli):
        code, _, err = cli("get", "claude:aaa", "--format", "json", "--entries", "9")
        assert code == 1
        error = json.loads(err)["error"]
        assert error["code"] == "invalid_range"
        assert error["details"]["total_entries"] == 2

    def test_malformed_and_inverted_ranges_error(self, cli):
        for bad in ("junk", "1:0", ":"):
            code, _, err = cli(
                "get", "claude:aaa", "--format", "json", "--entries", bad
            )
            assert code == 1
            assert json.loads(err)["error"]["code"] == "invalid_range"

    def test_nonpositive_head_tail_error(self, cli):
        for flag in ("--head", "--tail"):
            code, _, err = cli("get", "claude:aaa", "--format", "json", flag, "0")
            assert code == 1
            assert json.loads(err)["error"]["code"] == "invalid_range"

    def test_windowed_output_file(self, cli, tmp_path):
        target = tmp_path / "tail.md"
        code, _, _ = cli("get", "claude:aaa", "--tail", "1", "--output", str(target))
        assert code == 0
        body = target.read_text()
        assert "- Entries: 1–1 of 2" in body
        assert "alpha wombat message" not in body


class TestSubagentKeys:
    """parent_id and subagent_kind reach every command that emits a session."""

    @pytest.fixture
    def linked_cli(self, monkeypatch, capsys, tmp_path):
        # Codex-format, because the sessions below are Codex and the parser
        # dispatches on provider — a Claude file under a codex provider
        # parses to nothing and search silently finds no results.
        f = tmp_path / "linked.jsonl"
        write_codex(f, ["a wombat brief"])
        corpus = [
            Session(
                id="root",
                provider="codex",
                summary="the orchestrator",
                content_path=str(f),
                updated_at="2026-06-01T10:00:00+00:00",
                parent_id="",
                subagent_kind="",
            ),
            Session(
                id="child",
                provider="codex",
                summary="the explorer",
                content_path=str(f),
                updated_at="2026-06-01T10:01:00+00:00",
                parent_id="root",
                subagent_kind="thread_spawn",
            ),
            Session(
                id="opaque",
                provider="claude",
                summary="a provider with no link",
                content_path=str(f),
                updated_at="2026-06-01T10:02:00+00:00",
            ),
        ]

        def run(*argv: str):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: corpus
            )
            code = run_cli(list(argv))
            captured = capsys.readouterr()
            return code, captured.out, captured.err

        return run

    def test_list_names_the_parent_and_the_kind(self, linked_cli):
        code, out, _ = linked_cli("list", "--format", "json")
        assert code == 0
        rows = {r["session_id"]: r for r in json.loads(out)["sessions"]}
        assert rows["child"]["parent_id"] == "root"
        assert rows["child"]["subagent_kind"] == "thread_spawn"

    def test_null_means_the_provider_cannot_say_not_that_there_is_no_parent(
        self, linked_cli
    ):
        """The distinction the three-state shape exists to protect.

        Claude's subagent transcripts are not discovered at all, so reporting
        "" — the provider looked and there is no parent — would be a claim we
        cannot make. An agent filtering for roots on `parent_id == ""` must
        not silently exclude every Claude and Pi session.
        """
        code, out, _ = linked_cli("list", "--format", "json")
        assert code == 0
        rows = {r["session_id"]: r for r in json.loads(out)["sessions"]}
        assert rows["opaque"]["parent_id"] is None
        assert rows["opaque"]["subagent_kind"] is None
        # And "" is the other thing entirely: asked, and the answer is no.
        assert rows["root"]["parent_id"] == ""
        assert rows["root"]["subagent_kind"] == ""

    def test_search_and_get_carry_them_too(self, linked_cli):
        code, out, _ = linked_cli("search", "wombat", "--format", "json")
        assert code == 0
        results = {r["session_id"]: r for r in json.loads(out)["results"]}
        assert results["child"]["parent_id"] == "root"

        code, out, _ = linked_cli("get", "codex:child", "--format", "json")
        assert code == 0
        assert json.loads(out)["session"]["subagent_kind"] == "thread_spawn"

    def test_the_contract_says_what_the_three_states_mean(self, linked_cli, capsys):
        for command in ("list", "search", "get"):
            with pytest.raises(SystemExit):
                run_cli([command, "--help"])
            help_text = " ".join(capsys.readouterr().out.split())
            assert "three-state" in help_text, command
            assert "null when the provider exposes no parent-child link" in help_text


class TestGetBrief:
    """`get --brief` answers "what was asked for and how did it end" in one
    call — the two-invocation pattern that dominates real usage."""

    @pytest.fixture
    def talky_cli(self, monkeypatch, capsys, tmp_path):
        """Eight turns each way, plus tool noise between them."""
        f = tmp_path / "talky.jsonl"
        lines = []
        for i in range(8):
            lines.append(
                {
                    "type": "user",
                    "message": {"content": f"ask {i}"},
                    "timestamp": "2026-06-01T10:00:00Z",
                }
            )
            lines.append(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "text", "text": f"answer {i}"},
                            {
                                "type": "tool_use",
                                "name": "Bash",
                                "input": {"command": f"echo {i}"},
                            },
                        ]
                    },
                }
            )
        f.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
        sessions = [
            Session(
                id="talky",
                provider="claude",
                summary="talky",
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            )
        ]

        def run(*argv: str):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: sessions
            )
            code = run_cli(list(argv))
            captured = capsys.readouterr()
            return code, captured.out, captured.err

        return run

    def test_brief_returns_the_first_users_and_the_last_assistants(self, talky_cli):
        code, out, _ = talky_cli(
            "get", "claude:talky", "--brief", "2:3", "--format", "json"
        )
        assert code == 0
        data = json.loads(out)
        assert data["brief"] == {"intent": 2, "ending": 3}
        assert [(e["role"], e["text"]) for e in data["entries"]] == [
            ("user", "ask 0"),
            ("user", "ask 1"),
            ("assistant", "answer 5"),
            ("assistant", "answer 6"),
            ("assistant", "answer 7"),
        ]

    def test_brief_is_exactly_the_two_calls_it_replaces(self, talky_cli):
        """The whole claim of the flag, asserted rather than assumed."""
        _, one, _ = talky_cli(
            "get", "claude:talky", "--role", "user", "--head", "2", "--format", "json"
        )
        _, two, _ = talky_cli(
            "get",
            "claude:talky",
            "--role",
            "assistant",
            "--tail",
            "3",
            "--format",
            "json",
        )
        _, brief, _ = talky_cli(
            "get", "claude:talky", "--brief", "2:3", "--format", "json"
        )
        separate = [
            (e["entry_index"], e["role"], e["text"])
            for payload in (json.loads(one), json.loads(two))
            for e in payload["entries"]
        ]
        combined = [
            (e["entry_index"], e["role"], e["text"])
            for e in json.loads(brief)["entries"]
        ]
        assert combined == sorted(separate)

    def test_entries_come_back_in_transcript_order_with_absolute_indices(
        self, talky_cli
    ):
        code, out, _ = talky_cli(
            "get", "claude:talky", "--brief", "3:2", "--format", "json"
        )
        assert code == 0
        indices = [e["entry_index"] for e in json.loads(out)["entries"]]
        assert indices == sorted(indices)
        # Absolute: each turn is user + assistant + tool call, so the kept
        # blocks are three apart and the tool entries between them are
        # counted rather than renumbered away.
        assert indices == [0, 3, 6, 19, 22]

    def test_a_short_session_returns_every_turn_it_has(self, talky_cli):
        """Asking for more than exists must not wrap the slice round.

        A computed start of len - N goes negative below N and silently
        returns the last few instead of all of them; a real 7-assistant
        session asked for 8 came back with 1.
        """
        code, out, _ = talky_cli(
            "get", "claude:talky", "--brief", "99:99", "--format", "json"
        )
        assert code == 0
        roles = [e["role"] for e in json.loads(out)["entries"]]
        assert roles.count("user") == 8
        assert roles.count("assistant") == 8

    def test_one_sided_briefs_are_allowed(self, talky_cli):
        _, ending_only, _ = talky_cli(
            "get", "claude:talky", "--brief", "0:1", "--format", "json"
        )
        assert [e["role"] for e in json.loads(ending_only)["entries"]] == ["assistant"]
        _, intent_only, _ = talky_cli(
            "get", "claude:talky", "--brief", "1:0", "--format", "json"
        )
        assert [e["role"] for e in json.loads(intent_only)["entries"]] == ["user"]

    def test_bare_brief_uses_the_measured_default(self, talky_cli):
        code, out, _ = talky_cli("get", "claude:talky", "--brief", "--format", "json")
        assert code == 0
        assert json.loads(out)["brief"] == {"intent": 6, "ending": 8}

    def test_text_header_states_both_windows(self, talky_cli):
        code, out, _ = talky_cli("get", "claude:talky", "--brief", "2:3")
        assert code == 0
        # Stated even though the body cannot show it: "the first 2 user turns"
        # and "every user turn there was" render identically.
        assert "- Entries: 5 of 24 (brief: first 2 user, last 3 assistant)" in out
        # Each block carries its index and then its time (see get --help).
        assert re.search(rf"\[0\] {_STAMP}User: ask 0", out)
        assert re.search(rf"\[22\] (?:{_STAMP})?Assistant: answer 7", out)  # untimed
        assert "echo 3" not in out

    def test_brief_refuses_to_share_a_call_with_role(self, talky_cli):
        code, _, err = talky_cli("get", "claude:talky", "--brief", "--role", "user")
        assert code != 0
        assert "--brief chooses its own roles" in err

    def test_brief_refuses_to_share_a_call_with_another_window(self, talky_cli):
        """argparse owns this one: --brief joins the existing window group."""
        with pytest.raises(SystemExit) as exc:
            talky_cli("get", "claude:talky", "--brief", "--tail", "3")
        assert exc.value.code == 2

    def test_a_malformed_spec_says_what_it_wanted(self, talky_cli):
        for spec in ("6", "a:b", "6:", ":8"):
            code, _, err = talky_cli("get", "claude:talky", "--brief", spec)
            assert code != 0, spec
            assert "invalid --brief" in err, spec

    def test_asking_for_nothing_is_refused_rather_than_answered_empty(self, talky_cli):
        code, _, err = talky_cli("get", "claude:talky", "--brief", "0:0")
        assert code != 0
        assert "asks for nothing" in err

    def test_brief_reads_the_transcript_once(self, talky_cli, monkeypatch):
        """The point of the flag: one parse where the pattern costs two."""
        import session_browser.cli as cli_mod

        real = cli_mod.load_transcript
        calls = []

        def counted(session):
            calls.append(session.id)
            return real(session)

        monkeypatch.setattr(cli_mod, "load_transcript", counted)
        code, _, _ = talky_cli("get", "claude:talky", "--brief", "2:3")
        assert code == 0
        assert len(calls) == 1

    def test_brief_skips_bare_commands_and_their_output(
        self, monkeypatch, capsys, tmp_path
    ):
        """The shape a real session opened with: /clear, /effort and the
        stdout /effort printed, then the request. All three filled the intent
        window and pushed the request out of it. A command that carries
        arguments is the request, so it stays -- whichever order Claude Code
        wrote its tags in."""

        def cmd(name: str, args: str = "") -> str:
            return (
                f"<command-name>/{name}</command-name>\n"
                f"            <command-message>{name}</command-message>\n"
                f"            <command-args>{args}</command-args>"
            )

        user_texts = [
            cmd("clear"),
            cmd("effort"),
            "<local-command-stdout>Set effort level to high</local-command-stdout>",
            "would this app handle credit card interest elegantly?",
            "<command-message>yolo</command-message>\n<command-name>/yolo</command-name>",
            cmd("goal", "extend it for people who carry a balance"),
            "and keep it simple for me",
        ]
        f = tmp_path / "opened.jsonl"
        lines = [
            {"type": "user", "message": {"content": t}, "timestamp": "2026-06-01Z"}
            for t in user_texts
        ]
        lines.append(
            {
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "ok"}]},
            }
        )
        f.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
        monkeypatch.setattr(
            "session_browser.cli.discover_all",
            lambda *a, **k: [
                Session(id="opened", provider="claude", content_path=str(f))
            ],
        )

        assert (
            run_cli(["get", "claude:opened", "--brief", "3:1", "--format", "json"]) == 0
        )
        data = json.loads(capsys.readouterr().out)

        assert [(e["entry_index"], e["role"]) for e in data["entries"]] == [
            (3, "user"),
            (5, "user"),
            (6, "user"),
            (7, "assistant"),
        ]
        assert data["entries"][1]["text"].startswith("<command-name>/goal")

    def test_recent_matches_combined_tail_and_reads_once(self, talky_cli, monkeypatch):
        import session_browser.cli as cli_mod

        _, before, _ = talky_cli(
            "get",
            "talky",
            "--role",
            "user,assistant",
            "--tail",
            "8",
            "--format",
            "json",
        )
        real = cli_mod.load_transcript
        calls = []

        def counted(session):
            calls.append(session.id)
            return real(session)

        monkeypatch.setattr(cli_mod, "load_transcript", counted)
        code, out, _ = talky_cli("get", "talky", "--recent", "--format", "json")
        assert code == 0
        data = json.loads(out)
        assert data["entries"] == json.loads(before)["entries"]
        assert data["recent"] == 8
        assert data["budget"]["omitted"] == []
        assert calls == ["talky"]

    def test_budget_preserves_coordinates_and_can_expand_every_excerpt(self, talky_cli):
        import shlex

        _, full, _ = talky_cli(
            "get", "talky", "--recent", "4", "--budget", "0", "--format", "json"
        )
        originals = json.loads(full)["entries"]
        code, out, _ = talky_cli(
            "get", "talky", "--recent", "4", "--budget", "13", "--format", "json"
        )
        assert code == 0
        data = json.loads(out)
        assert [e["entry_index"] for e in data["entries"]] == [
            e["entry_index"] for e in originals
        ]
        assert sum(len(e["text"]) for e in data["entries"]) == 13
        assert data["budget"]["returned_chars"] == 13
        assert (
            data["budget"]["omitted_chars"]
            == sum(len(e["text"]) for e in originals) - 13
        )
        assert {e["role"] for e in data["entries"]} == {"user", "assistant"}
        for item in data["budget"]["omitted"]:
            code, expanded, _ = talky_cli(
                *shlex.split(item["expand"])[1:], "--format", "json"
            )
            assert code == 0
            entry = json.loads(expanded)["entries"][0]
            assert entry == next(
                e for e in originals if e["entry_index"] == item["entry_index"]
            )
        _, text, _ = talky_cli("get", "talky", "--recent", "4", "--budget", "13")
        assert "chars omitted" in text
        assert "expand: `session-browser get" in text

    def test_preview_uses_only_one_stream_and_latest_of_each_role(
        self, talky_cli, monkeypatch
    ):
        import session_browser.cli as cli_mod

        calls = []
        real = cli_mod.iter_entries

        def counted(session, warnings):
            calls.append(session.id)
            return real(session, warnings)

        monkeypatch.setattr(cli_mod, "iter_entries", counted)
        code, out, _ = talky_cli("list", "--preview", "ending")
        assert code == 0
        row = json.loads(out)["sessions"][0]
        assert row["total_entries"] == 24
        assert [(e["entry_index"], e["role"], e["text"]) for e in row["preview"]] == [
            (21, "user", "ask 7"),
            (22, "assistant", "answer 7"),
        ]
        assert calls == ["talky"]


class TestOrientationEdgeCases:
    def test_short_correction_survives_a_long_reply_and_small_budget(
        self, cli, sessions
    ):
        f = Path(sessions[0].content_path)
        f.write_text(
            "\n".join(
                json.dumps(row)
                for row in [
                    {
                        "type": "assistant",
                        "message": {
                            "content": [{"type": "text", "text": "done " * 1000}]
                        },
                    },
                    {"type": "user", "message": {"content": "No, still broken."}},
                ]
            )
            + "\n"
        )
        code, out, _ = cli(
            "get", "aaa", "--recent", "--budget", "40", "--format", "json"
        )
        assert code == 0
        data = json.loads(out)
        assert data["entries"][-1]["text"] == "No, still broken."
        assert sum(len(e["text"]) for e in data["entries"]) == 40
        assert data["budget"]["omitted"][0]["entry_index"] == 0
        code, out, _ = cli("list", "--preview", "ending", "--cwd", "projA")
        assert code == 0
        preview = json.loads(out)["sessions"][0]["preview"]
        assert [e["role"] for e in preview] == ["assistant", "user"]
        assert preview[-1]["text"] == "No, still broken."

    def test_preview_clips_and_reports_partial_and_unreadable(
        self, cli, sessions, tmp_path
    ):
        f = Path(sessions[0].content_path)
        write_claude(f, ["x" * 900])
        f.write_text(f.read_text() + "{broken\n")
        sessions.append(
            Session(id="bad", provider="claude", content_path=str(tmp_path / "missing"))
        )
        code, out, _ = cli("list", "--preview", "ending")
        assert code == 0
        data = json.loads(out)
        rows = {s["id"]: s for s in data["sessions"]}
        entry = rows["claude:aaa"]["preview"][0]
        assert entry["text"] == "x" * 600
        assert entry["original_chars"] == 900
        assert rows["claude:bad"]["preview"] is None
        assert data["counts"]["unreadable"] == 1
        assert any("claude:aaa" in w for w in data["warnings"])

    def test_preview_limit_is_applied_before_reading(self, cli, monkeypatch):
        import session_browser.cli as cli_mod

        real = cli_mod._ending_preview
        calls = []

        def counted(session):
            calls.append(session.id)
            return real(session)

        monkeypatch.setattr(cli_mod, "_ending_preview", counted)
        code, out, _ = cli("list", "--preview", "ending", "--limit", "1")
        assert code == 0
        assert calls == ["ccc"]
        assert json.loads(out)["warnings"]

    def test_empty_and_batch_recent_preserve_diagnostics(self, cli, sessions, tmp_path):
        Path(sessions[0].content_path).write_text("")
        sessions.append(
            Session(id="bad", provider="claude", content_path=str(tmp_path / "missing"))
        )
        code, out, _ = cli(
            "get", "aaa", "bbb", "bad", "--recent", "--budget", "3", "--format", "json"
        )
        assert code == 0
        data = json.loads(out)
        assert data["sessions"][0]["entries"] == []
        assert data["sessions"][0]["budget"]["returned_chars"] == 0
        assert data["sessions"][1]["budget"]["returned_chars"] == 3
        assert data["skipped"][0]["id"] == "claude:bad"

    @pytest.mark.parametrize(
        "flags",
        [
            ("--recent", "0"),
            ("--recent", "-1"),
            ("--recent", "--budget", "-1"),
            ("--recent", "--role", "user"),
            ("--recent", "--clip", "10"),
            ("--budget", "10"),
        ],
    )
    def test_invalid_recent_options_fail(self, cli, flags):
        code, _, err = cli("get", "aaa", *flags)
        assert code == 1
        assert "--" in err

    def test_preview_does_not_silently_disappear_in_text(self, cli):
        code, _, err = cli("list", "--preview", "ending", "--format", "text")
        assert code == 1
        assert "requires --format json" in err


class TestGetRoleFilter:
    """`get --role` keeps only entries of the named roles (plus the "error"
    pseudo-role for failed tool calls); kept entries carry their absolute
    indices so results compose with --entries and search's entry_index."""

    @pytest.fixture
    def mixed_cli(self, monkeypatch, capsys, tmp_path):
        f = tmp_path / "mmm.jsonl"
        lines = [
            {
                "type": "user",
                "message": {"content": "please fix the login bug"},
                "timestamp": "2026-06-01T10:00:00Z",
            },
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "text", "text": "looking at it now"},
                        {
                            "type": "tool_use",
                            "name": "Bash",
                            "input": {"command": "pytest -q"},
                        },
                    ]
                },
            },
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "content": "1 failed",
                            "is_error": True,
                        },
                    ]
                },
            },
            {"type": "assistant", "message": {"content": "fixed it"}},
        ]
        f.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
        sessions = [
            Session(
                id="mmm",
                provider="claude",
                summary="mixed",
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            )
        ]
        # entries: 0 user, 1 assistant, 2 tool call, 3 tool error, 4 assistant

        def run(*argv: str):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: sessions
            )
            code = run_cli(list(argv))
            captured = capsys.readouterr()
            return code, captured.out, captured.err

        return run

    def test_user_role_text_shows_indices_and_header(self, mixed_cli):
        code, out, _ = mixed_cli("get", "claude:mmm", "--role", "user")
        assert code == 0
        assert "- Entries: 1 of 5 (roles: user)" in out
        assert "[0] 2026-06-01 10:00:00Z User: please fix the login bug" in out
        assert "looking at it now" not in out and "1 failed" not in out

    def test_error_pseudo_role_finds_failed_tool_calls(self, mixed_cli):
        code, out, _ = mixed_cli(
            "get", "claude:mmm", "--role", "error", "--format", "json"
        )
        assert code == 0
        data = json.loads(out)
        assert data["roles"] == ["error"]
        assert data["total_entries"] == 5
        assert [(e["entry_index"], e["text"]) for e in data["entries"]] == [
            (3, "1 failed")
        ]

    def test_error_label_marked_in_text(self, mixed_cli):
        _, out, _ = mixed_cli("get", "claude:mmm", "--role", "error")
        assert "[3] Tool output (error): 1 failed" in out

    def test_comma_and_repeat_forms_canonical_order(self, mixed_cli):
        code, out, _ = mixed_cli(
            "get",
            "claude:mmm",
            "--role",
            "error,user",
            "--role",
            "assistant",
            "--format",
            "json",
        )
        assert code == 0
        data = json.loads(out)
        assert data["roles"] == ["user", "assistant", "error"]
        assert [e["entry_index"] for e in data["entries"]] == [0, 1, 3, 4]

    def test_composes_with_entry_window_absolute_indices(self, mixed_cli):
        code, out, _ = mixed_cli(
            "get",
            "claude:mmm",
            "--entries",
            "2:",
            "--role",
            "assistant",
            "--format",
            "json",
        )
        assert code == 0
        data = json.loads(out)
        assert data["entry_range"] == {"start": 2, "end": 4}
        assert [(e["entry_index"], e["text"]) for e in data["entries"]] == [
            (4, "fixed it")
        ]

    def test_no_matches_reported_not_empty_session(self, mixed_cli):
        code, out, _ = mixed_cli("get", "claude:mmm", "--role", "system")
        assert code == 0
        assert "- Entries: 0 of 5 (roles: system)" in out
        assert "(no entries with roles: system)" in out
        assert "(empty session)" not in out

    def test_invalid_role_structured_error(self, mixed_cli):
        code, out, err = mixed_cli(
            "get", "claude:mmm", "--role", "robot", "--format", "json"
        )
        assert code == 1 and out == ""
        assert json.loads(err)["error"]["code"] == "invalid_role"

    def test_unfiltered_entries_carry_entry_index_too(self, mixed_cli):
        """Replaces test_unfiltered_entries_carry_no_entry_index, which
        pinned the opposite. That test was deliberate — the position is
        derivable without --role, so omitting it was defensible — but the
        omission is what a reader reported as "get entries carry no index
        at all", and for a --role-less call that was literally true. The
        key is now unconditional; this test pins the reversal so it cannot
        drift back, and keeps the original's other half (no "roles" key
        when no --role was given)."""
        _, out, _ = mixed_cli("get", "claude:mmm", "--format", "json")
        data = json.loads(out)
        assert "roles" not in data
        assert [e["entry_index"] for e in data["entries"]] == [0, 1, 2, 3, 4]

    def test_windowed_entries_carry_absolute_entry_index(self, mixed_cli):
        """A window with no --role: positions are contiguous but offset,
        and the entry_index is the absolute one, matching entry_range —
        not the offset within the returned array."""
        _, out, _ = mixed_cli(
            "get", "claude:mmm", "--entries", "2:3", "--format", "json"
        )
        data = json.loads(out)
        assert data["entry_range"] == {"start": 2, "end": 3}
        assert [e["entry_index"] for e in data["entries"]] == [2, 3]

    def test_text_labels_blocks_only_when_role_filtered(self, mixed_cli):
        """The JSON key is unconditional; the "[N]" prefix in the document
        is not. A contiguous run needs no per-block label — the header line
        gives the range — and one on every block is noise for a reader."""
        _, out, _ = mixed_cli("get", "claude:mmm", "--entries", "2:3")
        assert "- Entries: 2–3 of 5" in out
        assert "[2]" not in out
        _, out, _ = mixed_cli("get", "claude:mmm", "--role", "assistant")
        assert "[1] Assistant: looking at it now" in out

    def test_get_and_search_name_the_position_the_same_way(self, mixed_cli):
        """One name for one concept. A reader who has just seen a snippet's
        entry_index must find that key, not a synonym, in the get payload —
        looking for the search name and missing it reads as "get records no
        position at all", which is what happened."""
        _, out, _ = mixed_cli(
            "search", "fixed it", "--format", "json", "--mode", "snippets"
        )
        snippet = json.loads(out)["results"][0]["snippets"][0]

        _, out, _ = mixed_cli(
            "get", "claude:mmm", "--role", "assistant", "--format", "json"
        )
        entry = json.loads(out)["entries"][-1]

        assert "entry_index" in snippet and "entry_index" in entry
        assert entry["entry_index"] == snippet["entry_index"] == 4


class TestMultiPhraseSearch:
    """Several literal phrases are OR'd in one scan; --match-all narrows to
    sessions containing every phrase."""

    def test_or_semantics_single_scan(self, cli):
        code, out, _ = cli("search", "alpha", "quokka", "--mode", "ids")
        assert code == 0
        data = json.loads(out)
        assert data["query"] == ["alpha", "quokka"]
        assert {r["id"] for r in data["results"]} == {"claude:aaa", "codex:bbb"}

    def test_single_query_keeps_string_shape(self, cli):
        _, out, _ = cli("search", "wombat", "--mode", "ids")
        assert json.loads(out)["query"] == "wombat"

    def test_match_all_requires_every_phrase(self, cli):
        # "wombat" hits aaa and ccc; only aaa also contains "alpha".
        _, out, _ = cli("search", "alpha", "wombat", "--mode", "ids", "--match-all")
        assert [r["id"] for r in json.loads(out)["results"]] == ["claude:aaa"]

    def test_multi_query_snippets_name_their_phrase(self, cli):
        _, out, _ = cli("search", "alpha", "quokka", "--context", "6")
        data = json.loads(out)
        snips = {s["query"] for r in data["results"] for s in r["snippets"]}
        assert snips == {"alpha", "quokka"}

    def test_single_query_snippets_have_no_query_key(self, cli):
        _, out, _ = cli("search", "wombat", "--context", "6")
        data = json.loads(out)
        assert all("query" not in s for r in data["results"] for s in r["snippets"])

    def test_any_empty_phrase_is_an_error(self, cli):
        code, _, err = cli("search", "wombat", "   ")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_query"


class TestJsonlFormat:
    """--format jsonl: line 1 is the envelope with the record array replaced
    by its count, then one record per line, identical to the json array's
    items. Pretty-printed JSON cut by `| head -N` is invalid JSON with exit 0;
    here every line is whole."""

    @pytest.mark.parametrize(
        ("argv", "key"),
        [
            (("list",), "sessions"),
            (("search", "wombat"), "results"),
            (("search", "wombat", "--mode", "ids"), "results"),
        ],
    )
    def test_each_line_is_a_record_and_the_envelope_counts_them(self, cli, argv, key):
        _, as_json, _ = cli(*argv, "--format", "json")
        _, as_jsonl, _ = cli(*argv, "--format", "jsonl")
        whole = json.loads(as_json)
        lines = [json.loads(line) for line in as_jsonl.splitlines()]
        envelope, records = lines[0], lines[1:]
        assert records == whole.pop(key)
        assert envelope.pop("records") == len(records) > 0
        assert envelope == whole

    def test_a_head_cut_keeps_whole_records_and_says_how_many_exist(self, cli):
        _, out, _ = cli("list", "--format", "jsonl")
        cut = out.splitlines()[:2]
        envelope, first = (json.loads(line) for line in cut)
        assert envelope["records"] > 1  # more existed than were kept
        assert first["id"]

    def test_preview_accepts_jsonl_and_still_refuses_text(self, cli):
        code, _, _ = cli("list", "--preview", "ending", "--format", "jsonl")
        assert code == 0
        code, _, err = cli("list", "--preview", "ending", "--format", "text")
        assert code == 1 and "json or jsonl" in err


class TestCodexForkLineage:
    """get on a Codex fork says where its earlier history lives, instead of
    returning the few entries after the fork as though they were all."""

    def test_a_fork_names_its_source_and_how_much_of_it_is_history(
        self, cli, sessions, tmp_path
    ):
        sessions.extend(_codex_fork_pair(tmp_path))
        _, out, _ = cli("get", "codex:fork1", "--format", "json")
        payload = json.loads(out)
        assert payload["forked_from"] == {"id": "codex:src1", "entries": 2}
        assert [e["text"] for e in payload["entries"]] == ["continuing in the fork"]
        # The count addresses the source directly: entries 0..1 are the
        # fork's history, entry 2 happened in the source after the fork.
        _, out, _ = cli("get", "codex:src1", "--format", "json")
        texts = [e["text"] for e in json.loads(out)["entries"]]
        assert texts[:2] == ["first ask", "first answer"]
        assert "forked_from" not in json.loads(out)

    def test_text_output_leads_with_the_lineage(self, cli, sessions, tmp_path):
        sessions.extend(_codex_fork_pair(tmp_path))
        _, out, _ = cli("get", "codex:fork1")
        assert out.splitlines()[0] == (
            "> Forked from codex:src1: its first 2 entries are this session's "
            "earlier history (`get codex:src1 --entries 0:1`)."
        )

    def test_a_missing_source_is_reported_not_guessed(self, cli, sessions, tmp_path):
        _src, fork = _codex_fork_pair(tmp_path)
        sessions.append(fork)
        _, out, _ = cli("get", "codex:fork1", "--format", "json")
        payload = json.loads(out)
        assert payload["forked_from"] == {"id": "codex:src1", "entries": None}
        assert any("not on this machine" in w for w in payload["warnings"])


class TestBriefedBy:
    """A session handed work through Herdr opens by naming its brief, and a
    brief in a Claude scratchpad names the session that wrote it."""

    @pytest.fixture
    def run(self, monkeypatch, capsys, tmp_path):
        home = tmp_path / "home"
        project = home / ".claude" / "projects" / "-Users-u-Projects-harrier"
        project.mkdir(parents=True)
        corpus: list[Session] = []

        def add(sid, provider, texts):
            f = tmp_path / f"{sid}.jsonl"
            write_claude(f, texts)
            corpus.append(Session(id=sid, provider=provider, content_path=str(f)))

        add(
            "child",
            "claude",
            [
                "<command-name>/clear</command-name>\n<command-args></command-args>",
                f"Read the brief at {_SCRATCHPAD_BRIEF}. Then report.",
                (
                    "later: also look at /private/tmp/claude-501/p/"
                    "11111111-2222-3333-4444-555555555555/scratchpad/x.md"
                ),
            ],
        )
        add("plain", "claude", ["fix the login page", f"see {_SCRATCHPAD_BRIEF}"])

        def go(*argv):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: corpus
            )
            with patch("session_browser.cli.Path.home", return_value=home):
                code = run_cli(list(argv))
            captured = capsys.readouterr()
            return code, captured.out

        return go, project

    def test_the_opening_brief_names_the_briefer(self, run):
        go, project = run
        code, out = go("get", "claude:child", "--tail", "1", "--format", "json")
        assert code == 0
        # Found in the opening even though --tail 1 windows it away, and the
        # bare /clear before it is passed over. The later path is a file the
        # session used, not who briefed it.
        assert json.loads(out)["briefed_by"] == {
            "id": f"claude:{_BRIEFER}",
            "path": _SCRATCHPAD_BRIEF,
            "present": False,
        }
        (project / f"{_BRIEFER}.jsonl").write_text("{}\n")
        _, out = go("get", "claude:child", "--format", "json")
        assert json.loads(out)["briefed_by"]["present"] is True
        _, out = go("get", "claude:child")
        assert out.startswith(f"> Briefed by claude:{_BRIEFER}, through `")

    def test_a_scratchpad_named_after_the_opening_is_not_a_brief(self, run):
        go, _ = run
        _, out = go("get", "claude:plain", "--format", "json")
        assert "briefed_by" not in json.loads(out)


class TestSearchRole:
    """`search --role` makes the roles of matching entries decide which
    sessions come back and in what order, not merely report them. In a
    dogfood run, tool output dominated hits: the top "adversarial review"
    result was a README read, and the "earliest session mentioning" a
    project was a pyproject.toml read."""

    WORD = "numbat"

    @pytest.fixture
    def role_cli(self, monkeypatch, capsys, tmp_path):
        def user(text):
            return {"type": "user", "message": {"content": text}}

        def assistant(text):
            return {
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": text}]},
            }

        def tool_read(text):
            return {
                "type": "user",
                "message": {
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t", "content": text}
                    ]
                },
            }

        w = self.WORD
        transcripts = {
            # The oldest, and the most hits -- every one of them a file
            # being read back. What --sort oldest/matches found before.
            "quoter": [
                user("read the docs"),
                tool_read(f"{w} {w} {w} {w} {w}"),
                assistant("done"),
            ],
            # Where somebody actually said it.
            "decider": [
                user(f"should the {w} index be a count?"),
                assistant(f"yes: count the {w}, do not time it"),
                tool_read(w),
            ],
            # The agent alone said it, most recently.
            "echo": [user("carry on"), assistant(f"the {w} rule holds")],
        }
        updated = {
            "quoter": "2026-06-01T10:00:00+00:00",
            "decider": "2026-06-02T10:00:00+00:00",
            "echo": "2026-06-03T10:00:00+00:00",
        }
        sessions = []
        for sid, records in transcripts.items():
            f = tmp_path / f"{sid}.jsonl"
            f.write_text("".join(json.dumps(r) + "\n" for r in records))
            sessions.append(
                Session(
                    id=sid,
                    provider="claude",
                    summary=sid,
                    updated_at=updated[sid],
                    content_path=str(f),
                )
            )
        # A session whose summary names the word and whose transcript does
        # not: it can match by summary alone.
        f = tmp_path / "titled.jsonl"
        f.write_text(json.dumps(user("unrelated")) + "\n")
        sessions.append(
            Session(
                id="titled",
                provider="claude",
                summary=f"{w} planning",
                updated_at="2026-05-01T10:00:00+00:00",
                content_path=str(f),
            )
        )

        def run(*argv: str):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: sessions
            )
            code = run_cli(list(argv))
            captured = capsys.readouterr()
            return code, captured.out, captured.err

        return run

    def _results(self, role_cli, *argv):
        code, out, err = role_cli("search", self.WORD, *argv)
        assert code == 0, err
        return json.loads(out)

    def test_without_role_the_quote_wins(self, role_cli):
        """The baseline the flag exists to change."""
        data = self._results(role_cli, "--mode", "ids", "--sort", "matches")
        assert data["results"][0]["id"] == "claude:quoter"
        assert "roles" not in data

    def test_authored_roles_drop_sessions_that_only_quote(self, role_cli):
        data = self._results(
            role_cli, "--role", "user,assistant", "--mode", "ids", "--sort", "matches"
        )
        assert data["roles"] == ["user", "assistant"]
        rows = {r["id"]: r for r in data["results"]}
        assert list(rows) == ["claude:decider", "claude:echo"]
        decider = rows["claude:decider"]
        # Counts are of the kept roles only: the tool read at entry 2 is gone
        # from match_count, match_roles and the span alike.
        assert decider["match_count"] == 2
        assert decider["match_roles"] == {"assistant": 1, "user": 1}
        assert (decider["first_match"], decider["last_match"]) == (0, 1)

    def test_oldest_finds_the_earliest_saying_not_the_earliest_quote(self, role_cli):
        data = self._results(
            role_cli, "--role", "user,assistant", "--sort", "oldest", "--mode", "ids"
        )
        assert data["results"][0]["id"] == "claude:decider"

    def test_role_applies_before_limit(self, role_cli):
        """The quote would otherwise take the one slot and be filtered out
        after it, returning nothing."""
        data = self._results(
            role_cli,
            "--role",
            "user,assistant",
            "--sort",
            "oldest",
            "--limit",
            "1",
            "--mode",
            "ids",
        )
        assert [r["id"] for r in data["results"]] == ["claude:decider"]

    def test_user_alone_is_what_the_human_said(self, role_cli):
        data = self._results(role_cli, "--role", "user")
        assert [r["id"] for r in data["results"]] == ["claude:decider"]
        snippets = data["results"][0]["snippets"]
        assert [s["role"] for s in snippets] == ["user"]

    def test_tool_role_finds_the_quotes(self, role_cli):
        data = self._results(role_cli, "--role", "tool", "--mode", "ids")
        assert [r["id"] for r in data["results"]] == [
            "claude:decider",
            "claude:quoter",
        ]

    def test_a_summary_alone_does_not_qualify(self, role_cli):
        """A summary has no role, so under --role it cannot say who said
        anything. Without --role it still qualifies, as before."""
        plain = self._results(role_cli, "--mode", "ids")
        assert "claude:titled" in [r["id"] for r in plain["results"]]
        roled = self._results(role_cli, "--role", "user", "--mode", "ids")
        assert "claude:titled" not in [r["id"] for r in roled["results"]]

    def test_unknown_role_is_refused(self, role_cli):
        code, out, err = role_cli("search", self.WORD, "--role", "human")
        assert code == 1 and out == ""
        assert json.loads(err)["error"]["code"] == "invalid_role"


class TestSearchTriageSignals:
    """Search results carry total_entries and first/last match indices, and
    can be ordered by match count."""

    def test_results_report_size_and_match_span(self, cli):
        _, out, _ = cli("search", "wombat", "--mode", "ids")
        by_id = {r["id"]: r for r in json.loads(out)["results"]}
        aaa = by_id["claude:aaa"]
        assert aaa["total_entries"] == 2
        assert aaa["first_match"] == 0 and aaa["last_match"] == 1
        ccc = by_id["claude:ccc"]
        assert ccc["total_entries"] == 1
        assert ccc["first_match"] == 0 and ccc["last_match"] == 0

    def test_match_roles_count_every_match_and_authored_skips_tools(self):
        """match_roles is a census from every match, not the snippets, so it
        survives --max-snippets; the authored indices skip tool and system
        entries, which quote text rather than say it."""
        import argparse

        from session_browser.cli import _result_item
        from session_browser.transcript import (
            EntryMatch,
            SessionSearchResult,
            TranscriptEntry,
        )

        def match(i, role, n):
            return EntryMatch(i, TranscriptEntry(role, "x " * n), list(range(n)))

        matches = [
            match(1, "tool", 3),
            match(2, "user", 1),
            match(4, "system", 1),
            match(5, "assistant", 2),
            match(7, "tool", 4),
        ]
        r = SessionSearchResult(
            Session(id="s", provider="claude"), match_count=11, matches=matches
        )
        args = argparse.Namespace(
            query=["x"], mode="snippets", max_snippets=1, context=10
        )
        item = _result_item(args, r, include_entries=False)
        assert item["match_roles"] == {
            "assistant": 2,
            "system": 1,
            "tool": 7,
            "user": 1,
        }
        assert sum(item["match_roles"].values()) == item["match_count"]
        assert len(item["snippets"]) == 1
        assert (item["first_authored_match"], item["last_authored_match"]) == (2, 5)

        tools_only = SessionSearchResult(
            Session(id="t", provider="claude"),
            match_count=3,
            matches=[match(0, "tool", 3)],
        )
        item = _result_item(args, tools_only, include_entries=False)
        assert item["match_roles"] == {"tool": 3}
        assert item["first_authored_match"] is None
        assert item["last_authored_match"] is None

    def test_sort_matches_orders_by_count(self, cli):
        # Recency order puts ccc (1 hit) first; --sort matches flips it.
        _, out, _ = cli("search", "wombat", "--mode", "ids", "--sort", "matches")
        assert [r["id"] for r in json.loads(out)["results"]] == [
            "claude:aaa",
            "claude:ccc",
        ]

    def test_default_sort_stays_recent(self, cli):
        _, out, _ = cli("search", "wombat", "--mode", "ids")
        assert [r["id"] for r in json.loads(out)["results"]] == [
            "claude:ccc",
            "claude:aaa",
        ]


class TestSearchArtifacts:
    def test_full_mode_writes_manifest_and_transcripts(self, cli, tmp_path):
        out_dir = tmp_path / "results"
        code, out, _ = cli(
            "search", "wombat", "--mode", "full", "--output-dir", str(out_dir)
        )
        assert code == 0
        summary = json.loads(out)
        assert summary["results"] == 2 and summary["files_written"] == 3
        assert "alpha wombat" not in out  # summary only, no content replay
        manifest = json.loads((out_dir / "manifest.json").read_text())
        assert manifest["query"] == "wombat"
        assert manifest["filters"]["provider"] is None
        assert {r["id"]: r["file"] for r in manifest["results"]} == {
            "claude:aaa": "claude-aaa.md",
            "claude:ccc": "claude-ccc.md",
        }
        assert {r["id"]: r["match_count"] for r in manifest["results"]} == {
            "claude:aaa": 2,
            "claude:ccc": 1,
        }
        body = (out_dir / "claude-aaa.md").read_text()
        assert body.startswith("# Session claude:aaa")
        assert "User: alpha wombat message" in body

    def test_snippets_mode_writes_manifest_only(self, cli, tmp_path):
        out_dir = tmp_path / "results"
        code, _out, _ = cli("search", "wombat", "--output-dir", str(out_dir))
        assert code == 0
        assert sorted(p.name for p in out_dir.iterdir()) == ["manifest.json"]
        manifest = json.loads((out_dir / "manifest.json").read_text())
        assert "snippets" in manifest["results"][0]
        assert "file" not in manifest["results"][0]

    def test_overwrite_protection_checks_before_writing_anything(self, cli, tmp_path):
        out_dir = tmp_path / "results"
        out_dir.mkdir()
        (out_dir / "claude-aaa.md").write_text("precious")
        code, _, err = cli(
            "search", "wombat", "--mode", "full", "--output-dir", str(out_dir)
        )
        assert code == 1 and "refusing to overwrite" in err
        assert (out_dir / "claude-aaa.md").read_text() == "precious"
        assert not (out_dir / "manifest.json").exists()  # nothing was written
        code2, _, _ = cli(
            "search",
            "wombat",
            "--mode",
            "full",
            "--output-dir",
            str(out_dir),
            "--overwrite",
        )
        assert code2 == 0
        assert (out_dir / "manifest.json").exists()

    def test_filenames_are_sanitized(self, sessions, tmp_path, monkeypatch, capsys):
        weird = tmp_path / "weird.jsonl"
        write_claude(weird, ["needle here"])
        sess = sessions + [
            Session(
                id="a/b:c",
                provider="claude",
                updated_at="2026-06-10T00:00:00+00:00",
                content_path=str(weird),
            )
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sess)
        out_dir = tmp_path / "res"
        code = run_cli(
            ["search", "needle", "--mode", "full", "--output-dir", str(out_dir)]
        )
        capsys.readouterr()
        assert code == 0
        manifest = json.loads((out_dir / "manifest.json").read_text())
        assert manifest["results"][0]["file"] == "claude-a-b-c.md"
        assert (out_dir / "claude-a-b-c.md").exists()

    def test_manifest_records_skipped_sessions(
        self, sessions, tmp_path, monkeypatch, capsys
    ):
        broken = sessions + [
            Session(id="bad", provider="claude", content_path="/nope/missing")
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: broken)
        out_dir = tmp_path / "res"
        code = run_cli(["search", "wombat", "--output-dir", str(out_dir)])
        _out, err = capsys.readouterr()
        assert code == 0
        manifest = json.loads((out_dir / "manifest.json").read_text())
        assert [s["id"] for s in manifest["skipped"]] == ["claude:bad"]
        # Artifact path also reports skipped sessions to stderr
        assert "claude:bad" in err
        assert "skipped" in err

    def test_cleanup_on_write_failure(self, sessions, tmp_path, monkeypatch, capsys):
        """When _write_text_atomic fails mid-operation, already-written
        files from this invocation are cleaned up."""
        import session_browser.cli as cli_mod
        from session_browser.cli import _write_text_atomic as real_write

        broken = sessions + [
            Session(id="bad", provider="claude", content_path="/nope/missing")
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: broken)

        call_count = [0]
        first_path = [None]

        def failing_write(path, content):
            call_count[0] += 1
            if call_count[0] == 1:
                first_path[0] = path
                real_write(path, content)
            else:
                raise cli_mod.CliError("write failed", code="write_error")

        monkeypatch.setattr(cli_mod, "_write_text_atomic", failing_write)

        out_dir = tmp_path / "results"
        code = run_cli(
            ["search", "wombat", "--mode", "full", "--output-dir", str(out_dir)]
        )
        capsys.readouterr()  # discard output
        assert code == 1
        # The file written in the successful first call should be cleaned up
        assert first_path[0] is not None
        assert not first_path[0].exists()


def test_atomic_write_mkstemp_oserror_wrapped(tmp_path, monkeypatch):
    """When tempfile.mkstemp raises OSError, _write_text_atomic wraps it as
    CliError with code='write_error'."""
    import session_browser.cli as cli_mod
    from session_browser.cli import CliError, _write_text_atomic

    def failing_mkstemp(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(cli_mod.tempfile, "mkstemp", failing_mkstemp)
    target = tmp_path / "out.txt"
    with pytest.raises(CliError) as exc_info:
        _write_text_atomic(target, "hello")
    assert exc_info.value.code == "write_error"
    error_msg = str(exc_info.value)
    assert "no space" in error_msg or str(target) in error_msg


class TestHereFilter:
    """`--here` scopes to os.getcwd() by exact path-prefix and warns about
    sessions excluded for a missing cwd."""

    def test_keeps_only_project_tree(self, capsys, monkeypatch, tmp_path):
        base = "/work/proj"
        f = tmp_path / "x.jsonl"
        write_claude(f, ["needle"])
        sess = [
            Session(
                id="root",
                provider="claude",
                summary="r",
                cwd=base,
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            ),
            Session(
                id="sub",
                provider="claude",
                summary="s",
                cwd=base + "/pkg",
                updated_at="2026-06-02T10:00:00+00:00",
                content_path=str(f),
            ),
            Session(
                id="sibling",
                provider="codex",
                summary="x",
                cwd=base + "x",
                updated_at="2026-06-03T10:00:00+00:00",
                content_path=str(f),
            ),
            Session(
                id="nocwd",
                provider="opencode",
                summary="g",
                cwd="",
                updated_at="2026-06-04T10:00:00+00:00",
                content_path=str(f),
            ),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sess)
        monkeypatch.setattr("os.getcwd", lambda: base)
        run_cli(["list", "--here"])
        out = capsys.readouterr().out
        # root and its subdir survive; sibling (path-boundary) and empty cwd drop
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:sub",
            "claude:root",
        ]

    def test_warns_about_missing_cwd(self, capsys, monkeypatch, tmp_path):
        base = "/work/proj"
        f = tmp_path / "x.jsonl"
        write_claude(f, ["needle"])
        sess = [
            Session(
                id="root",
                provider="claude",
                summary="r",
                cwd=base,
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            ),
            Session(
                id="nocwd",
                provider="opencode",
                summary="g",
                cwd="",
                updated_at="2026-06-04T10:00:00+00:00",
                content_path=str(f),
            ),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sess)
        monkeypatch.setattr("os.getcwd", lambda: base)
        run_cli(["list", "--here"])
        data = json.loads(capsys.readouterr().out)
        assert len(data["warnings"]) == 1
        assert "no recorded cwd" in data["warnings"][0]

    def test_no_warning_when_all_have_cwd(self, capsys, monkeypatch, tmp_path):
        base = "/work/proj"
        f = tmp_path / "x.jsonl"
        write_claude(f, ["needle"])
        sess = [
            Session(
                id="root",
                provider="claude",
                summary="r",
                cwd=base,
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            )
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sess)
        monkeypatch.setattr("os.getcwd", lambda: base)
        run_cli(["list", "--here"])
        assert "warnings" not in json.loads(capsys.readouterr().out)

    def test_text_warning_on_stderr(self, capsys, monkeypatch, tmp_path):
        base = "/work/proj"
        f = tmp_path / "x.jsonl"
        write_claude(f, ["needle"])
        sess = [
            Session(
                id="root",
                provider="claude",
                summary="r",
                cwd=base,
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            ),
            Session(
                id="nocwd",
                provider="opencode",
                summary="g",
                cwd="",
                updated_at="2026-06-04T10:00:00+00:00",
                content_path=str(f),
            ),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sess)
        monkeypatch.setattr("os.getcwd", lambda: base)
        run_cli(["list", "--here", "--format", "text"])
        assert "no recorded cwd" in capsys.readouterr().err

    def test_search_scopes_and_warns(self, capsys, monkeypatch, tmp_path):
        base = "/work/proj"
        f = tmp_path / "x.jsonl"
        write_claude(f, ["needle"])
        sess = [
            Session(
                id="root",
                provider="claude",
                summary="r",
                cwd=base,
                updated_at="2026-06-01T10:00:00+00:00",
                content_path=str(f),
            ),
            Session(
                id="sub",
                provider="claude",
                summary="s",
                cwd=base + "/pkg",
                updated_at="2026-06-02T10:00:00+00:00",
                content_path=str(f),
            ),
            Session(
                id="nocwd",
                provider="opencode",
                summary="g",
                cwd="",
                updated_at="2026-06-04T10:00:00+00:00",
                content_path=str(f),
            ),
        ]
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sess)
        monkeypatch.setattr("os.getcwd", lambda: base)
        run_cli(["search", "needle", "--here", "--mode", "ids"])
        data = json.loads(capsys.readouterr().out)
        assert {r["id"] for r in data["results"]} == {"claude:root", "claude:sub"}
        assert len(data["warnings"]) == 1


class TestCurrentSessionExclusion:
    """The caller's own live session(s) are auto-excluded by matching agent
    session-id env vars against canonical ids. `get` is never affected."""

    def test_excludes_caller_session_by_claude_env(self, cli, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "ccc")
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        _code, out, _ = cli("list")
        data = json.loads(out)
        assert [s["id"] for s in data["sessions"]] == ["codex:bbb", "claude:aaa"]
        assert any("claude:ccc" in w for w in data["warnings"])

    def test_excludes_caller_session_by_codex_env(self, cli, monkeypatch):
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
        monkeypatch.setenv("CODEX_THREAD_ID", "bbb")
        _, out, _ = cli("list")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "claude:aaa",
        ]

    def test_excludes_caller_session_by_pi_env(self, cli, monkeypatch, sessions):
        # pi exports PI_SESSION_ID into the environment of the processes its
        # bash tool spawns, which is where session-browser runs from.
        sessions.append(
            Session(
                id="ppp",
                provider="pi",
                summary="delta",
                cwd="/home/u/projD",
                updated_at="2026-06-06T10:00:00+00:00",
            )
        )
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        monkeypatch.setenv("PI_SESSION_ID", "ppp")
        _, out, _ = cli("list")
        data = json.loads(out)
        assert "pi:ppp" not in {s["id"] for s in data["sessions"]}
        assert any("pi:ppp" in w for w in data["warnings"])

    def test_excludes_caller_session_by_opencode_env(self, cli, monkeypatch, sessions):
        # OpenCode 2.3 exports OPENCODE_SESSION_ID, the session_v2 id, to the
        # commands it runs.
        sessions.append(
            Session(
                id="ses_live",
                provider="opencode",
                summary="echo",
                cwd="/home/u/projE",
                updated_at="2026-06-07T10:00:00+00:00",
            )
        )
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        monkeypatch.setenv("OPENCODE_SESSION_ID", "ses_live")
        _, out, _ = cli("list")
        data = json.loads(out)
        assert "opencode:ses_live" not in {s["id"] for s in data["sessions"]}
        assert any("opencode:ses_live" in w for w in data["warnings"])

    def test_union_excludes_whole_spawn_chain(self, cli, monkeypatch):
        # A Claude session that launched Codex carries both vars.
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "ccc")
        monkeypatch.setenv("CODEX_THREAD_ID", "bbb")
        _, out, _ = cli("list")
        assert [s["id"] for s in json.loads(out)["sessions"]] == ["claude:aaa"]

    def test_excludes_the_live_claude_sessions_subagents(
        self, cli, monkeypatch, sessions
    ):
        # A subagent inherits its root's CLAUDE_CODE_SESSION_ID, so without
        # this a subagent searching the corpus finds its own brief.
        for sid, parent, path in (
            ("agent-a1", "ccc", "/p/proj/ccc/subagents/agent-a1.jsonl"),
            ("agent-a2", "agent-a1", "/p/proj/ccc/subagents/agent-a2.jsonl"),
            ("agent-z9", "aaa", "/p/proj/aaa/subagents/agent-z9.jsonl"),
        ):
            sessions.append(
                Session(
                    id=sid,
                    provider="claude",
                    cwd="/home/u/projA",
                    updated_at="2026-06-06T10:00:00+00:00",
                    content_path=path,
                    parent_id=parent,
                    subagent_kind="general-purpose",
                )
            )
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "ccc")
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        _, out, _ = cli("list")
        data = json.loads(out)
        ids = {s["id"] for s in data["sessions"]}
        assert ids == {"claude:agent-z9", "codex:bbb", "claude:aaa"}
        assert any(
            "claude:ccc and 2 subagent(s) of it" in w for w in data["warnings"]
        ), data["warnings"]

    def test_include_current_keeps_them(self, cli, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "ccc")
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        _, out, _ = cli("list", "--include-current")
        data = json.loads(out)
        assert [s["id"] for s in data["sessions"]] == [
            "claude:ccc",
            "codex:bbb",
            "claude:aaa",
        ]
        assert "warnings" not in data  # nothing excluded → no note

    def test_no_known_env_no_exclusion(self, cli, monkeypatch):
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        monkeypatch.delenv("PI_SESSION_ID", raising=False)
        _, out, _ = cli("list")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "codex:bbb",
            "claude:aaa",
        ]

    def test_empty_env_value_is_ignored(self, cli, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "   ")
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        _, out, _ = cli("list")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "codex:bbb",
            "claude:aaa",
        ]

    def test_search_excludes_current(self, cli, monkeypatch):
        # ccc holds "gamma wombat note"; it must drop out of a wombat search.
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "ccc")
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        _, out, _ = cli("search", "wombat", "--mode", "ids")
        data = json.loads(out)
        assert [r["id"] for r in data["results"]] == ["claude:aaa"]
        assert any("claude:ccc" in w for w in data["warnings"])

    def test_get_is_unaffected(self, cli, monkeypatch):
        # Explicit retrieval of your own session must still work.
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "ccc")
        code, out, _ = cli("get", "claude:ccc")
        assert code == 0 and out.startswith("# Session claude:ccc")


class TestRelativeDates:
    """`--since` / `--until` accept relative bounds like -30m / -2h / -1d."""

    def test_relative_delta_parsing(self):
        from datetime import timedelta

        from session_browser.cli import _relative_delta

        assert _relative_delta("-45s") == timedelta(seconds=45)
        assert _relative_delta("-30m") == timedelta(minutes=30)
        assert _relative_delta("-2h") == timedelta(hours=2)
        assert _relative_delta("-1d") == timedelta(days=1)
        assert _relative_delta("-1w") == timedelta(weeks=1)
        assert _relative_delta("2026-06-01") is None
        assert _relative_delta("-30x") is None
        assert _relative_delta("junk") is None

    def test_parse_date_relative_resolves_to_now_minus_delta(self):
        from datetime import datetime, timedelta

        from session_browser.cli import _parse_date

        before = datetime.now(UTC) - timedelta(hours=1)
        got = _parse_date("-1h", "--until")
        after = datetime.now(UTC) - timedelta(hours=1)
        assert before <= got <= after

    def test_relative_until_includes_older_sessions(self, cli, monkeypatch):
        # Fixtures are dated early June 2026; "-1d" is well after them.
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        _, out, _ = cli("list", "--until", "-1d")
        assert [s["id"] for s in json.loads(out)["sessions"]] == [
            "claude:ccc",
            "codex:bbb",
            "claude:aaa",
        ]

    def test_relative_since_excludes_older_sessions(self, cli, monkeypatch):
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        _, out, _ = cli("list", "--since", "-1d")
        assert json.loads(out)["sessions"] == []

    def test_relative_equals_form_also_works(self, cli, monkeypatch):
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        _, out, _ = cli("list", "--since=-1d")
        assert json.loads(out)["sessions"] == []

    def test_today_and_yesterday_are_local_days(self, cli, sessions, monkeypatch):
        from datetime import datetime, time, timedelta

        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
        monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
        today = datetime.now(UTC).astimezone().date()
        midnight = datetime.combine(today, time()).astimezone()
        # One session late yesterday, one early today, both local time.
        sessions[0].updated_at = (midnight - timedelta(minutes=5)).isoformat()
        sessions[1].updated_at = (midnight + timedelta(minutes=5)).isoformat()
        ids = {s.id: f"{s.provider}:{s.id}" for s in sessions[:2]}

        def listed(*argv):
            return {s["id"] for s in json.loads(cli("list", *argv)[1])["sessions"]}

        assert listed("--since", "today") == {ids["bbb"]}
        assert listed("--since", "yesterday", "--until", "yesterday") == {ids["aaa"]}
        assert listed("--since", "Today") == {ids["bbb"]}

    def test_garbage_relative_is_a_structured_error(self, cli):
        code, _, err = cli("list", "--since", "-30x")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_date"

    # Too many days to count, and a count that lands before the year 1.
    @pytest.mark.parametrize("value", ["-99999999999999d", "-999999d"])
    def test_a_relative_date_past_the_calendar_is_a_structured_error(self, cli, value):
        for flag in ("--since", "--until"):
            code, _, err = cli("list", flag, value)
            assert code == 1
            error = json.loads(err)["error"]
            assert error["code"] == "invalid_date"
            assert f"invalid {flag} date: '{value}'" in error["message"]
        # No date to send to --since, so to these it is an id, and nobody's.
        for flag in ("--after", "--before"):
            code, _, err = cli("list", flag, value)
            assert code == 1
            assert json.loads(err)["error"]["code"] == "unknown_session"

    @pytest.mark.parametrize(
        "argv",
        [
            ("list", "--until", "-1d", "--until", "2026-06-02"),
            ("search", "wombat", "--cwd", "projA", "--cwd=projC"),
            ("stats", "--limit", "5", "--limit", "9"),
        ],
    )
    def test_a_single_valued_filter_given_twice_is_refused(self, cli, argv):
        """argparse keeps the last of a repeated option and says nothing, so
        an edited command line answered for a window nobody asked for."""
        with pytest.raises(SystemExit) as exc:
            cli(*argv)
        assert exc.value.code == 2

    def test_repeatable_filters_still_repeat(self, cli):
        code, out, _ = cli("list", "--exclude-cwd", "projA", "--exclude-cwd", "projB")
        assert code == 0
        assert [s["id"] for s in json.loads(out)["sessions"]] == ["claude:ccc"]


class TestStats:
    @pytest.fixture
    def recent_sessions(self):
        """Sessions with activity relative to *now* so the --days window is
        deterministic regardless of when the tests run."""
        from datetime import datetime, timedelta

        now = datetime.now(UTC)

        def iso(days_ago):
            return (now - timedelta(days=days_ago)).isoformat()

        return [
            Session(id="s0", provider="claude", cwd="/home/u/projA", updated_at=iso(0)),
            Session(id="s1", provider="claude", cwd="/home/u/projA", updated_at=iso(1)),
            Session(id="s2", provider="codex", cwd="/home/u/projB", updated_at=iso(1)),
            Session(
                id="s3", provider="opencode", cwd="", updated_at=iso(40)
            ),  # outside any small --days window
        ]

    @pytest.fixture
    def stats_cli(self, monkeypatch, capsys, recent_sessions):
        def run(*argv: str):
            monkeypatch.setattr(
                "session_browser.cli.discover_all", lambda *a, **k: recent_sessions
            )
            monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
            monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
            code = run_cli(list(argv))
            captured = capsys.readouterr()
            return code, captured.out, captured.err

        return run

    def test_json_shape_and_provider_breakdown(self, stats_cli):
        code, out, err = stats_cli("stats", "--format", "json")
        assert code == 0 and err == ""
        data = json.loads(out)
        assert data["total"] == 4
        assert [(p["provider"], p["count"]) for p in data["providers"]] == [
            ("claude", 2),
            ("codex", 1),
            ("opencode", 1),
        ]
        assert data["providers"][0]["percent"] == 50
        assert data["providers"][0]["updated_at"] is not None
        assert data["oldest"] < data["newest"]

    def test_a_total_that_limit_cut_short_says_so(self, stats_cli):
        _, out, _ = stats_cli("stats", "--limit", "3", "--format", "json")
        data = json.loads(out)
        assert data["total"] == 3
        (warning,) = data["warnings"]
        assert warning.startswith("--limit 3 dropped 1 session(s) (last activity ")
        assert warning.endswith("every number here counts only the sessions kept")
        _, out, _ = stats_cli("stats", "--limit", "4", "--format", "json")
        assert "warnings" not in json.loads(out)
        code, _, err = stats_cli("stats", "--limit", "-1")
        assert code == 1 and "--limit must be >= 0" in err

    def test_last_activity_is_named_updated_at_everywhere(self, stats_cli):
        """stats provider rows once called this last_activity while list
        session rows called it updated_at. Reading one name off the other's
        rows returned None rather than raising, so a sweep printed '?' for
        every date and looked like it had worked."""
        _, out, _ = stats_cli("stats", "--format", "json")
        assert "last_activity" not in out
        assert all(p["updated_at"] for p in json.loads(out)["providers"])

    def test_activity_survives_a_piped_head(self, stats_cli):
        """`| head -N` on a JSON tool is near-universal agent behaviour. A
        90-day window used to put activity below 12 lines of mostly-null
        filters and then spend 90 lines on counts, so head -60 returned a
        truncated fragment of the array instead of the answer."""
        _, out, _ = stats_cli("stats", "--days", "90", "--format", "json")
        lines = out.splitlines()
        assert len(json.loads(out)["activity"]["counts"]) == 90
        # All 90 buckets on one line, so the whole block clears a head -20.
        # Asserted as "one line, inside the budget" rather than as an exact
        # index: the index moved when `transcript_health` was added, which is
        # a legitimate key addition, while the property the docstring names —
        # the array does not explode across lines and does not sink below a
        # head -20 — is what actually protects the reader.
        counts_lines = [i for i, ln in enumerate(lines) if '"counts"' in ln]
        assert len(counts_lines) == 1
        assert counts_lines[0] < 20
        assert lines.index('  "filters": {') > lines.index('  "activity": {')

    def test_activity_buckets_by_day(self, stats_cli):
        _, out, _ = stats_cli("stats", "--days", "7", "--format", "json")
        act = json.loads(out)["activity"]
        assert act["days"] == 7 and len(act["counts"]) == 7
        # s3 (40d ago) is outside the window; today has s0, yesterday s1+s2.
        assert sum(act["counts"]) == 3
        assert act["counts"][-1] == 1
        assert act["counts"][-2] == 2

    def test_top_cwds_ranked_and_capped(self, stats_cli):
        _, out, _ = stats_cli("stats", "--format", "json", "--top", "1")
        data = json.loads(out)
        assert data["top_cwds"] == [{"cwd": "/home/u/projA", "count": 2}]

    def test_filters_apply(self, stats_cli):
        _, out, _ = stats_cli("stats", "--provider", "claude", "--format", "json")
        data = json.loads(out)
        assert data["total"] == 2
        assert [p["provider"] for p in data["providers"]] == ["claude"]

    def test_stats_preserves_free_text_near_miss_diagnostic(self, stats_cli):
        _, out, _ = stats_cli("stats", "--cwd", "projAA", "--format", "json")
        data = json.loads(out)
        assert data["total"] == 0
        assert any("/home/u/projA" in w for w in data["warnings"])

    def test_exclude_cwd_updates_every_aggregate(self, stats_cli):
        """stats derives all of its numbers from the filtered set, so an
        exclusion has to move total, providers and top_cwds together — a
        partially-filtered dashboard would be worse than none."""
        _, out, _ = stats_cli("stats", "--exclude-cwd", "projA", "--format", "json")
        data = json.loads(out)
        assert data["total"] == 2  # s0/s1 gone; s2 and the blank-cwd s3 stay
        assert [p["provider"] for p in data["providers"]] == ["codex", "opencode"]
        assert [d["cwd"] for d in data["top_cwds"]] == ["/home/u/projB"]
        assert data["filters"]["exclude_cwd"] == ["projA"]

    def test_text_dashboard(self, stats_cli):
        code, out, err = stats_cli("stats")
        assert code == 0 and err == ""
        assert out.startswith("4 sessions · 3 providers · 2 directories")
        assert "claude" in out and "█" in out
        assert "activity · last 30 days" in out
        assert "top working directories" in out

    def test_text_empty_state(self, stats_cli):
        # A filter that matches nothing but is *valid*. It used to be
        # --provider nonexistent, which no longer parses: an unknown provider
        # is now rejected rather than quietly filtering every session out.
        code, out, _ = stats_cli("stats", "--cwd", "no-such-directory")
        assert code == 0
        assert "no sessions match" in out

    def test_unknown_provider_is_rejected_not_filtered_with(self, capsys):
        """`--provider claude-code` used to report that there were no Claude
        Code sessions. Naming the valid values beats an empty set that reads
        as an answer.

        Goes through argparse rather than the fixture, because argparse exits
        the process on a bad value instead of returning a code — which is the
        behaviour being asserted, and is what the CLI's other enum flags do.
        """
        with pytest.raises(SystemExit) as exc:
            run_cli(["stats", "--provider", "claude-code"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "invalid choice: 'claude-code'" in err
        assert "claude" in err and "codex" in err and "opencode" in err

    def test_provider_stays_case_insensitive(self, stats_cli):
        code, out, _ = stats_cli("stats", "--provider", "CLAUDE")
        assert code == 0
        assert "no sessions match" not in out

    def test_invalid_days_and_top(self, stats_cli):
        code, _, err = stats_cli("stats", "--days", "0", "--format", "json")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_filter"
        code, _, err = stats_cli("stats", "--top", "-1", "--format", "json")
        assert code == 1
        assert json.loads(err)["error"]["code"] == "invalid_filter"


def _claude_tool_turns(path: Path) -> None:
    """A Claude transcript with three cue calls, one of them silent.

    Claude writes no entry for an empty tool result, so the silent call is
    the case order alone pairs wrongly: the id must carry it."""

    def use(i, cmd):
        return {
            "type": "assistant",
            "timestamp": f"2026-06-05T10:00:0{i}Z",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"toolu_{i}",
                        "name": "Bash",
                        "input": {"command": cmd},
                    }
                ]
            },
        }

    def result(i, content, error=False):
        block = {"type": "tool_result", "tool_use_id": f"toolu_{i}", "content": content}
        if error:
            block["is_error"] = True
        return {"type": "user", "message": {"content": [block]}}

    records = [
        {"type": "user", "message": {"content": "use cue to plan the week"}},
        use(1, "cue list --json"),
        result(1, "[]"),
        use(2, "cue add 'buy milk'"),
        result(2, ""),  # silent: no entry is written for it
        use(3, "cue frobnicate"),
        result(3, "unknown command: frobnicate", error=True),
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_4",
                        "name": "Read",
                        "input": {"file_path": "/p/cue.md"},
                    }
                ]
            },
        },
        result(4, "notes about cue"),
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


@pytest.fixture
def calls_cli(tmp_path, monkeypatch, capsys):
    path = tmp_path / "tools.jsonl"
    _claude_tool_turns(path)
    sess = [
        Session(
            id="tools",
            provider="claude",
            summary="cue",
            cwd="/p",
            updated_at="2026-06-05T10:00:09+00:00",
            content_path=str(path),
        )
    ]
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sess)

    def run(*argv):
        code = run_cli(list(argv))
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return run


class TestCalls:
    def test_every_call_with_the_output_that_answered_it(self, calls_cli):
        code, out, _ = calls_cli("calls", "cue", "--tool", "bash")
        assert code == 0
        calls = json.loads(out)["calls"]
        assert [(c["entry_index"], c["result"], c["is_error"]) for c in calls] == [
            (1, "[]", False),
            # The silent call has no result, rather than the next call's.
            (3, None, None),
            (4, "unknown command: frobnicate", True),
        ]
        assert calls[0]["input"] == 'Bash({"command": "cue list --json"})'

    def test_errors_keeps_only_failed_calls(self, calls_cli):
        _, out, _ = calls_cli("calls", "cue", "--errors")
        assert [c["entry_index"] for c in json.loads(out)["calls"]] == [4]

    def test_count_by_tables_the_word_after_the_pattern(self, calls_cli):
        _, out, _ = calls_cli("calls", "cue", "--tool", "Bash", "--count-by")
        assert json.loads(out)["counts"] == [
            {"word": "add", "count": 1},
            {"word": "frobnicate", "count": 1},
            {"word": "list", "count": 1},
        ]

    def test_text_is_two_lines_per_call(self, calls_cli, capsys):
        _, out, _ = calls_cli("calls", "cue", "--tool", "Bash", "--format", "text")
        lines = out.splitlines()
        assert len(lines) == 6
        _, help_text = _help_contract("calls", capsys)
        columns = _text_columns(help_text, "calls")
        for header, result in zip(lines[::2], lines[1::2], strict=True):
            assert len(header.split("\t")) == len(columns)
            assert result.startswith("  -> ")
        assert lines[3] == "  -> (no result recorded)"
        assert lines[5] == "  -> [error] unknown command: frobnicate"

    def test_contract_matches_runtime(self, calls_cli, capsys):
        payloads = []
        for argv in (
            ("calls", "cue"),
            ("calls", "cue", "--count-by"),
            ("calls", "--command", "cue"),
            ("calls", "--session", "tools"),
        ):
            code, out, _ = calls_cli(*argv)
            assert code == 0
            payloads.append(json.loads(out))
        contract, _ = _help_contract("calls", capsys)
        assert contract["envelope"] == _key_union(payloads)
        calls = [c for p in payloads for c in p["calls"]]
        assert calls, "the fixture must emit calls, or this compares nothing"
        assert contract["call"] == _key_union(calls)
        assert contract["count"] == _key_union(payloads[1]["counts"])
        assert contract["filters"] == _key_union(p["filters"] for p in payloads)


def test_calls_and_get_read_an_opencode_session(tmp_path, monkeypatch, capsys):
    """Discovery to output, over a database that keeps pieces as rows: the
    reply is there, and a call is listed with what came of it."""
    shell = {"type": "tool", "id": "call_1", "name": "shell"}
    make_opencode_v2_db(
        tmp_path,
        {
            "ses_a": {
                "messages": [
                    ("user", {"text": "count the wombats"}),
                    (
                        "assistant",
                        {"content": []},
                        [
                            {
                                **shell,
                                "time": {
                                    "created": 1792348002100,
                                    "completed": 1792348002900,
                                },
                                "state": {
                                    "status": "completed",
                                    "input": {"command": "frob --count"},
                                    "content": [{"type": "text", "text": "no pen"}],
                                    "metadata": {"exit": 3},
                                },
                            },
                            {
                                **shell,
                                "id": "call_2",
                                "state": {
                                    "status": "running",
                                    "input": {"command": "frob --wait"},
                                },
                            },
                            {
                                **shell,
                                "id": "call_3",
                                "state": {
                                    "status": "completed",
                                    "input": {"command": "frob --quiet"},
                                    "content": [],
                                    "metadata": {"exit": 0},
                                },
                            },
                            {"type": "text", "text": "there is no pen"},
                        ],
                    ),
                ]
            }
        },
        part_table=True,
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows' home

    assert run_cli(["calls", "frob", "--provider", "opencode"]) == 0
    calls = json.loads(capsys.readouterr().out)["calls"]
    assert [
        (c["tool"], c["input"], c["result"], c["is_error"], c["exit_code"])
        for c in calls
    ] == [
        ("shell", 'shell({"command": "frob --count"})', "no pen", True, 3),
        ("shell", 'shell({"command": "frob --wait"})', None, None, None),
        # Printed nothing, and is not to be taken for the one still running.
        ("shell", 'shell({"command": "frob --quiet"})', "", False, 0),
    ]
    assert calls[0]["timestamp"] == "2026-10-18T18:26:42.100000+00:00"

    argv = ["get", "opencode:ses_a", "--role", "assistant", "--format", "json"]
    assert run_cli(argv) == 0
    entries = json.loads(capsys.readouterr().out)["entries"]
    assert [e["text"] for e in entries] == ["there is no pen"]


class TestSortFirstSaid:
    """--sort oldest orders by last activity, so 'when was this first said'
    landed on whichever session went quiet earliest. first-said orders by
    the first entry that said it."""

    def _session(self, tmp_path, sid, said_at, updated, *, quoted=False):
        path = tmp_path / f"{sid}.jsonl"
        record = (
            {
                "type": "user",
                "timestamp": said_at,
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t",
                            "content": "the numbat plan",
                        }
                    ]
                },
            }
            if quoted
            else {
                "type": "user",
                "timestamp": said_at,
                "message": {"content": "the numbat plan"},
            }
        )
        path.write_text(json.dumps(record) + "\n")
        return Session(
            id=sid,
            provider="claude",
            summary=sid,
            updated_at=updated,
            content_path=str(path),
        )

    def test_orders_by_when_it_was_first_said(self, tmp_path, monkeypatch, capsys):
        sess = [
            # Said first, but went on long after.
            self._session(tmp_path, "early", "2026-06-01T09:00:00Z", "2026-06-10"),
            self._session(tmp_path, "later", "2026-06-05T09:00:00Z", "2026-06-06"),
            self._session(
                tmp_path, "quote", "2026-05-01T09:00:00Z", "2026-05-02", quoted=True
            ),
        ]
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
        monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sess)

        def ids(*argv):
            assert run_cli(["search", "numbat plan", "--mode", "ids", *argv]) == 0
            results = json.loads(capsys.readouterr().out)["results"]
            return [(r["id"], r["first_said_at"]) for r in results]

        assert ids("--sort", "first-said") == [
            ("claude:early", "2026-06-01T09:00:00Z"),
            ("claude:later", "2026-06-05T09:00:00Z"),
            # Only quoted in tool output: never said, so last.
            ("claude:quote", None),
        ]
        assert [i for i, _ in ids("--sort", "oldest")] == [
            "claude:quote",
            "claude:later",
            "claude:early",
        ]


def test_get_json_leaves_out_the_ids_calls_pairs_by(calls_cli):
    # The ids pair a call with its output for `calls`, which reads entries in
    # memory; in get's JSON they would be a token per tool entry.
    code, out, _ = calls_cli("get", "claude:tools", "--format", "json")
    assert code == 0
    metas = [e["metadata"] for e in json.loads(out)["entries"] if e["metadata"]]
    assert metas
    assert not any("id" in m or "call_id" in m for m in metas)


class TestRecapSummary:
    """A summary that is Claude Code's recap is labelled in JSON and text."""

    def _recap(self, sessions):
        sessions[0].summary = "The wombat survey is done. Next, read it."
        sessions[0].summary_is_recap = True
        return sessions

    def test_json_flags_the_recap_and_only_the_recap(self, cli, sessions):
        self._recap(sessions)
        code, out, _ = cli("list", "--format", "json")
        assert code == 0
        flags = {
            r["session_id"]: r["summary_is_recap"] for r in json.loads(out)["sessions"]
        }
        assert flags == {"aaa": True, "bbb": False, "ccc": False}

    def test_text_marks_the_recap(self, cli, sessions):
        self._recap(sessions)
        code, out, _ = cli("list", "--format", "text")
        assert code == 0
        rows = {line.split("\t")[0]: line.split("\t")[5] for line in out.splitlines()}
        assert rows["claude:aaa"] == "recap: The wombat survey is done. Next, read it."
        assert rows["claude:ccc"] == "gamma"

    def test_search_text_marks_the_recap(self, cli, sessions):
        self._recap(sessions)
        code, out, _ = cli("search", "wombat", "--format", "text")
        assert code == 0
        line = next(row for row in out.splitlines() if row.startswith("claude:aaa"))
        assert "\trecap: The wombat survey is done." in line
