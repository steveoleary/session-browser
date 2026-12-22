"""Non-interactive CLI for agents: list, search, get, and stats.

Each subcommand's ``--help`` is the public output contract. Keep it beside the
parser so callers can discover the runtime shape without reading source.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import json
import os
import re
import shlex
import sys
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from . import paths
from .config import ConfigError, load_ignore
from .discovery import (
    ALL_SCANNERS,
    ENDINGS,
    Session,
    claude_root_session,
    discover_all,
    fill_endings,
)
from .live import fill_live
from .resume import _filename_part
from .transcript import (
    FILTER_ROLES,
    EntryMatch,
    SessionSearchResult,
    Transcript,
    TranscriptEntry,
    TranscriptUnreadable,
    _parse_ts,
    cache_entries,
    canonical_id,
    codex_fork_base,
    codex_prefix_entries,
    codex_thread_of_segment,
    count_entries,
    entry_matches_roles,
    entry_time,
    is_command_noise,
    iter_entries,
    load_transcript,
    make_snippet,
    normalize_match_text,
    pi_skill_invocation,
    render_markdown,
    search_each,
    search_sessions,
    session_duration_seconds,
    session_to_dict,
    transcript_to_dict,
)

if TYPE_CHECKING:
    from .shell_commands import ShellCommand

_SESSION_KEYS = (
    "id",
    "provider",
    "model",
    "session_id",
    "summary",
    "summary_is_recap",
    "cwd",
    "branch",
    "repository",
    "created_at",
    "updated_at",
    "duration_seconds",
    "parent_id",
    "subagent_kind",
    "continued_in",
    "continued_from",
    "live",
    "ending",
)
_ENTRY_KEYS = ("entry_index", "role", "text", "timestamp", "metadata")

# --brief's default windows, in "first N user turns : last M assistant turns".
# Measured, not chosen: across 660 real invocations on this machine the median
# explicit --role user --head was 6 and the median --role assistant --tail was
# 8. The intent half is the softer number -- most intent reads took *every*
# user turn rather than a head window -- but an unbounded default is the wrong
# answer for a flag whose whole point is a bounded read, and it is tunable.
_DEFAULT_BRIEF = "6:8"
_FILTER_KEYS = (
    "provider",
    "repo",
    "cwd",
    "exclude_cwd",
    "here",
    "touches",
    "include_current",
    "no_ignore",
    "no_subagents",
    "ending",
    "model",
    "since",
    "until",
    "after",
    "before",
    "around",
    "window",
    "limit",
)
_ERROR_GROUPS = (
    ("error_envelope", ("error",)),
    ("error", ("code", "message", "details")),
)


def _json_key_contract(*groups: tuple[str, tuple[str, ...]]) -> str:
    """Render machine-checkable key sets inside human-readable help."""
    return "\n".join(
        f"JSON keys [{label}]: {', '.join(keys)}" for label, keys in groups
    )


# The tab-separated columns each text format emits, in order. Named here so
# --help can state them and a test can check the names against a real run,
# rather than leaving the shape to be rediscovered by piping and guessing.
#
# Worth stating at all because agents do not know it: across 660 real
# invocations measured on this machine, 222 piped output into jq or an inline
# python reducer to project exactly the fields these columns already carry,
# while --format text was requested 11 times. The data was not missing; the
# contract was, because --help named only the {json,text} enum.
# "ending" and "live" are last so that the columns before them kept their
# positions when they were added.
_LIST_TEXT_COLUMNS = (
    "id",
    "updated",
    "entries",
    "duration",
    "cwd",
    "summary",
    "ending",
    "live",
)
_SEARCH_TEXT_COLUMNS = ("id", "match_count", "updated", "summary")


# One sentence, in all three commands that emit a session, because the
# distinction is exactly the one a reader gets wrong: null is not "no parent".
_SUBAGENT_CONTRACT = (
    '"parent_id"/"subagent_kind" are three-state: null when the provider '
    'exposes\nno parent-child link at all (Pi), "" when it does and '
    "this session\nis not a subagent, otherwise the spawning session's id and "
    "the kind.\n"
    '"model" is spelled as that tool\'s --model flag takes it, and is null '
    "when it is not\nrecorded where discovery reads: always for Claude and "
    "OpenCode 1.x, and for a Codex\nsession read without its index whose "
    "first turn is not above its first prompt.\nSo null is "
    '"not known", never "no model".\n'
    '"continued_in"/"continued_from" link one Claude conversation resumed into '
    "a new\nfile: the new session holds a copy of the old one's history, so "
    "read the newer\nand treat the pair as one. Raw ids, null when no link is "
    "recorded.\n"
    '"live" is true when a running agent process holds the session, so its '
    "transcript may\nstill grow and counts and endings are as of this read: "
    "Claude Code's and Grok's own\nregistries of open sessions, and for the "
    "others a running process whose\narguments name the session, (Codex) "
    "that holds its rollout open, or (Pi,\nOpenCode) that runs in its folder "
    "and started before it was last written. false\nwhen no process of that "
    "agent is running. null when one is but nothing ties it\nto this session, "
    "for Claude subagents, and when the process table cannot be\nread. "
    "list's text marks a live session 'live'.\n"
    '"summary_is_recap" is true when "summary" is Claude Code\'s own recap of '
    "the session\n(the newest thing in it, nothing said since) rather than "
    "its opening prompt;\ntext output marks it with a leading 'recap: '. "
    "Written by the agent, never generated\nhere.\n"
    '"ending" is how the last turn ended: "completed" (the agent answered), '
    '"unanswered"\n(the last message got no reply, or an error in its place), '
    '"mid-action" (it\nstopped during a tool call) or "interrupted" (the person '
    "cancelled). Read off the\nend of the transcript for Claude, Codex, Grok and "
    "Pi, and from OpenCode 2.x's own\nrecord (1.x: its last message); null when "
    "that cannot say -- an OpenCode session\nstill busy, or a transcript with no "
    "conversation in it.\nGrok records a cancel only as a turn's outcome, "
    "so a Grok turn cut off before it\nclosed reads as where it stopped. As of "
    'this read: a live session "mid-action"\nnow may finish.'
)


def _text_column_contract(label: str, columns: tuple[str, ...], extra: str) -> str:
    return (
        f"Text columns [{label}]: {', '.join(columns)}\n"
        f"Text is tab-separated, one record per line, no header. {extra}"
    )


_LIST_EPILOG = """Output contract:
Default format: json. Text emits one tab-separated session per line. jsonl
emits the envelope on line 1 with "sessions" replaced by "records" (how many
lines follow), then one session object per line, so `| head -N` keeps whole
records and the envelope's counts and warnings.
{keys}
{text}
"warnings" and session "offset" are conditional. "total_entries" is null
when a transcript is unreadable; counts still classifies every returned row.
"preview" is present only with --preview ending: at most the latest user and
assistant entries in chronological order, or null if unreadable. It is an
excerpt, not a summary or evidence of completion. original_chars > len(text)
means clipped; expand retrieves the full entry. Empty readable sessions use [].
{subagents}
""".format(
    subagents=_SUBAGENT_CONTRACT,
    text=_text_column_contract(
        "list",
        _LIST_TEXT_COLUMNS,
        "With --around, an offset column follows updated. Warnings go to "
        "stderr, so stdout stays parseable; a missing value is '-'.",
    ),
    keys=_json_key_contract(
        ("envelope", ("sessions", "counts", "warnings")),
        ("session", _SESSION_KEYS + ("total_entries", "offset", "preview")),
        ("preview_entry", ("entry_index", "role", "text", "original_chars", "expand")),
        ("counts", ("returned", "readable", "empty", "unreadable")),
        *_ERROR_GROUPS,
    ),
)

_GET_EPILOG = """Output contract:
Default format: text (Markdown). JSON must be requested with --format json.
Text puts each entry's time before its role, in UTC ("10:12:35Z Assistant:"),
dated on the first entry and whenever the day changes; untimed entries have none.
Single JSON example: {{"session": {{"id": "claude:abc", ...}},
  "entries": [{{"entry_index": 0, "role": "user", ...}}], ...}}
Batch JSON example: {{"sessions": [{{"session": {{"id": "claude:abc", ...}},
  "entries": [...], ...}}], "skipped": [{{"id": "claude:bad", "error": "..."}}]}}
{keys}
{subagents}
"entry_range", "roles", "brief", "clip", "recent" and "budget" are conditional. Every entry has
all entry keys; entry_index is absolute and matches search snippets. A batch's
"sessions" items have exactly the single payload shape, not list rows.
"forked_from" appears only on a Codex fork, a continuation whose rollout holds
only what came after the fork: its earlier history is the first "entries"
entries of session "id" (null when that history is not on this machine).
It is reported, not spliced in, so entry indices stay the ones search reports.
A rewound Codex thread (Esc-Esc rewind) reads as one session across all its
files. The turns a rewind undid stay where they happened, each with
"rewound": true in its metadata and "(rewound)" after its role in text output:
it happened, but the conversation went on from before it.
"briefed_by" appears when the opening request names a file in another Claude
session's scratchpad (/private/tmp/claude-<uid>/<project>/<id>/scratchpad/), as
work handed to another agent through Herdr usually does: "id" is the session
that wrote the brief, "path" the brief, "present" whether that session is on
this machine. The other direction -- what a session briefed -- is a search for
"<its id>/scratchpad" with --role user.
With --output --format json, stdout is the output_confirmation shape.
""".format(
    subagents=_SUBAGENT_CONTRACT,
    keys=_json_key_contract(
        (
            "single",
            (
                "session",
                "entries",
                "warnings",
                "total_entries",
                "entry_range",
                "roles",
                "brief",
                "clip",
                "recent",
                "budget",
                "forked_from",
                "briefed_by",
            ),
        ),
        ("batch", ("sessions", "skipped")),
        ("forked_from", ("id", "entries")),
        ("briefed_by", ("id", "path", "present")),
        ("session", _SESSION_KEYS),
        ("entry", _ENTRY_KEYS),
        ("entry_range", ("start", "end")),
        ("brief", ("intent", "ending")),
        ("budget", ("limit", "returned_chars", "omitted_chars", "omitted")),
        ("omitted_entry", ("entry_index", "omitted_chars", "expand")),
        ("skipped", ("id", "error")),
        ("output_confirmation", ("written", "id", "warnings")),
        *_ERROR_GROUPS,
    ),
)

_SEARCH_RESULT_KEYS = _SESSION_KEYS + (
    "match_count",
    "total_entries",
    "summary_matches",
    "offset",
    "first_match",
    "last_match",
    "match_roles",
    "first_authored_match",
    "last_authored_match",
    "first_said_at",
    "parse_warnings",
    "snippets",
    "snippets_omitted",
    "entries",
    "file",
)
_SEARCH_EPILOG = """Output contract:
Default format: json; default mode: snippets. Text emits tab-separated result
headers. jsonl emits the envelope on line 1 with "results" replaced by
"records" (how many lines follow), then one result object per line.
ids omits snippets/entries; snippets adds snippets; full adds entries.
{keys}
{text}
{subagents}
Result keys are the union across stdout and manifest variants: "file" exists
only in full-mode manifests; other conditional keys depend on matches, modes,
warnings, and --around. A multi-phrase snippet adds "query". "role" preserves
provenance: tool hits are observed text, not necessarily agent-authored text.
With any match, "match_roles" counts every match by its entry's role (role ->
count, summing to match_count, never capped by --max-snippets), and
"first_authored_match"/"last_authored_match" are the entry indices of the
first and last matching user or assistant entry: null when only tool or
system text matched. "first_said_at" is when that first one was written (null
when it was not timestamped), and what --sort first-said orders by.
With --role, a match counts only if its entry has one of those roles, and
everything is computed from those matches alone: which sessions are returned
(before --limit), match_count, match_roles, first/last_match, snippets and
--sort matches. A summary match is still reported but no longer qualifies a
session by itself, since a summary has no role. "roles" echoes the flag.
With --after SESSION:ENTRY the same holds of that one session for the entries
after ENTRY: nothing up to it counts, nor does a summary match, and full mode
returns its entries from there on. entry_index and total_entries stay the
whole session's.
With --output-dir, stdout is artifact_confirmation and manifest.json uses the
artifact_manifest envelope.
""".format(
    subagents=_SUBAGENT_CONTRACT,
    text=_text_column_contract(
        "search",
        _SEARCH_TEXT_COLUMNS,
        "Result headers only: in snippets mode each is followed by INDENTED "
        "snippet lines, '[entry_index] role: text' as get prints them, and a "
        "blank line; full mode follows it with a "
        "Markdown transcript, so a header line is a record but a line is not. "
        "With --around an offset column follows updated; a summary-only hit "
        "appends a [summary match] column.",
    ),
    keys=_json_key_contract(
        (
            "envelope",
            ("query", "mode", "filters", "roles", "results", "skipped", "warnings"),
        ),
        ("filters", _FILTER_KEYS),
        ("result", _SEARCH_RESULT_KEYS),
        ("snippet", ("role", "entry_index", "query", "text")),
        ("entry", _ENTRY_KEYS),
        ("skipped", ("id", "error")),
        (
            "artifact_confirmation",
            ("output_dir", "manifest", "files_written", "results"),
        ),
        (
            "artifact_manifest",
            (
                "query",
                "mode",
                "filters",
                "roles",
                "generated_at",
                "results",
                "skipped",
                "warnings",
            ),
        ),
        *_ERROR_GROUPS,
    ),
)

_STATS_EPILOG = """Output contract:
Default format: text (human dashboard). JSON must be requested with --format json.
{keys}
"warnings" is conditional. transcript_health is always "not_checked": stats
counts discovered sessions without opening transcripts (--touches alone reads
some, to choose which sessions to count). activity.counts has one
bucket per local calendar day from start through end. top_cwds helps validate
whether a --repo or --cwd substring matched more projects than intended.
projects groups by the inferred project name (session "repository", the
same name --repo matches), so a project's worktree directories count as one;
each carries its total, how many of those are subagents, a count per
provider, and its last activity. --top caps projects and top_cwds alike.
subagents decomposes total: "linked" name a parent, "unlinked" are subagents
whose provider recorded none, and "unknown" are sessions from a provider that
exposes no link, so they are neither known to be subagents nor known not to be.
""".format(
    keys=_json_key_contract(
        (
            "envelope",
            (
                "total",
                "warnings",
                "transcript_health",
                "activity",
                "providers",
                "subagents",
                "projects",
                "top_cwds",
                "oldest",
                "newest",
                "filters",
            ),
        ),
        ("filters", _FILTER_KEYS),
        ("activity", ("days", "start", "end", "counts")),
        ("provider", ("provider", "count", "percent", "updated_at")),
        ("project", ("repository", "count", "subagents", "providers", "updated_at")),
        ("subagents", ("total", "linked", "unlinked", "unknown", "kinds")),
        ("subagent_kind", ("kind", "count")),
        ("top_cwd", ("cwd", "count")),
        *_ERROR_GROUPS,
    )
)


class CliError(Exception):
    """Expected failure: human message + machine-readable code, exit 1."""

    def __init__(self, message: str, code: str = "error", details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


# argparse treats any token starting with "-" as an option, so the documented
# relative bounds ("--since -1d") die with "expected one argument" before our
# code runs. Merge a date flag with a following relative-looking value into
# the --flag=value form argparse accepts. Values that merge but aren't valid
# relative bounds (e.g. "-30x") still reach _parse_date, which reports them
# as a structured invalid_date error. --window documents the dashless form
# ("1d") but habits from --since/--until make "-1d" likely, so it merges too.
# --after and --before take a session, and git's take a date: merged, "-1d"
# reaches the error that names the flag it belongs to.
_DATE_FLAGS = ("--since", "--until", "--window", "--after", "--before")


def _normalize_argv(argv: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in _DATE_FLAGS and i + 1 < len(argv) and re.match(r"-\d", argv[i + 1]):
            out.append(f"{tok}={argv[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def run_cli(argv: list[str]) -> int:
    args = build_parser().parse_args(_normalize_argv(argv))
    try:
        return args.handler(args)
    except CliError as exc:
        _print_error(exc, getattr(args, "format", "text"))
        return 1


def _output_path(value: str) -> str | None:
    """Normalise --output, treating the conventional '-' as stdout.

    Taken literally, '-' is a legal filename, so the tool used to create a file
    called '-' in the working directory and report 'wrote -'. The next run then
    failed with 'refusing to overwrite existing file: -', which reads as a tool
    error rather than as the caller's own slip. Since omitting --output already
    means stdout, '-' has no other useful meaning, so it maps onto that. A file
    genuinely named '-' is still reachable as './-'.
    """
    return None if value == "-" else value


_CALLS_TEXT_COLUMNS = ("timestamp", "id", "entry_index", "tool", "input")
_CALL_KEYS = (
    "id",
    "entry_index",
    "timestamp",
    "tool",
    "command",
    "input",
    "input_chars",
    "result_index",
    "result",
    "result_chars",
    "is_error",
    "exit_code",
)

_CALLS_EPILOG = """Output contract:
Default format: json. jsonl emits the envelope on line 1 with "calls" replaced
by "records" (how many lines follow), then one call per line.
{keys}
{text}
One record per tool call whose input contains PATTERN (case-insensitive), with
the output that answered it. "input" is the call as get prints it, tool name
and arguments; "result" is the output entry, null when none was recorded.
Both are clipped to --clip characters; *_chars give the full lengths.
"is_error" is true when the provider marked the output failed, false when it
did not, and null when no output was recorded; "exit_code" is null unless the
provider recorded one (Codex and OpenCode do). A call is paired with its
output by the provider's call id where it records one (Claude, Grok, OpenCode),
else by order: each output answers the oldest unanswered call before it, of the
same tool. Sessions come newest first, as list orders them (--sort oldest
reverses it); a session's calls are in order.
"counts" appears only with --count-by: the word that follows PATTERN in each
call's input, with how many calls used it, most first -- a subcommand table.
--command NAME asks what was run, not what was written. Every shell script a
call ran (for Codex, each one an exec call's JavaScript runs) is split into its
commands, and there is one record per command whose binary is NAME: two in one
call are two records with one "entry_index". Arguments, quoted text and heredoc
bodies never match. Commands inside $(...), loops and bash -c "..." do, and so
does one behind sudo, env, timeout, xargs, time, nice, nohup or wsl, which may
be NAME themselves, with their own options as written or with none of them:
"timeout 30 frob" and "timeout frob" both find timeout 30 frob list. A command
that a loop repeats is one record. Not seen: a command that code assembled, and
one handed to another program to run (ssh, find -exec). PowerShell is read as a
POSIX shell is, which misses some of what its blocks and assignments run.
"command" is that command's own source text, clipped as the rest are. It is
present only with --command, in the envelope as the NAME asked for; text output
shows it in the input column. --count-by then counts commands by the word after
NAME, looking past git's global options: git -C dir log counts as log.
"result", "is_error" and "exit_code" are the whole call's, so commands that
share a script share them. Codex's exec is the exception: it records a script
that failed by itself, so that script's commands carry its own output and exit
code, and the others in the batch are not marked failed by it.
"session" is present only with --session: the canonical ids it named. A PATTERN
that is itself a session id is still matched as text, with a warning.
{subagents}
""".format(
    subagents=_SUBAGENT_CONTRACT,
    text=_text_column_contract(
        "calls",
        _CALLS_TEXT_COLUMNS,
        "Each call header is followed by one INDENTED line, '-> ' and the "
        "result on one line (or '-> (no result recorded)'), so a header line "
        "is a record but a line is not. With --count-by, text is instead "
        "'count<TAB>word' per line.",
    ),
    keys=_json_key_contract(
        (
            "envelope",
            (
                "pattern",
                "command",
                "session",
                "tool",
                "errors",
                "filters",
                "calls",
                "counts",
                "skipped",
                "warnings",
            ),
        ),
        ("filters", _FILTER_KEYS),
        ("call", _CALL_KEYS),
        ("count", ("word", "count")),
        ("skipped", ("id", "error")),
        *_ERROR_GROUPS,
    ),
)


_MESSAGES_TEXT_COLUMNS = ("timestamp", "id", "entry_index", "role", "text")
_MESSAGE_KEYS = (
    "id",
    "provider",
    "cwd",
    "repository",
    "subagent_kind",
    "entry_index",
    "role",
    "timestamp",
    "text",
    "text_chars",
)

_MESSAGES_EPILOG = """Output contract:
Default format: json. jsonl emits the envelope on line 1 with "messages"
replaced by "records" (how many lines follow), then one message per line.
{keys}
{text}
One record per transcript entry with one of the --role roles, from every
session the filters keep, in order of time across all of them.
The window is on the message, not the session. --since, --until, --after,
--before and --around bound when each message was written, where every other
command goes by a session's last activity: a session that began before the
window or went on after it still gives what was said inside it. A message with
no time of its own ("timestamp" null) is placed by its session's last activity,
and a warning counts those.
"user" is who a transcript says spoke, not always a person: in a subagent it is
the agent that briefed it. "subagent_kind" says so on each record ("" is not a
subagent, null a provider that does not tell), and --no-subagents leaves them
out, for what a person typed.
"entry_index" is the entry's place in its session: `get ID --entries N` has the
conversation around it. "text" is the entry as get prints it, except that a Pi
skill expansion, a whole skill file nobody typed, is "/skill:NAME" and what was
typed after it. "text_chars" is its full length, clipped or not.
A message that several sessions hold is reported once, from the one that said
it first, and a warning counts the copies. A Claude conversation resumed into a
new file starts with a copy of the old one, and one prompt can be put to several
sessions at once (a workflow's agents, a Codex /review). A copy has the same
role, time and text; the same words typed twice are two messages. For any role
but user it counts as one only between the files of one resumed conversation,
since two sessions side by side can each be given the same reply at one time.
With --output, stdout is output_confirmation; text output prints only "wrote".
""".format(
    text=_text_column_contract(
        "messages",
        _MESSAGES_TEXT_COLUMNS,
        "Line breaks in the text become spaces; a missing time is '-'.",
    ),
    keys=_json_key_contract(
        (
            "envelope",
            (
                "roles",
                "no_commands",
                "clip",
                "filters",
                "messages",
                "skipped",
                "warnings",
            ),
        ),
        ("filters", _FILTER_KEYS),
        ("message", _MESSAGE_KEYS),
        ("skipped", ("id", "error")),
        ("output_confirmation", ("written", "records", "skipped", "warnings")),
        *_ERROR_GROUPS,
    ),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="session-browser",
        description="Browse and retrieve coding-agent sessions. "
        "Run with no arguments to launch the TUI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser(
        "list",
        help="discover sessions with metadata filters",
        epilog=_LIST_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_filter_args(p_list)
    p_list.add_argument(
        "--preview",
        choices=["ending"],
        help="include the latest user and assistant entries, in order, each capped "
        "at 600 characters with original length and an expansion command. "
        "Reuses the entry-count scan. JSON only; unreadable previews are null",
    )
    p_list.add_argument(
        "--sort",
        choices=["recent", "oldest"],
        default="recent",
        help="result order: last activity (default), or oldest-first "
        "(for targets buried under newer sessions); ignored with "
        "--around, whose order is nearest-first",
    )
    p_list.add_argument(
        "--format",
        choices=["json", "text", "jsonl"],
        default="json",
        help="output format (default: json); jsonl puts one session per "
        "line, so | head -N keeps N whole records",
    )
    p_list.set_defaults(handler=cmd_list)

    p_get = sub.add_parser(
        "get",
        help="retrieve complete session transcripts",
        epilog=_GET_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_get.add_argument(
        "session_id",
        nargs="+",
        help="one or more sessions: canonical provider:id, a "
        "raw id, or a unique prefix of either form (like "
        "git short hashes); several ids batch into one "
        'call (JSON wraps them as {"sessions": [...]})',
    )
    p_get.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="output format (default: text)",
    )
    p_get.add_argument(
        "--output",
        type=_output_path,
        help="write to this file instead of stdout (single session only); "
        "'-' means stdout, the same as omitting the flag",
    )
    p_get.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing output file",
    )
    window = p_get.add_mutually_exclusive_group()
    window.add_argument(
        "--entries",
        metavar="A:B",
        help="return only entries A:B (0-based, inclusive; "
        "open ends allowed: '40', '40:', ':40'); indices "
        "match the entry_index carried by search snippets and by "
        "get's own JSON entries, and search's first_match/last_match, "
        "and are always absolute, even with --role",
    )
    window.add_argument(
        "--head",
        type=int,
        metavar="N",
        help="return only the first N entries (with --role: the first N kept entries)",
    )
    window.add_argument(
        "--tail",
        type=int,
        metavar="N",
        help="return only the last N entries (how it ended; "
        "with --role: the last N kept entries, e.g. the "
        "last N user turns)",
    )
    window.add_argument(
        "--recent",
        nargs="?",
        const=8,
        type=int,
        metavar="N",
        help="last N user/assistant entries in conversation order (default 8), "
        "with a shared text budget (default 6000 chars). Includes progress "
        "messages; does not infer final replies. Cannot combine with --role or --clip",
    )
    p_get.add_argument(
        "--budget",
        type=int,
        metavar="N",
        help="with --recent: maximum total entry-text characters per session "
        "(default 6000; 0 disables). Headers, JSON syntax and omission receipts "
        "are additional. Short entries get space first; longer entries share the remainder",
    )
    window.add_argument(
        "--brief",
        nargs="?",
        const=_DEFAULT_BRIEF,
        metavar="N:M",
        help="what was asked for and how it ended, in one call: the "
        "first N user turns and the last M assistant turns "
        f"(default {_DEFAULT_BRIEF}). A slash command with no arguments "
        "(/clear, /effort) and a command's printed output are skipped and "
        "not counted; one with arguments (/goal ...) is kept, as the request. "
        "Both windows are stated in the output. Cannot be combined with "
        "--role, which it sets itself",
    )
    p_get.add_argument(
        "--role",
        action="append",
        metavar="ROLE[,ROLE]",
        help="keep only entries with these roles (repeatable "
        "or comma-separated): user, assistant, tool, "
        "system, or error (failed tool calls, and an "
        "OpenCode turn that ended in an error); kept "
        "entries carry their absolute indices, usable "
        "with --entries",
    )
    p_get.add_argument(
        "--clip",
        type=int,
        metavar="N",
        help="cap each entry's text at N chars with an "
        "omission marker — entry-count windows don't "
        "bound bytes, and one entry can embed a huge "
        "tool dump. Default: 4000 to stdout, 0 (off) "
        "with --output; 0 disables",
    )
    p_get.set_defaults(handler=cmd_get)

    p_search = sub.add_parser(
        "search",
        help="case-insensitive, markdown-insensitive literal "
        "search over complete transcripts and summaries",
        epilog=_SEARCH_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_search.add_argument(
        "query",
        nargs="+",
        help="literal phrase(s); multiple phrases are OR'd "
        "in a single scan (see --match-all)",
    )
    _add_filter_args(p_search)
    p_search.add_argument(
        "--mode",
        choices=["ids", "snippets", "full"],
        default="snippets",
        help="result detail (default: snippets)",
    )
    p_search.add_argument(
        "--match-all",
        action="store_true",
        help="with multiple phrases, keep only sessions that contain every phrase",
    )
    p_search.add_argument(
        "--role",
        action="append",
        metavar="ROLE[,ROLE]",
        help="count only matches in entries with these roles (repeatable or "
        "comma-separated): user, assistant, tool, system, or error. "
        "--role user,assistant keeps what the people and agents in a session "
        "said and drops text a tool merely printed back. Sessions with no such "
        "match are dropped before --limit",
    )
    p_search.add_argument(
        "--sort",
        choices=["recent", "matches", "oldest", "first-said"],
        default="recent",
        help="result order: last activity, newest first (default); "
        "match count; oldest, by that same last-activity time, not by "
        "when a session started (for targets buried under newer matches); "
        "or first-said, by first_said_at, earliest first -- for 'when was "
        "this first said', which last activity cannot answer for a session "
        "that ran on long after. Sessions that only quote it come last",
    )
    p_search.add_argument(
        "--context",
        type=int,
        default=200,
        help="snippet context characters (default 200)",
    )
    p_search.add_argument(
        "--max-snippets",
        type=int,
        metavar="N",
        help="cap snippets per result (default 20; 0 = "
        "unlimited); refused with --mode ids, which has none. Omitted "
        "snippets are counted in snippets_omitted, including a match already "
        "visible in a snippet from its entry and a passage repeated within one",
    )
    p_search.add_argument(
        "--format",
        choices=["json", "text", "jsonl"],
        default="json",
        help="output format (default: json); jsonl puts one result per "
        "line, so | head -N keeps N whole records",
    )
    p_search.add_argument(
        "--output-dir", help="write manifest.json (and full transcripts) here"
    )
    p_search.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing existing artifact files",
    )
    p_search.set_defaults(handler=cmd_search)

    p_stats = sub.add_parser(
        "stats",
        help="summarize sessions: provider breakdown, daily "
        "activity, top working directories",
        epilog=_STATS_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_filter_args(p_stats)
    p_stats.add_argument(
        "--days",
        type=int,
        default=30,
        help="activity window in days ending today (default 30)",
    )
    p_stats.add_argument(
        "--top",
        type=int,
        default=5,
        help="how many top projects and working directories to show (default 5)",
    )
    p_stats.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="output format (default: text)",
    )
    p_stats.set_defaults(handler=cmd_stats)

    p_calls = sub.add_parser(
        "calls",
        help="tool calls and what came back, by text in their input, by the "
        "shell command they ran (--command) or by session (--session)",
        epilog=_CALLS_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_calls.add_argument(
        "pattern",
        nargs="?",
        help="literal text to find in a call's input, case-insensitive (a "
        "file name, a flag, a phrase). Optional with --session, and with "
        "--command, where it keeps only the commands whose own text contains it",
    )
    p_calls.add_argument(
        "--command",
        dest="invocation",  # "command" already holds "calls"
        action=_Once,
        metavar="NAME",
        help="only shell commands that ran NAME, one record per command. The "
        "binary's basename must equal NAME, case included: frob finds "
        "~/bin/frob, not frobnicate and not a mention of frob. NAME may "
        "carry the words that must follow it: 'frob list', 'timeout 30'",
    )
    p_calls.add_argument(
        "--session",
        action="append",
        metavar="SESSION",
        help="only calls in this session, all of them unless PATTERN, "
        "--command or --tool says which; repeatable, same id forms as `get`: "
        "provider:id, raw id, or a unique prefix. A named session is read even "
        "when it is your own live one or the ignore file hides it; the other "
        "filters still apply",
    )
    _add_filter_args(p_calls)
    p_calls.add_argument(
        "--tool",
        action=_Once,
        help="only calls of this tool, case-insensitive (Bash, exec_command, "
        "shell, Read, ...)",
    )
    p_calls.add_argument(
        "--errors",
        action="store_true",
        help="only calls whose provider marked them failed",
    )
    p_calls.add_argument(
        "--count-by",
        action="store_true",
        help="count calls by the word after PATTERN in their input, or "
        "commands by the word after --command's NAME, instead of listing them "
        "-- for cue, the subcommand table",
    )
    p_calls.add_argument(
        "--clip",
        type=int,
        default=300,
        metavar="N",
        help="cap input and result at N characters each (default 300; 0 disables)",
    )
    p_calls.add_argument(
        "--sort",
        choices=["recent", "oldest"],
        default="recent",
        help="session order: last activity (default), or oldest first",
    )
    p_calls.add_argument(
        "--format",
        choices=["json", "text", "jsonl"],
        default="json",
        help="output format (default: json); text is two lines per call, so "
        "a few hundred fit in one read",
    )
    p_calls.set_defaults(handler=cmd_calls)

    p_messages = sub.add_parser(
        "messages",
        help="every message in a time window, across sessions: what was asked "
        "for, when and where",
        epilog=_MESSAGES_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_filter_args(p_messages, by_message=True)
    p_messages.add_argument(
        "--role",
        action="append",
        metavar="ROLE[,ROLE]",
        help="whose messages (repeatable or comma-separated): user (default), "
        "assistant, tool, system, or error (failed tool calls)",
    )
    p_messages.add_argument(
        "--no-commands",
        action="store_true",
        help="leave out slash commands with nothing typed after them (/clear, "
        "/effort) and what a command printed; one with arguments (/goal ...) is "
        "a request, and stays",
    )
    p_messages.add_argument(
        "--clip",
        type=int,
        metavar="N",
        help="cap each message's text at N chars with an omission marker. "
        "Default: 4000 to stdout, 0 (off) with --output; 0 disables",
    )
    p_messages.add_argument(
        "--sort",
        choices=["recent", "oldest"],
        default="recent",
        help="by message time: newest first (default), so that --limit N is the "
        "latest N, or oldest first. --around does not change it",
    )
    p_messages.add_argument(
        "--format",
        choices=["json", "text", "jsonl"],
        default="json",
        help="output format (default: json); jsonl and text are one message per line",
    )
    p_messages.add_argument(
        "--output",
        type=_output_path,
        help="write to this file instead of stdout; '-' means stdout, the same "
        "as omitting the flag",
    )
    p_messages.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing output file",
    )
    p_messages.set_defaults(handler=cmd_messages)

    return parser


class _Once(argparse.Action):
    """Store a single-valued option, refusing a second occurrence of it.

    argparse keeps the last of a repeated option and says nothing, so
    ``--until 2026-10-01 ... --until -1d`` -- the shape an edited command line
    takes -- answered for a window nobody asked for, and nothing in the output
    showed which bound had won. A filter given twice is a mistake to report,
    not a choice to make on the caller's behalf. Repeatable flags
    (--exclude-cwd, --role) keep ``append``.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        seen = namespace.__dict__.setdefault("_once_seen", set())
        if self.dest in seen:
            raise argparse.ArgumentError(
                self, "given more than once; it takes a single value"
            )
        seen.add(self.dest)
        setattr(namespace, self.dest, values)


# --ending's shorthand for everything but a finished turn.
_UNFINISHED = ("unanswered", "mid-action", "interrupted")


def _ending_states(value: str) -> frozenset[str]:
    """--ending's value: endings by name, "unfinished" for the other three."""
    states: set[str] = set()
    for part in value.lower().split(","):
        name = part.strip()
        if name == "unfinished":
            states.update(_UNFINISHED)
        elif name in ENDINGS:
            states.add(name)
        else:
            raise argparse.ArgumentTypeError(
                f"invalid ending {name!r} (choose from "
                f"{', '.join(ENDINGS)}, unfinished)"
            )
    return frozenset(states)


# What the window flags and --limit mean to `messages`, which bounds the time
# of each message where every other command bounds a session's last activity,
# and counts messages.
_MESSAGE_FILTER_HELP = {
    "since": "only messages written at or after this: ISO 8601, today, "
    "yesterday, or relative like -30m/-2h/-1d/-1w; a date-only value means from "
    "the start of that day in UTC, as times are printed (today and yesterday: "
    "local midnight)",
    "until": "only messages written at or before this; same forms as --since. A "
    "date-only value includes that whole day. A session that went on after it "
    "still gives what was said before it",
    "after": "only messages written at or after this session's last activity, its "
    "own left out. Same id forms as `get`, and found whatever the other filters "
    "are. SESSION:ENTRY (claude:abc123:120, an entry_index from get or search) "
    "starts when that entry was written instead, and then the session's own "
    "later messages are in. With --since or --until as well, the tighter bound "
    "wins; not combinable with --around",
    "before": "only messages written no later than this session's last activity, "
    "its own left out; or, for SESSION:ENTRY, than that entry, the session's own "
    "earlier messages in. With --after, the span between the two",
    "around": "only messages written within --window of this session's last "
    "activity, on either side, its own left out (same id forms as `get`); not "
    "combinable with --since/--until or --after/--before",
    "limit": "maximum number of messages, the first N in --sort order; omit it "
    "and every one is returned, unbounded. When it does truncate, a warning "
    "says how many of how many were kept",
}


def _add_filter_args(p: argparse.ArgumentParser, *, by_message: bool = False) -> None:
    own = _MESSAGE_FILTER_HELP if by_message else {}
    # Validated rather than filtered with. An unknown value used to filter
    # every session out and exit 0, so `--provider claude-code` -- the
    # product's actual name, and a natural guess -- reported that there were
    # no Claude Code sessions at all. Rejecting it names the three valid
    # values instead, which is what the CLI's other enum flags already do.
    # ``type`` runs before the choices check, so CLAUDE still works.
    p.add_argument(
        "--provider",
        action=_Once,
        type=str.lower,
        choices=sorted(ALL_SCANNERS),
        help="provider to scan (case-insensitive)",
    )
    p.add_argument(
        "--repo",
        action=_Once,
        help="case-insensitive substring of the inferred project name, not "
        "a git remote URL. OpenCode records a project root. Codex and Grok "
        "use the final segment of their recorded git origin when present, "
        "then fall back to the session directory name. Claude and Pi expose "
        "neither "
        "a project root nor origin, so theirs is the directory's name -- "
        "except under a worktrees directory in a known layout "
        "(.../worktrees/<project>/<checkout>, <repo>/.claude/worktrees/"
        "<checkout>, ~/.codex/worktrees/<id>/<project>), which is named for "
        "its project. A worktree elsewhere, and a Codex session without "
        "origin metadata, keeps the checkout directory's name; read cwd off "
        "hits when that uncertainty matters",
    )
    p.add_argument(
        "--cwd",
        action=_Once,
        help="case-insensitive substring of working directory",
    )
    p.add_argument(
        "--exclude-cwd",
        metavar="SUBSTR",
        action="append",
        help="drop sessions whose working directory contains this "
        "case-insensitive substring; repeatable (a session is "
        "dropped if any pattern matches), composes with --cwd/"
        "--here, and is applied before --limit so excluded "
        "sessions do not consume the result budget",
    )
    p.add_argument(
        "--here",
        action="store_true",
        help="scope to the current working directory (exact "
        "path-prefix); excludes sessions with no recorded cwd",
    )
    p.add_argument(
        "--touches",
        action=_Once,
        metavar="PATH",
        help="keep sessions that worked in PATH, a directory or a file, "
        "wherever they started, which --cwd and --repo cannot see. Counts: "
        "starting there, or a tool call that names PATH or something in it as "
        "a path argument (file_path, workdir, ...), as a word of a shell "
        "command (an argument, cd, --flag=PATH, a redirect; not inside a "
        "quoted sentence or a heredoc) or as a file a patch changes. What a "
        "message, a subagent's prompt, a file's content or any output says "
        "does not, nor does a path that a variable, a loop or a brace list "
        "puts together. "
        "Whole names only, case-insensitive: /a/proj is not /a/proj-old. A "
        "relative path in a call is read from the call's own workdir, or the "
        "directory the session started in, and from where a cd, pushd or git "
        "-C of the same call goes; a cd made in an earlier call is not "
        "followed. PATH may be "
        "relative to the current directory or go through a symlink, whose "
        "target counts as well, and need not exist any more. It "
        "reads tool calls, so it is the slowest filter and runs after the "
        "others",
    )
    p.add_argument(
        "--since",
        action=_Once,
        help=own.get("since")
        or "lower bound on last activity (newest message, not "
        "file mtime): ISO 8601, today, yesterday, or relative like "
        "-30m/-2h/-1d/-1w; a date-only value means from the "
        "start of that day in UTC, as times are printed (today and yesterday: "
        "local midnight). For what "
        "came after a session you already have, --after takes the session",
    )
    p.add_argument(
        "--until",
        action=_Once,
        help=own.get("until")
        or "upper bound on last activity (newest message, not "
        "file mtime): ISO 8601, today, yesterday, or relative like "
        "-30m/-2h/-1d/-1w; a date-only value includes that "
        "whole day",
    )
    p.add_argument(
        "--after",
        action=_Once,
        metavar="SESSION[:ENTRY]",
        help=own.get("after")
        or "keep sessions whose last activity is at or after this "
        "session's, itself left out: whatever came later, on the same day "
        "too, which a date typed into --since can miss. Same id forms as "
        "`get`, and found whatever the other filters are. SESSION:ENTRY "
        "(claude:abc123:120, an entry_index from get or search) starts when "
        "that entry was written instead; the session itself then stays if it "
        "went on, and search and calls report from it only what comes after "
        "that entry. With --since or --until as well, the tighter bound "
        "wins; not combinable with --around",
    )
    p.add_argument(
        "--before",
        action=_Once,
        metavar="SESSION[:ENTRY]",
        help=own.get("before")
        or "keep sessions whose last activity is no later than this "
        "session's, or than the moment its ENTRY was written; itself left out "
        "either way. With --after, the span between the two",
    )
    p.add_argument(
        "--around",
        action=_Once,
        metavar="SESSION",
        help=own.get("around")
        or "temporal anchor: keep sessions whose last activity "
        "falls within --window of this session's (same id "
        "forms as `get`: provider:id, raw id, or a unique "
        "prefix); the anchor itself is excluded, results "
        'sort nearest-first and carry a signed "offset" '
        "from the anchor; not combinable with --since/--until or "
        "--after/--before",
    )
    p.add_argument(
        "--window",
        action=_Once,
        metavar="DUR",
        help="half-width of the --around window on each side: "
        "30m/2h/1d/1w (default 1d)",
    )
    p.add_argument(
        "--include-current",
        action="store_true",
        help="include the caller's own live session(s) in results; "
        "by default they are auto-excluded (detected from the "
        "agent's session-id env var, e.g. CLAUDE_CODE_SESSION_ID)",
    )
    p.add_argument(
        "--no-ignore",
        action="store_true",
        help="include sessions the user's ignore file hides "
        "(~/.config/session-browser/ignore: gitignore patterns matched "
        "against the working directory, for noise such as loop runs). "
        "Silent otherwise, as ripgrep is; a filter that leaves nothing "
        "while ignored sessions would have matched says so",
    )
    p.add_argument(
        "--model",
        action=_Once,
        metavar="SUBSTR",
        help="case-insensitive substring of the session's model, as that "
        "tool's own --model flag spells it (gpt-6.1-sol, "
        "opencode-go/deepseek-v4.1-flash, grok-4.7). Recorded for Codex, "
        "Grok, Pi and OpenCode 2.x; Claude and OpenCode 1.x sessions carry "
        "model null and never match",
    )
    p.add_argument(
        "--no-subagents",
        action="store_true",
        help="drop sessions known to be subagents (subagent_kind set), to "
        "count or search only the sessions a person started. Kept: sessions "
        "from a provider that exposes no link (subagent_kind null), since "
        "they are not known to be subagents. Applied before --limit",
    )
    p.add_argument(
        "--ending",
        action=_Once,
        type=_ending_states,
        metavar="STATE[,STATE...]",
        help="keep sessions whose last turn ended this way: completed, "
        "unanswered, mid-action, interrupted, or unfinished for the last "
        "three together (what was left half-done); comma-separated. A session "
        "whose ending cannot be read (null) never matches. Applied before "
        "--limit",
    )
    p.add_argument(
        "--limit",
        action=_Once,
        type=int,
        help=own.get("limit")
        or "maximum number of results; omit it and every match is "
        "returned, unbounded. When it does truncate, a warning reports how "
        "many were dropped and their date range; for calls, which limits the "
        "calls, commands or words it prints, only how many",
    )


def _print_error(exc: CliError, fmt: str) -> None:
    if fmt == "json":
        payload: dict = {"error": {"code": exc.code, "message": str(exc)}}
        if exc.details:
            payload["error"]["details"] = exc.details
        print(json.dumps(payload), file=sys.stderr)
    else:
        print(f"error: {exc}", file=sys.stderr)


# Relative bounds like "-30m" / "-2h" / "-1d" / "-1w" resolve against "now",
# so an agent can say "before this task started" without computing a timestamp.
_RELATIVE_RE = re.compile(r"^-(\d+)([smhdw])$")
_REL_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}


def _relative_delta(value: str) -> timedelta | None:
    """Return the timedelta for a relative bound like '-30m', else None."""
    m = _RELATIVE_RE.match(value)
    if not m:
        return None
    return timedelta(**{_REL_UNITS[m.group(2)]: int(m.group(1))})


# "today" and "yesterday" are the commonest date anyone asks about, and an
# agent asked to look at today's sessions otherwise has to work out the date
# and spell it. Local days, because that is the day the person means.
_NAMED_DAYS = {"today": 0, "yesterday": 1}


def _named_day(value: str) -> date | None:
    back = _NAMED_DAYS.get(value.strip().lower())
    today = datetime.now(UTC).astimezone().date()  # the local date
    return None if back is None else today - timedelta(days=back)


def _local_midnight(day: date) -> datetime:
    """The instant *day* begins here, with that day's own UTC offset: a
    naive midnight given to astimezone() is read as local time, DST and all,
    where subtracting a day from an aware time keeps the wrong offset."""
    return datetime.combine(day, time()).astimezone()


def _parse_date(value: str, flag: str) -> datetime:
    try:
        delta = _relative_delta(value)
        if delta is not None:
            return datetime.now(UTC) - delta
    except OverflowError:
        raise CliError(
            f"invalid {flag} date: {value!r} (further back than dates go)",
            code="invalid_date",
        ) from None
    day = _named_day(value)
    if day is not None:
        return _local_midnight(day)
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        raise CliError(
            f"invalid {flag} date: {value!r} (expected ISO 8601, today, "
            f"yesterday, or relative like -30m/-2h/-1d)",
            code="invalid_date",
        ) from None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _session_time(s: Session) -> datetime | None:
    raw = s.updated_at or s.created_at
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


_DEFAULT_WINDOW = "1d"


def _parse_window(value: str | None) -> timedelta:
    raw = (value or _DEFAULT_WINDOW).strip()
    delta = _relative_delta(raw if raw.startswith("-") else f"-{raw}")
    if delta is None:
        raise CliError(
            f"invalid --window: {value!r} (expected a duration like 30m/2h/1d/1w)",
            code="invalid_window",
        )
    return delta


@dataclass(frozen=True)
class _Anchor:
    """What --after or --before was given, and the instant it stands for."""

    session: Session
    time: datetime
    # For SESSION:ENTRY, the entry's index and whether any entry follows it.
    entry: int | None = None
    goes_on: bool = False
    # The entries on the far side of the window from it, itself included,
    # for `messages`: what was said there is no answer in another file either.
    beyond: tuple[TranscriptEntry, ...] = ()


@dataclass(frozen=True)
class _Bounds:
    """The window the date and anchor flags ask for, resolved to instants.

    ``holds`` answers for one time whatever that time belongs to: a session's
    last activity here, a single entry's just as well."""

    lower: datetime | None = None
    upper: datetime | None = None
    upper_exclusive: bool = False
    # Sessions a flag names as its anchor and which are not their own answer.
    leave_out: tuple[Session, ...] = ()
    # --around's anchor time, which its order and its offsets measure from.
    around: datetime | None = None
    # --after SESSION:ENTRY's anchor, when that session went on after the
    # entry: it is part of the answer, from the next entry on.
    after_entry: _Anchor | None = None
    # `messages` puts the window on each message instead of on a session's
    # last activity. --before SESSION:ENTRY's session is then part of the
    # answer too, up to that entry, and is here rather than in leave_out.
    by_message: bool = False
    before_entry: _Anchor | None = None

    def holds(self, ts: datetime) -> bool:
        if self.lower is not None and ts < self.lower:
            return False
        if self.upper is None:
            return True
        return ts < self.upper if self.upper_exclusive else ts <= self.upper

    def holds_message(self, s: Session, index: int, ts: datetime | None) -> bool:
        """Whether entry *index* of *s*, written at *ts*, is in the window.

        In a session an anchor names an entry of, that entry's place says
        which side of it another is on, and not the two times: one record's
        entries share a time, and an entry can be stamped before the one it
        follows."""
        after, before = self.after_entry, self.before_entry
        if after is not None and s is after.session:
            if index <= after.entry:
                return False
            ts = max(ts or after.time, after.time)
        if before is not None and s is before.session:
            if index >= before.entry:
                return False
            ts = min(ts or before.time, before.time)
        if ts is None:
            return self.lower is None and self.upper is None
        return self.holds(ts)

    def may_hold_a_message(self, s: Session) -> bool:
        """False only when nothing in *s* can be in the window, so that its
        transcript need not be read.

        Last activity is the last thing said, which rules out what a person
        or an agent wrote. The harness writes on after it -- a recap up to 77
        minutes later, a tool's output -- in 64 of 332,000 entries here
        (2026-12-22), but never after the file was last written."""
        if any(a and s is a.session for a in (self.after_entry, self.before_entry)):
            return True
        start, end = _parse_ts(s.created_at), _session_time(s)
        # The start to the second, which is all Grok gives an entry's time.
        if self.upper and start and start.replace(microsecond=0) > self.upper:
            return False
        if self.lower is None or end is None or end >= self.lower:
            return True
        if s.provider == "opencode":  # one file for all, written all the time
            return False
        try:
            return os.stat(s.content_path).st_mtime >= self.lower.timestamp()
        except OSError:
            return False


def _resolve_bounds(
    sessions: list[Session],
    args,
    warnings: list[str] | None = None,
    *,
    by_message: bool = False,
) -> _Bounds:
    """Turn the date and anchor flags into one window.

    An anchor is looked up in the *unfiltered* session list, so it resolves
    even when other filters would drop it (the caller's own live session is
    the expected anchor: "what else was I doing around this?")."""
    around = getattr(args, "around", None)
    after = getattr(args, "after", None)
    before = getattr(args, "before", None)
    for flag, ident in (
        ("--around", around),
        ("--after", after),
        ("--before", before),
    ):
        # What --after "$ID" becomes when the lookup before it found nothing.
        # Read as no flag at all, the whole history answers as what came after.
        if ident is not None and not ident.strip():
            raise CliError(
                f"{flag} needs a session id; it was given an empty value",
                code="invalid_filter",
            )
    if around:
        for clash, given in (
            ("--since/--until", args.since or args.until),
            ("--after/--before", after or before),
        ):
            if given:
                raise CliError(
                    f"--around cannot be combined with {clash} "
                    "(it derives both bounds from the anchor; adjust "
                    "--window instead)",
                    code="invalid_filter",
                )
        anchor = resolve_session(sessions, around)
        ts = _anchor_time(anchor, "--around")
        window = getattr(args, "window", None)
        try:
            half = _parse_window(window)
            lower, upper = ts - half, ts + half
        except OverflowError:
            raise CliError(
                f"--window {window or _DEFAULT_WINDOW} around {ts.isoformat()} "
                "goes past the first or the last date there is",
                code="invalid_window",
            ) from None
        return _Bounds(
            lower, upper, leave_out=(anchor,), around=ts, by_message=by_message
        )
    if getattr(args, "window", None):
        raise CliError("--window requires --around", code="invalid_filter")
    # Each bound with the flag that set it, so that a window nothing can be
    # inside is reported in the words it was asked for in.
    lows: list[tuple[datetime, str]] = []
    highs: list[tuple[datetime, bool, str]] = []
    leave_out: list[Session] = []
    after_entry = before_entry = None
    if args.since:
        lows.append((_parse_date(args.since, "--since"), f"--since {args.since}"))
    if after:
        anchor = _bound_anchor(sessions, after, "--after", "--since")
        lows.append((anchor.time, f"--after {after}"))
        if anchor.goes_on or (by_message and anchor.entry is not None):
            after_entry = anchor
        else:
            leave_out.append(anchor.session)
    if args.until:
        ts, exclusive = _until_bound(args.until)
        highs.append((ts, not exclusive, f"--until {args.until}"))
    if before:
        anchor = _bound_anchor(sessions, before, "--before", "--until")
        highs.append((anchor.time, True, f"--before {before}"))
        if by_message and anchor.entry is not None:
            before_entry = anchor
        else:
            leave_out.append(anchor.session)
    # The tighter of each. At one instant the exclusive upper bound is the
    # tighter, and its False sorts first.
    lower, low_flag = max(lows, key=lambda b: b[0], default=(None, ""))
    upper, inclusive, high_flag = min(
        highs, key=lambda b: b[:2], default=(None, True, "")
    )
    bounds = _Bounds(
        lower,
        upper,
        not inclusive,
        tuple(leave_out),
        after_entry=after_entry,
        by_message=by_message,
        before_entry=before_entry,
    )
    if lower is not None and not bounds.holds(lower) and warnings is not None:
        # Anchors taken in the wrong order are the likely way here, and an
        # empty list would read as "nothing happened in between".
        warnings.append(
            f"no session can match: {low_flag} starts the window at "
            f"{lower.isoformat()} and {high_flag} ends it at {upper.isoformat()}"
        )
    return bounds


# --after/--before's SESSION:ENTRY. Nine digits, so that int() cannot refuse one.
_ENTRY_ANCHOR_RE = re.compile(r"(.+):([0-9]{1,9})")


def _bound_anchor(
    sessions: list[Session], ident: str, flag: str, date_flag: str
) -> _Anchor:
    """What --after or --before names: a session, or an entry of one.

    An id that resolves whole always wins, and digits after a provider's name
    are an id prefix: claude:7645 is a session, never entry 7645 of one
    called "claude". git log's flags of the same names take a date, so a
    date here is answered with the flag that does."""
    name, entry = ident, None
    m = _ENTRY_ANCHOR_RE.fullmatch(ident)
    if m and m[1].lower() not in ALL_SCANNERS and not _id_matches(sessions, ident):
        name, entry = m[1], int(m[2])
    try:
        found = resolve_session(sessions, name)
    except CliError as exc:
        if exc.code == "unknown_session" and _reads_as_date(ident):
            raise CliError(
                f"{flag} takes a session, not a date: use {date_flag} {ident}",
                code="invalid_filter",
            ) from None
        raise
    if entry is None:
        return _Anchor(found, _anchor_time(found, flag))
    return _entry_anchor(found, entry, flag)


def _entry_anchor(session: Session, entry: int, flag: str) -> _Anchor:
    """The moment *session*'s entry was written, which only its transcript
    can say; from the entry cache when it is there."""
    name = canonical_id(session)
    try:
        entries = load_transcript(session).entries
    except (TranscriptUnreadable, OSError) as exc:
        raise CliError(
            f"could not read session {name}: {exc}", code="unreadable_session"
        ) from exc
    total = len(entries)
    if entry >= total:
        span = f" (indices 0..{total - 1})" if total else ""
        raise CliError(
            f"{flag} names entry {entry} of {name}, which has {total} entries{span}",
            code="invalid_range",
            details={"total_entries": total},
        )
    ts = _parse_ts(entries[entry].timestamp)
    if ts is None:
        raise CliError(
            f"entry {entry} of {name} has no recorded time to anchor {flag} on; "
            f"{flag} {name} goes by the session's last activity instead",
            code="invalid_filter",
        )
    beyond = entries[: entry + 1] if flag == "--after" else entries[entry:]
    return _Anchor(session, ts, entry, entry + 1 < total, tuple(beyond))


def _reads_as_date(value: str) -> bool:
    try:
        _parse_date(value, "")
    except CliError:
        return False
    return True


def _until_bound(value: str) -> tuple[datetime, bool]:
    """--until as (bound, whether it is exclusive).

    Date-only ("2026-06-10") includes the whole day, so it is everything
    before the next one starts; relative bounds ("-30m") are precise
    instants, so they must not get the +1 day bump."""
    until = _parse_date(value, "--until")
    named = _named_day(value)
    if named is not None:
        # The whole of that day, to the next local midnight.
        return _local_midnight(named + timedelta(days=1)), True
    try:
        # Not "has no T in it": 2026-06-10 09:30 is a moment as well.
        date.fromisoformat(value)
        return until + timedelta(days=1), True
    except ValueError:
        return until, False
    except OverflowError:
        return until, False  # 9999-12-31, which people write for "no end"


def _anchor_time(anchor: Session, flag: str) -> datetime:
    ts = _session_time(anchor)
    if ts is None:
        raise CliError(
            f"session {canonical_id(anchor)} has no parseable "
            f"timestamp to anchor {flag} on",
            code="invalid_filter",
        )
    return ts


# Agents export their own session id into the environment of processes they
# spawn, so session-browser reads it from its *own* inherited environment — the
# agent never has to identify or pass anything. The map is additive: drop in a
# new {provider: env var} entry as other agents are confirmed. Empty for an
# agent that exports nothing, in which case nothing is excluded (safe no-op).
_CURRENT_SESSION_ENV = {
    "claude": "CLAUDE_CODE_SESSION_ID",
    "codex": "CODEX_THREAD_ID",
    "pi": "PI_SESSION_ID",
    # OpenCode 2.3 exports the session_v2 id (ses_...) to the commands it
    # runs, which is the id discovery assigns. Checked 2026-11-14.
    "opencode": "OPENCODE_SESSION_ID",
    # Grok names GROK_SESSION_ID among the variables it gives its hooks;
    # unconfirmed for the commands its agent runs, and harmless if absent.
    "grok": "GROK_SESSION_ID",
}


def _current_session_ids() -> set[str]:
    """Canonical ids (provider:id) of the caller's own live session(s).

    Env vars accumulate down the spawn chain — a Claude session that launches
    Codex carries both CLAUDE_CODE_SESSION_ID and CODEX_THREAD_ID — so this set
    naturally covers the whole live parent/child chain, not just the innermost
    caller. The values match the ids `discovery` assigns (Claude file stem,
    Codex session_meta id, Pi session-header id, OpenCode session id), so
    canonical-id equality is exact."""
    ids: set[str] = set()
    for provider, var in _CURRENT_SESSION_ENV.items():
        val = os.environ.get(var, "").strip()
        if val:
            ids.add(f"{provider}:{val}")
    return ids


def apply_filters(
    sessions: list[Session],
    args,
    *,
    bounds: _Bounds | None = None,
    apply_limit: bool = True,
    warnings: list[str] | None = None,
) -> list[Session]:
    """Metadata filters + recency sort. `search` defers the limit until after
    matching so --limit bounds results, not the candidate set. *bounds* is
    for a caller that has resolved them already, to use them itself. When
    *warnings* is provided, advisory notes (e.g. sessions --here dropped for
    missing cwd) are appended to it."""
    out = sessions
    ignored = False
    if not getattr(args, "no_ignore", False):
        try:
            rules = load_ignore()
        except ConfigError as exc:
            raise CliError(str(exc), code="invalid_config") from exc
        if rules is not None:
            before = len(out)
            out = [s for s in out if not rules.ignores(s.cwd)]
            ignored = len(out) != before
    if args.provider:
        p = args.provider.lower()
        out = [s for s in out if s.provider.lower() == p]
    if getattr(args, "model", None):
        q = args.model.lower()
        unknown = sum(1 for s in out if s.model is None)
        out = [s for s in out if q in (s.model or "").lower()]
        # Same reasoning as --repo's blank count: "no session ran on that
        # model" and "no session says which model it ran on" must not read
        # alike, and for Claude and OpenCode 1.x it is always the second.
        if not out and unknown and warnings is not None:
            warnings.append(
                f"--model matched nothing, and {unknown} session(s) record no "
                f"model where discovery reads (Claude and OpenCode 1.x never do); "
                f"a content search for the model name can still reach them"
            )
    if getattr(args, "no_subagents", False):
        # Opt-in only. Subagents are real work -- a median 49% of a child's
        # vocabulary is absent from its parent -- so nothing hides them by
        # default; this is for counting what people started. Early, so a
        # search never parses a session it was told to leave out.
        out = [s for s in out if not s.subagent_kind]
    if args.repo:
        q = args.repo.lower()
        candidates = out
        blank = sum(1 for s in out if not (s.repository or "").strip())
        out = [s for s in out if q in (s.repository or "").lower()]
        # An empty result and an empty *field* are indistinguishable to the
        # caller, and this flag spent its whole life returning the first while
        # meaning the second. Report the blanks whenever the filter comes up
        # empty, so "no sessions in that repo" cannot be read off a filter
        # that had nothing to match against.
        if not out and blank and warnings is not None:
            warnings.append(
                f"--repo matched nothing, and {blank} session(s) have no "
                f"recorded project name — a session run outside any project "
                f"directory has none. Those can only be reached by --cwd "
                f"<path fragment>, a content search, or --provider."
            )
        if not out and warnings is not None:
            _append_near_miss_warning(
                warnings,
                flag="--repo",
                query=args.repo,
                values=[s.repository for s in candidates if s.repository],
            )
    if args.cwd:
        q = paths.searchable(args.cwd)
        candidates = out
        blank = sum(1 for s in out if not (s.cwd or "").strip())
        out = [s for s in out if q in paths.searchable(s.cwd or "")]
        if not out and blank and warnings is not None:
            warnings.append(
                f"--cwd matched nothing, and {blank} session(s) have no "
                f"recorded working directory. Those can only be reached by "
                f"a content search or --provider."
            )
        if not out and warnings is not None:
            _append_near_miss_warning(
                warnings,
                flag="--cwd",
                query=args.cwd,
                values=[s.cwd for s in candidates if s.cwd],
                path_components=True,
            )
    if bounds is None:
        bounds = _resolve_bounds(sessions, args, warnings)
    for anchor in bounds.leave_out:
        out = [s for s in out if s is not anchor]
    if bounds.by_message:
        out = [s for s in out if bounds.may_hold_a_message(s)]
    elif bounds.lower is not None or bounds.upper is not None:
        kept = []
        missing_time = 0
        anchor = bounds.after_entry
        anchored = anchor.session if anchor is not None else None
        for s in out:
            ts = _session_time(s)
            if s is anchored:
                # It went on after the entry, whatever its last activity says.
                # That is the last message discovery reads, and a transcript
                # can end in tool results or a recap written after it: 57 of
                # 3,193 sessions had such an entry (2026-12-22).
                ts = max(ts or anchor.time, anchor.time)
            if ts is None:
                missing_time += 1  # date filters need a parseable time
            elif bounds.holds(ts):
                kept.append(s)
        out = kept
        if missing_time and warnings is not None:
            warnings.append(
                f"date filters excluded {missing_time} session(s) with no "
                f"parseable last-activity timestamp; they cannot be placed "
                f"inside or outside the requested window"
            )
    if getattr(args, "here", False):
        here = paths.under(os.getcwd())
        missing = sum(1 for s in out if not (s.cwd or "").strip())
        out = [s for s in out if s.cwd and here(s.cwd)]
        if missing and warnings is not None:
            warnings.append(
                f"--here excluded {missing} session(s) with no recorded cwd; "
                f"they can't be project-scoped. "
                f"To reach them, drop --here and use --cwd <name>, a content "
                f"search, or --provider."
            )
    if not getattr(args, "include_current", False):
        current = _current_session_ids()
        if current:
            # A live Claude session's subagents are live too, and a subagent
            # running session-browser inherits its root's id, so it would
            # otherwise find its own brief.
            def live(s: Session) -> bool:
                if canonical_id(s) in current:
                    return True
                root = claude_root_session(s)
                return root is not None and f"claude:{root}" in current

            kept, dropped = [], []
            for s in out:
                (dropped if live(s) else kept).append(s)
            if dropped:
                out = kept
                if warnings is not None:
                    roots = sorted(
                        canonical_id(s) for s in dropped if canonical_id(s) in current
                    )
                    children = len(dropped) - len(roots)
                    ids = ", ".join(roots)
                    if children:
                        ids += " and " if ids else ""
                        ids += f"{children} subagent(s) of it"
                    warnings.append(
                        f"excluded your own live session(s): {ids} "
                        f"(pass --include-current to keep them)"
                    )
    # Last of the filters, and deliberately so. Membership is unaffected by
    # position — these all AND together — but the reported count is not: run
    # before --since/--here and it counts sessions the caller was never going
    # to see, so `removed 27` lands on a listing that only lost 25. A warning
    # that overstates is the same defect class as one that stays silent.
    #
    # Kept as its own guarded block rather than folded into the --cwd
    # comprehension above: that one runs on every list/search/stats call, and
    # an `and not ...` clause there would charge every caller per-session for
    # a flag almost none of them pass. Unused, this costs one falsy check per
    # invocation; used, it runs over the smallest candidate set there is.
    # Still well ahead of --limit, which is the ordering the feature exists for.
    if excluded := _exclude_patterns(args):
        before = len(out)
        kept = []
        for s in out:
            # Lower once per session, not once per pattern. Measured 1.21x on
            # a 1500-session corpus with 3 patterns; `any(p in (s.cwd or
            # "").lower() ...)` re-lowers for every pattern. No loop opcode
            # probe covers apply_filters, so nothing but this comment and the
            # tests defend it.
            c = paths.searchable(s.cwd or "")
            if not any(p in c for p in excluded):
                kept.append(s)
        out = kept
        # A session with no recorded cwd has nothing to match against, so a
        # non-empty pattern never excludes it. --here is what drops those.
        if (dropped := before - len(out)) and warnings is not None:
            warnings.append(
                f"--exclude-cwd removed {dropped} session(s) matching "
                f"{', '.join(excluded)}"
            )
    if endings := getattr(args, "ending", None):
        # After every other filter, so only the sessions still in the running
        # are asked for an ending discovery could not read.
        fill_endings(out)
        unknown = sum(1 for s in out if s.ending is None)
        out = [s for s in out if s.ending in endings]
        if not out and unknown and warnings is not None:
            warnings.append(
                f"--ending matched nothing, and {unknown} session(s) have no "
                f"readable ending (a busy OpenCode session has none yet, and a "
                f"transcript with no conversation has none)"
            )
    if (touches := getattr(args, "touches", None)) is not None:
        # Last of all: it is the one filter that reads what sessions did.
        out = _keep_touching(out, touches, sessions, warnings)
    if not out and ignored and warnings is not None:
        # ripgrep's "No files were searched, which means ripgrep probably
        # applied a filter you didn't expect", made exact. Only an empty
        # result speaks: a count on every call invites an agent to go and
        # check the ignored sessions each time, and a user who wrote the
        # file already knows. Re-running the filters without the ignore file
        # costs nothing on the path that matters, which is the non-empty one.
        hidden = apply_filters(
            sessions,
            argparse.Namespace(**{**vars(args), "no_ignore": True}),
            bounds=bounds,
            apply_limit=False,
        )
        if hidden:
            warnings.append(
                f"no sessions matched, but {len(hidden)} that would have are "
                f"hidden by the ignore file; pass --no-ignore to include them"
            )
    out = sorted(
        sorted(out, key=lambda s: s.id), key=lambda s: s.sort_key, reverse=True
    )
    if bounds.around is not None:
        # Nearest-first is the order --around asks about; the stable sort
        # keeps equal distances in recency order.
        anchor_ts = bounds.around
        out.sort(key=lambda s: abs((_session_time(s) or anchor_ts) - anchor_ts))
    if apply_limit and args.limit is not None:
        out = _limited(out, args.limit)
    return out


def _keep_touching(
    candidates: list[Session],
    path: str,
    discovered: list[Session],
    warnings: list[str] | None,
) -> list[Session]:
    """--touches: the *candidates* that worked in *path*."""
    if not path.strip():
        # What --touches "$DIR" becomes when DIR is unset; read as a relative
        # path, it would be the current directory.
        raise CliError(
            "--touches needs a path; it was given an empty value",
            code="invalid_filter",
        )
    # Here and not at the top, as in _commands_run: only this flag needs it.
    from .touches import PathFilter

    wanted = PathFilter(path)
    kept, unread = wanted.split(candidates)
    if warnings is None:
        return kept
    if unread:
        warnings.append(
            f"--touches left out {len(unread)} session(s) whose tool calls "
            f"could not be read: {_id_sample([canonical_id(s) for s in unread])}"
        )
    if candidates and not kept:
        gone = "" if os.path.lexists(wanted.path) else "; nothing is there now"
        warnings.append(
            f"--touches matched nothing: of the {len(candidates)} session(s) the "
            f"other filters left, none started in {wanted.path} or named it in "
            f"a tool call{gone}"
        )
        if not any(wanted.holds(s.cwd) for s in discovered):
            # Shortest first, so that a name is suggested by the directory
            # that bears it and not by one below.
            _append_near_miss_warning(
                warnings,
                flag="--touches",
                query=os.path.basename(wanted.path),
                values=sorted((s.cwd for s in discovered if s.cwd), key=len),
                path_components=True,
            )
    return kept


def _append_near_miss_warning(
    warnings: list[str],
    *,
    flag: str,
    query: str,
    values: list[str],
    path_components: bool = False,
) -> None:
    """Suggest close recorded values after a free-text filter matches nothing.

    The filters remain literal substrings and are never broadened silently.
    For cwd values, compare against path components as well as full paths so
    ``coffe_run`` can suggest ``/work/coffee_run`` instead of being judged
    dissimilar merely because of its parent directories.
    """
    by_key: dict[str, str] = {}
    for value in values:
        key = value.lower()
        by_key.setdefault(key, value)
        if path_components:
            whole = Path(value)
            for component in whole.parts:
                if component != whole.anchor:
                    by_key.setdefault(component.lower(), value)
    close = difflib.get_close_matches(query.lower(), by_key, n=3, cutoff=0.8)
    suggestions = list(dict.fromkeys(by_key[key] for key in close))
    if suggestions:
        rendered = ", ".join(repr(value) for value in suggestions)
        warnings.append(
            f"{flag} {query!r} matched nothing; did you mean {rendered}? "
            f"The filter was not changed."
        )


def _exclude_patterns(args) -> list[str]:
    """Lowercased --exclude-cwd patterns, or [] when the flag was not passed.

    Blank values are a hard error rather than a no-op: the empty string is a
    substring of every string, so `--exclude-cwd ""` would silently return an
    empty corpus. A filter that silently drops everything is the failure this
    flag is written to avoid, so it fails closed and says why."""
    raw = getattr(args, "exclude_cwd", None)
    if not raw:
        return []
    patterns = []
    for value in raw:
        pattern = paths.searchable(value.strip())
        if not pattern:
            raise CliError(
                "--exclude-cwd needs a non-empty substring; an empty value "
                "matches every working directory and would exclude every "
                "session",
                code="invalid_filter",
            )
        patterns.append(pattern)
    return patterns


def _limited(items: list, limit: int) -> list:
    if limit < 0:
        raise CliError("--limit must be >= 0", code="invalid_filter")
    return items[:limit]


# Discovery hints: --provider (or a provider:id handle) names the only
# scanner worth running, so skip the other providers' file/DB scans entirely.
# apply_filters/resolve_session still see a correct (smaller) candidate set.


def _discover(args) -> list[Session]:
    provider = getattr(args, "provider", None)
    if not provider:
        return discover_all()
    providers = [provider]
    # An --around anchor may live under a different provider than the one
    # being filtered to ("codex sessions around this claude session"), so
    # its provider must be scanned too for the anchor to resolve.
    around_provider, sep, _ = (getattr(args, "around", None) or "").partition(":")
    if sep and around_provider in ALL_SCANNERS and around_provider != provider:
        providers.append(around_provider)
    # So may an --after or --before anchor. One that names no provider could
    # be under any, so there is no scanner to leave out.
    for ident in (getattr(args, "after", None), getattr(args, "before", None)):
        if not ident:
            continue
        named, sep, _ = ident.partition(":")
        if not (sep and named in ALL_SCANNERS):
            return discover_all()
        if named not in providers:
            providers.append(named)
    return discover_all(providers=providers)


def _discover_for_idents(idents: list[str]) -> list[Session]:
    providers: set[str] = set()
    for ident in idents:
        provider, sep, _ = ident.partition(":")
        if not (sep and provider in ALL_SCANNERS):
            return discover_all()
        providers.add(provider)
    return discover_all(providers=sorted(providers))


def _entry_count(s: Session) -> int | None:
    """Transcript length without materializing it; None when unreadable."""
    try:
        return count_entries(s)
    except (TranscriptUnreadable, OSError):
        return None


def _expand_entry(s: Session, index: int) -> str:
    return shlex.join(
        [
            "session-browser",
            "get",
            canonical_id(s),
            "--entries",
            str(index),
            "--clip",
            "0",
        ]
    )


def _ending_preview(s: Session) -> tuple[int | None, list[dict] | None, list[str]]:
    """Count and retain at most two bounded excerpts in one streaming read."""
    warnings: list[str] = []
    latest: dict[str, dict] = {}
    count = 0
    try:
        for i, entry in enumerate(iter_entries(s, warnings)):
            count = i + 1
            if entry.role in {"user", "assistant"}:
                latest[entry.role] = {
                    "entry_index": i,
                    "role": entry.role,
                    "text": entry.text[:600],
                    "original_chars": len(entry.text),
                }
    except (TranscriptUnreadable, OSError):
        return None, None, warnings
    preview = sorted(latest.values(), key=lambda e: e["entry_index"])
    for item in preview:
        item["expand"] = _expand_entry(s, item["entry_index"])
    return count, preview, warnings


def _budget_transcript(t: Transcript, indices: list[int], budget: int):
    """Share a source-text budget without letting a long reply erase user context.

    Allocate shortest entries first. Long entries share the remaining budget;
    ties favour newer entries. Receipts stay outside the source text.
    """
    entries = list(t.entries)
    remaining = budget
    order = sorted(range(len(entries)), key=lambda i: (len(entries[i].text), i))
    omitted = []
    for position, i in enumerate(order):
        entry = entries[i]
        keep = (
            min(len(entry.text), remaining // (len(order) - position))
            if budget
            else len(entry.text)
        )
        remaining -= keep
        if keep < len(entry.text):
            entries[i] = replace(entry, text=entry.text[:keep])
            omitted.append(
                {
                    "entry_index": indices[i],
                    "omitted_chars": len(entry.text) - keep,
                    "expand": _expand_entry(t.session, indices[i]),
                }
            )
    receipt = {
        "limit": budget,
        "returned_chars": sum(len(e.text) for e in entries),
        "omitted_chars": sum(e["omitted_chars"] for e in omitted),
        "omitted": sorted(omitted, key=lambda e: e["entry_index"]),
    }
    return Transcript(t.session, entries, t.warnings), receipt


def _render_budget(receipt: dict) -> str:
    lines = [
        (
            f"Text budget: {receipt['returned_chars']} chars returned; "
            f"{receipt['omitted_chars']} chars omitted from the selected entries. "
            "Metadata and receipts are additional."
        )
    ]
    for item in receipt["omitted"]:
        lines.append(
            f"- [{item['entry_index']}] clipped {item['omitted_chars']} chars; "
            f"expand: `{item['expand']}`"
        )
    return "\n".join(lines)


def _human_duration(seconds: int | None) -> str:
    if seconds is None:
        return "-"
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m" if m else f"{s}s"


def _signed_offset(ts: datetime, anchor: datetime) -> str:
    """Signed distance from the --around anchor; negative = before it."""
    seconds = round((ts - anchor).total_seconds())
    sign = "-" if seconds < 0 else "+"
    days, rem = divmod(abs(seconds), 86400)
    if days:
        return f"{sign}{days}d{rem // 3600:02d}h"
    return sign + _human_duration(abs(seconds))


_DEFAULT_CLIP = 4000


def _resolve_clip(args) -> int:
    """Per-entry char cap for get. Explicit --clip always wins; otherwise
    stdout defaults to _DEFAULT_CLIP because --head/--tail/--entries bound
    entry *count*, not bytes — a single entry embedding a giant tool dump
    can dwarf everything else — while --output stays complete (files are
    the documented home for full transcripts)."""
    if args.clip is not None:
        if args.clip < 0:
            raise CliError(
                "--clip must be >= 0 (0 disables clipping)", code="invalid_filter"
            )
        return args.clip
    return 0 if args.output else _DEFAULT_CLIP


def _clip_transcript(t: Transcript, clip: int) -> Transcript:
    if not clip:
        return t
    entries = list(t.entries)
    changed = False
    for i, e in enumerate(entries):
        if len(e.text) > clip:
            entries[i] = replace(e, text=_clip_entry(e.text, clip))
            changed = True
    return Transcript(t.session, entries, t.warnings) if changed else t


def _clip_entry(text: str, clip: int) -> str:
    if not clip or len(text) <= clip:
        return text
    return (
        f"{text[:clip]}\n… [clipped {len(text) - clip} chars — "
        f"pass --clip 0 for the full entry]"
    )


def _id_sample(ids: list[str], cap: int = 5) -> str:
    shown = ", ".join(ids[:cap])
    return shown + (f", … ({len(ids) - cap} more)" if len(ids) > cap else "")


def cmd_list(args) -> int:
    if args.preview and args.format == "text":
        raise CliError(
            "--preview requires --format json or jsonl", code="invalid_filter"
        )
    warnings: list[str] = []
    discovered = _discover(args)
    bounds = _resolve_bounds(discovered, args, warnings)
    around = bounds.around
    # Defer the limit so the drop can be counted and reported. It is still
    # applied before the entry counts below, which are the only I/O here —
    # a listing reads exactly as many transcripts as it prints.
    sessions = apply_filters(
        discovered, args, bounds=bounds, apply_limit=False, warnings=warnings
    )
    if around is None and args.sort == "oldest":
        # apply_filters returns recency-descending; --around's nearest-first
        # order answers a different question, so leave it alone.
        sessions.reverse()
    if args.limit is not None and len(sessions) > args.limit >= 0:
        warnings.append(_truncation_warning(args, sessions[args.limit :]))
    if args.limit is not None:
        sessions = _limited(sessions, args.limit)
    # Only the rows shown: an ending discovery could not read is read here,
    # and the running processes are asked which of them they hold.
    fill_endings(sessions)
    fill_live(sessions)
    # Entry counts open every listed transcript — I/O-bound reads, so
    # overlap them (same rationale as search's per-session scan pool).
    counts: list[int | None] = []
    previews = {}
    if sessions:
        with ThreadPoolExecutor(max_workers=8) as ex:
            if args.preview:
                results = list(ex.map(_ending_preview, sessions))
                for s, (n, preview, parse_warnings) in zip(
                    sessions, results, strict=True
                ):
                    counts.append(n)
                    previews[canonical_id(s)] = preview
                    warnings.extend(f"{canonical_id(s)}: {w}" for w in parse_warnings)
            else:
                counts = list(ex.map(_entry_count, sessions))
        unreadable = [
            canonical_id(s) for s, n in zip(sessions, counts, strict=True) if n is None
        ]
        empty = [
            canonical_id(s) for s, n in zip(sessions, counts, strict=True) if n == 0
        ]
        if unreadable:
            warnings.append(
                f"{len(unreadable)} session(s) have unreadable transcripts "
                f"(total_entries: null) — likely corrupt or partial "
                f"records: {_id_sample(unreadable)}"
            )
        if empty:
            warnings.append(
                f"{len(empty)} session(s) parsed to zero entries — "
                f"possibly corrupt records; treat their metadata with "
                f"suspicion: {_id_sample(empty)}"
            )
    if args.format != "text":
        items = []
        for s, n in zip(sessions, counts, strict=True):
            item = session_to_dict(s)
            item["total_entries"] = n
            if args.preview:
                item["preview"] = previews[canonical_id(s)]
            if around is not None:
                ts = _session_time(s)
                item["offset"] = _signed_offset(ts, around) if ts is not None else None
            items.append(item)
        payload: dict = {
            "sessions": items,
            "counts": {
                "returned": len(counts),
                "readable": sum(n is not None and n > 0 for n in counts),
                "empty": sum(n == 0 for n in counts),
                "unreadable": sum(n is None for n in counts),
            },
        }
        if warnings:
            payload["warnings"] = warnings
        if args.format == "jsonl":
            _print_jsonl(payload, "sessions")
        else:
            print(json.dumps(payload, indent=2))
    else:
        for s, n in zip(sessions, counts, strict=True):
            updated = s.updated_at or s.created_at or "-"
            duration = _human_duration(session_duration_seconds(s))
            cols = [canonical_id(s), updated]
            if around is not None:
                ts = _session_time(s)
                cols.append(_signed_offset(ts, around) if ts else "-")
            cols += [
                str(n) if n is not None else "-",
                duration,
                s.cwd or "-",
                _summary_cell(s),
                s.ending or "-",
                "live" if s.live else "-",
            ]
            print("\t".join(cols))
        if not sessions:
            # Text has no envelope to carry an empty list, and no output at
            # all read as success to agents who then moved on. stderr, so
            # stdout stays one record per line.
            print("no sessions matched", file=sys.stderr)
        for w in warnings:
            print(w, file=sys.stderr)
    return 0


def _id_matches(sessions: list[Session], ident: str) -> list[Session]:
    """The sessions *ident* could mean: provider:id, a raw id, or a prefix
    of either form. Exact matches always win; only when nothing matches
    exactly does a git-style prefix lookup run (`claude:7645` or bare
    `7645`)."""
    provider = raw = None
    if ":" in ident:
        provider, _, raw = ident.partition(":")
        for s in sessions:
            if s.provider == provider and s.id == raw:
                return [s]
    exact = [s for s in sessions if s.id == ident]
    if exact:
        return exact
    if provider is not None:
        return [
            s
            for s in sessions
            if s.provider == provider and raw and s.id.startswith(raw)
        ]
    return [s for s in sessions if ident and s.id.startswith(ident)]


def resolve_session(sessions: list[Session], ident: str) -> Session:
    """Resolve provider:id, a raw id, or a unique prefix of either form; it
    resolves only when a single session matches."""
    candidates = _id_matches(sessions, ident)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        suggestions = _close_ids(sessions, ident)
        msg = f"unknown session id: {ident}"
        if suggestions:
            msg += " — did you mean: " + ", ".join(suggestions) + "?"
        raise CliError(
            msg,
            code="unknown_session",
            details=({"suggestions": suggestions} if suggestions else None),
        )
    handles = sorted(canonical_id(s) for s in candidates)
    raise CliError(
        f"ambiguous session id {ident!r}; matches: " + ", ".join(handles),
        code="ambiguous_session",
        details={"candidates": handles},
    )


def _close_ids(sessions: list[Session], ident: str) -> list[str]:
    """Near-miss candidates for an id that matched nothing exactly — catches
    a mistyped hex group inside an otherwise-correct id, where the prefix
    lookup can't help (the typo sits mid-string). Short idents skip this:
    they were prefix attempts, not typos of a full id."""
    provider, sep, raw = ident.partition(":")
    if not sep:
        provider, raw = None, ident
    if len(raw) < 6:
        return []
    pool = [
        s for s in sessions if provider is None or s.provider == provider
    ] or sessions
    by_raw = {s.id: canonical_id(s) for s in pool}
    close = difflib.get_close_matches(raw, by_raw, n=3, cutoff=0.8)
    return [by_raw[c] for c in close]


def _check_writable(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise CliError(
            f"refusing to overwrite existing file: {path} (pass --overwrite)",
            code="exists",
        )


def _write_text_atomic(path: Path, content: str) -> None:
    """Atomically write *content* to *path* via same-directory temp file."""
    fd: int | None = None
    tmp_path: str | None = None
    # Ensure parent directory exists (wrap OSError, including FileExistsError
    # when a regular file occupies the parent path).
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CliError(
            f"could not write output: {exc}",
            code="write_error",
            details={"path": str(path)},
        ) from exc
    try:
        fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".__tmp_")
        # Transfer fd ownership to the file object so the with-block manages it.
        # The same bytes on every platform: a tool's output captured on
        # Windows already ends its lines "\r\n", and translating the "\n"
        # again would write "\r\r\n". A lone surrogate, which a transcript can
        # hold and UTF-8 cannot, is written as its escape.
        file_obj = os.fdopen(
            fd, "w", encoding="utf-8", errors="backslashreplace", newline="\n"
        )
        fd = None
        with file_obj as f:
            f.write(content)
        os.replace(tmp_path, path)
    except OSError as exc:
        # Clean up on failure — best-effort.
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        raise CliError(
            f"could not write output: {exc}",
            code="write_error",
            details={"path": str(path)},
        ) from exc


def _entry_window(args, total: int) -> tuple[int, int] | None:
    """Resolve --entries/--head/--tail into a (start, end) inclusive window
    of 0-based entry indices, or None when no windowing was requested. The
    end is clamped to the last entry; a start past the end is an error."""
    if args.head is not None or args.tail is not None:
        n = args.head if args.head is not None else args.tail
        flag = "--head" if args.head is not None else "--tail"
        if n <= 0:
            raise CliError(f"{flag} must be > 0", code="invalid_range")
        if total == 0:
            return None  # empty session: nothing to trim
        if args.head is not None:
            return (0, min(n, total) - 1)
        return (max(0, total - n), total - 1)
    if args.entries is None:
        return None
    spec = args.entries.strip()
    m = re.fullmatch(r"(\d+)|(\d*):(\d*)", spec)
    if not m or (m.group(1) is None and not m.group(2) and not m.group(3)):
        raise CliError(
            f"invalid --entries range: {spec!r} (expected N, A:B, A:, or :B)",
            code="invalid_range",
        )
    if m.group(1) is not None:
        start = end = int(m.group(1))
    else:
        start = int(m.group(2)) if m.group(2) else 0
        end = int(m.group(3)) if m.group(3) else max(total - 1, 0)
    if start >= total:
        raise CliError(
            f"--entries starts at {start} but the session has "
            f"{total} entries (indices 0..{total - 1})",
            code="invalid_range",
            details={"total_entries": total},
        )
    if end < start:
        raise CliError(
            f"invalid --entries range: {spec!r} (start after end)", code="invalid_range"
        )
    return (start, min(end, total - 1))


def _parse_brief(spec) -> tuple[int, int] | None:
    """Resolve --brief into (intent turns, ending turns).

    "N:M" mirrors --entries A:B so the CLI has one punctuation for one idea,
    but the numbers are counts rather than positions: the first N user turns
    and the last M assistant turns. Both may be 0, which is how you ask for
    one half without spelling out the two-call form it replaces.
    """
    if spec is None:
        return None
    text = str(spec).strip()
    head, sep, tail = text.partition(":")
    if not sep or not head.strip().isdigit() or not tail.strip().isdigit():
        raise CliError(
            f"invalid --brief {text!r} (expected N:M, e.g. {_DEFAULT_BRIEF})",
            code="invalid_filter",
        )
    intent, ending = int(head), int(tail)
    if intent == 0 and ending == 0:
        raise CliError(
            "--brief 0:0 asks for nothing; give a count on at least one side",
            code="invalid_filter",
        )
    return intent, ending


def _brief_view(transcript: Transcript, brief: tuple[int, int]):
    """The first N user turns and the last M assistant turns, in order.

    One pass over the entries the read already produced -- the whole point of
    the flag is that this costs one transcript parse where the two-call form
    it replaces costs two. The two halves cannot overlap (an entry has one
    role), so no de-duplication is needed, and both are returned in transcript
    order rather than intent-then-ending: a reader who sees absolute indices
    ascending can trust that ordering means what it always means.

    A bare slash command and a command's printed output are not turns of
    intent, and do not count against N. A session opened by /clear, /effort
    and its stdout otherwise spent half the default window on them and pushed
    the actual request out of it. A command that carries arguments stays: it
    is the request.
    """
    intent_n, ending_n = brief
    intent: list[tuple[int, TranscriptEntry]] = []
    ending: list[tuple[int, TranscriptEntry]] = []
    for i, e in enumerate(transcript.entries):
        if e.role == "user":
            if len(intent) < intent_n and not is_command_noise(e):
                intent.append((i, e))
        elif e.role == "assistant":
            ending.append((i, e))
    # ending[-ending_n:], written out: a computed start of len - ending_n
    # goes NEGATIVE when the session has fewer assistant turns than asked
    # for, and the slice then wraps to the last few instead of returning all
    # of them. A 7-turn session asked for 8 came back with 1.
    if ending_n:
        kept = intent + (ending[-ending_n:] if ending_n <= len(ending) else ending)
    else:
        kept = intent
    kept.sort(key=lambda pair: pair[0])
    return kept


def _parse_roles(values: list[str] | None) -> list[str] | None:
    """Resolve repeated/comma-separated --role values into an ordered,
    validated role list, or None when the flag wasn't given."""
    if not values:
        return None
    wanted = set()
    for value in values:
        for part in value.split(","):
            part = part.strip().lower()
            if not part:
                continue
            if part not in FILTER_ROLES:
                raise CliError(
                    f"invalid --role {part!r} (choose from: {', '.join(FILTER_ROLES)})",
                    code="invalid_role",
                )
            wanted.add(part)
    return [r for r in FILTER_ROLES if r in wanted] or None


def _session_view(session: Session, args, roles):
    """Load and window one session's transcript. Returns
    (transcript, total, window, indices, briefed); raises when unreadable.
    *briefed* is what _briefed_by found in the whole transcript's opening.

    *indices* are the absolute positions of the entries actually returned,
    always — including the unfiltered case, where they are contiguous but
    still offset by the window's start. They are what "entry_index" reports,
    and a caller that wants to know whether the kept set is *sparse* should
    ask *roles*, not whether indices are present."""
    transcript = load_transcript(session)
    total = len(transcript.entries)
    # Read before any window cuts the opening away.
    briefed = _briefed_by(session, transcript.entries)
    window = None
    brief = _parse_brief(getattr(args, "brief", None))
    if brief is not None:
        kept = _brief_view(transcript, brief)
        indices = [i for i, _ in kept]
        transcript = Transcript(
            transcript.session, [e for _, e in kept], transcript.warnings
        )
        return transcript, total, None, indices, briefed
    if roles is not None and (args.head is not None or args.tail is not None):
        # --head/--tail bound the *kept* entries when --role is given —
        # "--role user --tail 5" means the last five user turns, not the
        # user turns among the last five raw entries. Kept entries still
        # carry absolute indices; entry_range is omitted because the kept
        # set is sparse and a contiguous span would mislead.
        role_set = set(roles)
        kept = [
            (i, e)
            for i, e in enumerate(transcript.entries)
            if entry_matches_roles(e, role_set)
        ]
        w = _entry_window(args, len(kept))
        if w is not None:
            kept = kept[w[0] : w[1] + 1]
        indices = [i for i, _ in kept]
        transcript = Transcript(
            transcript.session, [e for _, e in kept], transcript.warnings
        )
    else:
        window = _entry_window(args, total)
        start = 0
        if window is not None:
            start, end = window
            transcript = Transcript(
                transcript.session,
                transcript.entries[start : end + 1],
                transcript.warnings,
            )
        if roles is not None:
            role_set = set(roles)
            kept = [
                (i, e)
                for i, e in enumerate(transcript.entries, start=start)
                if entry_matches_roles(e, role_set)
            ]
            indices = [i for i, _ in kept]
            transcript = Transcript(
                transcript.session, [e for _, e in kept], transcript.warnings
            )
        else:
            indices = list(range(start, start + len(transcript.entries)))
    return transcript, total, window, indices, briefed


def _fork_receipt(
    session: Session, discovered: list[Session], warnings: list[str]
) -> dict | None:
    """Where a Codex fork's earlier history lives, or None if not a fork.

    A fork's rollout holds only what happened after it was forked; the turns
    before are the first part of the session it was forked from. Reported
    rather than spliced in, so entry indices stay the ones search reports
    and --entries addresses: {"id": the source, "entries": how many of the
    source's entries are this fork's history (null when the source is not on
    this machine or its rollout no longer reaches the fork point)}.
    """
    base = codex_fork_base(session)
    if base is None:
        return None
    source_id, byte_end = base
    receipt: dict = {"id": f"codex:{source_id}", "entries": None}
    source = next(
        (s for s in discovered if s.provider == "codex" and s.id == source_id), None
    )
    if (
        source is None
        and (owner := codex_thread_of_segment(source_id, discovered)) is not None
    ):
        # The fork's history ends in a file a rewind made. Which of that
        # thread's entries it inherits is not counted: no fork of a rewound
        # thread has been seen to check the shape against.
        receipt["id"] = f"codex:{owner.id}"
        warnings.append(
            f"forked from codex:{owner.id} after it was rewound; how much of "
            "its history the fork inherits is not counted"
        )
        return receipt
    if source is None:
        warnings.append(
            f"forked from codex:{source_id}, which is not on this machine; "
            "the history before the fork is unavailable"
        )
        return receipt
    prefix = codex_prefix_entries(source, byte_end, warnings)
    if prefix is not None:
        receipt["entries"] = len(prefix)
    return receipt


# A Claude Code session's scratchpad is /private/tmp/claude-<uid>/<project>/
# <session-id>/scratchpad/, so a brief written there names the session that
# wrote it. Another agent handed work through Herdr typically opens "Read the
# brief at <that path> and follow it": the one trace a cross-tool hand-off
# leaves in the session that received it. Measured 2026-11-01: 20 sessions
# here open that way with nothing else linking them to their briefer (Codex,
# Pi and Claude panes), 10 of whose briefers are still on disk. On Windows it
# is under the user's own temporary directory, with no uid to put in the name.
#
# The lookbehind lets a match start only where a run of non-spaces does, which
# is where the greedy \S* puts it anyway. Without it a run holding no such
# path is gone through again from each of its characters: a prompt with 40,000
# characters of base64 in it made `get` take 7.7 s (2026-12-22).
_SCRATCHPAD_BRIEF = re.compile(
    r"(?<!\S)(?P<path>\S*[/\\]claude(?:-\d+)?[/\\][^/\\\s]+[/\\]"
    r"(?P<id>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
    r"[/\\]scratchpad[/\\]\S*)"
)


def _briefed_by(session: Session, entries) -> tuple[str, str] | None:
    """(briefer's session id, brief path) when this session's opening request
    names a file in another Claude session's scratchpad, else None.

    Only the opening request is read -- a bare /clear or a command's output
    before it is passed over -- because that is where a hand-off's brief is
    named. A path met later is a file the session used, not who briefed it.
    """
    for e in entries:
        if e.role != "user" or is_command_noise(e):
            continue
        m = _SCRATCHPAD_BRIEF.search(e.text)
        if m is None or m["id"] == session.id:
            return None
        return m["id"], m["path"].rstrip(".,;:)\"'`")
    return None


def _brief_receipt(found: tuple[str, str] | None) -> dict | None:
    if found is None:
        return None
    briefer, path = found
    return {
        "id": f"claude:{briefer}",
        "path": path,
        "present": _claude_transcript_exists(briefer),
    }


def _claude_transcript_exists(session_id: str) -> bool:
    """Whether ``~/.claude/projects/*/<session_id>.jsonl`` exists.

    Asked of the disk rather than of discovery, which `get` scopes to the
    providers its ids name: a Codex session briefed by Claude would otherwise
    report its briefer missing, and discovering every Claude session to ask
    would put that whole scan on every Codex `get`. One stat per project."""
    root = Path.home() / ".claude" / "projects"
    try:
        return any((d / f"{session_id}.jsonl").is_file() for d in root.iterdir())
    except OSError:
        return False


def _render_brief(receipt: dict) -> str:
    where = "" if receipt["present"] else ", which is not on this machine"
    return f"> Briefed by {receipt['id']}{where}, through `{receipt['path']}`."


def _render_fork(fork: dict) -> str:
    n = fork["entries"]
    if n is None:
        return (
            f"> Forked from {fork['id']}; the history before the fork is unavailable."
        )
    return (
        f"> Forked from {fork['id']}: its first {n} entries are this session's "
        f"earlier history (`get {fork['id']} --entries 0:{n - 1}`)."
        if n
        else f"> Forked from {fork['id']} at its start."
    )


def cmd_get(args) -> int:
    roles = _parse_roles(args.role)
    brief = _parse_brief(args.brief)
    if args.recent is not None:
        if args.recent < 1:
            raise CliError("--recent must be positive", code="invalid_filter")
        if roles is not None or args.clip is not None:
            raise CliError(
                "--recent chooses its roles and uses --budget instead of --clip",
                code="invalid_filter",
            )
        roles = ["user", "assistant"]
        args.tail = args.recent
        args.clip = 0
        if args.budget is None:
            args.budget = 6000
        if args.budget < 0:
            raise CliError("--budget must be non-negative", code="invalid_filter")
    elif args.budget is not None:
        raise CliError("--budget requires --recent", code="invalid_filter")
    if brief is not None and roles is not None:
        raise CliError(
            "--brief chooses its own roles (user for the intent, assistant "
            "for the ending); drop --role, or drop --brief and ask for the "
            "two windows separately",
            code="invalid_filter",
        )
    idents = args.session_id
    if args.output and len(idents) > 1:
        raise CliError(
            "--output writes a single transcript; pass one "
            "session id (for a batch, use search --output-dir "
            "or one get per file)",
            code="invalid_filter",
        )
    clip = _resolve_clip(args)
    discovered = _discover_for_idents(idents)
    sessions: list[Session] = []
    for ident in idents:
        s = resolve_session(discovered, ident)
        if all(s is not prev for prev in sessions):
            sessions.append(s)
    fill_endings(sessions)
    fill_live(sessions)
    views = []
    budgets = {}
    briefs: dict[str, dict] = {}
    skipped: list[tuple[Session, str]] = []
    for s in sessions:
        try:
            t, total, window, indices, briefed = _session_view(s, args, roles)
        except (TranscriptUnreadable, OSError) as exc:
            if len(sessions) == 1:
                raise CliError(
                    f"could not read session {canonical_id(s)}: {exc}",
                    code="unreadable_session",
                ) from exc
            skipped.append((s, str(exc)))
            continue
        if args.recent is not None:
            t, receipt = _budget_transcript(t, indices, args.budget)
            budgets[canonical_id(s)] = receipt
        views.append((s, _clip_transcript(t, clip), total, window, indices))
        if (receipt := _brief_receipt(briefed)) is not None:
            briefs[canonical_id(s)] = receipt
    if not views:
        raise CliError(
            "no readable sessions among: "
            + ", ".join(canonical_id(s) for s, _ in skipped),
            code="unreadable_session",
        )
    single = len(idents) == 1
    forks = {
        canonical_id(s): fork
        for s, *_ in views
        if (fork := _fork_receipt(s, discovered, views[0][1].warnings)) is not None
    }
    parse_warnings = [w for _, t, *_ in views for w in t.warnings]
    if args.format == "json":
        payloads = []
        for _s, t, total, window, indices in views:
            payload = transcript_to_dict(t, entry_indices=indices)
            payload["total_entries"] = total
            if canonical_id(t.session) in forks:
                payload["forked_from"] = forks[canonical_id(t.session)]
            if canonical_id(t.session) in briefs:
                payload["briefed_by"] = briefs[canonical_id(t.session)]
            if window is not None:
                payload["entry_range"] = {"start": window[0], "end": window[1]}
            if roles is not None:
                payload["roles"] = roles
            if brief is not None:
                payload["brief"] = {"intent": brief[0], "ending": brief[1]}
            if clip:
                payload["clip"] = clip
            if args.recent is not None:
                payload["recent"] = args.recent
                payload["budget"] = budgets[canonical_id(t.session)]
            payloads.append(payload)
        if single:
            content = json.dumps(payloads[0], indent=2)
        else:
            batch: dict = {"sessions": payloads}
            if skipped:
                batch["skipped"] = [
                    {"id": canonical_id(s), "error": err} for s, err in skipped
                ]
            content = json.dumps(batch, indent=2)
    else:
        docs = [
            render_markdown(
                t,
                total_entries=total,
                entry_range=window,
                # Label a block with its position only when the kept set is
                # sparse. JSON gains nothing by omitting a key, so it always
                # carries one; a document read by a person does — an unbroken
                # run of "[7] [8] [9]" prefixes is noise the header line
                # already covers with an "Entries: 7 to 9 of 40" range.
                entry_indices=(
                    indices if roles is not None or brief is not None else None
                ),
                roles=roles,
                brief=brief,
                timestamps=True,
            )
            for _, t, total, window, indices in views
        ]
        if args.recent is not None:
            docs = [
                _render_budget(budgets[canonical_id(s)]) + "\n\n" + doc
                for doc, (s, *_) in zip(docs, views, strict=True)
            ]
        docs = [
            _render_fork(forks[canonical_id(s)]) + "\n\n" + doc
            if canonical_id(s) in forks
            else doc
            for doc, (s, *_) in zip(docs, views, strict=True)
        ]
        docs = [
            _render_brief(briefs[canonical_id(s)]) + "\n\n" + doc
            if canonical_id(s) in briefs
            else doc
            for doc, (s, *_) in zip(docs, views, strict=True)
        ]
        content = "\n\n---\n\n".join(docs)
    if args.output:
        path = Path(args.output)
        _check_writable(path, args.overwrite)
        _write_text_atomic(path, content)
        if args.format == "json":
            print(
                json.dumps(
                    {
                        "written": str(path),
                        "id": canonical_id(views[0][0]),
                        "warnings": parse_warnings,
                    }
                )
            )
        else:
            print(f"wrote {path}")
        if parse_warnings and args.format == "text":
            print(
                f"[{len(parse_warnings)} parse warning(s) — transcript may be partial]",
                file=sys.stderr,
            )
        return 0
    print(content)
    if args.format == "text":
        for s, err in skipped:
            print(f"skipped {canonical_id(s)}: {err}", file=sys.stderr)
        if parse_warnings:
            print(
                f"[{len(parse_warnings)} parse warning(s) — transcript may be partial]",
                file=sys.stderr,
            )
    return 0


def _summary_cell(session: Session) -> str:
    """A session's summary as a text column: marked when it is the recap."""
    if not session.summary:
        return "-"
    return f"recap: {session.summary}" if session.summary_is_recap else session.summary


def _summary_matches(session: Session, queries: list[str]) -> list[str]:
    """Query phrases whose normalized text appears in the session summary.

    Summaries are the only place a session's *title* lives ("Adapt SQL
    Scripts For Admin App"), and that title often never recurs in the
    transcript body — without this, the most distinctive metadata field
    is invisible to search."""
    summary = normalize_match_text(session.summary or "")
    if not summary:
        return []
    return [q for q in queries if normalize_match_text(q) in summary]


def _truncation_warning(args, dropped) -> str:
    """Make --limit truncation loud: silently dropping results reads as
    "covered everything", and under the default recency sort it is exactly
    the old sessions — the likely target — that vanish first.

    Shared by `search`, whose *dropped* are match results, and `list` and
    `stats`, whose *dropped* are bare Sessions; hence the `.session`
    unwrap-if-present."""
    times = sorted(
        t for r in dropped if (t := _session_time(getattr(r, "session", r))) is not None
    )
    span = f" (last activity {times[0].date()} → {times[-1].date()})" if times else ""
    # `--sort matches` exists only on search, so naming it in list's hint
    # would send the reader to an unrecognized argument — the very trap this
    # warning is here to spare them.
    searching = getattr(args, "command", "search") == "search"
    what = "matches" if searching else "sessions"
    alts = "--sort oldest or --sort matches" if searching else "--sort oldest"
    noun = "matched session" if searching else "session"
    hint = {
        "recent": f"the oldest {what} were dropped first — if the target "
        f"may be old, narrow with --since/--until, or use {alts}",
        "oldest": f"the newest {what} were dropped first",
        "matches": "the lowest match counts were dropped first",
        "first-said": "the sessions that said it latest were dropped first",
        # stats, which has no order to choose.
        None: "every number here counts only the sessions kept",
    }[getattr(args, "sort", None)]
    return f"--limit {args.limit} dropped {len(dropped)} {noun}(s){span}; {hint}"


def _settle_deferred(
    matched: list, queries: list[str], keep: bool, limit: int, summaries
) -> tuple[list, list]:
    """Load the deferred matches --limit will show; returns (matched, the
    rows found unreadable on the way, which drop out of it).

    ``search_sessions(defer=True)`` settles whether a session matches from
    the scan of its cached entry text alone and loads none of them. Under
    --sort recent or oldest the order comes from session metadata too, so the
    rows --limit keeps are known before anything is read: they are loaded
    here, and the rest lend only their dates to the truncation warning. For
    "the" over 2,574 sessions that was 1.6 s to 0.3 s (2026-11-14).

    A loaded row is checked, not trusted. One that holds no match after all,
    and has no summary match to stand on, is dropped and the next one pulled
    in. The scan is exact, so that can only happen to a transcript changed
    or removed between the scan and the load, which is also the only way a
    row here turns out unreadable. The rows past the limit are never read:
    one that went unreadable that way is not reported, and the warning
    counts it as a match.
    """
    out: list = []
    unreadable: list = []
    pos = 0
    while len(out) < limit and pos < len(matched):
        batch = matched[pos : pos + limit - len(out)]
        pos += len(batch)
        pending = [r.session for r in batch if r.deferred]
        loaded = iter(search_each(pending, queries, keep_entries=keep))
        for r in batch:
            if r.deferred:
                r = next(loaded)
                if r.unreadable:
                    unreadable.append(r)
                    continue
                if r.match_count == 0 and canonical_id(r.session) not in summaries:
                    continue
            out.append(r)
    return out + matched[pos:], unreadable


def cmd_search(args) -> int:
    queries = [q.strip() for q in args.query]
    if not all(queries):
        raise CliError("empty search query", code="invalid_query")
    if args.context < 0:
        raise CliError("--context must be >= 0", code="invalid_filter")
    if args.max_snippets is not None and args.max_snippets < 0:
        raise CliError(
            "--max-snippets must be >= 0 (0 disables the cap)", code="invalid_filter"
        )
    if args.max_snippets is not None and args.mode == "ids":
        # Accepted and ignored, it read as a bound on something; it is not.
        raise CliError(
            "--max-snippets caps snippets, and --mode ids returns none: drop it, "
            "or use --mode snippets",
            code="invalid_filter",
        )
    roles = _parse_roles(getattr(args, "role", None))
    warnings: list[str] = []
    discovered = _discover(args)
    bounds = _resolve_bounds(discovered, args, warnings)
    anchor_ts = bounds.around
    candidates = apply_filters(
        discovered, args, bounds=bounds, apply_limit=False, warnings=warnings
    )
    keep = args.mode == "full"
    # --limit bounds the work and not only the output when nothing but
    # session metadata decides which matches it keeps: see _settle_deferred.
    # --role and --match-all decide from the matches themselves, and so do
    # --sort matches and first-said.
    defer = (
        args.limit is not None
        and args.limit >= 0
        and args.sort in ("recent", "oldest")
        and roles is None
        and not (args.match_all and len(queries) > 1)
    )
    results = search_sessions(candidates, queries, keep_entries=keep, defer=defer)
    anchor = bounds.after_entry
    if anchor is not None:
        _keep_after_entry(results, anchor, queries, trim=keep)
    if roles is not None:
        _keep_matches_in_roles(results, set(roles))
    summary_map = {
        canonical_id(r.session): hits
        for r in results
        if not r.unreadable and (hits := _summary_matches(r.session, queries))
    }
    # A summary has no role, so under --role it is reported but cannot
    # qualify a session by itself: the flag asks who said it, and a summary
    # cannot answer that.
    qualifying_summaries = summary_map if roles is None else {}
    if anchor is not None:
        # Nor has it a place among the entries, to be after one of them.
        qualifying_summaries = dict(qualifying_summaries)
        qualifying_summaries.pop(canonical_id(anchor.session), None)
    matched = [
        r
        for r in results
        if not r.unreadable
        and (
            r.match_count > 0
            or r.deferred
            or canonical_id(r.session) in qualifying_summaries
        )
    ]
    skipped = [r for r in results if r.unreadable]
    if args.match_all and len(queries) > 1:
        wanted = {q.casefold() for q in queries}
        matched = [
            r
            for r in matched
            if (
                {m.query.casefold() for m in r.matches}
                | {
                    q.casefold()
                    for q in qualifying_summaries.get(canonical_id(r.session), [])
                }
            )
            >= wanted
        ]
    if args.sort == "matches":
        # Stable: equal match counts keep their recency order.
        matched.sort(key=lambda r: r.match_count, reverse=True)
    elif args.sort == "oldest":
        _floor = datetime.min.replace(tzinfo=UTC)
        matched.sort(key=lambda r: _session_time(r.session) or _floor)
    elif args.sort == "first-said":
        _ceiling = datetime.max.replace(tzinfo=UTC)
        # Stable: sessions that never said it keep their recency order, last.
        matched.sort(key=lambda r: _first_said_time(r) or _ceiling)
    if defer:
        matched, unreadable = _settle_deferred(
            matched, queries, keep, args.limit, qualifying_summaries
        )
        if unreadable:
            # Reported where every other skipped session is, in input order.
            order = {id(r.session): i for i, r in enumerate(results)}
            skipped = sorted(skipped + unreadable, key=lambda r: order[id(r.session)])
            for r in unreadable:
                summary_map.pop(canonical_id(r.session), None)
    if args.limit is not None and len(matched) > args.limit >= 0:
        warnings.append(_truncation_warning(args, matched[args.limit :]))
    if args.limit is not None:
        matched = _limited(matched, args.limit)
    fill_endings(r.session for r in matched)
    fill_live(r.session for r in matched)
    for r in matched:
        # Summary-only matches were often prefilter-skipped, never parsed:
        # their total_entries would read 0 and look like a corrupt record.
        # Only a row that is shown reports it, so this waits for the limit.
        if r.match_count == 0 and r.total_entries == 0:
            r.total_entries = _entry_count(r.session) or 0
    if args.output_dir:
        _report_warnings_stderr(warnings)
        _report_skipped_stderr(skipped)
        return _write_search_artifacts(
            args,
            matched,
            skipped,
            warnings,
            anchor_ts=anchor_ts,
            summary_map=summary_map,
        )
    if args.format != "text":
        payload = _search_payload(
            args,
            matched,
            skipped,
            warnings,
            anchor_ts=anchor_ts,
            summary_map=summary_map,
        )
        if args.format == "jsonl":
            _print_jsonl(payload, "results")
        else:
            print(json.dumps(payload, indent=2))
    else:
        _print_search_text(args, matched, anchor_ts=anchor_ts, summary_map=summary_map)
        if not matched:
            print("no sessions matched", file=sys.stderr)
        _report_warnings_stderr(warnings)
        _report_skipped_stderr(skipped)
    return 0


def cmd_calls(args) -> int:
    pattern = args.pattern.strip() if args.pattern is not None else None
    if pattern == "":
        raise CliError("empty calls pattern", code="invalid_query")
    invocation = _parse_invocation(args.invocation)
    if pattern is None and invocation is None:
        if not args.session:
            raise CliError(
                "calls needs a PATTERN, --command NAME or --session SESSION",
                code="invalid_query",
            )
        if args.count_by:
            raise CliError(
                "--count-by counts the word after PATTERN or after --command's "
                "NAME; give one of them",
                code="invalid_query",
            )
    if args.clip < 0:
        raise CliError("--clip must be >= 0 (0 disables)", code="invalid_filter")
    warnings: list[str] = []
    named: list[Session] = []
    if args.session:
        candidates, bounds = _named_sessions(args, named, warnings)
    else:
        discovered = _discover(args)
        bounds = _resolve_bounds(discovered, args, warnings)
        candidates = apply_filters(
            discovered, args, bounds=bounds, apply_limit=False, warnings=warnings
        )
        if pattern is not None and (note := _pattern_is_an_id(discovered, args)):
            warnings.append(note)
    if args.sort == "oldest":
        _floor = datetime.min.replace(tzinfo=UTC)
        candidates.sort(key=lambda s: _session_time(s) or _floor)
    # Search does the finding: its prefilter rules out every session whose raw
    # bytes lack the pattern, and keep_entries leaves each parsed transcript in
    # hand, so pairing a call with its output reads nothing a second time. A
    # command's name is in the input of every call that ran it, so --command
    # searches for that, and PATTERN narrows what it finds.
    phrase = pattern if invocation is None else invocation[0]
    queries = [] if phrase is None else [phrase]
    if queries:
        results = search_sessions(candidates, queries, keep_entries=True)
    else:
        results = [_all_tool_entries(s) for s in candidates]
    if bounds.after_entry is not None:
        # Not trimmed: a call finds its output by position in the whole.
        _keep_after_entry(results, bounds.after_entry, queries)
    tool = args.tool.casefold() if args.tool else None
    calls: list[dict] = []
    words: dict[str, int] = {}
    for r in results:
        if r.unreadable or not r.matches or r.entries is None:
            continue
        hits = {
            m.entry_index: m
            for m in r.matches
            if m.entry.metadata
            and m.entry.metadata.get("kind") == "call"
            and (tool is None or _tool_name(m.entry).casefold() == tool)
        }
        if not hits:
            continue
        answers = _pair_tool_outputs(r.entries)
        found: Iterable[tuple[int, int | None, ShellCommand | None]]
        if invocation is None:
            found = ((index, answers.get(index), None) for index in hits)
        else:
            found = _commands_run(r.entries, hits, answers, invocation, pattern)
        for index, answer, command in found:
            entry = r.entries[index]
            out = r.entries[answer] if answer is not None else None
            out_meta = (out.metadata or {}) if out is not None else {}
            # Every provider marks only failure; an output without the flag
            # is one that succeeded, and no output at all says nothing.
            is_error = bool(out_meta.get("is_error")) if out is not None else None
            if args.errors and not is_error:
                continue
            if args.count_by:
                if command is None:
                    start = hits[index].offsets[0] + len(pattern)
                    word = _word_after(entry.text, start)
                else:
                    following = command.after(invocation) or ("",)
                    word = following[0] or "(none)"
                words[word] = words.get(word, 0) + 1
                continue
            ran = {}
            if command is not None:
                ran["command"] = _clip_to(command.text, args.clip)
            calls.append(
                {
                    "id": canonical_id(r.session),
                    "entry_index": index,
                    "timestamp": entry_time(entry),
                    "tool": _tool_name(entry),
                    **ran,
                    "input": _clip_to(entry.text, args.clip),
                    "input_chars": len(entry.text),
                    "result_index": answer,
                    "result": _clip_to(out.text, args.clip) if out else None,
                    "result_chars": len(out.text) if out else None,
                    "is_error": is_error,
                    "exit_code": out_meta.get("exit_code"),
                }
            )
    skipped = [r for r in results if r.unreadable]
    counts = sorted(
        ({"word": w, "count": n} for w, n in words.items()),
        key=lambda c: (-c["count"], c["word"]),
    )
    if args.limit is not None:
        rows = counts if args.count_by else calls
        what = "calls" if invocation is None else "commands"
        what = "words" if args.count_by else what
        kept = _limited(rows, args.limit)
        if len(kept) < len(rows):
            warnings.append(
                f"--limit {args.limit} kept {len(kept)} of {len(rows)} {what}; "
                "omit it for every one"
            )
        if args.count_by:
            counts = kept
        else:
            calls = kept
    if args.format == "text":
        if args.count_by:
            for c in counts:
                print(f"{c['count']}\t{' '.join(c['word'].split())}")
        else:
            for c in calls:
                print(
                    "\t".join(
                        (
                            c["timestamp"],
                            c["id"],
                            str(c["entry_index"]),
                            c["tool"],
                            " ".join(c.get("command", c["input"]).split()),
                        )
                    )
                )
                if c["result"] is None:
                    print("  -> (no result recorded)")
                else:
                    flag = " [error]" if c["is_error"] else ""
                    print(f"  ->{flag} {' '.join(c['result'].split())}")
        if not (counts if args.count_by else calls):
            print("no calls matched", file=sys.stderr)
        _report_warnings_stderr(warnings)
        _report_skipped_stderr(skipped)
        return 0
    payload: dict = {
        "pattern": pattern,
        **({"command": args.invocation} if invocation is not None else {}),
        **({"session": [canonical_id(s) for s in named]} if named else {}),
        "tool": args.tool,
        "errors": args.errors,
        "filters": _filters_dict(args),
        "calls": calls,
        "skipped": _skipped_list(skipped),
        "warnings": warnings,
    }
    if args.count_by:
        payload["counts"] = counts
    if args.format == "jsonl":
        _print_jsonl(payload, "counts" if args.count_by else "calls")
    else:
        print(json.dumps(payload, indent=2))
    return 0


def cmd_messages(args) -> int:
    roles = _parse_roles(args.role) or ["user"]
    clip = _resolve_clip(args)
    if args.output:
        _check_writable(Path(args.output), args.overwrite)
    warnings: list[str] = []
    discovered = _discover(args)
    bounds = _resolve_bounds(discovered, args, warnings, by_message=True)
    candidates = apply_filters(
        discovered, args, bounds=bounds, apply_limit=False, warnings=warnings
    )
    resumed = {
        (s.provider, s.id): s.continued_from for s in discovered if s.continued_from
    }
    found, skipped = _messages_in(
        candidates, bounds, args, set(roles), resumed, warnings
    )
    # Ties go by session and place, so that the order is the same every time.
    found.sort(key=lambda m: (m[0], canonical_id(m[1]), m[2]))
    if args.sort == "recent":
        found.reverse()
    if args.limit is not None:
        if len(found) > args.limit >= 0:
            warnings.append(
                f"--limit {args.limit} kept {args.limit} of {len(found)} messages; "
                "omit it for every one"
            )
        found = _limited(found, args.limit)
    messages = []
    for _, s, index, entry in found:
        text = _as_typed(entry)
        # A record's stamp can be anything JSON holds. One that is no time is
        # none here too, as it was when the message was placed.
        timed = _parse_ts(entry.timestamp) is not None
        messages.append(
            {
                "id": canonical_id(s),
                "provider": s.provider,
                "cwd": s.cwd,
                "repository": s.repository,
                "subagent_kind": s.subagent_kind,
                "entry_index": index,
                "role": entry.role,
                "timestamp": entry.timestamp if timed else None,
                "text": _clip_entry(text, clip),
                "text_chars": len(text),
            }
        )
    if args.format == "text":
        content = "\n".join(
            "\t".join(
                (
                    m["timestamp"] or "-",
                    m["id"],
                    str(m["entry_index"]),
                    m["role"],
                    " ".join(m["text"].split()),
                )
            )
            for m in messages
        )
    else:
        payload = {
            "roles": roles,
            "no_commands": args.no_commands,
            "clip": clip,
            "filters": _filters_dict(args),
            "messages": messages,
            "skipped": _skipped_list(skipped),
            "warnings": warnings,
        }
        if args.format == "jsonl":
            content = _jsonl(payload, "messages")
        else:
            content = json.dumps(payload, indent=2)
    if args.output:
        _write_text_atomic(Path(args.output), content and content + "\n")
        confirmation = {
            "written": args.output,
            "records": len(messages),
            "skipped": _skipped_list(skipped),
            "warnings": warnings,
        }
        text = args.format == "text"
        print(f"wrote {args.output}" if text else json.dumps(confirmation))
    elif content:
        print(content)
    if args.format == "text":
        if not messages:
            print("no messages matched", file=sys.stderr)
        _report_warnings_stderr(warnings)
        _report_skipped_stderr(skipped)
    return 0


def _messages_in(
    sessions: list[Session],
    bounds: _Bounds,
    args,
    roles: set[str],
    resumed: dict[tuple[str, str], str],
    warnings: list[str],
) -> tuple[list[tuple[datetime, Session, int, TranscriptEntry]], list]:
    """The messages of *sessions* that the window and the roles keep, each
    with the time that places it, and the sessions that could not be read.

    One that several sessions hold, with the same role, time and text, is
    given once, as the first session's. Of 8,206 user messages in 3,213
    sessions, 120 were such copies (2026-12-22), and all were one thing said
    once: 103 a workflow's relay of the person's request to each of its
    agents, 8 a prompt put to several Pi models at once, 3 a Codex /review,
    which its reviewer's session records too, and 6 the history that a Claude
    conversation resumed into a new file starts with. Two alike in one
    session stay, as get shows them: parallel calls answer alike at one time.
    Not caught: three old Codex forks, whose copy of the history has times of
    its own.

    What nobody typed is a copy only within one conversation, whose files
    *resumed* links. That one copied 251 replies and tool entries, and 5 more
    were alike by chance: sessions started together by a script, each told in
    the same millisecond that the usage limit was reached, or each reading
    the same file.

    Every entry of a session is loaded to keep a few of them. Reading only
    the wanted entries' bytes, by the sizes in the cache's index, would halve
    that: over 60 days, 1,097 cached sessions and 246 MB of text, 0.14 s for
    0.28 s, in a command that takes 0.84 (2026-12-22). Not worth a second way
    to read a session."""
    found = []
    skipped = []
    partial = []
    untimed = unplaced = copies = 0
    first: dict[tuple, Session] = {}

    def said_first(s: Session, conversation: tuple, entry: TranscriptEntry) -> Session:
        among = None if entry.role == "user" else conversation
        return first.setdefault((among, entry.role, entry.timestamp, entry.text), s)

    # What an anchor starts after, or stops before, is not said again by
    # another file that has it at the same time, whether the filters keep the
    # anchor's own or not, and whichever of the two said it first.
    for anchor in (bounds.after_entry, bounds.before_entry):
        if anchor is not None:
            conversation = _first_file(anchor.session, resumed)
            for entry in anchor.beyond:
                if _parse_ts(entry.timestamp) is not None:
                    said_first(anchor.session, conversation, entry)
    # Nor is that of a session left out whole.
    left_out = {id(s) for s in bounds.leave_out}
    cache_entries(sessions)
    for s in sorted([*sessions, *bounds.leave_out], key=_said_it_first):
        try:
            transcript = load_transcript(s)
        except (TranscriptUnreadable, OSError) as exc:
            if id(s) not in left_out:
                skipped.append(
                    SessionSearchResult(s, unreadable=True, warnings=[str(exc)])
                )
            continue
        if transcript.warnings and id(s) not in left_out:
            partial.append(canonical_id(s))
        conversation = _first_file(s, resumed)
        for i, entry in enumerate(transcript.entries):
            if not entry_matches_roles(entry, roles):
                continue
            said = _parse_ts(entry.timestamp)
            owner = s if said is None else said_first(s, conversation, entry)
            if id(s) in left_out:
                continue
            when = said or _session_time(s)
            if not bounds.holds_message(s, i, when):
                unplaced += when is None
                continue
            if args.no_commands and is_command_noise(entry):
                continue
            if owner is not s:
                copies += 1
                continue
            untimed += said is None
            found.append((when or _NO_TIME, s, i, entry))
    if partial:
        warnings.append(
            f"{len(partial)} session(s) did not parse whole, so messages of "
            f"theirs may be missing (`get ID` says what was skipped): "
            f"{_id_sample(partial)}"
        )
    if copies:
        warnings.append(
            f"left out {copies} copies of messages that another session said "
            f"first, at the same time in the same words"
        )
    if untimed:
        warnings.append(
            f"{untimed} message(s) have no time of their own and are placed by "
            f"their session's last activity"
        )
    if unplaced:
        warnings.append(
            f"date filters excluded {unplaced} message(s) with no time, in a "
            f"session with none either; they cannot be placed inside or outside "
            f"the requested window"
        )
    return found, skipped


_NO_TIME = datetime.min.replace(tzinfo=UTC)


def _first_file(s: Session, resumed: dict[tuple[str, str], str]) -> tuple[str, str]:
    """The file the conversation in *s* began in: the same for every file it
    was resumed into, whichever of them the filters keep."""
    first = (s.provider, s.id)
    seen = {first}
    while (before := resumed.get(first)) and (s.provider, before) not in seen:
        first = (s.provider, before)
        seen.add(first)
    return first


def _said_it_first(s: Session) -> tuple:
    """Puts the session a message was said in before those that hold a copy.

    A person's session before a subagent's, then the older. A resumed
    conversation's new file starts when the old one did, having copied it, so
    there the one that continues another comes second."""
    return (
        bool(s.subagent_kind),
        s.created_at or "",
        s.continued_from is not None,
        s.updated_at or "",
        s.id,
    )


def _as_typed(entry: TranscriptEntry) -> str:
    """*entry*'s text, less the skill file Pi puts in place of a command:
    81% of all the user text in Pi's sessions here, and nobody typed it."""
    skill = pi_skill_invocation(entry.text) if entry.role == "user" else None
    if skill is None:
        return entry.text
    name, end = skill
    return f"/skill:{name} {entry.text[end:].strip()}".rstrip()


def _named_sessions(
    args, named: list[Session], warnings: list[str]
) -> tuple[list[Session], _Bounds]:
    """The sessions --session names, put in *named*, less any that another
    filter drops -- which is worth a word, since they were asked for."""
    if args.around:
        raise CliError(
            "--around finds sessions and --session names them; pass one",
            code="invalid_filter",
        )
    # An --after or --before anchor need not be one of them, so it is looked up
    # among everything discovered and not only what was named.
    anchors = [ident for ident in (args.after, args.before) if ident]
    discovered = _discover_for_idents([*args.session, *anchors])
    for ident in args.session:
        s = resolve_session(discovered, ident)
        if all(s is not prev for prev in named):
            named.append(s)
    bounds = _resolve_bounds(discovered, args, warnings)
    kept = apply_filters(
        named,
        argparse.Namespace(
            **{**vars(args), "include_current": True, "no_ignore": True}
        ),
        bounds=bounds,
        apply_limit=False,
        warnings=warnings,
    )
    if dropped := [canonical_id(s) for s in named if all(s is not k for k in kept)]:
        warnings.append(
            f"the other filters dropped {', '.join(dropped)}, which --session named"
        )
    return kept, bounds


def _pattern_is_an_id(sessions: list[Session], args) -> str | None:
    """A warning for a PATTERN that names a session, which calls only ever
    matches as text: the answer is whoever mentioned the id, and it looks
    like an answer to the question that was meant."""
    pattern = args.pattern.strip()
    provider, colon, raw = pattern.partition(":")
    if not colon:
        provider, raw = "", pattern
    if len(pattern) < 6 or not raw:
        return None
    ids = [s for s in sessions if s.id.startswith(raw) and provider in ("", s.provider)]
    exact = [s for s in ids if s.id == raw]
    handles = sorted(canonical_id(s) for s in exact or ids)
    # A word that begins a whole family of ids ("agent-") is a word.
    if not 1 <= len(handles) <= 5:
        return None
    named = "the id" if exact else "the start of the id"
    command = ["session-browser", "calls"]
    for handle in handles:
        command += ["--session", handle]
    if args.invocation is not None:
        command += ["--command", args.invocation]
    if args.tool:
        command += ["--tool", args.tool]
    return (
        f"{pattern!r} is {named} of {', '.join(handles)}, but PATTERN is matched "
        f"as text and finds only calls that mention it; for the session's own "
        f"calls: {shlex.join(command)}"
    )


def _all_tool_entries(session: Session) -> SessionSearchResult:
    """What a search that every tool entry matched would return."""
    try:
        t = load_transcript(session)
    except (TranscriptUnreadable, OSError) as exc:
        return SessionSearchResult(session, unreadable=True, warnings=[str(exc)])
    matches = [
        EntryMatch(i, e, []) for i, e in enumerate(t.entries) if e.role == "tool"
    ]
    return SessionSearchResult(
        session, matches=matches, entries=t.entries, warnings=t.warnings
    )


def _parse_invocation(value: str | None) -> list[str] | None:
    """--command's value as the binary's basename and the words after it."""
    if value is None:
        return None
    # Here and not at the top, as in _commands_run.
    from .shell_commands import program

    try:
        words = shlex.split(value)
    except ValueError:  # an unbalanced quote
        words = value.split()
    name = program(words[0]) if words else ""
    if not name:
        raise CliError("--command needs the name of a command", code="invalid_query")
    return [name, *words[1:]]


def _tool_name(entry: TranscriptEntry) -> str:
    return str((entry.metadata or {}).get("tool") or "")


def _commands_run(
    entries: list[TranscriptEntry],
    calls: Iterable[int],
    answers: dict[int, int],
    invocation: list[str],
    pattern: str | None,
) -> list[tuple[int, int | None, ShellCommand]]:
    """Every command in the *calls* that runs *invocation*, and whose own text
    contains *pattern*: (its call's entry index, its result's, the command)."""
    # Here and not at the top: compiling the splitter's patterns takes 3 ms of
    # the 60 it takes to import this module, and no other command needs it.
    from .shell_commands import call_scripts, split_script

    wanted = normalize_match_text(pattern or "")
    if pattern and not wanted:
        return []  # only characters the matcher drops, which match nothing
    scripts: list[tuple[int, str]] = []
    commands: list[list[ShellCommand]] = []
    for index in calls:
        entry = entries[index]
        # Case is the matcher's to ignore and ours to mind. Checking for the
        # name first also spares nearly every script the split: a short name
        # is somewhere in the text of far more calls than run it.
        if invocation[0] not in entry.text:
            continue
        for script in call_scripts(_tool_name(entry), entry.text):
            if invocation[0] not in script:
                continue
            ran = [
                c
                for c in split_script(script)
                if c.after(invocation) is not None
                and wanted in normalize_match_text(c.text)
            ]
            if ran:
                scripts.append((index, script))
                commands.append(ran)
    failures = _codex_failures(entries, scripts)
    return [
        (index, failures.get(n, answers.get(index)), command)
        for n, (index, _) in enumerate(scripts)
        for command in commands[n]
    ]


def _codex_failures(
    entries: list[TranscriptEntry], scripts: list[tuple[int, str]]
) -> dict[int, int]:
    """{position in *scripts*: the index of the entry that says it failed}.

    *scripts* are (call's entry index, script) in transcript order. A Codex
    exec call runs a batch of them and its output only ever says "Script
    completed"; one that failed is recorded as an entry of its own, which
    names the script and not the call. So it belongs to the call it directly
    follows, when that ran this text or text code could have made into it, and
    else to the latest call before it that ran this very text: the entry can
    come after later calls, when the command outlived the wait for it. Text
    left partly to code is no evidence that far back."""
    failed: dict[int, int] = {}
    unanswered: dict[str, list[int]] = {}
    batch: list[int] = []
    following = 0
    if not any(_tool_name(entries[index]) == "exec" for index, _ in scripts):
        return failed
    for i, entry in enumerate(entries):
        meta = entry.metadata
        if entry.role != "tool" or not meta:
            continue
        if meta.get("kind") == "call" and meta.get("tool") == "exec":
            batch = []
            while following < len(scripts) and scripts[following][0] <= i:
                if scripts[following][0] == i:
                    unanswered.setdefault(scripts[following][1], []).append(following)
                    batch.append(following)
                following += 1
        elif meta.get("kind") == "command":
            code = meta.get("exit_code")
            status = "failed" if code is None else f"exit {code}"
            recorded = entry.text.partition(f" [{status}]")[0]
            same = unanswered.get(recorded, [])
            while same and same[-1] in failed:
                same.pop()
            ran = same[-1] if same else None
            if ran not in batch:
                fits = (
                    n
                    for n in batch
                    if n not in failed and _could_be(scripts[n][1], recorded)
                )
                ran = next(fits, ran)
            if ran is not None:
                failed[ran] = i
    return failed


_UNKNOWN_PART = re.compile(r"\$\{[^{}]*\}")


def _could_be(script: str, recorded: str) -> bool:
    """Whether *recorded* is what *script* became once code had filled in its
    ``${...}`` parts and, for a stored helper, put its own commands first."""
    first, *rest = _UNKNOWN_PART.split(script)
    end = "" if rest else r"\Z"
    found = re.search(rf"(?:\A|[;&\n]) *{re.escape(first)}{end}", recorded)
    if found is None:
        return False
    at = found.end()
    for piece in rest[:-1]:
        at = recorded.find(piece, at)
        if at < 0:
            return False
        at += len(piece)
    return not rest or recorded.endswith(rest[-1], at)


def _pair_tool_outputs(entries) -> dict[int, int]:
    """{call entry index: the output entry index that answered it}.

    By id where the provider records one on both sides (Claude, which writes
    no entry for an empty result, so order would pair every later call with
    the wrong output). Otherwise by order: a call's output follows it, and
    parallel calls are answered in the order they were made, so an output
    answers the oldest unanswered call before it -- of its own tool, when
    the output names one. Codex writes an output for every call, even a
    silent command's carries its exit header, so order is sound there."""
    pending: list[int] = []
    by_id: dict[str, int] = {}
    answered: dict[int, int] = {}
    for i, e in enumerate(entries):
        meta = e.metadata
        if e.role != "tool" or not meta:
            continue
        kind = meta.get("kind")
        if kind == "call":
            call_id = meta.get("id")
            if call_id:
                by_id[call_id] = i
            else:
                pending.append(i)
        elif kind == "output":
            call_id = meta.get("call_id")
            if call_id:
                call = by_id.pop(call_id, None)
                if call is not None:
                    answered[call] = i
                continue
            if not pending:
                continue
            name = meta.get("tool")
            pick = 0
            if name:
                pick = next(
                    (
                        n
                        for n, c in enumerate(pending)
                        if entries[c].metadata.get("tool") == name
                    ),
                    0,
                )
            answered[pending.pop(pick)] = i
    return answered


def _word_after(text: str, start: int) -> str:
    """The first word after *start*, stripped of quoting; '' at the end."""
    rest = text[start:].lstrip(" \t\"'")
    word = rest.split(None, 1)[0] if rest.split(None, 1) else ""
    return word.strip("\"',;)(}{[]\\") or "(none)"


def _clip_to(text: str, limit: int) -> str:
    if limit == 0 or len(text) <= limit:
        return text
    return text[:limit] + f"… [clipped {len(text) - limit} chars]"


def _first_said(r):
    """The first match in an entry a person or agent wrote (user or
    assistant), among the matches --role kept; None if only tools matched."""
    for m in r.matches:
        if m.entry.role == "user" or m.entry.role == "assistant":
            return m
    return None


def _first_said_time(r) -> datetime | None:
    """When _first_said's entry was written, or None when it was not stamped.
    From the entry search already holds: nothing is read for it."""
    m = _first_said(r)
    return None if m is None else _parse_ts(m.entry.timestamp)


def _keep_matches_in_roles(results, roles: set[str]) -> None:
    """Narrow every result's matches to entries of *roles*, in place.

    Everything downstream reads ``matches`` and ``match_count``, so once this
    has run, selection, --sort matches, first/last_match, match_roles and the
    snippets all count only those entries without each having to be told.
    Tool output dominates raw hits -- agents re-reading a README, a tracker
    listing -- so without this the most-QUOTED session ranked first and
    --sort oldest found the earliest quote: in one run, a pyproject.toml read
    answered "the earliest session mentioning" a project.

    Free: search parses every candidate and keeps every match whatever the
    mode, so the roles are already known and nothing is read again.
    """
    for r in results:
        if r.matches:
            r.matches = [m for m in r.matches if entry_matches_roles(m.entry, roles)]
            r.match_count = sum(len(m.offsets) for m in r.matches)


def _keep_after_entry(results, anchor: _Anchor, queries, *, trim: bool = False) -> None:
    """Narrow the --after SESSION:ENTRY session's matches to those after the
    entry, in place, and with *trim* the entries it carries as well.

    As with _keep_matches_in_roles, everything downstream then counts only
    those. A deferred match is loaded first: the scan that settled it says
    the session holds the phrase, not where. That is one load more than
    --limit's own rows cost, and only for a search given such an anchor.
    """
    for i, r in enumerate(results):
        if r.session is not anchor.session:
            continue
        if r.deferred:
            [r] = search_each([r.session], queries, keep_entries=trim)
            results[i] = r
        r.matches = [m for m in r.matches if m.entry_index > anchor.entry]
        r.match_count = sum(len(m.offsets) for m in r.matches)
        if trim and r.entries:
            r.entries = r.entries[anchor.entry + 1 :]
        return


def _entries_carried(r) -> range:
    """Absolute indices of the entries a full-mode result carries: every one,
    unless _keep_after_entry trimmed it, and then the last so many."""
    return range(r.total_entries - len(r.entries), r.total_entries)


def _full_markdown(r) -> str:
    """A full-mode result as Markdown; its header says which entries these
    are when --after SESSION:ENTRY left only part of the session."""
    t = Transcript(r.session, r.entries or [], r.warnings)
    if not r.entries or len(r.entries) == r.total_entries:
        return render_markdown(t)
    carried = _entries_carried(r)
    return render_markdown(
        t, total_entries=r.total_entries, entry_range=(carried[0], carried[-1])
    )


def _write_search_artifacts(
    args, matched, skipped, warnings=None, *, anchor_ts=None, summary_map=None
) -> int:
    """Write manifest.json (+ one Markdown transcript per result in full
    mode). All target paths are checked before anything is written."""
    out_dir = Path(args.output_dir)
    planned: list[tuple[Path, str]] = []
    items = []
    for r in matched:
        item = _result_item(
            args, r, include_entries=False, anchor_ts=anchor_ts, summary_map=summary_map
        )
        if args.mode == "full":
            fname = (
                f"{_filename_part(r.session.provider)}-"
                f"{_filename_part(r.session.id)}.md"
            )
            planned.append((out_dir / fname, _full_markdown(r)))
            item["file"] = fname
        items.append(item)
    manifest = {
        "query": _query_value(args),
        "mode": args.mode,
        "filters": _filters_dict(args),
        **_roles_echo(args),
        "generated_at": datetime.now(UTC).isoformat(),
        "results": items,
    }
    if skipped:
        manifest["skipped"] = _skipped_list(skipped)
    if warnings:
        manifest["warnings"] = warnings
    manifest_path = out_dir / "manifest.json"
    planned.append((manifest_path, json.dumps(manifest, indent=2)))
    if not args.overwrite:
        clashes = [str(p) for p, _ in planned if p.exists()]
        if clashes:
            raise CliError(
                "refusing to overwrite: " + ", ".join(clashes) + " (pass --overwrite)",
                code="exists",
                details={"paths": clashes},
            )
    written: list[Path] = []
    try:
        for path, content in planned:
            _write_text_atomic(path, content)
            written.append(path)
    except CliError:
        # Clean up files written in this operation on failure so artifact
        # sets do not remain partially written.
        for p in written:
            with contextlib.suppress(OSError):
                p.unlink(missing_ok=True)
        raise
    summary = {
        "output_dir": str(out_dir),
        "manifest": str(manifest_path),
        "files_written": len(planned),
        "results": len(matched),
    }
    if args.format != "text":
        print(json.dumps(summary))
    else:
        print(f"wrote {len(planned)} file(s) to {out_dir} (manifest: {manifest_path})")
    return 0


def _roles_echo(args) -> dict:
    """{"roles": [...]} when search was narrowed with --role, else {}.

    Its own envelope key, as on `get`, rather than a member of "filters":
    that block is shared with stats, which has no roles to report."""
    roles = _parse_roles(getattr(args, "role", None))
    return {"roles": roles} if roles is not None else {}


def _filters_dict(args) -> dict:
    return {
        "provider": args.provider,
        "repo": args.repo,
        "cwd": args.cwd,
        "exclude_cwd": getattr(args, "exclude_cwd", None),
        "here": getattr(args, "here", False),
        "touches": getattr(args, "touches", None),
        "include_current": getattr(args, "include_current", False),
        "no_ignore": getattr(args, "no_ignore", False),
        "no_subagents": getattr(args, "no_subagents", False),
        "ending": sorted(args.ending) if getattr(args, "ending", None) else None,
        "model": getattr(args, "model", None),
        "since": args.since,
        "until": args.until,
        "after": getattr(args, "after", None),
        "before": getattr(args, "before", None),
        "around": getattr(args, "around", None),
        "window": getattr(args, "window", None),
        "limit": args.limit,
    }


def _skipped_list(skipped) -> list[dict]:
    return [
        {
            "id": canonical_id(r.session),
            "error": r.warnings[0] if r.warnings else "unreadable",
        }
        for r in skipped
    ]


def _report_skipped_stderr(skipped) -> None:
    """Print a skipped-session diagnostic line for each unreadable result."""
    for r in skipped:
        err_msg = r.warnings[0] if r.warnings else "unreadable"
        print(f"skipped {canonical_id(r.session)}: {err_msg}", file=sys.stderr)


def _report_warnings_stderr(warnings) -> None:
    """Print each advisory warning (e.g. --here missing-cwd notes) to stderr."""
    for w in warnings or []:
        print(w, file=sys.stderr)


_DEFAULT_MAX_SNIPPETS = 20


def _snippet_cap(args) -> int:
    """Snippets kept per result; 0 disables. A phrase that hits 500 times
    in one session would otherwise emit 500 snippets — entry-count limits
    don't bound this, so it needs its own cap."""
    if getattr(args, "max_snippets", None) is None:
        return _DEFAULT_MAX_SNIPPETS
    return args.max_snippets


def _shown_snippets(args, r) -> list[tuple]:
    """(match, snippet text) for each snippet a result shows, in match order.

    At most --max-snippets of them, and never the same passage twice from
    one entry. A tool output that prints a file twice -- AGENTS.md read once
    by name and once through its CLAUDE.md symlink -- matches twice, and the
    two windows around those matches are character-for-character identical:
    the second says nothing the first did not and spends a slot of the cap.
    A match lying inside a window already shown from its entry is skipped
    too: it is on screen already. Both kinds still count in match_count, so
    they land in snippets_omitted. Built per returned result, outside any
    scan loop.
    """
    cap = _snippet_cap(args)
    shown: list[tuple] = []
    seen: set[tuple[int, str]] = set()
    # Windows already shown, per entry. A match lying wholly inside one is
    # already on screen: several phrases OR'd together, or one repeated
    # within a sentence, otherwise each re-showed the same passage, which two
    # agents in a dogfood run reported as near-duplicate snippets.
    windows: dict[int, list[tuple[int, int]]] = {}
    context = args.context
    for m in r.matches:
        width = len(m.query)
        for off in m.offsets:
            if cap and len(shown) >= cap:
                return shown
            spans = windows.setdefault(m.entry_index, [])
            if any(a <= off and off + width <= b for a, b in spans):
                continue
            text = make_snippet(m.entry.text, off, width, context)
            if (m.entry_index, text) in seen:
                continue
            seen.add((m.entry_index, text))
            spans.append((off - context, off + width + context))
            shown.append((m, text))
    return shown


def _result_item(
    args, r, *, include_entries: bool, anchor_ts=None, summary_map=None
) -> dict:
    item = session_to_dict(r.session)
    item["match_count"] = r.match_count
    item["total_entries"] = r.total_entries
    summary_hits = (summary_map or {}).get(canonical_id(r.session))
    if summary_hits:
        # The phrase(s) found in the session's summary — a session can
        # match by summary alone (match_count 0, no snippets).
        item["summary_matches"] = summary_hits
    if anchor_ts is not None:
        ts = _session_time(r.session)
        item["offset"] = _signed_offset(ts, anchor_ts) if ts else None
    if r.matches:
        # Entry indices of the first/last matching entry: where in the
        # session the topic lives, and direct targets for `get --entries`.
        item["first_match"] = r.matches[0].entry_index
        item["last_match"] = r.matches[-1].entry_index
        # Who said it, counted from every match rather than the capped
        # snippets, and where the people in the session -- not the tools --
        # first and last said it. Built per returned result from matches
        # search already holds: no extra read, and outside any scan loop.
        roles: dict[str, int] = {}
        authored = []
        for m in r.matches:
            role = m.entry.role
            roles[role] = roles.get(role, 0) + len(m.offsets)
            if role == "user" or role == "assistant":
                authored.append(m.entry_index)
        item["match_roles"] = dict(sorted(roles.items()))
        item["first_authored_match"] = authored[0] if authored else None
        item["last_authored_match"] = authored[-1] if authored else None
        first = _first_said(r)
        item["first_said_at"] = entry_time(first.entry) or None if first else None
    if r.warnings:
        item["parse_warnings"] = r.warnings
    multi = len(args.query) > 1
    if args.mode in ("snippets", "full"):
        snippets = [
            {
                "role": m.entry.role,
                "entry_index": m.entry_index,
                **({"query": m.query} if multi else {}),
                "text": text,
            }
            for m, text in _shown_snippets(args, r)
        ]
        item["snippets"] = snippets
        omitted = r.match_count - len(snippets)
        if omitted > 0:
            item["snippets_omitted"] = omitted
    if include_entries and r.entries is not None:
        t = Transcript(r.session, r.entries, r.warnings)
        carried = list(_entries_carried(r))
        item["entries"] = transcript_to_dict(t, entry_indices=carried)["entries"]
    return item


def _query_value(args):
    """Payload/manifest "query": the plain string for a single phrase
    (stable legacy shape), the list when several were OR'd."""
    return args.query[0] if len(args.query) == 1 else args.query


def _search_payload(
    args, matched, skipped, warnings=None, *, anchor_ts=None, summary_map=None
) -> dict:
    payload = {
        "query": _query_value(args),
        "mode": args.mode,
        "filters": _filters_dict(args),
        **_roles_echo(args),
        "results": [
            _result_item(
                args,
                r,
                include_entries=(args.mode == "full"),
                anchor_ts=anchor_ts,
                summary_map=summary_map,
            )
            for r in matched
        ],
    }
    if skipped:
        payload["skipped"] = _skipped_list(skipped)
    if warnings:
        payload["warnings"] = warnings
    return payload


def _print_search_text(args, matched, *, anchor_ts=None, summary_map=None) -> None:
    for r in matched:
        line = (
            f"{canonical_id(r.session)}\t{r.match_count}\t{r.session.updated_at or '-'}"
        )
        if anchor_ts is not None:
            ts = _session_time(r.session)
            line += f"\t{_signed_offset(ts, anchor_ts) if ts else '-'}"
        summary_hits = (summary_map or {}).get(canonical_id(r.session))
        tag = "\t[summary match]" if summary_hits else ""
        print(f"{line}\t{_summary_cell(r.session)}{tag}")
        if args.mode == "snippets":
            shown = _shown_snippets(args, r)
            for m, snip in shown:
                # get's own role-filtered shape, so the index can go straight
                # back to get --entries without a JSON detour.
                print(f"  [{m.entry_index}] {m.entry.role}: {snip}")
            if r.match_count > len(shown):
                print(
                    f"  … {r.match_count - len(shown)} more snippet(s) "
                    f"omitted (--max-snippets, or a passage already shown)"
                )
            print()
        elif args.mode == "full":
            print()
            print(_full_markdown(r))


# ---------------------------------------------------------------------------
# stats — at-a-glance dashboard over the (filtered) session history
# ---------------------------------------------------------------------------

_SPARK_LEVELS = "▁▂▃▄▅▆▇█"
_BAR_WIDTH = 24


def _sparkline(counts: list[int]) -> str:
    """One glyph per bucket, scaled to the peak. Zero days render as a
    middle dot so quiet stretches stay visually distinct from low activity."""
    peak = max(counts, default=0)
    if peak == 0:
        return "·" * len(counts)
    n = len(_SPARK_LEVELS)
    return "".join(
        "·" if c == 0 else _SPARK_LEVELS[min(n - 1, (c * n - 1) // peak)]
        for c in counts
    )


_INT_ARRAY_RE = re.compile(r"\[\n\s+-?\d+(?:,\n\s+-?\d+)*\n\s*\]")


def _jsonl(payload: dict, records_key: str) -> str:
    """The envelope on one line, then one record per line.

    Pretty-printed JSON is the wrong shape for the line tools agents reach
    for: measured over real usage, 18 of 28 replayed `--format json | head -N`
    calls produced more lines than the cap, so the agent got JSON cut
    mid-object and nothing said so. Here a line is a record, so `| head -N`
    keeps N - 1 whole ones. The envelope comes first, so a cut keeps the
    counts and warnings, and its "records" says how many lines follow it --
    which turns a truncation into something the reader can see.
    """
    records = payload.pop(records_key)
    payload["records"] = len(records)
    return "\n".join([json.dumps(payload), *(json.dumps(r) for r in records)])


def _print_jsonl(payload: dict, records_key: str) -> None:
    print(_jsonl(payload, records_key))


def _compact_int_arrays(text: str) -> str:
    """Collapse pretty-printed integer arrays onto one line.

    json.dumps has no per-value formatting, so `activity.counts` printed one
    integer per line: a 45-day window was 45 lines, and `| head -N` — which
    is close to universal agent behaviour on a JSON tool — landed inside the
    array, where the fragment is silently misleading rather than obviously
    cut. Rewriting the rendered text is safe: json escapes newlines inside
    strings, so a literal newline is always indentation and this pattern
    cannot match data.
    """
    return _INT_ARRAY_RE.sub(lambda m: re.sub(r"\s+", "", m.group(0)), text)


def cmd_stats(args) -> int:
    if args.days <= 0:
        raise CliError("--days must be > 0", code="invalid_filter")
    if args.top < 0:
        raise CliError("--top must be >= 0", code="invalid_filter")
    warnings: list[str] = []
    sessions = apply_filters(
        _discover(args), args, apply_limit=False, warnings=warnings
    )
    if args.limit is not None:
        dropped = sessions[max(args.limit, 0) :]
        sessions = _limited(sessions, args.limit)
        if dropped:
            warnings.append(_truncation_warning(args, dropped))

    # Activity buckets over local calendar days so "today" means the user's
    # today, not UTC's. Sessions outside the window still count everywhere else.
    today = datetime.now().astimezone().date()
    start = today - timedelta(days=args.days - 1)
    counts = [0] * args.days

    provider_counts: dict[str, int] = {}
    provider_last: dict[str, datetime] = {}
    cwd_counts: dict[str, int] = {}
    times: list[datetime] = []
    # Subagents are 9.3% of a real corpus and share their parent's cwd
    # exactly, so no other filter separates them and nothing here would
    # otherwise say they exist. Counted rather than hidden: sampling
    # parent/child pairs, a median 49% of a child's vocabulary is absent
    # from its parent, so they are real work and not duplicates of it.
    subagent_kinds: dict[str, int] = {}
    linked = unlinked = unknown = 0
    # Per inferred project name, which is what folds a project's worktree
    # directories together: one project appeared as 9 cwds in top_cwds. The
    # question it answers -- which projects had work, with which providers --
    # used to take a 60 KB `list` and a hand-written group-by.
    projects: dict[str, list] = {}  # name -> [count, subagents, {provider: n}]
    for s in sessions:
        provider_counts[s.provider] = provider_counts.get(s.provider, 0) + 1
        name = (s.repository or "").strip()
        if name:
            proj = projects.get(name)
            if proj is None:
                proj = projects[name] = [0, 0, {}, None]
            proj[0] += 1
            if s.subagent_kind:
                proj[1] += 1
            proj[2][s.provider] = proj[2].get(s.provider, 0) + 1
        if s.subagent_kind is None:
            unknown += 1
        elif s.subagent_kind:
            subagent_kinds[s.subagent_kind] = subagent_kinds.get(s.subagent_kind, 0) + 1
            if s.parent_id:
                linked += 1
            else:
                unlinked += 1
        cwd = (s.cwd or "").strip()
        if cwd:
            cwd_counts[cwd] = cwd_counts.get(cwd, 0) + 1
        ts = _session_time(s)
        if ts is None:
            continue
        times.append(ts)
        if name and (proj[3] is None or ts > proj[3]):
            proj[3] = ts
        prev = provider_last.get(s.provider)
        if prev is None or ts > prev:
            provider_last[s.provider] = ts
        try:
            day = ts.astimezone().date()
        except (OverflowError, OSError):
            # 0001-01-01, a common zero time: outside any window. Windows
            # cannot say the local day of anything before 1970.
            continue
        if start <= day <= today:
            counts[(day - start).days] += 1

    total = len(sessions)
    providers = [
        {
            "provider": p,
            "count": n,
            "percent": round(100 * n / total) if total else 0,
            # Deliberately updated_at, the name session rows use, and not a
            # second spelling of it: one concept had two names across this
            # CLI, and reading the wrong one returned None instead of
            # raising, so a sweep looked like it had worked.
            "updated_at": (
                provider_last[p].isoformat() if p in provider_last else None
            ),
        }
        for p, n in sorted(provider_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    top_cwds = sorted(cwd_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    # Key order is part of the contract: agents pipe JSON through `head`, so
    # the blocks that answer a question come first and the request echo goes
    # last. See _compact_int_arrays for the other half of that.
    payload: dict = {"total": total}
    if warnings:
        payload["warnings"] = warnings
    # What this total is a count *of*, stated in the payload rather than left
    # to the reader. `list` opens the transcripts it returns and names the
    # unreadable ones in `warnings`; `stats` is forbidden from opening any
    # (see the cli.stats guard in docs/perf_budgets.json), so it aggregates
    # corrupt and empty records into the number silently. That is the correct
    # trade — the fix is not to breach the guard, it is to stop the number
    # claiming more than it knows. A constant string costs no file opens.
    payload["transcript_health"] = "not_checked"
    payload["activity"] = {
        "days": args.days,
        "start": start.isoformat(),
        "end": today.isoformat(),
        "counts": counts,
    }
    payload["providers"] = providers
    payload["subagents"] = {
        "total": linked + unlinked,
        # Of those, how many name the session that spawned them. The rest
        # are subagents whose provider recorded no parent -- Codex "review"
        # and "guardian" threads carry none anywhere, so "is a subagent" and
        # "has a known parent" have to stay separate numbers.
        "linked": linked,
        "unlinked": unlinked,
        # Sessions from a provider that exposes no link at all, so they are
        # neither known to be subagents nor known not to be.
        "unknown": unknown,
        "kinds": [
            {"kind": k, "count": n}
            for k, n in sorted(subagent_kinds.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
    }
    ranked = sorted(projects.items(), key=lambda kv: (-kv[1][0], kv[0]))
    payload["projects"] = [
        {
            "repository": name,
            "count": count,
            "subagents": subs,
            "providers": dict(sorted(by.items(), key=lambda kv: (-kv[1], kv[0]))),
            "updated_at": last.isoformat() if last else None,
        }
        for name, (count, subs, by, last) in ranked[: args.top]
    ]
    payload["top_cwds"] = [{"cwd": c, "count": n} for c, n in top_cwds[: args.top]]
    payload["oldest"] = min(times).isoformat() if times else None
    payload["newest"] = max(times).isoformat() if times else None
    payload["filters"] = _filters_dict(args)
    if args.format == "json":
        print(_compact_int_arrays(json.dumps(payload, indent=2)))
    else:
        _print_stats_text(payload, distinct_cwds=len(cwd_counts))
        _report_warnings_stderr(warnings)
    return 0


def _print_stats_text(payload: dict, *, distinct_cwds: int) -> None:
    total = payload["total"]
    if total == 0:
        print("no sessions match the given filters")
        return
    head = f"{total} sessions · {len(payload['providers'])} providers"
    if distinct_cwds:
        head += f" · {distinct_cwds} directories"
    if payload["oldest"]:
        head += f" · {payload['oldest'][:10]} → {payload['newest'][:10]}"
    print(head)

    print()
    peak = max(p["count"] for p in payload["providers"])
    name_w = max(len(p["provider"]) for p in payload["providers"])
    for p in payload["providers"]:
        bar = "█" * max(1, round(_BAR_WIDTH * p["count"] / peak))
        last = (p["updated_at"] or "")[:10] or "-"
        pct = "<1" if p["percent"] == 0 else str(p["percent"])
        print(
            f"  {p['provider']:<{name_w}}  {bar:<{_BAR_WIDTH}}  "
            f"{p['count']:>5}  {pct:>3}%  last {last}"
        )

    sub = payload["subagents"]
    if sub["total"]:
        print()
        kinds = ", ".join(f"{k['count']} {k['kind']}" for k in sub["kinds"][:4])
        print(f"subagents · {sub['total']} of {total}")
        line = f"  {sub['linked']} linked to a parent"
        if sub["unlinked"]:
            line += f" · {sub['unlinked']} with none recorded"
        print(line)
        if kinds:
            print(f"  {kinds}")
        if sub["unknown"]:
            print(f"  {sub['unknown']} from providers that expose no link")

    act = payload["activity"]
    day_peak = max(act["counts"], default=0)
    print()
    label = f"activity · last {act['days']} days"
    if day_peak:
        label += f" · peak {day_peak}/day"
    print(label)
    print(f"  {_sparkline(act['counts'])}")
    print(f"  {act['start'][5:]} → {act['end'][5:]}")

    if payload["projects"]:
        print()
        print("top projects")
        name_w = max(len(p["repository"]) for p in payload["projects"])
        for p in payload["projects"]:
            by = " · ".join(f"{n} {prov}" for prov, n in p["providers"].items())
            n = p["subagents"]
            subs = f"  ({n} subagent{'' if n == 1 else 's'})" if n else ""
            print(f"  {p['count']:>5}  {p['repository']:<{name_w}}  {by}{subs}")

    if payload["top_cwds"]:
        print()
        print("top working directories")
        for d in payload["top_cwds"]:
            print(f"  {d['count']:>5}  {paths.tilde(d['cwd'])}")
