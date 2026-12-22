"""Deterministic work-accounting for the retrieval hot paths.

Timing cannot police performance in this repository, and that is a measured
conclusion rather than a preference. ``benchmarks/retrieval_compare.py``
already encodes it: it reports ``unresolvable`` rather than pretend a ratio it
cannot resolve is a regression, because a revision's own samples scatter by
more than the effects worth catching. Measured 2026-08-23 on an Apple M1 Pro
(16 GB, macOS 25.6) against a real ``$HOME`` of 1,180 sessions and 873 MB, the
product command run exactly as the comparator runs it and scored with the
comparator's own ``relative_spread()``:

    comparator defaults, 7 repeats, 2 discarded    1% - 21%
    broad query while the machine reclaims memory  up to 50%
    below four samples, where ``relative_spread``
    falls back to the full range                   44% - 67%

Spread tracks how many transcripts a query actually parses -- 42 hits give
2-3%, 1,558 hits give 15-16% -- and, more than anything else, how many samples
the estimator is handed. That last row is no longer a configuration the
comparator will run: re-measured the same way on 2026-08-24, six sample sets
scored 48%-96% at three samples against 5%-14% at the defaults, and a floor
that wide swallowed a synthetic 12% slowdown as ``unresolvable`` in every one
of the six. Earlier revisions of this docstring quoted "over 100%"
with no method attached; that did not reproduce in any configuration tried, on
this revision or on the pre-2026-08-14 code that over-read the corpus, so the
figure is stated here as a band with the conditions that produced it.

A wall-clock threshold in the test suite would therefore still be two bad
things at once -- flaky on changes that cost nothing, and silent on the changes
that matter most, because the regressions actually worth catching here are
individually far below even the 1% floor. The per-row ``if progress is not
None`` branch that prompted this module measured +0.18% against a 0.4-1.0%
spread. Unmeasurable, real, and exactly the kind of thing that accumulates.

So this module does not time anything. It counts *work*: transcripts parsed,
bytes read off the corpus, ripgrep invocations, SQL statements, sessions handed
to the process pool, progress callbacks fired. Those are integers. They are
identical on every machine and every run, they are computed in milliseconds,
and they move the instant someone drops the prefilter, reads a file twice,
routes the wrong shape to worker processes, or makes the CLI pay for a readout
only the TUI displays.

Each counter is pinned to an exact number in ``docs/perf_budgets.json``. Any
movement in either direction fails, because a drop is as much a signal as a
rise -- it usually means a workload stopped exercising the path it was written
to guard. Accepting a change is a deliberate act:

    python -m session_browser.perf_budget bless

which rewrites the budgets file so the new numbers land in the diff and get
argued about in review, instead of eroding quietly.

What this does *not* do is tell you whether a change is fast. It tells you
whether a change altered the amount of work done, which is the question you can
actually answer reliably. When a budget legitimately moves, that is the moment
to reach for ``benchmarks/retrieval_compare.py`` and decide whether the extra
work pays for itself.

Those counters work at the grain of a file, a statement, a parse, so CPU added
*inside* a loop doing the same I/O moves none of them. A second layer covers
most of that: the loop probes below count executed Python opcodes over fixed
inputs -- still a count, still identical on every machine, but fine enough to
see a loop body change. Where a structure was already chosen for this reason it
is also pinned directly; ``row_tick_wrappers`` predates the probes and still
guards that the opencode cursor is wrapped at all.

What remains invisible, stated plainly so nobody trusts a green run further
than it deserves: work that stays inside C. Swapping ``str.find`` for a regex
is about one opcode either way. That residue is a job for code review and for
``benchmarks/retrieval_compare.py``, and no green run here is a substitute for
either.
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import datetime
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from . import (
    compressed,
    discovery,
    entry_cache,
    scan_memo,
    shell_commands,
    touches,
    transcript,
)

BUDGETS_PATH = Path(__file__).resolve().parent.parent / "docs" / "perf_budgets.json"

# Terms chosen so each exercises a different fate in the prefilter. Their
# selectivity is a property of the synthetic corpus below, not of the machine.
QUERY_ABSENT = "zzqabsentzz"  # in no session: nothing may be parsed at all
QUERY_RARE = "kookaburra"  # in a known handful: the prefilter's whole job
QUERY_COMMON = "session"  # in every session: the unavoidable upper bound


# ---------------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------------


@dataclass
class WorkLedger:
    """Thread-safe tallies of work done against the corpus.

    The search path runs probes across a thread pool, so every increment can
    race. A lock rather than an atomic-by-accident idiom keeps that honest:
    these numbers are asserted on exactly, and a lost increment would present
    as a phantom regression on an unrelated change.
    """

    counts: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _muted: bool = field(default=False, repr=False)

    def add(self, name: str, amount: int = 1) -> None:
        with self._lock:
            if not self._muted:
                self.counts[name] = self.counts.get(name, 0) + amount

    @contextlib.contextmanager
    def muted(self) -> Iterator[None]:
        """Run setup that must not be counted as the workload's own work.

        For a workload that measures a steady state: the run that brings the
        entry cache up to date happens inside this, and the run after it is
        the one whose counters are recorded.
        """
        with self._lock:
            self._muted = True
        try:
            yield
        finally:
            with self._lock:
                self._muted = False

    def snapshot(self) -> dict[str, int]:
        """Every counter, including the ones that stayed at zero.

        A counter absent from the report and a counter at zero must not look
        alike: "the CLI fired no progress callbacks" is a guarantee this module
        exists to enforce, and it can only be enforced if the zero is written
        down.
        """
        with self._lock:
            return {name: self.counts.get(name, 0) for name in COUNTERS}


COUNTERS = (
    "corpus_bytes_read",
    "corpus_file_opens",
    "transcripts_parsed",
    "prefilter_file_scans",
    "rg_subprocess_calls",
    "sqlite_connections",
    "sqlite_statements",
    "opencode_sessions_parsed",
    "process_pool_sessions",
    "progress_callbacks",
    "row_tick_wrappers",
    "zst_decompressions",
    "entry_cache_loads",
    "entry_cache_stores",
    "entry_cache_index_opens",
    "entry_cache_bytes_read",
    "process_pool_stores",
    "discovery_scans",
    "scan_memo_hits",
    # A rollout read to learn how its session ended, and what that read
    # consumed -- counted here and not as corpus reads, so that the corpus
    # counters go on meaning what the command's own retrieval read, and the
    # price of printing an ending stays visible on its own line.
    "ending_reads",
    "ending_bytes_read",
)


class _CountingReader:
    """A file object that reports how much of the corpus was consumed.

    Wraps rather than subclasses because the underlying object differs by mode
    (buffered binary reader, text wrapper) and only the read surface needs
    intercepting; everything else delegates untouched so the wrapped code
    cannot tell the difference.
    """

    def __init__(
        self, fh, ledger: WorkLedger, counter: str = "corpus_bytes_read"
    ) -> None:
        self._fh = fh
        self._ledger = ledger
        self._counter = counter

    def read(self, *args, **kwargs):
        data = self._fh.read(*args, **kwargs)
        self._ledger.add(self._counter, len(data))
        return data

    def readline(self, *args, **kwargs):
        data = self._fh.readline(*args, **kwargs)
        self._ledger.add(self._counter, len(data))
        return data

    def readlines(self, *args, **kwargs):
        lines = self._fh.readlines(*args, **kwargs)
        self._ledger.add(self._counter, sum(len(x) for x in lines))
        return lines

    def __iter__(self):
        return self

    def __next__(self):
        line = next(self._fh)
        self._ledger.add(self._counter, len(line))
        return line

    def __enter__(self):
        self._fh.__enter__()
        return self

    def __exit__(self, *exc):
        return self._fh.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._fh, name)


@contextlib.contextmanager
def instrumented(
    ledger: WorkLedger, corpus: Path, *, disable_rg: bool = False
) -> Iterator[None]:
    """Count corpus work for the duration, changing no behaviour.

    Instrumentation lives here and never in the shipped code, which is the
    point: a counter compiled into a hot loop is itself the regression this
    module was written to catch. Everything is patched at the boundary of the
    module under test and restored on exit.

    The one deliberate behavioural override is the process pool, which is
    replaced by a recorder that returns the existing "use threads instead"
    sentinel. Worker processes would take the parse out of this interpreter
    where nothing can see it, and would make the numbers depend on whether the
    host can spawn. Recording the *routing decision* -- how many sessions the
    parent chose to send -- pins the strategy, which is the part a change can
    get wrong; the parsing is then counted in-process as usual.
    """
    real_open = builtins.open
    real_read_bytes = Path.read_bytes
    real_connect = sqlite3.connect
    real_run = transcript.subprocess.run
    real_parse_entries = transcript._parse_entries
    real_cache_load = entry_cache.load
    real_cache_store = entry_cache.store
    real_store_in_processes = transcript._store_in_processes
    real_rg_text = transcript._rg_entry_text_candidates
    real_claude_session = discovery._claude_session
    real_pi_session = discovery._pi_session
    real_grok_session = discovery._grok_session
    real_memo_get = scan_memo.Memo.get
    real_file_may_match = transcript._file_may_match
    real_search_entries = transcript._search_entries
    real_probe = transcript._probe_in_processes
    real_map_in_processes = transcript._map_in_processes
    real_ticking_rows = transcript._ticking_rows
    real_rg = transcript._rg_candidate_paths
    real_decompress = compressed._decompress
    real_stream = compressed._stream
    real_rollout_ending = discovery._codex_rollout_ending
    # Set while a rollout is read for its ending, on that thread only.
    reading_ending = threading.local()
    corpus_str = str(corpus)
    corpus_uri = corpus.as_uri()
    # The entry cache sits inside the corpus home, and what is read back from
    # it is this package's own earlier work rather than the provider's files.
    # Counted apart, so "read less of the corpus" cannot be achieved on paper
    # by reading the same text from somewhere else.
    cache_str = os.fspath(entry_cache.cache_dir())
    memo_str = os.fspath(scan_memo.directory())

    def in_cache(target) -> bool:
        try:
            return cache_str in str(target) or memo_str in str(target)
        except (TypeError, ValueError):
            return False

    def in_corpus(target) -> bool:
        try:
            # Containment, not a prefix test: SQLite is opened through a
            # read-only URI (``file:/path/to/db?mode=ro``), so the corpus path
            # sits in the middle of the string rather than at its start.
            # On Windows the URI spells that path differently as well.
            named = str(target)
            return (corpus_str in named or corpus_uri in named) and not in_cache(target)
        except (TypeError, ValueError):
            return False

    def counting_open(file, *args, **kwargs):
        fh = real_open(file, *args, **kwargs)
        if in_cache(file):
            mode = args[0] if args else kwargs.get("mode", "r")
            if "r" not in mode or "+" in mode or memo_str in str(file):
                # The scan memo is one file per provider, read once per
                # discovery; what it saves is counted as scan_memo_hits.
                return fh
            # Bytes are counted for the text files only. An index's header
            # names its source by absolute path, so its length varies with
            # where the corpus was built, and a count that differs between
            # two temp directories cannot be pinned. Indexes are counted by
            # the open instead, which is the same on every machine.
            if str(file).endswith(entry_cache.INDEX_SUFFIX):
                ledger.add("entry_cache_index_opens")
                return fh
            return _CountingReader(fh, ledger, "entry_cache_bytes_read")
        if not in_corpus(file):
            return fh
        if getattr(reading_ending, "on", False):
            ledger.add("ending_reads")
            return _CountingReader(fh, ledger, "ending_bytes_read")
        ledger.add("corpus_file_opens")
        return _CountingReader(fh, ledger)

    def counting_rollout_ending(path):
        reading_ending.on = True
        try:
            return real_rollout_ending(path)
        finally:
            reading_ending.on = False

    def counting_read_bytes(self):
        data = real_read_bytes(self)
        if in_corpus(self):
            ledger.add("corpus_file_opens")
            ledger.add("corpus_bytes_read", len(data))
        return data

    def counting_connect(database, *args, **kwargs):
        conn = real_connect(database, *args, **kwargs)
        if in_corpus(database):
            ledger.add("sqlite_connections")
            # A trace callback counts statements without proxying the
            # connection, so callers keep the real object and can still set
            # row_factory or reach any attribute a proxy would have to forward.
            conn.set_trace_callback(lambda _sql: ledger.add("sqlite_statements"))
        return conn

    def counting_run(args, *rest, **kwargs):
        if args and Path(str(args[0])).stem == "rg":
            ledger.add("rg_subprocess_calls")
        return real_run(args, *rest, **kwargs)

    def counting_parse_entries(session, *args, **kwargs):
        # The single gate every canonical parse passes through, whether it was
        # reached by search, by `get`, by the TUI's transcript cache, or by
        # the entry cache filling itself. A counter on `search_session` would
        # have missed retrieval entirely, and one on `iter_entries` would
        # count a load from the entry cache as a parse.
        ledger.add("transcripts_parsed")
        return real_parse_entries(session, *args, **kwargs)

    def counting_cache_load(ref, make):
        loaded = real_cache_load(ref, make)
        if loaded is not None:
            ledger.add("entry_cache_loads")
        return loaded

    def counting_cache_store(ref, entries, warnings, fold=b""):
        stored = real_cache_store(ref, entries, warnings, fold)
        if stored:
            ledger.add("entry_cache_stores")
        return stored

    def counting_claude_session(f, *args, **kwargs):
        # A transcript opened by discovery to read its head and tail: the
        # work the scan memo exists to do once per version of a file.
        ledger.add("discovery_scans")
        return real_claude_session(f, *args, **kwargs)

    def counting_pi_session(f):
        ledger.add("discovery_scans")
        return real_pi_session(f)

    def counting_grok_session(session_dir):
        ledger.add("discovery_scans")
        return real_grok_session(session_dir)

    def counting_memo_get(self, path, sig):
        known = real_memo_get(self, path, sig)
        if known is not scan_memo.MISS:
            ledger.add("scan_memo_hits")
        return known

    def recording_store_in_processes(jobs, cancelled, tick=None):
        # As for the probe below: record the routing decision, then let the
        # threads do the work where the counters can see it.
        ledger.add("process_pool_stores", len(jobs))
        return transcript._PROC_FALLBACK

    def counting_file_may_match(path, *args, **kwargs):
        ledger.add("prefilter_file_scans")
        return real_file_may_match(path, *args, **kwargs)

    def counting_search_entries(session, *args, **kwargs):
        if session.provider == "opencode":
            ledger.add("opencode_sessions_parsed")
        return real_search_entries(session, *args, **kwargs)

    def counting_ticking_rows(rows, progress):
        # Counting the wrapper rather than the ticks it emits. The distinction
        # is the whole point: progress reporting has to stay *outside* the row
        # loop, and an inline `if progress is not None` per row would emit
        # identical ticks while costing the CLI a test it can never benefit
        # from. That rewrite is invisible to every other counter here -- it
        # adds no I/O, no parse, no statement -- so the structure gets pinned
        # instead of its output.
        ledger.add("row_tick_wrappers")
        return real_ticking_rows(rows, progress)

    def counting_decompress(path, target):
        # The decompression itself reads through zstd's own file object, which
        # the open() patch above never sees, so it is counted here instead.
        ledger.add("zst_decompressions")
        return real_decompress(path, target)

    def counting_stream(path, *args, **kwargs):
        # A compressed rollout read with no copy made: decompressed as it is
        # read, through zstd's own file object again. zst_decompressions
        # counts copies written, so this is counted as the corpus read it
        # is, in the bytes it yields -- a parse that streams must not look
        # cheaper than one that reads a copy of the same text.
        fh = real_stream(path, *args, **kwargs)
        if not in_corpus(path):
            return fh
        if getattr(reading_ending, "on", False):
            ledger.add("ending_reads")
            return _CountingReader(fh, ledger, "ending_bytes_read")
        ledger.add("corpus_file_opens")
        return _CountingReader(fh, ledger)

    def recording_probe_in_processes(pairs, query, cancelled):
        ledger.add("process_pool_sessions", len(pairs))
        return transcript._PROC_FALLBACK

    def recording_map_in_processes(worker, jobs, cancelled, tick=None):
        # What the two recorders above leave over: --touches, whose jobs are
        # (filter, batch of sessions).
        ledger.add("process_pool_sessions", sum(len(job[1]) for _, job in jobs))
        return transcript._PROC_FALLBACK

    def no_rg(sessions, needles):
        return None

    builtins.open = counting_open
    Path.read_bytes = counting_read_bytes
    sqlite3.connect = counting_connect
    transcript.subprocess.run = counting_run
    transcript._parse_entries = counting_parse_entries
    entry_cache.load = counting_cache_load
    entry_cache.store = counting_cache_store
    transcript._store_in_processes = recording_store_in_processes
    discovery._claude_session = counting_claude_session
    discovery._pi_session = counting_pi_session
    discovery._grok_session = counting_grok_session
    scan_memo.Memo.get = counting_memo_get
    transcript._file_may_match = counting_file_may_match
    transcript._search_entries = counting_search_entries
    transcript._probe_in_processes = recording_probe_in_processes
    transcript._map_in_processes = recording_map_in_processes
    transcript._ticking_rows = counting_ticking_rows
    compressed._decompress = counting_decompress
    compressed._stream = counting_stream
    discovery._codex_rollout_ending = counting_rollout_ending
    if disable_rg:
        transcript._rg_candidate_paths = no_rg
        transcript._rg_entry_text_candidates = no_rg
    try:
        yield
    finally:
        builtins.open = real_open
        Path.read_bytes = real_read_bytes
        sqlite3.connect = real_connect
        transcript.subprocess.run = real_run
        transcript._parse_entries = real_parse_entries
        entry_cache.load = real_cache_load
        entry_cache.store = real_cache_store
        transcript._store_in_processes = real_store_in_processes
        transcript._rg_entry_text_candidates = real_rg_text
        discovery._claude_session = real_claude_session
        discovery._pi_session = real_pi_session
        discovery._grok_session = real_grok_session
        scan_memo.Memo.get = real_memo_get
        transcript._file_may_match = real_file_may_match
        transcript._search_entries = real_search_entries
        transcript._probe_in_processes = real_probe
        transcript._map_in_processes = real_map_in_processes
        transcript._ticking_rows = real_ticking_rows
        transcript._rg_candidate_paths = real_rg
        compressed._decompress = real_decompress
        compressed._stream = real_stream
        discovery._codex_rollout_ending = real_rollout_ending


# ---------------------------------------------------------------------------
# The corpus
# ---------------------------------------------------------------------------

CLAUDE_SESSIONS = 180  # above _PROC_MIN_CANDIDATES, so the process
CODEX_SESSIONS = 40  # routing decision is reachable and pinnable
OPENCODE_SESSIONS = 40
PI_SESSIONS = 40
GROK_SESSIONS = 12
RARE_EVERY = 60  # one session in sixty carries the rare term

# Claude subagents are separate transcripts under their root session's own
# directory, so every one discovery finds is a file search opens and may
# parse. Without them here the gate could not see a change that stopped
# finding them, or one that started reading them twice. One root in thirty
# spawns a child and a grandchild beside it (stored flat, as Claude Code does)
# and a workflow agent a level further down; one other root in thirty has a
# directory holding only tool results, which discovery must look past.
CLAUDE_SUBAGENT_EVERY = 30
CLAUDE_SUBAGENTS = 3 * len(range(0, CLAUDE_SESSIONS, CLAUDE_SUBAGENT_EVERY))

# Codex records a turn under three vocabularies, and which one a rollout uses
# is decided by the history mode it was written in -- the era note above the
# Codex parser in transcript.py has the corpus counts. All forty rollouts used
# to be Legacy, which left discovery's recognition of the other two unguarded:
# a rollout whose vocabulary nothing recognises yields no turn and no summary,
# and neither miss is free. The head scan reads on to the end of the file
# looking for a user record it will not find, and the tail scan quadruples its
# window until it has read the file whole -- 93 MB and 106 MB respectively on
# the real corpus, both to return "".
CODEX_ERAS = ("legacy", "paginated", "response_item")

# The tail widening only reaches a counter when a file is larger than the
# window the scan starts with (16 KiB). Anything below it is read whole either
# way, so a corpus of uniformly small rollouts pins which vocabularies are
# understood but not the bound the guard claims. These three -- one per era --
# are the ones that pin the bound.
CODEX_DEEP = frozenset({3, 4, 5})
CODEX_TURNS = 19
CODEX_DEEP_TURNS = 120


def _filler(index: int, line: int) -> str:
    """Deterministic prose with no incidental hits for any pinned query.

    Content is ASCII on purpose. Text-mode reads count characters and binary
    reads count bytes, and the two only agree while the corpus stays ASCII --
    which keeps ``corpus_bytes_read`` a single meaningful number instead of a
    sum of two units.
    """
    return (
        f"turn {line} of session {index} covering retries, offsets, "
        f"buffers and the ordering of parsed output"
    )


def _claude_subagents(session_dir: Path, index: int) -> None:
    """A child, its grandchild and a workflow agent under one root session.

    The child carries the rare term when its root does, so a rare search
    reaches a subagent through the same prefilter a root goes through.
    """
    subagents = session_dir / "subagents"
    agents = (
        (subagents, "a1", {"agentType": "Explore", "description": "survey"}),
        (
            subagents,
            "a2",
            {"agentType": "general-purpose", "parentAgentId": f"{index:04d}a1"},
        ),
        (
            subagents / "workflows" / "wf_perf",
            "w1",
            {"agentType": "workflow-subagent", "description": "phase one"},
        ),
    )
    for where, suffix, meta in agents:
        where.mkdir(parents=True, exist_ok=True)
        agent_id = f"{index:04d}{suffix}"
        records = [
            {
                "type": "user",
                "isSidechain": True,
                "sessionId": session_dir.name,
                "cwd": f"/Users/perf/project{index % 3}",
                "timestamp": f"2026-01-{(index % 28) + 1:02d}T09:30:00.000Z",
                "message": {"role": "user", "content": f"brief {agent_id}"},
            }
        ]
        for line in range(1, 8):
            text = _filler(index, 100 + line)
            if _has_rare(index) and suffix == "a1" and line == 3:
                text = f"{text} {QUERY_RARE} sighted"
            records.append(
                {
                    "type": "assistant",
                    "isSidechain": True,
                    "sessionId": session_dir.name,
                    "timestamp": f"2026-01-{(index % 28) + 1:02d}T09:3{line}:00.000Z",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": text}],
                    },
                }
            )
        (where / f"agent-{agent_id}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (where / f"agent-{agent_id}.meta.json").write_text(
            json.dumps(meta), encoding="utf-8", newline="\n"
        )


def _has_rare(index: int) -> bool:
    return index % RARE_EVERY == 0


def _codex_ts(turn: int) -> str:
    """The per-record timestamp a real rollout carries and both scans need.

    ``_last_activity_iso`` returns the timestamp of the last *recognised*
    turn, so a record without one is not a turn as far as it is concerned.
    Leaving these out made every rollout here widen its window to the whole
    file whatever vocabulary it was written in, which would have hidden the
    difference the era split exists to expose.
    """
    return f"2026-01-05T09:{turn // 60:02d}:{turn % 60:02d}.000Z"


def _codex_rollout(index: int, sid: str) -> list[str]:
    """One Codex rollout's JSONL lines, in the era this index is assigned.

    The eras differ in how the *user* turn is recorded -- which is what the
    head scan behind every summary looks for -- and in what record sits at the
    tail, which is what the last-activity scan reads backwards to find.
    """
    era = CODEX_ERAS[index % 3]
    turns = CODEX_DEEP_TURNS if index in CODEX_DEEP else CODEX_TURNS
    cwd = f"/Users/perf/project{index % 3}"
    opening = f"start session {index} {_filler(index, 0)}"
    lines = [
        json.dumps(
            {
                "type": "session_meta",
                "timestamp": _codex_ts(0),
                "payload": {
                    "id": sid,
                    "cwd": cwd,
                    "git": {"branch": "main"},
                    "timestamp": "2026-01-05T09:00:00.000Z",
                },
            }
        ),
        json.dumps(_codex_user_record(era, opening)),
    ]
    for turn in range(1, turns + 1):
        text = _filler(index, turn)
        if _has_rare(index) and turn == 7:
            text = f"{text} {QUERY_RARE} sighted"
        ts = _codex_ts(turn)
        if era == "legacy":
            lines.append(
                json.dumps(
                    {
                        "type": "event_msg",
                        "timestamp": ts,
                        "payload": {"type": "agent_message", "message": text},
                    }
                )
            )
            continue
        lines.append(
            json.dumps(
                {
                    "type": "response_item",
                    "timestamp": ts,
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    },
                }
            )
        )
        if era == "paginated":
            # Paginated mode records the same answer twice, milliseconds
            # apart: the response item above and the TurnItem here. The parser
            # keeps one of them; the tail scan reads whichever comes last, so
            # putting the item second is what exercises the ``AgentMessage``
            # half of its item vocabulary.
            lines.append(
                json.dumps(
                    {
                        "type": "event_msg",
                        "timestamp": ts,
                        "payload": {
                            "type": "item_completed",
                            "item": {
                                "type": "AgentMessage",
                                "content": [{"type": "text", "text": text}],
                            },
                        },
                    }
                )
            )
    return lines


def _codex_user_record(era: str, text: str) -> dict:
    """The opening user turn, spelled the way *era* spells it.

    Three eras, three field names for the same prose: ``message`` on a legacy
    event, ``text`` inside a paginated TurnItem, ``input_text`` inside the raw
    response item that survives both.
    """
    if era == "legacy":
        return {
            "type": "event_msg",
            "timestamp": _codex_ts(0),
            "payload": {"type": "user_message", "message": text},
        }
    if era == "paginated":
        return {
            "type": "event_msg",
            "timestamp": _codex_ts(0),
            "payload": {
                "type": "item_completed",
                "item": {
                    "type": "UserMessage",
                    "content": [{"type": "text", "text": text}],
                },
            },
        }
    return {
        "type": "response_item",
        "timestamp": _codex_ts(0),
        "payload": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        },
    }


def build_corpus(root: Path) -> Path:
    """Write a fixed provider-native home tree under *root* and return it.

    Synthetic rather than the author's real sessions: budgets are exact
    integers, so the corpus has to be identical for everyone who runs the
    check. It is built fresh per run rather than committed, because a few
    hundred small files cost milliseconds to write and a committed tree would
    drift out of step with the parsers that read it.
    """
    home = root / "home"
    claude_root = home / ".claude" / "projects"
    for i in range(CLAUDE_SESSIONS):
        project = claude_root / f"-Users-perf-project{i % 3}"
        project.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(
                {
                    "type": "user",
                    "cwd": f"/Users/perf/project{i % 3}",
                    "gitBranch": "main",
                    "timestamp": f"2026-01-{(i % 28) + 1:02d}T09:00:00.000Z",
                    "message": {
                        "role": "user",
                        "content": f"start session {i} {_filler(i, 0)}",
                    },
                }
            )
        ]
        for line in range(1, 20):
            text = _filler(i, line)
            if _has_rare(i) and line == 7:
                text = f"{text} {QUERY_RARE} sighted"
            lines.append(
                json.dumps(
                    {
                        "type": "assistant",
                        "timestamp": f"2026-01-{(i % 28) + 1:02d}T09:0{line % 10}:00.000Z",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": text}],
                        },
                    }
                )
            )
        (project / f"perf-claude-{i:04d}.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
        )
        if i % CLAUDE_SUBAGENT_EVERY == 0:
            _claude_subagents(project / f"perf-claude-{i:04d}", i)
        elif i % CLAUDE_SUBAGENT_EVERY == CLAUDE_SUBAGENT_EVERY // 2:
            results = project / f"perf-claude-{i:04d}" / "tool-results"
            results.mkdir(parents=True)
            (results / "toolu_perf.txt").write_text(
                _filler(i, 0) + "\n", encoding="utf-8", newline="\n"
            )

    codex_root = home / ".codex" / "sessions" / "2026" / "01" / "05"
    codex_root.mkdir(parents=True, exist_ok=True)
    for i in range(CODEX_SESSIONS):
        sid = f"perf-codex-{i:04d}"
        (codex_root / f"rollout-2026-01-05T09-00-00-{sid}.jsonl").write_text(
            "\n".join(_codex_rollout(i, sid)) + "\n", encoding="utf-8", newline="\n"
        )

    codex_db = home / ".codex" / "state_5.sqlite"
    conn = sqlite3.connect(str(codex_db))
    conn.execute(
        "CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT NOT NULL, "
        "cwd TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', "
        "git_branch TEXT, git_origin_url TEXT, source TEXT, "
        "first_user_message TEXT NOT NULL DEFAULT '', "
        "created_at_ms INTEGER, updated_at_ms INTEGER, "
        "archived INTEGER NOT NULL DEFAULT 0, model TEXT)"
    )
    for i in range(CODEX_SESSIONS):
        sid = f"perf-codex-{i:04d}"
        rollout = codex_root / f"rollout-2026-01-05T09-00-00-{sid}.jsonl"
        conn.execute(
            "INSERT INTO threads (id, rollout_path, cwd, git_branch, git_origin_url, "
            "first_user_message, created_at_ms, updated_at_ms, archived, model) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
            (
                sid,
                str(rollout),
                f"/Users/perf/project{i % 3}",
                "main",
                f"https://example.test/perf/project{i % 3}.git",
                f"start session {i} {_filler(i, 0)}",
                1767603600000,
                1767603600000,
                # Older Codex left it empty, which the query reads as NULL.
                "gpt-5.5" if i % 4 else "",
            ),
        )
    conn.commit()
    conn.close()

    pi_root = home / ".pi" / "agent" / "sessions"
    for i in range(PI_SESSIONS):
        project = pi_root / f"--Users-perf-project{i % 3}--"
        project.mkdir(parents=True, exist_ok=True)
        sid = f"perf-pi-{i:04d}"
        day = f"2026-01-{(i % 28) + 1:02d}"
        lines = [
            json.dumps(
                {
                    "type": "session",
                    "version": 3,
                    "id": sid,
                    "timestamp": f"{day}T09:00:00.000Z",
                    "cwd": f"/Users/perf/project{i % 3}",
                }
            ),
            json.dumps(
                {
                    "type": "message",
                    "id": f"{sid}-m000",
                    "parentId": None,
                    "timestamp": f"{day}T09:00:01.000Z",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"start session {i} {_filler(i, 0)}",
                            }
                        ],
                    },
                }
            ),
        ]
        for line in range(1, 20):
            text = _filler(i, line)
            if _has_rare(i) and line == 7:
                text = f"{text} {QUERY_RARE} sighted"
            lines.append(
                json.dumps(
                    {
                        "type": "message",
                        "id": f"{sid}-m{line:03d}",
                        "parentId": f"{sid}-m{line - 1:03d}",
                        "timestamp": f"{day}T09:0{line % 10}:00.000Z",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": text}],
                        },
                    }
                )
            )
        (project / f"{day}T09-00-00-000Z_{sid}.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
        )

    _grok_corpus(home)

    db_path = home / ".local" / "share" / "opencode" / "opencode.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE project (id TEXT PRIMARY KEY, worktree TEXT NOT NULL, "
        "name TEXT, time_created INTEGER NOT NULL, "
        "time_updated INTEGER NOT NULL, sandboxes TEXT NOT NULL DEFAULT '[]')"
    )
    conn.execute(
        "CREATE TABLE session (id TEXT PRIMARY KEY, project_id TEXT NOT NULL, "
        "slug TEXT NOT NULL DEFAULT '', directory TEXT NOT NULL, "
        "title TEXT NOT NULL DEFAULT '', version TEXT NOT NULL DEFAULT '1', "
        "time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL, "
        "parent_id TEXT, agent TEXT)"
    )
    conn.execute(
        "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, "
        "time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL, "
        "data TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT NOT NULL, "
        "session_id TEXT NOT NULL, time_created INTEGER NOT NULL, "
        "time_updated INTEGER NOT NULL, data TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO project VALUES (?, ?, ?, ?, ?, ?)",
        (
            "perf-proj",
            "/Users/perf/project0",
            "project0",
            1700000000000,
            1700000000000,
            "[]",
        ),
    )
    for i in range(OPENCODE_SESSIONS):
        sid = f"perf-oc-{i:04d}"
        conn.execute(
            "INSERT INTO session (id, project_id, slug, directory, title, version, "
            "time_created, time_updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                sid,
                "perf-proj",
                f"s{i}",
                "/Users/perf/project0",
                f"start session {i}",
                "1",
                1700000000000,
                1700000000000 + i,
            ),
        )
        for line in range(20):
            mid = f"{sid}-m{line:03d}"
            # An answered turn, as 1.x writes one: an assistant message
            # carries how it finished, which is what its ending is read from.
            data = (
                {"role": "user"}
                if line == 0
                else {"role": "assistant", "finish": "stop"}
            )
            conn.execute(
                "INSERT INTO message VALUES (?, ?, ?, ?, ?)",
                (
                    mid,
                    sid,
                    1700000000000 + line,
                    1700000000000 + line,
                    json.dumps(data),
                ),
            )
            text = _filler(i, line)
            if _has_rare(i) and line == 7:
                text = f"{text} {QUERY_RARE} sighted"
            conn.execute(
                "INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
                (
                    f"{mid}-p0",
                    mid,
                    sid,
                    1700000000000 + line,
                    1700000000000 + line,
                    json.dumps({"type": "text", "text": text}),
                ),
            )
    conn.commit()
    conn.close()
    _opencode_v2_twin(db_path)
    return home


def _grok_update(sid: str, stamp: int, kind: str, **fields) -> str:
    """One line of a Grok updates.jsonl."""
    return json.dumps(
        {
            "timestamp": stamp,
            "method": "session/update",
            "params": {"sessionId": sid, "update": {"sessionUpdate": kind, **fields}},
        }
    )


def _grok_corpus(home: Path) -> None:
    """Grok sessions as grok 1.0.92 lays them out: a directory per session
    under its percent-encoded folder, holding summary.json, the streamed
    updates.jsonl that is the transcript, and events.jsonl with its turns."""
    root = home / ".grok" / "sessions"
    for i in range(GROK_SESSIONS):
        cwd = f"/Users/perf/project{i % 3}"
        sid = f"01a1d169-6a61-7cc1-b039-{i:012d}"
        folder = root / cwd.replace("/", "%2F") / sid
        folder.mkdir(parents=True, exist_ok=True)
        day = f"2026-01-{(i % 28) + 1:02d}"
        (folder / "summary.json").write_text(
            json.dumps(
                {
                    "info": {"id": sid, "cwd": cwd},
                    "created_at": f"{day}T09:00:00.000000Z",
                    "last_active_at": f"{day}T09:30:00.000000Z",
                    "current_model_id": "grok-4.7",
                    "head_branch": "main",
                    "generated_title": f"session {i}",
                }
            ),
            encoding="utf-8",
            newline="\n",
        )
        stamp = 1767603600 + i * 60

        lines = [
            _grok_update(
                sid,
                stamp,
                "user_message_chunk",
                content={"type": "text", "text": f"start session {i} {_filler(i, 0)}"},
            )
        ]
        for line in range(1, 20):
            text = _filler(i, line)
            if _has_rare(i) and line == 7:
                text = f"{text} {QUERY_RARE} sighted"
            call = f"call-{i}-{line}"
            lines += [
                _grok_update(
                    sid,
                    stamp,
                    "tool_call",
                    toolCallId=call,
                    title="read_file",
                    rawInput={"n": line},
                ),
                _grok_update(
                    sid,
                    stamp,
                    "tool_call_update",
                    toolCallId=call,
                    status="completed",
                    content=[
                        {"type": "content", "content": {"type": "text", "text": text}}
                    ],
                ),
            ]
        lines += [
            _grok_update(
                sid,
                stamp,
                "agent_message_chunk",
                content={"type": "text", "text": "done"},
            ),
            _grok_update(sid, stamp, "turn_completed", stop_reason="end_turn"),
        ]
        (folder / "updates.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
        )
        (folder / "events.jsonl").write_text(
            "\n".join(
                json.dumps(e)
                for e in (
                    {
                        "ts": f"{day}T09:00:00.000Z",
                        "type": "turn_started",
                        "yolo_mode": True,
                        "session_relationship": "primary",
                    },
                    {
                        "ts": f"{day}T09:30:00.000Z",
                        "type": "turn_ended",
                        "outcome": "completed",
                    },
                )
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )


# Beside the corpus's v1 database, the same sessions under OpenCode 2.x's
# schema. It sits under a name nothing reads until a workload renames it into
# place, and it is built here rather than by that workload so building it is
# never counted as the workload's own SQL.
OPENCODE_V2_TWIN = "opencode.db.v2-twin"
# How many of a session's 20 messages predate the part table.
OPENCODE_V2_INLINE_LINES = 4


def _opencode_v2_twin(v1_path: Path) -> None:
    """Write the v1 database's sessions as a 2.x one, in the shape 2.6 keeps:
    session_v2 with how each last turn ended, session_message, and a
    session_part row per piece, which an assistant message's own JSON leaves
    empty.

    The first replies of each session are as an earlier 2.x wrote them, text
    in the message and no row, since a migrated database holds both. Every
    session also thinks about the rare term in a reasoning row, which never
    becomes an entry: a search that read it would parse all of them."""
    twin = v1_path.with_name(OPENCODE_V2_TWIN)
    src = sqlite3.connect(str(v1_path))
    dst = sqlite3.connect(str(twin))
    dst.execute(
        "CREATE TABLE project (id TEXT PRIMARY KEY, worktree TEXT NOT NULL, "
        "name TEXT, time_created INTEGER NOT NULL, "
        "time_updated INTEGER NOT NULL, sandboxes TEXT NOT NULL DEFAULT '[]')"
    )
    dst.execute(
        "CREATE TABLE session_v2 (id TEXT PRIMARY KEY, project_id TEXT NOT NULL, "
        "parent_id TEXT, fork_session_id TEXT, slug TEXT NOT NULL, "
        "directory TEXT NOT NULL, title TEXT, version TEXT NOT NULL, agent TEXT, "
        "model TEXT, idle_outcome TEXT, "
        "time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL)"
    )
    dst.execute(
        "CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT "
        "NOT NULL, type TEXT NOT NULL, seq INTEGER NOT NULL, time_created "
        "INTEGER NOT NULL, time_updated INTEGER NOT NULL, data TEXT NOT NULL)"
    )
    dst.execute(
        "CREATE UNIQUE INDEX session_message_session_seq_idx "
        "ON session_message (session_id, seq)"
    )
    dst.execute(
        "CREATE TABLE session_part (message_id TEXT NOT NULL, session_id TEXT "
        "NOT NULL, ordinal INTEGER NOT NULL, type TEXT NOT NULL, call_id TEXT, "
        "time_created INTEGER NOT NULL, time_updated INTEGER NOT NULL, "
        "data TEXT NOT NULL, PRIMARY KEY (message_id, ordinal))"
    )
    dst.executemany(
        "INSERT INTO project VALUES (?, ?, ?, ?, ?, ?)",
        src.execute("SELECT * FROM project"),
    )
    dst.executemany(
        "INSERT INTO session_v2 (id, project_id, parent_id, slug, directory, "
        "title, version, agent, model, idle_outcome, time_created, time_updated) "
        "VALUES (?, ?, ?, ?, ?, ?, '2', ?, ?, 'succeeded', ?, ?)",
        src.execute(
            "SELECT id, project_id, parent_id, slug, directory, title, agent, "
            """'{"id": "perf-model", "providerID": "perf"}', """
            "time_created, time_updated FROM session"
        ),
    )
    for seq, (mid, sid, created, mdata, pdata) in enumerate(
        src.execute(
            "SELECT m.id, m.session_id, m.time_created, m.data, p.data "
            "FROM message m JOIN part p ON p.message_id = m.id "
            "ORDER BY m.session_id, m.time_created"
        )
    ):
        role = json.loads(mdata)["role"]
        piece = json.loads(pdata)
        parts = []
        if role == "user":
            data = {"text": piece["text"], "files": [], "agents": []}
        elif int(mid.rsplit("-m", 1)[1]) < OPENCODE_V2_INLINE_LINES:
            data = {"content": [piece]}
        else:
            data = {"content": []}
            parts = [
                {"type": "reasoning", "text": f"considering {QUERY_RARE}"},
                piece,
            ]
        dst.execute(
            "INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?, ?)",
            (mid, sid, role, seq, created, created, json.dumps(data)),
        )
        dst.executemany(
            "INSERT INTO session_part VALUES (?, ?, ?, ?, NULL, ?, ?, ?)",
            [
                (mid, sid, n, part["type"], created, created, json.dumps(part))
                for n, part in enumerate(parts)
            ],
        )
    dst.commit()
    dst.close()
    src.close()


# ---------------------------------------------------------------------------
# The workloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Workload:
    """One named scenario, and the optimisation its counters exist to defend.

    ``guards`` is not decoration. When a budget breaks, the failure report
    prints it, because the number alone does not tell the next person what
    property they just broke or why anyone cared.
    """

    name: str
    guards: str
    run: Callable[[], None]
    needs_rg: bool = False
    disable_rg: bool = False


def _cli(*argv: str) -> None:
    """Drive the real command, discarding its output.

    Through ``run_cli`` rather than the library functions underneath, so the
    budgets cover argument handling, discovery and rendering as a user meets
    them -- a regression bolted onto the command layer counts just as much as
    one in the parser.
    """
    from .cli import run_cli

    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        run_cli(list(argv))


def _corpus_home_guard() -> Path:
    """The corpus home, refusing anything that is not one.

    The helpers below move files around inside it; a caller that runs them
    against a real home would hide the user's actual Codex index. The corpus
    home always sits inside a ``sb-perf-`` tempdir, which a real home never
    does."""
    home = Path(os.environ["HOME"])
    parent = home.parent.name
    if not parent.startswith(("perf", "sb-perf")):
        raise AssertionError(f"refusing to touch non-corpus home {home}")
    return home


def _without_codex_db(run: Callable[[], None]) -> None:
    """Run *run* with the corpus Codex index hidden, exercising the fallback.

    The corpus home is the process HOME while workloads run, so the index is
    found and hidden through the environment. Restored afterwards even on
    failure: a rename touches no counters, so this changes nothing except
    which discovery path the workload takes.
    """
    home = _corpus_home_guard()
    db = home / ".codex" / "state_5.sqlite"
    hidden = home / ".codex" / "state_5.sqlite.hidden"
    db.rename(hidden)
    try:
        run()
    finally:
        hidden.rename(db)


def _with_extra_codex_rollout(run: Callable[[], None]) -> None:
    """Run *run* with one unindexed rollout added, exercising the stale path.

    An index present but incomplete is the case that fires in real life (a
    just-written session, or one Codex never indexed at all), and the extra
    file is the only one the index path should have to read. Removed
    afterwards even on failure."""
    home = _corpus_home_guard()
    extra = (
        home
        / ".codex"
        / "sessions"
        / "2026"
        / "01"
        / "05"
        / "rollout-2026-01-05T09-00-00-perf-extra.jsonl"
    )
    extra.write_text(
        json.dumps(
            {
                "type": "session_meta",
                "payload": {
                    "id": "perf-codex-extra",
                    "cwd": "/Users/perf/project0",
                    "git": {"branch": "main"},
                    "timestamp": "2026-01-05T09:00:00.000Z",
                },
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "extra session"},
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    try:
        run()
    finally:
        extra.unlink()


QUERY_REWOUND = "quollbeforetherewind"  # only in a rewound thread's first file
_REWOUND_THREAD = "019b8f00-0000-7000-8000-000000000001"
_REWOUND_SEGMENT = "019b8f05-0000-7000-8000-000000000002"


def _with_rewound_codex_thread(run: Callable[[], None]) -> None:
    """Run *run* with one rewound Codex thread added: two files, one index row.

    Codex's index names only the newest file of a rewound thread, so the first
    file looks unindexed. Discovery must attach it by name without opening
    it, and search must still reach the phrase only it contains. The row is
    written through ``sqlite3.Connection`` rather than ``connect``, which is
    the counted entry point, so the setup is not counted as the workload's.
    Removed afterwards even on failure."""
    home = _corpus_home_guard()
    day = home / ".codex" / "sessions" / "2026" / "01" / "05"
    base = day / f"rollout-2026-01-05T09-30-00-{_REWOUND_THREAD}.jsonl"
    segment = day / (
        f"rollout-2026-01-05T09-40-00-{_REWOUND_THREAD}_{_REWOUND_SEGMENT}.jsonl"
    )

    def record(ordinal: int, payload: dict, kind: str = "event_msg") -> bytes:
        obj = {
            "timestamp": "2026-01-05T09:30:00.000Z",
            "ordinal": ordinal,
            "type": kind,
            "payload": payload,
        }
        return json.dumps(obj).encode() + b"\n"

    meta = {"id": _REWOUND_THREAD, "cwd": "/Users/perf/project0"}
    kept = record(0, meta, "session_meta") + record(
        1, {"type": "user_message", "message": f"a {QUERY_REWOUND} before it"}
    )
    base.write_bytes(
        kept + record(2, {"type": "user_message", "message": "an undone turn"})
    )
    link = {
        "thread_id": _REWOUND_THREAD,
        "end_ordinal_exclusive": 2,
        "end_byte_offset": len(kept),
    }
    segment.write_bytes(
        record(2, {**meta, "history_base": link}, "session_meta")
        + record(3, {"type": "user_message", "message": "after the rewind"})
    )
    conn = sqlite3.Connection(str(home / ".codex" / "state_5.sqlite"))
    try:
        conn.execute(
            "INSERT INTO threads (id, rollout_path, cwd, first_user_message, "
            "created_at_ms, updated_at_ms) VALUES (?, ?, ?, ?, ?, ?)",
            (
                _REWOUND_THREAD,
                str(segment),
                "/Users/perf/project0",
                "a rewound thread",
                1767605400000,
                1767606000000,
            ),
        )
        conn.commit()
        run()
    finally:
        conn.execute("DELETE FROM threads WHERE id = ?", (_REWOUND_THREAD,))
        conn.commit()
        conn.close()
        base.unlink(missing_ok=True)
        segment.unlink(missing_ok=True)


def _with_compressed_codex_rollouts(run: Callable[[], None]) -> None:
    """Run *run* with every corpus rollout compressed, as Codex compresses them.

    The index keeps its ``.jsonl`` paths, which is what Codex does too. The
    originals are read through ``io.open`` rather than ``open`` so that this
    setup is not counted as the workload's own reading. Restored afterwards
    even on failure, along with the cache of decompressed copies, so no other
    workload meets a compressed rollout or a warm cache."""
    home = _corpus_home_guard()
    originals = sorted((home / ".codex" / "sessions").rglob("rollout-*.jsonl"))
    saved: dict[Path, bytes] = {}
    for f in originals:
        with io.open(f, "rb") as fh:  # noqa: UP020 - open() is the counted one
            saved[f] = fh.read()
        f.with_name(f.name + compressed.SUFFIX).write_bytes(
            compressed.zstd.compress(saved[f])
        )
        f.unlink()
    try:
        run()
    finally:
        for f, data in saved.items():
            f.with_name(f.name + compressed.SUFFIX).unlink(missing_ok=True)
            f.write_bytes(data)
        shutil.rmtree(compressed.cache_dir(), ignore_errors=True)
        compressed._known.clear()


def _with_opencode_v2(run: Callable[[], None]) -> None:
    """Run *run* with the corpus's OpenCode database in its 2.x schema.

    Swaps the prebuilt v2 twin into place by rename, which touches no counter,
    and puts the v1 file back afterwards even on failure."""
    home = _corpus_home_guard()
    share = home / ".local" / "share" / "opencode"
    v1, twin, parked = (
        share / "opencode.db",
        share / OPENCODE_V2_TWIN,
        share / "opencode.db.v1-parked",
    )
    v1.rename(parked)
    twin.rename(v1)
    try:
        run()
    finally:
        v1.rename(twin)
        parked.rename(v1)


def _stateless(run: Callable[[], None]) -> None:
    """Run *run* with the entry cache switched off.

    The stateless path is what runs wherever the cache cannot -- switched off,
    an unwritable home, a session it will not hold -- so it keeps its own
    budgets rather than being trusted to stay as it was."""
    saved = os.environ.get("SESSION_BROWSER_CACHE")
    os.environ["SESSION_BROWSER_CACHE"] = "0"
    try:
        run()
    finally:
        if saved is None:
            os.environ.pop("SESSION_BROWSER_CACHE", None)
        else:
            os.environ["SESSION_BROWSER_CACHE"] = saved


def _warmed(ledger: WorkLedger, run: Callable[[], None]) -> None:
    """Run *run* against an entry cache that already holds every session.

    The same command twice: the first, uncounted, parses whatever it reaches
    into the cache; the second is the steady state a user meets on every
    search after their first, and is what the workload records."""
    with ledger.muted():
        run()
    run()


def _with_appended_transcript(run: Callable[[], None]) -> None:
    """Run *run* after one Claude transcript has grown by a turn.

    What a live session looks like to the cache: one file whose size and
    mtime moved since it was parsed. Written through ``io.open`` so the setup
    is not counted, and the original bytes are put back afterwards even on
    failure."""
    home = _corpus_home_guard()
    target = (
        home
        / ".claude"
        / "projects"
        / "-Users-perf-project1"
        / ("perf-claude-0001.jsonl")
    )
    with io.open(target, "rb") as fh:  # noqa: UP020 - open() is the counted one
        original = fh.read()
    extra = json.dumps(
        {
            "type": "user",
            "cwd": "/Users/perf/project1",
            "gitBranch": "main",
            "timestamp": "2026-02-01T09:00:00.000Z",
            "message": {"role": "user", "content": "one more turn, typed later"},
        }
    )
    with io.open(target, "ab") as fh:  # noqa: UP020
        fh.write(extra.encode() + b"\n")
    try:
        run()
    finally:
        with io.open(target, "wb") as fh:  # noqa: UP020
            fh.write(original)


def _with_dated_transcripts(ledger: WorkLedger, run: Callable[[], None]) -> None:
    """Run *run* with every transcript last written when its last record was.

    So a real one is, and `messages` rules a session out by it. Here they are
    as old as the corpus, or as the last workload that wrote to them, and
    would all look as if they might hold something new."""
    with ledger.muted():
        for path in _corpus_home_guard().rglob("*.jsonl"):
            records = map(json.loads, path.read_text(encoding="utf-8").splitlines())
            times = [r["timestamp"] for r in records if r.get("timestamp")]
            if not times:
                continue  # Grok's log of events, which is not a transcript
            last = times[-1]
            if type(last) is not int:  # and Grok's times are epoch seconds
                last = datetime.datetime.fromisoformat(last).timestamp()
            os.utime(path, (last, last))
    run()


def _tui_search(ledger: WorkLedger, query: str) -> None:
    """The TUI's shape: full entries retained, progress reported throughout."""
    sessions = discovery.discover_all()
    transcript.search_sessions(
        sessions,
        query,
        keep_entries=True,
        progress=lambda *_a: ledger.add("progress_callbacks"),
    )


def _after_append(ledger: WorkLedger, run: Callable[[], None]) -> None:
    """Warm the cache, uncounted, then count *run* once a transcript grew."""
    with ledger.muted():
        run()
    _with_appended_transcript(run)


# What a ".stateless" twin's guard opens with.
_STATELESS = "With the entry cache switched off, the raw files answer. "


def workloads(ledger: WorkLedger) -> list[Workload]:
    """Every scenario the gate runs.

    A workload that parses or searches comes in up to three states of the
    entry cache, because they are three different amounts of work and a
    regression in one hides behind the others:

    * its plain name is the steady state -- the entry cache holds every
      session and the scan memo every transcript's metadata, which is what
      every command after a history's first one meets;
    * ``.cold`` is that first one, with nothing cached;
    * ``.stateless`` is the cache switched off, the path that ran before the
      cache existed and still runs wherever it cannot.
    """

    def warm(run: Callable[[], None]) -> Callable[[], None]:
        return lambda: _warmed(ledger, run)

    def off(run: Callable[[], None]) -> Callable[[], None]:
        return lambda: _stateless(run)

    def search_absent() -> None:
        _cli("search", QUERY_ABSENT)

    def search_rare() -> None:
        _cli("search", QUERY_RARE)

    def search_common() -> None:
        _cli("search", QUERY_COMMON)

    def search_common_limited() -> None:
        _cli("search", QUERY_COMMON, "--limit", "5")

    def search_common_limited_many() -> None:
        _cli("search", QUERY_COMMON, "--limit", "160")

    def search_common_after_entry() -> None:
        _cli(
            "search",
            QUERY_COMMON,
            "--limit",
            "5",
            "--after",
            "claude:perf-claude-0000:0",
        )

    def search_pi() -> None:
        _cli("search", QUERY_RARE, "--provider", "pi")

    def search_grok() -> None:
        _cli("search", QUERY_RARE, "--provider", "grok")

    def search_zst_twice() -> None:
        _with_compressed_codex_rollouts(
            lambda: (
                _cli("search", QUERY_RARE, "--provider", "codex"),
                compressed._known.clear(),
                _cli("search", QUERY_RARE, "--provider", "codex"),
            )
        )

    def search_rewound() -> None:
        _cli("search", QUERY_REWOUND, "--provider", "codex")

    def stats() -> None:
        _cli("stats")

    def list_plain() -> None:
        _cli("list", "--limit", "50")

    def list_preview() -> None:
        _cli("list", "--limit", "50", "--preview", "ending")

    def list_unfinished() -> None:
        _cli("list", "--ending", "unfinished", "--limit", "50")

    def get_one() -> None:
        _cli("get", "claude:perf-claude-0000")

    def messages_week() -> None:
        _cli("messages", "--since", "2026-01-10", "--until", "2026-01-16")

    def tui_rare() -> None:
        _tui_search(ledger, QUERY_RARE)

    def tui_words() -> None:
        transcript.search_session_word_hits(
            discovery.discover_all(),
            f"sighted {QUERY_RARE}",
            progress=lambda *_a: ledger.add("progress_callbacks"),
        )

    def lib_snippets() -> None:
        transcript.search_sessions(
            discovery.discover_all(), QUERY_COMMON, keep_entries=False
        )

    def lib_entries() -> None:
        transcript.search_sessions(
            discovery.discover_all(), QUERY_COMMON, keep_entries=True
        )

    return [
        Workload(
            "cli.search.absent",
            "A term in no session must cost no parse and no load. Every "
            "session's entries are already cached, and the scan of that text "
            "-- not the parser, and not a read of the raw transcripts -- "
            "answers a miss.",
            warm(search_absent),
            needs_rg=True,
        ),
        Workload(
            "cli.search.absent.stateless",
            _STATELESS + "A term in no session must cost zero canonical "
            "parses: the prefilter, not the parser, answers a miss.",
            off(search_absent),
            needs_rg=True,
        ),
        Workload(
            "cli.search.rare",
            "A warm entry cache leaves only genuine matches to load and "
            "nothing to parse. transcripts_parsed rising from zero means a "
            "session that had not changed was parsed again; entry_cache_loads "
            "rising towards the corpus means the scan of cached text was "
            "dropped; corpus_bytes_read rising above cli.list's means a raw "
            "transcript was read to answer a search the cache already could.",
            warm(search_rare),
            needs_rg=True,
        ),
        Workload(
            "cli.search.rare.cold",
            "The first search of a history, nothing cached. Every file-backed "
            "session is parsed exactly once and stored, the build is routed "
            "to worker processes, and the search then loads only its matches. "
            "transcripts_parsed above the file session count means a session "
            "was parsed once to cache it and again to search it.",
            search_rare,
            needs_rg=True,
        ),
        Workload(
            "cli.search.rare.appended",
            "One transcript grew since it was cached, which is what a live "
            "session looks like. It alone is parsed again: transcripts_parsed "
            "and entry_cache_stores are both 1. More means a change to one "
            "file discarded what was known about the others.",
            lambda: _after_append(ledger, search_rare),
            needs_rg=True,
        ),
        Workload(
            "cli.search.rare.stateless",
            _STATELESS + "The prefilter must rule out the corpus and leave "
            "only genuine candidates to parse. This is the number that grows "
            "to the whole corpus if the native scan is dropped.",
            off(search_rare),
            needs_rg=True,
        ),
        Workload(
            "cli.search.rare.no_rg",
            "With ripgrep unavailable, the in-process scan must read each "
            "cached text file exactly once and load only the candidates: "
            "entry_cache_bytes_read is every text file once plus the "
            "candidates' own pairs, never the text twice.",
            warm(search_rare),
            disable_rg=True,
        ),
        Workload(
            "cli.search.rare.no_rg.stateless",
            _STATELESS + "With ripgrep unavailable too, the in-process byte "
            "prefilter must still read each candidate file exactly once, not "
            "once to partition and again to parse.",
            off(search_rare),
            disable_rg=True,
        ),
        Workload(
            "cli.search.rare.role",
            "--role narrows matches search already holds, so every counter "
            "must equal cli.search.rare's. A role filter that re-read a "
            "transcript to learn its roles, or that skipped the prefilter to "
            "classify candidates first, shows here as a rise over it.",
            warm(lambda: _cli("search", QUERY_RARE, "--role", "user,assistant")),
            needs_rg=True,
        ),
        Workload(
            "cli.search.common",
            "The unavoidable upper bound -- a term in every session. Each "
            "session is loaded once and none is parsed, and above the "
            "threshold the loads are routed to worker processes.",
            warm(search_common),
            needs_rg=True,
        ),
        Workload(
            "cli.search.common.limit",
            "A term in every session, and --limit 5. The scan of cached text "
            "says which sessions match and discovery says when each was last "
            "active, so only the rows shown are loaded: entry_cache_loads is "
            "the file-backed sessions among those five, not the corpus. "
            "Rising towards cli.search.common's means --limit went back to "
            "bounding the output and not the work.",
            warm(search_common_limited),
            needs_rg=True,
        ),
        Workload(
            "cli.search.common.limit.after_entry",
            "The same from an entry of one session on (--after "
            "SESSION:ENTRY). The scan of cached text cannot say on which side "
            "of the entry a phrase is, so the anchor's session is loaded, "
            "once for the entry's time and once for its matches, and nothing "
            "else is: entry_cache_loads is two more than the file-backed "
            "sessions shown. Rising towards cli.search.common's means one "
            "such anchor made the search load every match.",
            warm(search_common_after_entry),
            needs_rg=True,
        ),
        Workload(
            "cli.search.common.limit_many",
            "The same with --limit 160, enough rows that loading them is "
            "routed to worker processes, as the unlimited search's loads are. "
            "process_pool_sessions falling to zero means a large limit loads "
            "on threads, which is slower than the search it replaced.",
            warm(search_common_limited_many),
            needs_rg=True,
        ),
        Workload(
            "cli.search.common.stateless",
            _STATELESS + "The unavoidable upper bound -- a term in every "
            "session. Nothing may read the corpus more than once even when "
            "nothing is skipped.",
            off(search_common),
            needs_rg=True,
        ),
        Workload(
            "cli.search.claude",
            "Provider scoping must confine the work to that provider: no "
            "SQLite connection is opened when opencode was not asked for, and "
            "no other provider's cached entries are scanned or loaded.",
            warm(lambda: _cli("search", QUERY_RARE, "--provider", "claude")),
            needs_rg=True,
        ),
        Workload(
            "cli.search.opencode",
            "The thin raw-part scan must rule sessions out before the ordered "
            "join, so only survivors reach a canonical parse. OpenCode is "
            "never held in the entry cache: every cache counter stays zero.",
            lambda: _cli("search", QUERY_RARE, "--provider", "opencode"),
        ),
        Workload(
            "cli.search.opencode.v2",
            "The same scan over OpenCode 2.x's schema: one statement makes a "
            "thin raw pass over the messages and their parts before the ordered "
            "read, so only survivors are parsed. Every session's reasoning "
            "holds the term and is never an entry, so reading it would parse "
            "them all. The v1 attempt each reader makes first must stay free -- "
            "rejected while preparing, it never counts as a statement -- and a "
            "session's ending comes from its own row, not a query for it.",
            lambda: _with_opencode_v2(
                lambda: _cli("search", QUERY_RARE, "--provider", "opencode")
            ),
        ),
        Workload(
            "cli.search.pi",
            "Pi transcripts are ordinary JSONL, so they are cached and "
            "scanned like the claude files. A parse here means Pi fell out of "
            "the entry cache; a load per session means it fell out of the "
            "scan.",
            warm(search_pi),
            needs_rg=True,
        ),
        Workload(
            "cli.search.pi.stateless",
            _STATELESS + "Pi transcripts must be ruled out by the same "
            "candidate scan the claude files go through. A parse per session "
            "here means Pi fell out of the prefilter path.",
            off(search_pi),
            needs_rg=True,
        ),
        Workload(
            "cli.search.grok",
            "Grok sessions are discovered from three small files each "
            "(summary.json, the head and tail of updates.jsonl, events.jsonl), "
            "kept in the scan memo: warm, discovery_scans is zero. The "
            "transcript is ordinary JSONL, cached and scanned like the claude "
            "files; a parse here means Grok fell out of the entry cache.",
            warm(search_grok),
            needs_rg=True,
        ),
        Workload(
            "cli.search.grok.stateless",
            _STATELESS + "Every Grok session is scanned once by discovery "
            "(discovery_scans is the session count) and its transcript ruled "
            "out by the same candidate scan the claude files go through; a "
            "parse per session means Grok fell out of the prefilter path.",
            off(search_grok),
            needs_rg=True,
        ),
        Workload(
            "cli.search.codex_zst",
            "Codex compresses old rollouts to .jsonl.zst. The first of these "
            "two searches reads each one once, decompressing it as it is "
            "parsed into the entry cache, and keeps no decompressed copy: "
            "zst_decompressions, which counts copies written, is zero, and "
            "corpus_file_opens and transcripts_parsed are the rollout count. "
            "The second -- a fresh process as far as either cache can tell "
            "-- must read and parse nothing. A copy per rollout here is five "
            "times its size on disk, kept for a parse that never comes back.",
            search_zst_twice,
            needs_rg=True,
        ),
        Workload(
            "cli.search.codex_zst.stateless",
            _STATELESS + "Decompressing compressed rollouts per query cost "
            "~1s over 684 real ones. Each must be decompressed once, into "
            "the on-disk cache, and the second of these two searches must "
            "read only the copies: zst_decompressions is the rollout count, "
            "not twice it.",
            off(search_zst_twice),
            needs_rg=True,
        ),
        Workload(
            "cli.list",
            "Listing is metadata plus each returned session's entry count, "
            "and the count comes from one header line of the entry cache. It "
            "must never parse a transcript or load one, and its corpus reads "
            "must stay bounded by the discovery window rather than by "
            "session length: they equal cli.stats's.",
            warm(list_plain),
        ),
        Workload(
            "cli.list.cold",
            "A listing over sessions nothing has cached reads each returned "
            "session once to count it, and keeps what it read: one parse and "
            "one store per row returned, none for the rows the limit dropped.",
            list_plain,
        ),
        Workload(
            "cli.list.stateless",
            _STATELESS + "A listing counts each returned session's entries "
            "by reading it once -- the returned rows only, never the corpus.",
            off(list_plain),
        ),
        Workload(
            "cli.list.ending",
            "--ending filters on how each session ended. Claude and Pi carry "
            "it from discovery's tail read, so only Codex sessions from its "
            "index are asked, and each rollout's answer is remembered: warm, "
            "ending_reads is zero and every Codex candidate is a scan_memo "
            "hit. Reads here mean the memo stopped holding, or the filter ran "
            "before the others and asked sessions it was going to drop.",
            warm(list_unfinished),
        ),
        Workload(
            "cli.list.ending.stateless",
            _STATELESS + "With nothing remembered, --ending reads each Codex "
            "candidate's rollout once, from its end: ending_reads is the Codex "
            "session count, and ending_bytes_read a tail of each, not the "
            "rollouts whole.",
            off(list_unfinished),
        ),
        Workload(
            "cli.list.preview",
            "Ending previews must take each returned session's entries from "
            "the cache, once, and parse nothing: the count and the ending "
            "come from the same load.",
            warm(list_preview),
        ),
        Workload(
            "cli.list.preview.stateless",
            _STATELESS + "Ending previews must reuse the listing's count "
            "scan, limited to the returned sessions, rather than load "
            "transcripts again.",
            off(list_preview),
        ),
        Workload(
            "cli.list.no_codex_db",
            "The file-scan fallback is the safety net for a missing or stale "
            "Codex index. It must stay budgeted so a regression in it cannot "
            "hide behind the DB fast path. It is also the only workload that "
            "reads rollout files, so it is where a Codex vocabulary the head "
            "or tail scan no longer recognises shows up -- as a rise, since "
            "finding no turn means reading the whole file to discover it.",
            lambda: _without_codex_db(warm(list_plain)),
        ),
        Workload(
            "cli.list.codex_db_stale",
            "A Codex index lacking one rollout must cost that rollout's read "
            "and no more: corpus_file_opens is cli.list's plus one file's "
            "worth. Codex leaves some rollouts unindexed for good, and when a "
            "gap fell back to scanning the whole tree it put ~1.5 s on every "
            "call on a real machine. If this rises to cli.list.no_codex_db's "
            "opens, the whole-tree fallback is back.",
            lambda: _with_extra_codex_rollout(warm(list_plain)),
        ),
        Workload(
            "cli.calls.absent",
            "calls finds its sessions through search's scan: a pattern in no "
            "session loads nothing and parses nothing, whatever the corpus "
            "holds.",
            warm(lambda: _cli("calls", QUERY_ABSENT)),
            needs_rg=True,
        ),
        Workload(
            "cli.calls.rare",
            "calls must load only the scan's candidates, and once each: the "
            "call's output is paired from the entries the search already "
            "holds, never by reading a transcript again.",
            warm(lambda: _cli("calls", QUERY_RARE)),
            needs_rg=True,
        ),
        Workload(
            "cli.calls.rare.stateless",
            _STATELESS + "calls must parse only the prefilter's candidates, "
            "and once each: the call's output is paired from the entries the "
            "search already holds, never by reading a transcript again.",
            off(lambda: _cli("calls", QUERY_RARE)),
            needs_rg=True,
        ),
        Workload(
            "cli.calls.common",
            "A pattern in every session: calls keeps every candidate's "
            "entries to pair outputs, so this pins how many sessions a broad "
            "pattern loads and that it still reads each one once.",
            warm(lambda: _cli("calls", QUERY_COMMON)),
            needs_rg=True,
        ),
        Workload(
            "cli.calls.command",
            "A command's name is a phrase like any other: --command loads the "
            "sessions that hold it, once each, and never the rest to split "
            "their scripts. Every counter equals cli.calls.rare's.",
            warm(lambda: _cli("calls", "--command", QUERY_RARE)),
            needs_rg=True,
        ),
        Workload(
            "cli.calls.session",
            "calls --session reads the session it names and no other, and "
            "discovers only that session's provider: no scan, one load.",
            warm(lambda: _cli("calls", "--session", "claude:perf-claude-0000")),
        ),
        Workload(
            "cli.messages",
            "messages reads the sessions that can hold something said in its "
            "window, once each and from the cache, and no other: "
            "entry_cache_loads is the 61 sessions of those seven days. More "
            "means one that was over before the window, or began after it, "
            "was read to find nothing.",
            lambda: _with_dated_transcripts(ledger, warm(messages_week)),
        ),
        Workload(
            "cli.messages.cold",
            "messages over a whole history nothing has cached. What it lacks "
            "is parsed before any session is read, in worker processes as a "
            "search does it: process_pool_stores is the file-backed session "
            "count. Zero means each was parsed as it came up, on one core.",
            lambda: _cli("messages"),
        ),
        Workload(
            "cli.messages.stateless",
            _STATELESS + "messages must parse the sessions that can hold "
            "something said in its window, once each, and no other: "
            "transcripts_parsed equals cli.messages's entry_cache_loads.",
            lambda: _with_dated_transcripts(ledger, off(messages_week)),
        ),
        Workload(
            "cli.list.codex_rewound",
            "A rewound Codex thread's earlier files are attached by name and "
            "never opened in discovery: every counter equals cli.list's. The "
            "gap reader used to open each one, decompressing a 39 MB first "
            "file on a real machine, only to drop it for a known id.",
            lambda: _with_rewound_codex_thread(warm(list_plain)),
        ),
        Workload(
            "cli.search.codex_rewound",
            "A phrase said only before a rewind lives only in a file the "
            "index does not name. The thread's cached entries span every one "
            "of its files, so the scan finds the phrase and exactly the one "
            "thread is loaded; zero loads means text said before a rewind is "
            "unsearchable again.",
            lambda: _with_rewound_codex_thread(warm(search_rewound)),
            needs_rg=True,
        ),
        Workload(
            "cli.search.codex_rewound.stateless",
            _STATELESS + "A phrase said only before a rewind lives only in a "
            "file the index does not name. The prefilter must scan that file "
            "too and send exactly the one thread to a parse; zero parses "
            "means text said before a rewind is unsearchable again.",
            lambda: _with_rewound_codex_thread(off(search_rewound)),
            needs_rg=True,
        ),
        Workload(
            "cli.stats",
            "Statistics come from discovery metadata alone, and discovery "
            "remembers what it read from each Claude and Pi transcript: with "
            "nothing changed, no transcript is opened at all -- "
            "discovery_scans is zero and scan_memo_hits is every such file. "
            "What is left in corpus_bytes_read is what no memo covers.",
            warm(stats),
        ),
        Workload(
            "cli.stats.cold",
            "The first discovery of a history: each Claude and Pi transcript "
            "is opened once, for its head and its tail, and remembered. "
            "discovery_scans above the file count means one was read twice.",
            stats,
        ),
        Workload(
            "cli.stats.appended",
            "One transcript grew since the last discovery. It alone is "
            "opened again: discovery_scans is 1.",
            lambda: _after_append(ledger, stats),
        ),
        Workload(
            "cli.stats.touches",
            "--touches opens no session that started inside its path, and "
            "rules the others out by one scan for the path's name: here no "
            "text holds it, so nothing is loaded and nothing parsed.",
            warm(lambda: _cli("stats", "--touches", "/Users/perf/project0")),
            needs_rg=True,
        ),
        Workload(
            "cli.stats.touches.rare",
            "Only the sessions whose text holds the path's name are loaded to "
            "read their calls, once each: the loads are cli.search.rare's.",
            warm(lambda: _cli("stats", "--touches", f"/Users/perf/{QUERY_RARE}")),
            needs_rg=True,
        ),
        Workload(
            "cli.stats.touches.common",
            "A path named by a word that is in every session is the worst case. "
            "Each is loaded once and none is parsed, and above the threshold "
            "their calls are read on worker processes: process_pool_sessions "
            "falling to zero means that is back in one process, at over twice "
            "the time.",
            warm(lambda: _cli("stats", "--touches", f"/Users/perf/{QUERY_COMMON}")),
            needs_rg=True,
        ),
        Workload(
            "cli.stats.stateless",
            _STATELESS + "Statistics come from discovery metadata alone: no "
            "transcript may be parsed to produce them, and the read volume "
            "is bounded by the discovery window, not by session length.",
            off(stats),
        ),
        Workload(
            "cli.get",
            "Retrieving a session whose entries are cached must load it once "
            "and parse nothing, on top of the discovery pass that located it.",
            warm(get_one),
        ),
        Workload(
            "cli.get.cold",
            "Retrieving one session nothing has cached must read one "
            "transcript, on top of the discovery pass that located it, and "
            "store it: one parse, one store, and no load.",
            get_one,
        ),
        Workload(
            "cli.get.recent",
            "A recent conversation and its text budget must use one load of "
            "the session's entries, not separate user and assistant "
            "retrievals.",
            warm(lambda: _cli("get", "claude:perf-claude-0000", "--recent")),
        ),
        Workload(
            "tui.search.rare",
            "The progress readout the TUI displays. Callback volume is capped "
            "by design -- per session and per 4096 database rows, never per "
            "row or per entry.",
            warm(tui_rare),
            needs_rg=True,
        ),
        Workload(
            "tui.search.rare.stateless",
            _STATELESS + "The progress readout must observe the scan the CLI "
            "runs, not re-walk it: its corpus reads equal "
            "cli.search.rare.stateless's.",
            off(tui_rare),
            needs_rg=True,
        ),
        Workload(
            "tui.search.unordered",
            "The TUI's words wave. It must load each candidate ONCE, in one "
            "scan for all the typed words together, after one native scan of "
            "the cached text per word has narrowed the sessions -- never a "
            "loading scan per word. The key keeps its old name so a bless "
            "shows this workload's counters moving rather than a new "
            "workload.",
            warm(tui_words),
            needs_rg=True,
        ),
        Workload(
            "tui.search.unordered.stateless",
            _STATELESS + "The words wave must parse each candidate ONCE, in "
            "one scan for all the typed words together, after one native "
            "candidate scan per word has narrowed the files -- never a "
            "parsing scan per word, which would read the corpus once for "
            "each word typed.",
            off(tui_words),
            needs_rg=True,
        ),
        Workload(
            "lib.search.process_route",
            "The ids/snippets shape above the candidate threshold must be "
            "routed to worker processes, and the ruled-out majority must not "
            "be sent with it.",
            warm(lib_snippets),
            needs_rg=True,
        ),
        Workload(
            "lib.search.process_route.stateless",
            _STATELESS + "The ids/snippets shape above the candidate "
            "threshold must be routed to worker processes, and the "
            "prefiltered-out majority must not be sent with it.",
            off(lib_snippets),
            needs_rg=True,
        ),
        Workload(
            "lib.search.keep_entries",
            "The entries-retaining shape must stay in this process: shipping "
            "whole transcripts back from workers would pickle the corpus.",
            warm(lib_entries),
            needs_rg=True,
        ),
        Workload(
            "lib.search.keep_entries.stateless",
            _STATELESS + "The entries-retaining shape must stay in this "
            "process: shipping whole transcripts back from workers would "
            "pickle the corpus.",
            off(lib_entries),
            needs_rg=True,
        ),
    ]


# ---------------------------------------------------------------------------
# The loop probes
# ---------------------------------------------------------------------------
#
# The workloads above count work at the granularity of a file, a statement, a
# parse. That is the right grain for the questions they answer, and it is why
# they are blind to CPU added *inside* a loop that reads the same files and
# runs the same statements. Everything below exists to close that gap.
#
# The measure is executed Python opcodes. It keeps the property that makes this
# module worth having -- it is a count, not a time, so it is identical on every
# machine and every run -- while resolving effects a stopwatch cannot see. The
# two changes that prompted it measure clearly:
#
#     try/except -> contextlib.suppress   9,007 -> 20,507 opcodes  (caught)
#     manual counter -> enumerate()       5,507 ->  4,509 opcodes  (improvement)
#
# The second is the point. This does not merely flag change; it tells you the
# direction, which is what distinguishes a regression from a win and what a
# plausible-sounding argument about CPython internals cannot be trusted to do.
#
# Each probe drives one loop over a fixed input, single-threaded, with no
# corpus and no pool. Small inputs on purpose: the number has to be legible
# enough that a diff of "+9" points at a line, and every probe traces in
# milliseconds despite tracing costing ~22x.
#
# What this still cannot see: work that stays inside C. Swapping ``str.find``
# for a regex is about one opcode either way. It narrows the blind spot from
# "all in-loop CPU" to "in-loop CPU that never returns to the interpreter" --
# smaller, and far more visible in review.
#
# One constraint worth stating: opcode counts are a property of the
# interpreter. They shift between Python versions, so the budgets file records
# the version they were taken on and a mismatch is reported as such rather than
# as a regression.


def count_opcodes(fn: Callable[[], object]) -> int:
    """Executed Python opcodes inside *fn*, counted exactly.

    Every Python frame is counted, stdlib included, because that is where the
    cost being defended against actually lands: ``contextlib.suppress`` is a
    Python context manager, and a probe that only counted this package's own
    frames would score it identical to ``try``/``except``. Work implemented in
    C stays invisible, which is the documented limit of the technique rather
    than an oversight.

    Restores any tracer that was already installed instead of assuming there
    was none, so running under a debugger or a coverage tool leaves the outer
    tool working rather than silently disabled.
    """
    n = 0

    def tracer(frame, event, arg):
        nonlocal n
        if event == "call":
            frame.f_trace_opcodes = True
            frame.f_trace = tracer
            return tracer
        if event == "opcode":
            n += 1
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        fn()
    finally:
        sys.settrace(previous)
    return n


@dataclass(frozen=True)
class LoopProbe:
    """One hot loop, its fixed input, and the property its count defends."""

    name: str
    guards: str
    run: Callable[[], None]


def _probe_entries(count: int = 40) -> list:
    """Entries whose text carries a known number of hits for "offset"."""
    return [
        transcript.TranscriptEntry(
            role="user",
            text=(
                f"turn {i} discussing an offset, then another offset, "
                f"with buffers and retries in between"
            ),
        )
        for i in range(count)
    ]


def _probe_jsonl(root: Path) -> Path:
    """A small JSONL transcript, written once and reused by the probes."""
    path = root / "probe.jsonl"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(
                {
                    "type": "user",
                    "message": {
                        "role": "user",
                        "content": f"line {i} about offsets and buffers",
                    },
                    "timestamp": "2026-01-01T00:00:00Z",
                }
            )
            for i in range(200)
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def _probe_claude_tools_jsonl(root: Path) -> Path:
    """A Claude transcript of tool calls and their results.

    The ``parse_jsonl`` probe holds user text only, so nothing measured the
    tool_use and tool_result branches, which are most of an agent session's
    records. One assistant record per call and one user record per result,
    as Claude Code writes them, each block with the ids it carries."""
    path = root / "probe-claude-tools.jsonl"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        ts = "2026-01-01T00:00:00Z"
        lines: list[str] = []
        for i in range(60):
            lines.append(
                json.dumps(
                    {
                        "type": "assistant",
                        "timestamp": ts,
                        "message": {
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": f"toolu_{i:04d}",
                                    "name": "Bash",
                                    "input": {"command": f"ls dir{i}"},
                                }
                            ]
                        },
                    }
                )
            )
            lines.append(
                json.dumps(
                    {
                        "type": "user",
                        "timestamp": ts,
                        "message": {
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": f"toolu_{i:04d}",
                                    "content": f"file {i}",
                                }
                            ]
                        },
                    }
                )
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def _probe_codex_jsonl(root: Path) -> Path:
    """A small Codex rollout, in the record mix a real one carries.

    Proportions matter more than volume here: ``reasoning`` and the tool
    call/output pair dominate a real rollout, ``message`` records are a
    minority, and the branch order in the parser is what decides how many
    comparisons the common records pay. A file of nothing but user turns
    would score a change to the rarest branch as though it were the hot one.
    """
    path = root / "probe-codex.jsonl"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        ts = "2026-01-01T00:00:00Z"

        def response(payload: dict) -> str:
            return json.dumps(
                {"type": "response_item", "timestamp": ts, "payload": payload}
            )

        lines: list[str] = []
        for i in range(40):
            lines.append(response({"type": "reasoning", "encrypted_content": "opaque"}))
            lines.append(
                response(
                    {
                        "type": "function_call",
                        "name": "shell",
                        "arguments": f'{{"cmd": "ls {i}"}}',
                    }
                )
            )
            lines.append(
                response({"type": "function_call_output", "output": f"file {i}\n"})
            )
            lines.append(
                response(
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": f"question {i} about offsets",
                            }
                        ],
                    }
                )
            )
            lines.append(
                json.dumps(
                    {
                        "type": "event_msg",
                        "timestamp": ts,
                        "payload": {
                            "type": "user_message",
                            "message": f"question {i} about offsets",
                        },
                    }
                )
            )
            lines.append(
                response(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": f"answer {i}"}],
                    }
                )
            )
            lines.append(
                json.dumps(
                    {
                        "type": "event_msg",
                        "timestamp": ts,
                        "payload": {"type": "token_count", "total": i},
                    }
                )
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def _probe_opencode_rows() -> list[tuple]:
    """The joined rows of an OpenCode 2.x session as its parser gets them: a
    prompt, then a reply of six pieces, mostly tool calls, as a real one is."""
    stamp = 1767603600000
    ran = {"created": stamp, "completed": stamp + 40}
    rows = []
    for i in range(20):
        prompt = json.dumps({"text": f"question {i} about offsets"})
        rows.append(("ses", f"u{i}", prompt, stamp, None, None, "user"))
        reply = json.dumps({"content": [], "finish": "stop", "time": ran})
        for n in range(6):
            piece = (
                {"type": "text", "text": f"answer {i}"}
                if n == 5
                else {
                    "type": "tool",
                    "id": f"call_{i}_{n}",
                    "name": "shell",
                    "time": ran,
                    "state": {
                        "status": "completed",
                        "input": {"command": f"ls {n}"},
                        "content": [{"type": "text", "text": f"file {n}"}],
                        "metadata": {"exit": 0},
                    },
                }
            )
            rows.append(
                ("ses", f"a{i}", reply, stamp, json.dumps(piece), stamp, "assistant")
            )
    return rows


def loop_probes(root: Path) -> list[LoopProbe]:
    jsonl = _probe_jsonl(root)
    codex_jsonl = _probe_codex_jsonl(root)
    claude_tools_jsonl = _probe_claude_tools_jsonl(root)

    def parse_jsonl() -> None:
        warnings: list[str] = []
        # The per-line decode loop: the single hottest path in the codebase,
        # run once per line of every transcript ever read.
        for _ in transcript._parse_jsonl(jsonl, warnings, transcript._claude_entries):
            pass

    def claude_tool_entries() -> None:
        warnings: list[str] = []
        for _ in transcript._parse_jsonl(
            claude_tools_jsonl, warnings, transcript._claude_entries
        ):
            pass

    def codex_entries() -> None:
        warnings: list[str] = []
        # The Codex record loop as production composes it: the per-record
        # branch dispatch *and* the dedupe generator every entry passes
        # through. Both are traversed once per record of every Codex
        # transcript read, and the corpus is majority Codex.
        for _ in transcript._dedupe_codex_turns(
            transcript._parse_jsonl(codex_jsonl, warnings, transcript._codex_entries)
        ):
            pass

    opencode_rows = _probe_opencode_rows()

    def opencode_entries() -> None:
        for _ in transcript._opencode_v2_entries_from_rows(opencode_rows):
            pass

    def ticking_rows() -> None:
        rows = [(i, "part", "text") for i in range(500)]
        for _ in transcript._ticking_rows(rows, lambda *_a: None):
            pass

    def entry_matches() -> None:
        for _ in transcript.find_entry_matches(_probe_entries(), "offset"):
            pass

    def count_overlapping() -> None:
        text = " ".join(f"turn {i} offset buffer" for i in range(200))
        transcript._count_overlapping(text, "offset")

    def raw_may_match() -> None:
        raw = " ".join(
            f"line {i} about offsets \\u00e9 and buffers" for i in range(200)
        )
        for _ in range(20):
            transcript._raw_text_may_match(raw, ["kookaburra"])

    def codex_db_rows() -> None:
        # Keep values that do not select a constructor branch constant. This
        # probe includes its input-literal construction, so formatting an
        # irrelevant varying fixture value would count fixture work rather
        # than the per-row Session construction the guard names.
        rows = [
            {
                "id": f"perf-codex-{i:04d}",
                "rollout_path": (
                    "/Users/perf/.codex/sessions/2026/01/05/"
                    f"rollout-2026-01-05T09-00-00-perf-codex-{i:04d}.jsonl"
                ),
                "cwd": f"/Users/perf/project{i % 3}",
                "git_branch": "main",
                "repository_source": "project",
                "first_user_message": f"start session {i} {_filler(i, 0)}",
                "created_at_ms": 1767603600000,
                "updated_at_ms": 1767603600000,
                # The subagent classification the query computes in SQL. Held
                # constant for the same reason the other values are: this
                # probe measures per-row Session construction, not the cost
                # of whichever branch a varying fixture would select.
                "subagent_kind": "",
                "parent_thread_id": None,
                "model": "gpt-5.5",
            }
            for i in range(40)
        ]
        for r in rows:
            discovery._codex_session_from_row(r)

    def split_script() -> None:
        # What agents write: a few commands chained, quoting, a pipe, a
        # substitution, and a heredoc whose body has to be passed over whole.
        script = "\n".join(
            f'cd /p/{i} && FROB={i} frob list --at "$HOME/{i}" 2>&1 | head -5; '
            f'echo "n=$(wc -l < notes{i})"\n'
            f"cat > out{i} <<'EOF'\nit's text; not a command\nEOF"
            for i in range(40)
        )
        for command in shell_commands.split_script(script):
            command.after(["frob", "list"])

    def codex_scripts() -> None:
        cmds = ", ".join(f'"frob show {i} | head"' for i in range(40))
        shell_commands.call_scripts(
            "exec",
            f"exec(const cmds = [{cmds}];\n"
            "const rs = await Promise.all(cmds.map(cmd =>"
            ' tools.exec_command({cmd, workdir: "/p"})));\n'
            "for (const r of rs) text(r.output);\n)",
        )

    # Made here, not in the probe: making one asks this machine's disk what its
    # symlinks are, and macOS has a few that Linux has not.
    frob = touches.PathFilter("/q/frob")

    def touches_calls() -> None:
        # Calls that write the name and are none of them inside the path, so
        # every one is read to its end, among more that never write it.
        given = [
            {"command": f"cd /p/{i} && ls -la other/frob | head > out{i}.txt"}
            if i % 2
            else {"file_path": f"/p/{i}/frob", "limit": i}
            for i in range(40)
        ]
        texts = [("Bash" if i % 2 else "Read", v) for i, v in enumerate(given)]
        calls = [(tool, f"{tool}({json.dumps(value)})") for tool, value in texts]
        calls += [("Read", f'Read({{"file_path": "/p/{i}"}})') for i in range(80)]
        calls += [
            ("exec", f'exec(tools.exec_command({{cmd: "ls frob", workdir: "/p/{i}"}}))')
            for i in range(10)
        ]
        entries = [
            transcript.TranscriptEntry("tool", text, "", {"kind": "call", "tool": tool})
            for tool, text in calls
        ]
        frob.named_in(entries, "/p")

    return [
        LoopProbe(
            "loop.parse_jsonl",
            "The per-line decode loop. Anything added per line is multiplied "
            "by every line of every transcript read -- this is where a "
            "context manager per line (contextlib.suppress over try/except, "
            "measured at 4.85x) or an extra attribute lookup actually costs.",
            parse_jsonl,
        ),
        LoopProbe(
            "loop.claude_tool_entries",
            "Claude's tool_use and tool_result branches, most of an agent "
            "session's records and outside loop.parse_jsonl's user-text "
            "input. Each block's metadata carries the call id that pairs it "
            "(measured at ~40 ns a block); more per block is paid on every "
            "tool record of every Claude transcript read.",
            claude_tool_entries,
        ),
        LoopProbe(
            "loop.ticking_rows",
            "The opencode row loop, which reads the entire part table. "
            "row_tick_wrappers pins that the wrapper exists; this pins what "
            "one row through it costs.",
            ticking_rows,
        ),
        LoopProbe(
            "loop.find_entry_matches",
            "The offsets loop, including its every-1024 cancellation gate. "
            "The gate must stay cheap: it runs on every hit, and a cancelled() "
            "call moved out of its mask would run on every one.",
            entry_matches,
        ),
        LoopProbe(
            "loop.count_overlapping",
            "The match-counting scan. Its body is a str.find and an integer "
            "add; anything else added here runs once per match in the corpus.",
            count_overlapping,
        ),
        LoopProbe(
            "loop.raw_text_may_match",
            "The byte-prefilter's escape decoding, run over raw text before "
            "any parse. It decides whether a file is read at all, so work "
            "added here is paid on sessions that never match.",
            raw_may_match,
        ),
        LoopProbe(
            "loop.codex_entries",
            "The Codex record loop and the dedupe generator behind it. Codex "
            "is the largest provider in a real corpus, so a comparison added "
            "to the branch dispatch is paid on every record of every rollout "
            "read -- including the reasoning and tool records that never "
            "produce a user-visible entry.",
            codex_entries,
        ),
        LoopProbe(
            "loop.opencode_entries",
            "OpenCode 2.x's rows to entries. The join repeats a message on "
            "every row of its pieces, and its JSON must be decoded once and "
            "not once per piece; OpenCode is never cached, so this is paid "
            "by every search and read of it.",
            opencode_entries,
        ),
        LoopProbe(
            "loop.codex_db_rows",
            "Per-row Session construction in the Codex DB fast path. One "
            "dataclass per index row per discovery; anything added inside "
            "this loop is paid once per Codex session, per run.",
            codex_db_rows,
        ),
        LoopProbe(
            "loop.split_script",
            "The shell splitter, which calls --command runs over every script "
            "that mentions the command. It must go over a script once, taking "
            "plain runs and heredoc bodies whole and not by the character.",
            split_script,
        ),
        LoopProbe(
            "loop.codex_scripts",
            "Finding the scripts in a Codex exec call's JavaScript. One pass "
            "makes the tokens and one reads them; a scan of the source per "
            "command found would show here.",
            codex_scripts,
        ),
        LoopProbe(
            "loop.touches",
            "Reading calls for --touches. A call that never writes the path's "
            "name costs one test; one that does is taken apart once.",
            touches_calls,
        ),
    ]


def measure_loops(root: Path) -> dict[str, int]:
    """Opcode counts for every loop probe.

    Warmed twice, and the second warm-up is *traced*. The first execution of a
    code path can differ -- an import resolved, a cache filled, a regex
    compiled -- and the budget should pin the steady state, not the setup. But
    installing a tracer is itself a first execution: CPython de-optimizes
    specialized bytecode when tracing turns on, and on 3.12 the first traced
    call of an already-specialized code object reports **zero** opcodes before
    settling on the right number from the second call onwards. Measured
    2026-09-03: `loop.parse_jsonl` scored 0, then 36053, then 36053. One
    untraced warm-up cannot cover that, because the thing being warmed is the
    tracing.

    A discarded traced run costs one extra pass over a fixed input and makes
    the count the same on every interpreter that can produce one.
    """
    counts: dict[str, int] = {}
    for probe in loop_probes(root):
        probe.run()
        count_opcodes(probe.run)
        counts[probe.name] = count_opcodes(probe.run)
    return counts


def python_tag() -> str:
    """The interpreter the opcode counts belong to."""
    return f"{sys.version_info.major}.{sys.version_info.minor}"


# ---------------------------------------------------------------------------
# Measuring and checking
# ---------------------------------------------------------------------------


def rg_available() -> bool:
    return shutil.which("rg") is not None


@contextlib.contextmanager
def _corpus_home(root: Path) -> Iterator[Path]:
    """Point the process at the synthetic corpus for the duration.

    ``discovery`` resolves every provider root through ``Path.home()``, so
    overriding HOME is enough to redirect all three at once -- the same lever
    ``benchmarks/retrieval_compare.py`` pulls with ``--home``.
    """
    home = build_corpus(root)
    saved = {
        k: os.environ.get(k)
        for k in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME", "XDG_CACHE_HOME")
    }
    os.environ["HOME"] = str(home)
    os.environ["USERPROFILE"] = str(home)
    # The user's ignore file would otherwise drop corpus sessions, and the
    # counts would depend on whose machine blessed them. Likewise a cache of
    # decompressed rollouts left by an earlier run would turn decompressions
    # into cache hits.
    os.environ["XDG_CONFIG_HOME"] = str(home / ".config")
    os.environ["XDG_CACHE_HOME"] = str(home / ".cache")
    try:
        yield home
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def measure(root: Path) -> dict[str, dict[str, int]]:
    """Run every runnable workload once and return its counters.

    Once, not repeatedly: these are counts, so a second run would return the
    same integers. Workloads needing ripgrep are omitted from the result when
    it is absent rather than recorded as zero, so a machine without it reports
    a smaller set instead of a corpus of phantom regressions.
    """
    measured: dict[str, dict[str, int]] = {}
    have_rg = rg_available()
    with _corpus_home(root) as home:
        for workload in workloads(WorkLedger()):
            if workload.needs_rg and not have_rg:
                continue
            ledger = WorkLedger()
            # Rebuilt per workload so the closure over `ledger` in tui.search
            # reports into the ledger being measured.
            live = next(w for w in workloads(ledger) if w.name == workload.name)
            # Every workload starts with no entry cache and no scan memo, so
            # none inherits what the one before it read and the counts do not
            # depend on the order they run in. A workload that measures a
            # warm cache warms it itself, under ledger.muted().
            shutil.rmtree(entry_cache.cache_dir(), ignore_errors=True)
            shutil.rmtree(scan_memo.directory(), ignore_errors=True)
            with instrumented(ledger, home, disable_rg=live.disable_rg):
                live.run()
            measured[workload.name] = ledger.snapshot()
    return measured


# Counters a platform has a number of its own for, which the budgets, taken
# on macOS and the same on Linux, do not hold it to. Windows takes a command
# line an eighth as long, so ripgrep is started several times where one did.
PLATFORM_COUNTERS = {"win32": frozenset({"rg_subprocess_calls"})}


@dataclass(frozen=True)
class Breach:
    workload: str
    counter: str
    expected: int
    actual: int


def compare(
    measured: dict[str, dict[str, int]], budgets: dict[str, dict[str, int]]
) -> tuple[list[Breach], list[str]]:
    """Breaches, and the names of workloads with no budget on either side.

    A workload present in one and missing from the other is reported as
    unbudgeted rather than as a breach: adding or removing a scenario is a
    normal edit, and treating it as a regression would train people to bless
    without reading.
    """
    breaches: list[Breach] = []
    unbudgeted: list[str] = []
    for name in sorted(set(measured) | set(budgets)):
        if name not in budgets or name not in measured:
            unbudgeted.append(name)
            continue
        for counter in COUNTERS:
            expected = budgets[name].get(counter)
            actual = measured[name].get(counter, 0)
            if counter in PLATFORM_COUNTERS.get(sys.platform, ()):
                continue
            if expected is None:
                unbudgeted.append(f"{name}.{counter}")
            elif expected != actual:
                breaches.append(Breach(name, counter, expected, actual))
    return breaches, unbudgeted


def format_report(
    breaches: list[Breach],
    unbudgeted: list[str],
    guards: dict[str, str],
    *,
    skipped: bool,
) -> str:
    """The message a failing budget prints.

    Written to be read by whoever just broke it and does not yet know what
    they broke: the counters that moved, the property the workload defends,
    and the one command that accepts the change on purpose.
    """
    lines: list[str] = []
    if skipped:
        lines.append(
            "NOTE: ripgrep is not installed; workloads covering the "
            "native candidate scan were not measured."
        )
        lines.append("")
    if unbudgeted:
        lines.append("No budget recorded for: " + ", ".join(unbudgeted))
        lines.append("Run `python -m session_browser.perf_budget bless` to record one.")
        lines.append("")
    if not breaches:
        lines.append("All performance budgets met.")
        return "\n".join(lines)

    by_workload: dict[str, list[Breach]] = {}
    for breach in breaches:
        by_workload.setdefault(breach.workload, []).append(breach)
    for name, items in by_workload.items():
        lines.append(f"PERF BUDGET BREACH  {name}")
        lines.append("")
        width = max(len(b.counter) for b in items)
        for b in items:
            delta = b.actual - b.expected
            lines.append(
                f"  {b.counter:<{width}}  {b.expected:>9,}  ->  "
                f"{b.actual:>9,}   ({delta:+,})"
            )
        lines.append("")
        lines.append(f"  Guards: {guards.get(name, '')}")
        lines.append("")
    lines.append(
        "This is a change in how much work the code does, measured "
        "exactly, not a timing wobble."
    )
    lines.append("")
    lines.append(
        "If the change is wanted, weigh it against "
        "benchmarks/retrieval_compare.py first, then run:"
    )
    lines.append("    python -m session_browser.perf_budget bless")
    lines.append(
        "and say why in the commit message -- the new numbers land in "
        "the diff so the trade-off gets reviewed."
    )
    return "\n".join(lines)


def compare_loops(
    measured: dict[str, int], budgets: dict[str, int]
) -> tuple[list[Breach], list[str]]:
    """Breaches and unbudgeted probes, in the same shape as ``compare``.

    A drop fails as loudly as a rise, for the same reason it does above: the
    usual cause is a probe that stopped exercising its loop, not a loop that
    got cheaper. When a fall is genuine it is a win worth blessing on purpose.
    """
    breaches: list[Breach] = []
    unbudgeted: list[str] = []
    for name in sorted(set(measured) | set(budgets)):
        if name not in budgets or name not in measured:
            unbudgeted.append(name)
            continue
        if budgets[name] != measured[name]:
            breaches.append(Breach(name, "opcodes", budgets[name], measured[name]))
    return breaches, unbudgeted


def format_loop_report(
    breaches: list[Breach],
    unbudgeted: list[str],
    guards: dict[str, str],
    *,
    recorded_python: str | None,
) -> str:
    """The message a failing loop probe prints.

    Deliberately different advice from the workload report. A workload breach
    asks whether the extra work pays for itself; a loop breach is per
    iteration, so the question is narrower and the evidence needed is
    different -- ``retrieval_compare.py`` cannot resolve an effect this small,
    which is the entire reason these probes exist.
    """
    lines: list[str] = []
    actual_python = python_tag()
    if recorded_python and recorded_python != actual_python:
        return (
            f"NOTE: loop opcode budgets were recorded on Python "
            f"{recorded_python}; this is {actual_python}. Opcode counts are a "
            f"property of the interpreter, so these were not checked. Re-bless "
            f"on this version to resume enforcing them."
        )
    if unbudgeted:
        lines.append("No loop budget recorded for: " + ", ".join(unbudgeted))
        lines.append("Run `python -m session_browser.perf_budget bless` to record one.")
        lines.append("")
    if not breaches:
        lines.append("All loop opcode budgets met.")
        return "\n".join(lines)

    for b in breaches:
        delta = b.actual - b.expected
        pct = (delta / b.expected * 100) if b.expected else 0.0
        lines.append(f"LOOP OPCODE BREACH  {b.workload}")
        lines.append("")
        lines.append(
            f"  opcodes  {b.expected:>9,}  ->  {b.actual:>9,}   "
            f"({delta:+,}, {pct:+.1f}%)"
        )
        lines.append("")
        lines.append(f"  Guards: {guards.get(b.workload, '')}")
        lines.append("")
    lines.append(
        "This is Python-level work added or removed *inside* a loop "
        "-- the case the workload counters above cannot see, because "
        "the I/O, the parses and the statements are all unchanged."
    )
    lines.append("")
    lines.append(
        "A rise is paid once per iteration. Before accepting one, "
        "time the two forms directly with timeit on a realistic "
        "input; retrieval_compare.py cannot resolve an effect this "
        "small, which is why these probes exist. A fall is usually a "
        "win -- confirm it is not the probe having stopped covering "
        "the loop, then bless it."
    )
    lines.append("")
    lines.append("    python -m session_browser.perf_budget bless")
    return "\n".join(lines)


def _committed_json(path: Path) -> dict | None:
    """*path* as HEAD has it, or None when there is no committed version.

    None covers every "there is nothing to compare against" case identically:
    no git, not a work tree, the file untracked or not yet committed, a
    checkout with no HEAD, or a committed version that will not parse. Each of
    those means the caller should fall back to the working copy, and none of
    them is an error worth stopping a bless for.
    """
    try:
        root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            cwd=path.parent,
        )
        if root.returncode:
            return None
        relative = path.resolve().relative_to(Path(root.stdout.strip()).resolve())
        shown = subprocess.run(
            ["git", "show", f"HEAD:{relative.as_posix()}"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            cwd=path.parent,
        )
        if shown.returncode:
            return None
        return json.loads(shown.stdout)
    except (OSError, ValueError, json.JSONDecodeError):
        # ValueError covers relative_to on a path outside the work tree.
        return None


def committed_baseline() -> tuple[dict[str, dict[str, int]], dict[str, int]] | None:
    """The budgets as the last commit has them, for the movement record.

    A bless compares against this rather than against the working copy,
    because the ``_blessed`` block's whole job is to describe the diff a
    reviewer will read. Compared against the working copy it described the
    last *bless* instead, so blessing twice -- which is what happens when
    anything in the generated file is adjusted and re-recorded -- replaced a
    movement record with an empty one, and the commit then asserted that no
    counter moved. No hand-edit, no flag, no warning.
    """
    data = _committed_json(BUDGETS_PATH)
    if data is None:
        return None
    return data.get("workloads", {}), data.get("loop_opcodes", {})


def load_budgets() -> dict[str, dict[str, int]]:
    if not BUDGETS_PATH.is_file():
        return {}
    data = json.loads(BUDGETS_PATH.read_text(encoding="utf-8"))
    return data.get("workloads", {})


def load_loop_budgets() -> tuple[dict[str, int], str | None]:
    """Recorded opcode counts, and the Python version they were taken on."""
    if not BUDGETS_PATH.is_file():
        return {}, None
    data = json.loads(BUDGETS_PATH.read_text(encoding="utf-8"))
    return data.get("loop_opcodes", {}), data.get("loop_python")


def loops_enforceable(recorded_python: str | None) -> bool:
    """Whether recorded opcode counts can be checked on this interpreter.

    Counts taken on another Python are not evidence of anything here, so they
    are reported as unenforceable rather than compared and failed. This is the
    one place the module tolerates going quiet, and it says so out loud.

    Nor are they on Windows: the standard library's own frames are counted,
    and its path and subprocess modules are other code there.
    """
    if sys.platform == "win32":
        return False
    return recorded_python is None or recorded_python == python_tag()


def _delta(old: int, new: int) -> str:
    """One counter's movement, as it appears in the diff."""
    if old == 0:
        return f"{old} -> {new}"
    return f"{old} -> {new} ({(new - old) / old * 100:+.1f}%)"


def blessed_delta(
    previous: dict[str, dict[str, int]],
    measured: dict[str, dict[str, int]],
    previous_loops: dict[str, int],
    loops: dict[str, int] | None,
) -> dict[str, object]:
    """What this bless changes, derived rather than asserted by whoever ran it.

    Blessing used to end at a modal asking a human to approve the rewrite. That
    put the question to someone mid-run, with no evidence in front of them, and
    it fired on benign blesses too -- so it trained people to approve unread.

    This replaces the question with the evidence. Every counter that moved is
    computed here and written into the budgets file, which means it lands in
    the diff beside the new numbers and is reviewed at commit time with the
    change that caused it. Consent moved; it did not disappear.

    Derived is the load-bearing word: an agent blessing a regression records
    that it did so whether or not it chooses to mention it.
    """
    moved: dict[str, str] = {}
    for name in sorted(set(previous) & set(measured)):
        for counter in COUNTERS:
            old = previous[name].get(counter)
            new = measured[name].get(counter)
            if old is not None and new is not None and old != new:
                moved[f"{name}.{counter}"] = _delta(old, new)
            elif old is None and new:
                # A counter added since the committed budgets has no old value
                # to move from, but work it counts is still work this bless
                # accepts. Recorded from nothing, so it cannot arrive unseen.
                moved[f"{name}.{counter}"] = f"(new counter) -> {new:,}"

    # Loops are replaced wholesale rather than merged, so a bless that did not
    # re-measure them (loops is None) has not changed them and must not claim
    # movement it never observed.
    if loops is not None:
        for name in sorted(set(previous_loops) & set(loops)):
            if previous_loops[name] != loops[name]:
                moved[f"loop_opcodes.{name}"] = _delta(
                    previous_loops[name], loops[name]
                )

    added = sorted(set(measured) - set(previous))
    if loops is not None:
        added += [f"loop_opcodes.{n}" for n in sorted(set(loops) - set(previous_loops))]

    return {
        # UTC, not local: the budgets file is committed and read on other
        # machines, where a local-time stamp would be a small lie.
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
        "python": python_tag(),
        "moved": moved,
        "added": added,
    }


def format_blessed(blessed: dict[str, object]) -> str:
    """The movement a bless just recorded, printed for whoever ran it.

    Says nothing was blessed away when nothing was: a bless over an unchanged
    baseline is a no-op worth naming out loud, because it is what a bless run
    out of reflex looks like.
    """
    moved = blessed.get("moved") or {}
    added = blessed.get("added") or []
    lines: list[str] = []
    if not moved and not added:
        lines.append("No counter moved. The baseline is unchanged.")
    if moved:
        lines.append(f"{len(moved)} counter(s) moved, now recorded in the diff:")
        lines += [f"    {k}  {v}" for k, v in moved.items()]
        lines.append("")
        lines.append(
            "If any of these is a slowdown rather than a new or removed "
            "workload, say so in the commit message: the numbers above are "
            "now the baseline everything after this is measured against."
        )
    if added:
        lines.append(f"{len(added)} newly budgeted: {', '.join(added)}")
    return "\n".join(lines)


def save_budgets(
    measured: dict[str, dict[str, int]],
    guards: dict[str, str],
    loops: dict[str, int] | None = None,
    loop_guards: dict[str, str] | None = None,
) -> dict[str, object]:
    """Write the budgets file, merging over any workloads not measured here.

    Returns the ``_blessed`` block it recorded, so the caller can print the
    same movement it just wrote rather than computing it a second time.

    Merging matters on a machine without ripgrep: blessing there must not
    silently delete the budgets for the workloads it could not run.

    The loop counts are replaced rather than merged, and stamped with the
    interpreter they were taken on. They are all measured together on any
    machine -- there is no partial case to preserve -- and a merge would let
    counts from two Python versions coexist in one file, each looking valid.
    """
    previous = dict(load_budgets())
    existing_loops, existing_python = load_loop_budgets()
    # Two different baselines, deliberately. The MERGE keeps the working copy,
    # so blessing on a machine without ripgrep cannot delete the budgets for
    # the workloads it could not run. The RECORD is against the last commit,
    # so it describes the diff a reviewer will read rather than the last time
    # anyone ran bless.
    committed = committed_baseline()
    base, base_loops = (
        committed if committed is not None else (previous, existing_loops)
    )
    # Computed before the merge below overwrites the numbers it compares against.
    blessed = blessed_delta(base, measured, base_loops, loops)
    workloads_out = dict(previous)
    workloads_out.update(measured)
    BUDGETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BUDGETS_PATH.write_text(
        json.dumps(
            {
                "_comment": (
                    "Exact work counts for session-browser's retrieval hot paths. "
                    "Generated by `python -m session_browser.perf_budget bless`; do "
                    "not hand-edit. Any movement fails the suite on purpose -- see "
                    "session_browser/perf_budget.py for why these are counts and not "
                    "timings. _blessed records what this file's committed version "
                    "says versus what is here now; it is derived, not written by "
                    "hand, so it is the diff's own account of whether a regression "
                    "was accepted -- and it survives being re-blessed."
                ),
                "_blessed": blessed,
                "guards": guards,
                "workloads": {k: workloads_out[k] for k in sorted(workloads_out)},
                "loop_guards": loop_guards if loops is not None else _loop_guards(),
                "loop_python": python_tag() if loops is not None else existing_python,
                "loop_opcodes": dict(
                    sorted((loops if loops is not None else existing_loops).items())
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return blessed


def _guards() -> dict[str, str]:
    return {w.name: w.guards for w in workloads(WorkLedger())}


def _loop_guards() -> dict[str, str]:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="sb-perf-guards-") as tmp:
        return {p.name: p.guards for p in loop_probes(Path(tmp))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m session_browser.perf_budget",
        description="Check or re-record the retrieval work budgets.",
    )
    parser.add_argument(
        "action", choices=("check", "bless", "show"), nargs="?", default="check"
    )
    args = parser.parse_args(argv)
    if args.action == "bless" and sys.platform == "win32":
        parser.error(
            "the budgets are macOS's and Linux's; Windows has other numbers for "
            "some of them, which would fail there"
        )

    import tempfile

    with tempfile.TemporaryDirectory(prefix="sb-perf-") as tmp:
        measured = measure(Path(tmp))
        loops = measure_loops(Path(tmp))

    if args.action == "show":
        # One JSON document, so it can be piped to jq or json.load as it is;
        # it used to be two printed back to back, which neither can read. No
        # workload is named loop_opcodes or loop_python, so the keys share a
        # level and `jq '."cli.list"'` reads as it always did.
        print(
            json.dumps(
                {**measured, "loop_opcodes": loops, "loop_python": python_tag()},
                indent=2,
            )
        )
        return 0
    if args.action == "bless":
        blessed = save_budgets(measured, _guards(), loops, _loop_guards())
        print(
            f"Recorded {len(measured)} workloads and {len(loops)} loop "
            f"probes (Python {python_tag()}) to "
            f"{BUDGETS_PATH.relative_to(BUDGETS_PATH.parent.parent)}."
        )
        print(format_blessed(blessed))
        return 0

    breaches, unbudgeted = compare(measured, load_budgets())
    print(format_report(breaches, unbudgeted, _guards(), skipped=not rg_available()))
    loop_budgets, loop_python = load_loop_budgets()
    enforceable = loops_enforceable(loop_python)
    loop_breaches, loop_unbudgeted = (
        compare_loops(loops, loop_budgets) if enforceable else ([], [])
    )
    print()
    print(
        format_loop_report(
            loop_breaches, loop_unbudgeted, _loop_guards(), recorded_python=loop_python
        )
    )
    return 1 if (breaches or loop_breaches) else 0


if __name__ == "__main__":
    sys.exit(main())
