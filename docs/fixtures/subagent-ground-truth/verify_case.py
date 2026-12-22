#!/usr/bin/env python3
"""Check subagent linking against a parent->child graph recorded at spawn time.

``ground_truth.json`` was read from the spawning side of every edge -- the
tool result that answered each spawn call -- which is not the field discovery
reads, so a linking bug cannot agree with itself here. See README.md.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIXTURE_DIR.parents[2]
TRUTH = json.loads((FIXTURE_DIR / "ground_truth.json").read_text(encoding="utf-8"))
OPENCODE_ROWS = json.loads(
    (FIXTURE_DIR / "opencode_sessions.json").read_text(encoding="utf-8")
)
CODEX_INDEX = json.loads(
    (FIXTURE_DIR / "codex_threads.json").read_text(encoding="utf-8")
)

CLAUDE = TRUTH["claude"]
OPENCODE = TRUTH["opencode"]
CODEX = TRUTH["codex"]
CODEX_HOME = FIXTURE_DIR / "home" / ".codex"
CLAUDE_PARENT = CLAUDE["parent_session"]
SUBAGENTS_DIR = (
    FIXTURE_DIR
    / "home"
    / ".claude"
    / "projects"
    / "-fixture-spawn-claude"
    / CLAUDE_PARENT
    / "subagents"
)
INTERRUPTED = CLAUDE["interrupted"]
KILL_PARENT = INTERRUPTED["parent_session"]
KILL_PROJECT_DIR = (
    FIXTURE_DIR / "home" / ".claude" / "projects" / "-fixture-spawn-claude-kill"
)
WORKFLOW = CLAUDE["workflow"]
WF_PARENT = WORKFLOW["parent_session"]
WF_PROJECT_DIR = (
    FIXTURE_DIR / "home" / ".claude" / "projects" / "-fixture-spawn-claude-wf"
)
CLAUDE_PARENTS = {CLAUDE_PARENT, KILL_PARENT, WF_PARENT}
CLAUDE_EDGES = CLAUDE["edges"] + [INTERRUPTED["edge"], WORKFLOW["edge"]]


def build_home(root: Path, *, codex_index: bool = True) -> Path:
    """A private copy of ``home/`` plus databases built from JSON.

    The databases are generated rather than committed so the rows stay
    reviewable in a diff, and they go into a temporary copy so the verifier
    never writes into the repository. ``codex_index=False`` leaves Codex's
    ``state_5.sqlite`` out, so discovery takes the rollout file scan instead.
    """
    home = root / "home"
    shutil.copytree(FIXTURE_DIR / "home", home)
    db_dir = home / ".local" / "share" / "opencode"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "opencode.db")
    conn.executescript(
        "CREATE TABLE project (id TEXT PRIMARY KEY, worktree TEXT, name TEXT);"
        "CREATE TABLE session (id TEXT PRIMARY KEY, project_id TEXT, parent_id TEXT,"
        " title TEXT, directory TEXT, agent TEXT, time_created INTEGER,"
        " time_updated INTEGER);"
    )
    conn.executemany(
        "INSERT INTO session (id, project_id, parent_id, title, directory, agent,"
        " time_created, time_updated) VALUES (?, NULL, ?, ?, ?, ?, ?, ?)",
        [
            (
                r["id"],
                r["parent_id"],
                r["title"],
                r["directory"],
                r["agent"],
                r["time_created"],
                r["time_updated"],
            )
            for r in OPENCODE_ROWS
        ],
    )
    conn.commit()
    conn.close()
    if codex_index:
        build_codex_index(home)
    return home


def build_codex_index(home: Path) -> None:
    """``~/.codex/state_5.sqlite`` from the rows Codex wrote for this run.

    Only the columns discovery reads, plus the ones the raw facts cite.
    ``rollout_path`` is stored relative to ``~/.codex`` and made absolute here,
    because discovery checks every rollout on disk has an index row.
    """
    conn = sqlite3.connect(home / ".codex" / "state_5.sqlite")
    conn.executescript(
        "CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT NOT NULL,"
        " created_at_ms INTEGER, updated_at_ms INTEGER, source TEXT NOT NULL,"
        " thread_source TEXT, cwd TEXT NOT NULL, git_branch TEXT,"
        " git_origin_url TEXT, first_user_message TEXT NOT NULL DEFAULT '',"
        " archived INTEGER NOT NULL DEFAULT 0, agent_path TEXT,"
        " agent_nickname TEXT);"
        "CREATE TABLE thread_spawn_edges (parent_thread_id TEXT NOT NULL,"
        " child_thread_id TEXT NOT NULL PRIMARY KEY, status TEXT NOT NULL);"
    )
    columns = list(CODEX_INDEX["threads"][0])
    conn.executemany(
        f"INSERT INTO threads ({', '.join(columns)})"
        f" VALUES ({', '.join('?' * len(columns))})",
        [
            tuple(
                str(home / ".codex" / row[c]) if c == "rollout_path" else row[c]
                for c in columns
            )
            for row in CODEX_INDEX["threads"]
        ],
    )
    conn.executemany(
        "INSERT INTO thread_spawn_edges VALUES (?, ?, ?)",
        [
            (e["parent_thread_id"], e["child_thread_id"], e["status"])
            for e in CODEX_INDEX["thread_spawn_edges"]
        ],
    )
    conn.commit()
    conn.close()


def list_sessions(home: Path, provider: str, *, quiet: bool = False) -> list[dict]:
    """``session-browser list`` against *home*.

    ``quiet`` fails on anything written to stderr. Discovery logs there when
    it abandons the Codex index for the file scan, so a quiet run is proof
    the index path produced the result, not a silent fallback.
    """
    payload = cli_json(home, ["list", "--provider", provider], quiet=quiet)
    return payload["sessions"] if isinstance(payload, dict) else payload


def cli_json(home: Path, argv: list[str], *, quiet: bool = False):
    """``session-browser <argv> --format json`` against *home*, parsed."""
    env = os.environ.copy()
    env["HOME"] = env["USERPROFILE"] = str(home)  # the second is Windows'
    for var in ("CLAUDE_CODE_SESSION_ID", "CODEX_THREAD_ID"):
        env.pop(var, None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "session_browser.app",
            *argv,
            "--format",
            "json",
        ],
        cwd=REPO_ROOT,
        env=env,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if result.returncode:
        sys.stderr.write(result.stderr)
        raise SystemExit(f"session-browser {' '.join(argv)} failed")
    assert not (quiet and result.stderr), result.stderr
    return json.loads(result.stdout)


# ----------------------------------------------------------------- raw facts
# These hold in both states. They are claims about what the providers write,
# checked against the recorded graph with no session-browser code involved, so
# a later implementation can rely on them -- and a provider upgrade that breaks
# one shows up here rather than as a mysteriously wrong tree.


def check_claude_raw_facts() -> None:
    edges = CLAUDE["edges"]
    by_child = {e["child_agent_id"]: e for e in edges}
    files = sorted(SUBAGENTS_DIR.glob("agent-*.jsonl"))
    on_disk = {f.stem.removeprefix("agent-") for f in files}
    assert on_disk == set(by_child), f"subagent files {on_disk} != spawned {by_child}"

    # A grandchild is stored FLAT beside its parent agent, not nested under
    # it: nesting lives in the sidecar, never in the directory layout.
    nested = [p for p in SUBAGENTS_DIR.iterdir() if p.is_dir()]
    assert not nested, f"unexpected nested directories: {nested}"

    for f in files:
        agent_id = f.stem.removeprefix("agent-")
        edge = by_child[agent_id]
        meta = json.loads(
            f.with_name(f.stem + ".meta.json").read_text(encoding="utf-8")
        )
        assert meta["toolUseId"] == edge["tool_use_id"], (agent_id, meta)
        assert meta["description"] == edge["description"], (agent_id, meta)
        if edge["spawner"] == CLAUDE_PARENT:
            assert meta["spawnDepth"] == 1 and "parentAgentId" not in meta, meta
        else:
            assert meta["spawnDepth"] == 2, meta
            assert meta["parentAgentId"] == edge["spawner"], meta

        first = json.loads(f.read_text(encoding="utf-8").splitlines()[0])
        # sessionId on a subagent's records names the PARENT session. Using it
        # as the child's id files every child under its parent's identity --
        # the same trap Codex's payload.session_id sets.
        assert first["sessionId"] == CLAUDE_PARENT, first["sessionId"]
        assert first["agentId"] == agent_id and first["isSidechain"] is True
        assert first["promptId"] == edge["spawn_prompt_id"], (agent_id, first)

    # promptId names the ROOT turn in the parent, not the direct spawner: the
    # grandchild shares it with the child that spawned it. So it groups a
    # fan-out, and it cannot on its own say which agent spawned which.
    turns: dict[str, set[str]] = {}
    for e in edges:
        turns.setdefault(e["spawn_prompt_id"], set()).add(e["child_agent_id"])
    grouped = sorted(
        sorted(by_child[c]["description"] for c in g) for g in turns.values()
    )
    assert grouped == [["alpha", "beta"], ["delta", "gamma"]], grouped


def check_claude_interrupted_raw_facts() -> None:
    """What Claude Code leaves behind when a run is killed mid-subagent.

    The spawning side never gets the ``agentId: …`` tool result here: the
    parent's tool_result for the Agent call is a bare denial string. So the
    only edge from the parent's side is the tool_use id itself, which the
    child's sidecar repeats. Everything else about the kill is in the child.
    """
    edge = INTERRUPTED["edge"]
    sub_dir = KILL_PROJECT_DIR / KILL_PARENT / "subagents"
    files = sorted(sub_dir.glob("agent-*.jsonl"))
    assert [f.stem.removeprefix("agent-") for f in files] == [edge["child_agent_id"]]
    (f,) = files
    meta = json.loads(f.with_name(f.stem + ".meta.json").read_text(encoding="utf-8"))
    assert meta["toolUseId"] == edge["tool_use_id"], meta
    assert meta["description"] == edge["description"], meta
    assert meta["spawnDepth"] == 1 and "parentAgentId" not in meta, meta

    parent = [
        json.loads(line)
        for line in (KILL_PROJECT_DIR / f"{KILL_PARENT}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    calls = [
        b
        for r in parent
        if r["type"] == "assistant"
        for b in r["message"]["content"]
        if b.get("type") == "tool_use" and b.get("name") == "Agent"
    ]
    assert [c["id"] for c in calls] == [edge["tool_use_id"]], calls
    assert calls[0]["input"]["description"] == edge["description"], calls[0]
    (answer,) = [
        r
        for r in parent
        if r["type"] == "user"
        and isinstance(r["message"]["content"], list)
        and any(
            b.get("type") == "tool_result"
            and b.get("tool_use_id") == edge["tool_use_id"]
            for b in r["message"]["content"]
        )
    ]
    # No agentId anywhere in the answer: a killed child is never announced to
    # its parent, so a linker that waits for the spawn-side id never sees it.
    assert answer["toolUseResult"] == INTERRUPTED["parent_tool_use_result"], answer
    assert answer["toolDenialKind"] == INTERRUPTED["denial_kind"], answer
    assert "agentId" not in json.dumps(answer), answer

    child = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    first = child[0]
    assert first["sessionId"] == KILL_PARENT and first["isSidechain"] is True, first
    assert first["agentId"] == edge["child_agent_id"], first
    assert first["promptId"] == edge["spawn_prompt_id"], first
    # The child's one tool call is answered by the same denial its parent got,
    # and the transcript ends on the interruption marker, not on a result.
    tool_uses = [
        b
        for r in child
        if r["type"] == "assistant"
        for b in r["message"]["content"]
        if b.get("type") == "tool_use"
    ]
    assert len(tool_uses) == 1 and tool_uses[0]["name"] == "Bash", tool_uses
    denied, last = child[-2], child[-1]
    assert denied["toolDenialKind"] == INTERRUPTED["denial_kind"], denied
    assert denied["message"]["content"][0]["tool_use_id"] == tool_uses[0]["id"], denied
    assert last["type"] == "user", last
    assert last["message"]["content"][0]["text"] == INTERRUPTED["child_last_text"], last


def check_claude_workflow_raw_facts() -> None:
    """Where a Workflow-tool agent lands, and what links it to its parent.

    The transcript is one directory deeper than an Agent-tool child, under
    ``subagents/workflows/<runId>/``, and its sidecar carries no toolUseId.
    The edge runs through the run id instead: the parent's Workflow tool
    result names it, the directory is named for it, and the journal beside
    the transcript maps each agent id to its label.
    """
    edge = WORKFLOW["edge"]
    run_dir = (
        WF_PROJECT_DIR / WF_PARENT / "subagents" / "workflows" / WORKFLOW["run_id"]
    )
    flat = list((WF_PROJECT_DIR / WF_PARENT / "subagents").glob("agent-*"))
    assert not flat, f"a workflow agent should not be stored flat: {flat}"
    files = sorted(run_dir.glob("agent-*.jsonl"))
    assert [f.stem.removeprefix("agent-") for f in files] == [edge["child_agent_id"]]
    (f,) = files
    meta = json.loads(f.with_name(f.stem + ".meta.json").read_text(encoding="utf-8"))
    assert meta["agentType"] == "workflow-subagent", meta
    assert meta["description"] == edge["description"], meta
    assert meta["workflowPhase"] == WORKFLOW["phase"], meta
    assert meta["spawnDepth"] == 1 and "toolUseId" not in meta, meta

    journal = [
        json.loads(line)
        for line in (run_dir / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    (started,) = [j for j in journal if j["type"] == "started"]
    assert started["agentId"] == edge["child_agent_id"], started
    assert started["label"] == edge["description"], started

    parent = [
        json.loads(line)
        for line in (WF_PROJECT_DIR / f"{WF_PARENT}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    calls = [
        b
        for r in parent
        if r["type"] == "assistant"
        for b in r["message"]["content"]
        if b.get("type") == "tool_use" and b.get("name") == "Workflow"
    ]
    assert [c["id"] for c in calls] == [WORKFLOW["tool_use_id"]], calls
    (answer,) = [
        r
        for r in parent
        if r["type"] == "user"
        and isinstance(r["message"]["content"], list)
        and any(
            b.get("type") == "tool_result"
            and b.get("tool_use_id") == WORKFLOW["tool_use_id"]
            for b in r["message"]["content"]
        )
    ]
    result = answer["toolUseResult"]
    assert result["status"] == "async_launched", result
    assert result["runId"] == WORKFLOW["run_id"], result
    assert result["transcriptDir"].endswith(
        f"subagents/workflows/{WORKFLOW['run_id']}"
    ), result
    # The launch answer names no agent: agent ids exist only once the run has
    # started them, in the journal and in the run record under workflows/.
    assert "agentId" not in json.dumps(result), result
    run_record = json.loads(
        (
            WF_PROJECT_DIR / WF_PARENT / "workflows" / f"{WORKFLOW['run_id']}.json"
        ).read_text(encoding="utf-8")
    )
    agents = [
        p for p in run_record["workflowProgress"] if p["type"] == "workflow_agent"
    ]
    assert [a["agentId"] for a in agents] == [edge["child_agent_id"]], agents
    # Completion reaches the parent as a task-notification user record with a
    # promptId of its own, not the turn that launched the run.
    (done,) = [
        r for r in parent if (r.get("origin") or {}).get("kind") == "task-notification"
    ]
    assert done["promptId"] != WORKFLOW["spawn_prompt_id"], done
    assert WORKFLOW["tool_use_id"] in done["message"]["content"], done

    child = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    first = child[0]
    assert first["sessionId"] == WF_PARENT and first["isSidechain"] is True, first
    assert first["agentId"] == edge["child_agent_id"], first
    assert first["promptId"] == edge["spawn_prompt_id"], first


def check_opencode_raw_facts() -> None:
    rows = {r["id"]: r for r in OPENCODE_ROWS}
    fork = OPENCODE["fork"]
    # A fork is not a child: it records no parent at all...
    assert rows[fork["session"]]["parent_id"] is None
    # ...but it carries copies of its source's spawn records, still naming the
    # source. Rebuilding edges from task parts would credit both to the fork.
    copied = OPENCODE["fork_copied_spawn_records"]
    assert {c["in_session"] for c in copied} == {fork["session"]}, copied
    assert {c["names_spawner"] for c in copied} == {fork["forked_from"]}, copied
    for e in OPENCODE["edges"]:
        assert rows[e["child"]]["parent_id"] == e["spawner"], e
    # Interrupted mid-run (OpenCode 2.x): unlike a killed Claude subagent,
    # the spawning side still names the child -- the parent's `subagent`
    # tool ends "aborted" with the child's id in its message -- and the
    # child keeps its parent_id, so the edge survives the kill on both sides.
    cut = OPENCODE["interrupted"]
    parent, child = cut["parent"], cut["child"]
    assert rows[child]["parent_id"] == parent, rows[child]
    assert rows[parent]["parent_id"] is None, rows[parent]
    spawn = cut["spawning_side"]
    assert spawn["tool_name"] == "subagent" and spawn["status"] == "error", spawn
    assert spawn["error"]["type"] == "aborted", spawn
    assert spawn["error"]["message"].endswith(f"(sessionID: {child})"), spawn
    assert cut["idle_outcome"] == {"parent": "interrupted", "child": "interrupted"}
    assert cut["child_last_record"] == {"type": "idle", "outcome": "interrupted"}


def codex_rollout(thread_id: str) -> list[dict]:
    (path,) = CODEX_HOME.glob(f"sessions/*/*/*/rollout-*-{thread_id}.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check_codex_raw_facts() -> None:
    edges = CODEX["edges"]
    spawner_of = {e["child"]: e["spawner"] for e in edges}
    by_child = {e["child"]: e for e in edges}

    def root_of(thread_id: str) -> str:
        while thread_id in spawner_of:
            thread_id = spawner_of[thread_id]
        return thread_id

    def depth_of(thread_id: str) -> int:
        return 0 if thread_id not in spawner_of else 1 + depth_of(spawner_of[thread_id])

    def path_of(thread_id: str) -> str:
        e = by_child.get(thread_id)
        return "/root" if e is None else f"{path_of(e['spawner'])}/{e['task_name']}"

    for e in edges:
        child = e["child"]
        records = codex_rollout(child)
        metas = [r["payload"] for r in records if r["type"] == "session_meta"]
        meta = metas[0]
        spawn = meta["source"]["subagent"]["thread_spawn"]
        assert meta["id"] == child and meta["thread_source"] == "subagent", meta
        # Nesting is recursive: the parent is the DIRECT spawner, depth counts
        # from the root, and agent_path spells out the whole chain rather than
        # a leaf name.
        assert spawn["parent_thread_id"] == e["spawner"], (e, spawn)
        assert spawn["depth"] == depth_of(child), (e, spawn)
        assert spawn["agent_path"] == meta["agent_path"] == e["agent_path"], e
        assert e["agent_path"] == path_of(child), e
        # The spawner is also written at the TOP level, the shape agent-sessions
        # guards against -- here on a subagent, never on a fork.
        assert meta["parent_thread_id"] == e["spawner"], meta
        # EVERY SUBAGENT IS ALSO A FORK of its spawner. forked_from_id alone
        # cannot tell a fork from a spawn; source/thread_source can.
        assert meta["forked_from_id"] == e["spawner"], meta
        # session_id names the ROOT of the tree, not the direct parent: at
        # depth 2 the two differ. Never use it as either id.
        assert meta["session_id"] == root_of(child), (e, meta)
        # The rollout embeds its spawner's session_meta as its second record
        # (inherited history). Only the first session_meta describes the file.
        assert [m["id"] for m in metas] == [child, e["spawner"]], metas

    # Turn grouping mirrors Claude's promptId: a spawn's root_turn_id names the
    # ROOT turn, so a grandchild shares it with the child that spawned it.
    turns: dict[str, set[str]] = {}
    for e in edges:
        if root_of(e["child"]) == CODEX["roots"][0]:
            turns.setdefault(e["spawn_root_turn_id"], set()).add(e["task_name"])
    assert sorted(sorted(g) for g in turns.values()) == [
        ["alpha", "beta"],
        ["delta", "gamma"],
    ], turns

    forked = set()
    for fork in CODEX["forks"]:
        records = codex_rollout(fork["session"])
        metas = [r["payload"] for r in records if r["type"] == "session_meta"]
        assert len(metas) == 1, metas
        meta = metas[0]
        forked.add(fork["session"])
        assert meta["forked_from_id"] == fork["forked_from"], meta
        assert meta["history_base"]["thread_id"] == fork["forked_from"], meta
        # A fork -- even of a subagent -- inherits no subagent identity...
        assert meta["source"] == "exec" and meta["thread_source"] == "user", meta
        assert "parent_thread_id" not in meta and "agent_path" not in meta, meta
        # ...and, unlike an OpenCode fork, copies none of its source's spawn
        # records: it points at the source's history instead of repeating it.
        assert not any(
            (r["payload"].get("item") or {}).get("type") == "SubAgentActivity"
            for r in records
            if isinstance(r.get("payload"), dict)
        ), fork
    assert not forked & set(spawner_of), forked

    rows = {r["id"]: r for r in CODEX_INDEX["threads"]}
    with_forked_from = {
        tid for tid in rows if "forked_from_id" in codex_rollout(tid)[0]["payload"]
    }
    assert with_forked_from == forked | set(spawner_of), with_forked_from
    assert {
        r["child_thread_id"]: r["parent_thread_id"]
        for r in CODEX_INDEX["thread_spawn_edges"]
    } == spawner_of

    # An interrupted child is visible only as a started event with no matching
    # completion. The index edge status does not record it: every edge here is
    # still "open", finished or killed.
    killed = CODEX["interrupted"]
    assert not by_child[killed["child"]]["completed"]
    assert all(e["completed"] for e in edges if e["child"] != killed["child"])
    for tid in (killed["session"], killed["child"]):
        aborted = [
            r["payload"]["reason"]
            for r in codex_rollout(tid)
            if r["type"] == "event_msg" and r["payload"]["type"] == "turn_aborted"
        ]
        assert aborted == ["interrupted"], (tid, aborted)
    statuses = {r["status"] for r in CODEX_INDEX["thread_spawn_edges"]}
    assert statuses == {"open"}, statuses


# ------------------------------------------------------- session-browser view


def check_codex_review_raw_facts() -> None:
    """A ``codex review`` child: a subagent with a parent, but not a spawn.

    The parent is written at the TOP level of the child's session_meta, not
    inside ``source.subagent`` (which is the bare string "review"), and the
    pair has no thread_spawn_edges row. So the fork guard -- read the parent
    only from inside the subagent object -- is exactly what loses it, and the
    threads index has no column that carries it either.
    """
    review = CODEX["review"]
    parent, child = review["parent"], review["child"]
    want = review["child_session_meta"]
    child_rollout = codex_rollout(child)
    metas = [r for r in child_rollout if r["type"] == "session_meta"]
    assert len(metas) == 1, "a review child does not copy its spawner's history"
    meta = metas[0]["payload"]
    assert meta["source"] == want["source"], meta
    assert meta["thread_source"] == want["thread_source"], meta
    assert meta["parent_thread_id"] == parent, meta
    assert meta["session_id"] == parent and meta["id"] == child, meta
    assert meta["multi_agent_version"] == want["multi_agent_version"], meta
    assert "subagent_history_start_ordinal" not in meta, meta
    parent_meta = codex_rollout(parent)[0]["payload"]
    assert parent_meta["source"] == "exec" and "parent_thread_id" not in parent_meta
    # Spawning side: the parent's own rollout records the child's items.
    items = [
        r["payload"]
        for r in codex_rollout(parent)
        if r["type"] == "event_msg" and r["payload"]["type"] == "item_completed"
    ]
    modes = [i["item"]["type"] for i in items if i["thread_id"] == parent]
    assert modes[0] == "EnteredReviewMode" and "ExitedReviewMode" in modes, modes
    assert any(i["thread_id"] == child for i in items), items
    assert not any(
        child in (e["parent_thread_id"], e["child_thread_id"])
        for e in CODEX_INDEX["thread_spawn_edges"]
    )
    (row,) = [t for t in CODEX_INDEX["threads"] if t["id"] == child]
    assert json.loads(row["source"]) == want["source"], row
    assert "parent_thread_id" not in row, row


def check_codex_guardian_raw_facts() -> None:
    """A Guardian review thread: the approvals reviewer, opened when the
    parent asked for escalated permissions with approvals_reviewer set to
    auto_review. Shaped like a review child -- parent at the top level of
    session_meta, none inside source.subagent, no thread_spawn_edges row --
    and, unlike one, its prompt quotes the parent's history as a user
    message, so it repeats the parent's words."""
    guardian = CODEX["guardian"]
    parent, child = guardian["parent"], guardian["child"]
    want = guardian["child_session_meta"]
    child_rollout = codex_rollout(child)
    metas = [r for r in child_rollout if r["type"] == "session_meta"]
    assert len(metas) == 1, "a guardian copies no spawner history records"
    meta = metas[0]["payload"]
    assert meta["source"] == want["source"], meta
    assert meta["thread_source"] == want["thread_source"], meta
    assert meta["parent_thread_id"] == parent, meta
    assert meta["session_id"] == parent and meta["id"] == child, meta
    assert meta["multi_agent_version"] == want["multi_agent_version"], meta
    assert "subagent_history_start_ordinal" not in meta, meta
    started = next(
        r["payload"]
        for r in child_rollout
        if r["type"] == "event_msg" and r["payload"]["type"] == "task_started"
    )
    attribution = started["turn_attribution"]
    parent_rollout = codex_rollout(parent)
    parent_turn = next(
        r["payload"]["turn_id"]
        for r in parent_rollout
        if r["type"] == "event_msg" and r["payload"]["type"] == "task_started"
    )
    assert attribution["turn_trigger"] == "guardian_review", attribution
    assert attribution["parent_turn_id"] == parent_turn, attribution
    prompt = next(
        r["payload"]
        for r in parent_rollout
        if r["type"] == "response_item" and r["payload"].get("role") == "user"
    )["content"][0]["text"]
    quoted = [
        c["text"]
        for r in child_rollout
        if r["type"] == "response_item" and r["payload"].get("role") == "user"
        for c in r["payload"]["content"]
    ]
    assert any(prompt in q for q in quoted), "the guardian quotes its parent"
    parent_meta = parent_rollout[0]["payload"]
    assert parent_meta["source"] == "exec" and "parent_thread_id" not in parent_meta
    assert not any(
        child in (e["parent_thread_id"], e["child_thread_id"])
        for e in CODEX_INDEX["thread_spawn_edges"]
    )
    (row,) = [t for t in CODEX_INDEX["threads"] if t["id"] == child]
    assert json.loads(row["source"]) == want["source"], row
    assert row["thread_source"] == want["thread_source"], row


def check_codex_graph() -> None:
    """The Codex graph through both discovery paths: index and file scan."""
    spawner_of = {e["child"]: e["spawner"] for e in CODEX["edges"]}
    expected_ids = {f"codex:{r['id']}" for r in CODEX_INDEX["threads"]}
    for use_index in (True, False):
        with tempfile.TemporaryDirectory() as tmp:
            home = build_home(Path(tmp), codex_index=use_index)
            listed = {s["id"]: s for s in list_sessions(home, "codex", quiet=use_index)}
        where = "index" if use_index else "file scan"
        assert set(listed) == expected_ids, (where, sorted(set(listed) ^ expected_ids))
        for sid, s in listed.items():
            thread_id = sid.removeprefix("codex:")
            if thread_id in spawner_of:
                assert s["parent_id"] == spawner_of[thread_id], (where, s)
                assert s["subagent_kind"] == "thread_spawn", (where, s)
            elif thread_id == CODEX["review"]["child"]:
                # Known as a subagent on both paths; its parent is not read on
                # either, although the rollout carries it (see the raw facts).
                assert s["subagent_kind"] == "review", (where, s)
                assert s["parent_id"] == "", (where, s)
            elif thread_id == CODEX["guardian"]["child"]:
                # The same shape as review, and the same status today.
                assert s["subagent_kind"] == "guardian", (where, s)
                assert s["parent_id"] == "", (where, s)
            else:
                # Roots and forks alike: a fork is not a child.
                assert s["parent_id"] == "" and s["subagent_kind"] == "", (where, s)


def check_codex_inherited_history() -> None:
    """A spawned child reads as its own work, not its spawner's.

    Its rollout opens with a copy of the spawner's history (see the raw
    facts), so the root's prompt is in every descendant's file. Through
    session-browser it must not be: the root's marker finds the root alone,
    and each child is named by the task path its spawner gave it rather than
    by the root's prompt. Both discovery paths, since the file scan reads the
    copied prompt straight off the rollout and the index never stored one.
    """
    root = CODEX["edges"][0]["spawner"]
    path_of = {e["child"]: e["agent_path"] for e in CODEX["edges"]}
    for use_index in (True, False):
        where = "index" if use_index else "file scan"
        with tempfile.TemporaryDirectory() as tmp:
            home = build_home(Path(tmp), codex_index=use_index)
            listed = {
                s["id"].removeprefix("codex:"): s
                for s in list_sessions(home, "codex", quiet=use_index)
            }
            found = cli_json(
                home,
                ["search", "sb-fixture-parent", "--provider", "codex", "--mode", "ids"],
                quiet=use_index,
            )["results"]
        assert [r["session_id"] for r in found] == [root], (where, found)
        for child, agent_path in path_of.items():
            summary = listed[child]["summary"]
            assert summary.startswith(agent_path + " · "), (where, child, summary)


def check_codex_guardian_roles() -> None:
    """A guardian quotes its parent's prompt; it must not read as saying it.

    The parent's own words stay `user`; the guardian's copy of them is
    `system`, the role for copied and injected text. Both paths."""
    guardian = CODEX["guardian"]
    for use_index in (True, False):
        where = "index" if use_index else "file scan"
        with tempfile.TemporaryDirectory() as tmp:
            home = build_home(Path(tmp), codex_index=use_index)
            found = cli_json(
                home,
                [
                    "search",
                    "sb-fixture-guardian",
                    "--provider",
                    "codex",
                    "--mode",
                    "snippets",
                ],
                quiet=use_index,
            )["results"]
        roles = {r["session_id"]: r["match_roles"] for r in found}
        assert set(roles) == {guardian["parent"], guardian["child"]}, (where, roles)
        assert "user" in roles[guardian["parent"]], (where, roles)
        assert set(roles[guardian["child"]]) == {"system"}, (where, roles)


def check_opencode_graph(home: Path) -> None:
    listed = {s["id"]: s for s in list_sessions(home, "opencode")}
    expected_ids = {f"opencode:{r['id']}" for r in OPENCODE_ROWS}
    assert set(listed) == expected_ids, sorted(set(listed) ^ expected_ids)
    spawner_of = {e["child"]: e["spawner"] for e in OPENCODE["edges"]}
    for row in OPENCODE_ROWS:
        s = listed[f"opencode:{row['id']}"]
        if row["id"] in spawner_of:
            assert s["parent_id"] == spawner_of[row["id"]], s
            assert s["subagent_kind"] == "general", s
        else:
            assert s["parent_id"] == "" and s["subagent_kind"] == "", s


def claude_children(listed: list[dict]) -> dict[str, dict]:
    """Listed sessions that are recorded children, keyed by agent id.

    A Claude subagent is addressed by its transcript's file stem,
    ``agent-<agentId>``, the same rule that makes a session's id its file
    stem. Matched by suffix so the baseline, which predates that decision,
    can still say none are listed; the candidate pins the exact id.
    """
    out = {}
    for agent_id in (e["child_agent_id"] for e in CLAUDE_EDGES):
        hits = [s for s in listed if s["id"].endswith(agent_id)]
        assert len(hits) <= 1, (agent_id, hits)
        if hits:
            out[agent_id] = hits[0]
    return out


def check_baseline() -> None:
    check_claude_raw_facts()
    check_claude_interrupted_raw_facts()
    check_claude_workflow_raw_facts()
    check_opencode_raw_facts()
    check_codex_raw_facts()
    check_codex_review_raw_facts()
    check_codex_guardian_raw_facts()
    check_codex_graph()
    with tempfile.TemporaryDirectory() as tmp:
        home = build_home(Path(tmp))
        check_opencode_graph(home)
        listed = list_sessions(home, "claude")
        ids = sorted(s["id"] for s in listed)
        assert ids == sorted(f"claude:{p}" for p in CLAUDE_PARENTS), ids
        assert all(s["parent_id"] is None for s in listed), listed
        found = claude_children(listed)
        assert not found, f"Claude subagents are now discovered: {sorted(found)}"
    print(
        "PASS: OpenCode and Codex graphs match spawn-time ground truth; "
        "Claude subagents are still invisible to discovery"
    )


def check_candidate() -> None:
    check_claude_raw_facts()
    check_claude_interrupted_raw_facts()
    check_claude_workflow_raw_facts()
    check_opencode_raw_facts()
    check_codex_raw_facts()
    check_codex_review_raw_facts()
    check_codex_guardian_raw_facts()
    check_codex_graph()
    check_codex_inherited_history()
    check_codex_guardian_roles()
    with tempfile.TemporaryDirectory() as tmp:
        home = build_home(Path(tmp))
        check_opencode_graph(home)
        listed = list_sessions(home, "claude")
        found = claude_children(listed)
        missing = sorted({e["child_agent_id"] for e in CLAUDE_EDGES} - set(found))
        assert not missing, f"Claude subagents not discovered: {missing}"
        for parent_id in CLAUDE_PARENTS:
            parent = next(s for s in listed if s["id"] == f"claude:{parent_id}")
            assert parent["parent_id"] == "", parent
        for e in CLAUDE_EDGES:
            child = found[e["child_agent_id"]]
            assert child["id"] == f"claude:agent-{e['child_agent_id']}", child
            if e["spawner"] in CLAUDE_PARENTS:
                want = e["spawner"]
            else:
                want = found[e["spawner"]]["id"].split(":", 1)[1]
            assert child["parent_id"] == want, (e, child)
            assert child["subagent_kind"], child
    print("PASS: Claude, OpenCode and Codex graphs match spawn-time ground truth")


def main() -> None:
    modes = {"baseline": check_baseline, "candidate": check_candidate}
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} {{baseline,candidate}}")
    try:
        check = modes[sys.argv[1]]
    except KeyError:
        raise SystemExit(
            f"unknown mode {sys.argv[1]!r}; choose baseline or candidate"
        ) from None
    check()


if __name__ == "__main__":
    main()
