---
name: using-session-browser
description: Recover what earlier agent sessions actually said — the history, reasoning and precedent that is not in the repo, the tracker or this conversation, across every project on this machine. Use whenever the user asks why something was done, decided or dropped; asks you to find the session where something happened; refers to work this conversation has no memory of ("we did this before", "last week", "the thing we sent over"); says they can't remember or have lost track; or asserts something about the past you cannot confirm from the tree. Reach for it BEFORE answering from the repo, git log or the tracker alone, and before saying there is no record of something. Also on "use session browser", "check the sessions", "read the last session", "find where we", "for context", "for history", "what was the rationale". For a cold-open state of play, `where-are-we` runs first and calls this for any single session it needs.
---

# Using Session Browser

`session-browser` searches every Claude Code, Codex, OpenCode, Pi and Grok session on
this machine. Narrow before you read: metadata, then a rare phrase, then a
window — never a whole transcript to stdout.

## The four traps that produce a wrong answer

Everything after this section makes you faster. These four make you **wrong**,
silently, with exit 0. Read them before your first command.

**1. Text filters are substrings, not names.** `--repo coffee_run` also matches
`coffee_run_private`; `--cwd api` also matches `api-gateway`. So any count off
a filtered `list` or `stats` is an upper bound. The receipt is already in the
output: `stats --format json` returns `top_cwds`, which decomposes your own
filter — read it back before you report a number, and group `list` results by
their `cwd` field. A filter that matches nothing returns an empty set rather
than an error, so a typo (`--repo coffe_run`) looks exactly like an answer.
They also only filter on where a session *started*. A sentinel, `/goal` run or
handoff started in one project often files issues or edits files in another,
and `--cwd` on the second hides it. `--touches PATH` keeps every session that
*worked* there, wherever it started, so use it in place of `--cwd` before you
say a project has no session about something. When the user names a source ("one
of the sentinels raised it"), search that source's sessions too.

**2. A hit is as often a quotation as a statement.** A transcript records every
file the agent read, every diff, every pasted doc — not only what someone said.
`--mode snippets` puts a `role` on each snippet: `tool` means the phrase was in
something the agent *read*, `user` and `assistant` mean somebody wrote it, and
`system` is injected or copied text — compaction summaries, task notifications,
pasted reports — which can quote earlier speech and is never fresh evidence
that anyone said it *there*. Check `role` before quoting a hit as evidence that
a thing was discussed. `--mode ids` carries no snippets, which is why ids alone
nominate candidates and never confirm a finding. For the census, read
`match_roles` on each result: every match counted by role, never capped by
`--max-snippets`. Counting snippet roles yourself counts at most 20 per result
and silently truncates the tally. To make roles *decide* rather than report,
search with `--role user,assistant`: matches in tool and system text are
dropped before anything is counted, sorted or limited, in every mode.

**3. Sessions self-correct.** A confident mid-session claim is often reversed a
few entries later: claim → user pushback → correction. Treat any snippet or
mid-session window as a *lead*. Before quoting a decision, read the ending —
`get ID --role assistant --tail 10`. To *find* a reversal rather than guard
against one, search the phrases people actually use — "I was wrong", "I was
mistaken", "actually", "correction" — then check that claim and correction
share a session and that both are `assistant`- or `user`-authored, not `tool`.
A decision can also be reversed in a *later* session, often the same day. To
ask "was this reversed, is it still open?", search from the deciding entry on
with `--after ID:ENTRY`: the rest of that session, then everything later. Leave
out `--cwd`, and list the project's open tracker items before you say nothing
is outstanding. A date typed into `--since` is how this goes wrong: the day
after a 15:00 decision skips the 17:10 session that reopened it.

**4. `stats` counts what it discovered, not what is readable.** It never opens
a transcript, by design — it says so in the payload, `"transcript_health":
"not_checked"` — so its total cannot see sessions that are corrupt or empty.
`list` does open them, but it does **not** remove them: all of them stay in
`.sessions`, and the warning names a handful of ids and then says "(N more)".
Use its top-level `counts.readable` rather than treating the array length as a
readable count. Also note the total is caller-relative: your own live session,
and its subagents, are excluded unless you pass `--include-current`.

## Flags are not documented here

Flag semantics, defaults, enum values, and complete JSON key sets live in
`session-browser <cmd> --help`, next to the code that implements them. This
skill deliberately does not restate them: a restatement is a copy, and it goes
stale on the commit that changes the flag or payload. This skill tells you
*which* flag and *why* — run `--help` before parsing a command whose exact
envelope or nested object shape decides your answer.

If a command or flag this skill teaches comes back `invalid choice` or
`unrecognized arguments`, suspect the binary on your PATH before you suspect
the skill — refresh the install and retry the narrowing command rather than
working around it by dumping full transcripts. But this skill can be wrong too;
where they disagree, `--help` describes the binary you are actually running.

## Retrieval Workflow

1. **Orient.** `session-browser stats --format json` (shared filters apply,
   e.g. `--here`, `--since -7d`) gives provider counts, per-day activity,
   `projects` — each project's sessions split by provider, worktree directories
   folded into one name — and `top_cwds` values you can feed straight to
   `--cwd`. Subagents are counted in every total; `--no-subagents` leaves only
   sessions a person started. Mind trap 4 on its total.
2. **Discover with metadata.** Two things distort discovery before any trap
   does, and both are properties of the corpus rather than of your query:

   - **Worktrees.** `--repo` goes by a project's name, and a worktree kept in
     one of the usual places has its project's (`list --help` lists them under
     `--repo`). One kept anywhere else goes by its own directory's name, unless
     OpenCode or a Codex Git origin says better. A reused worktree path can hold
     work from several projects over time: if completeness matters, search
     without `--repo` and inspect `cwd`.
   - **Other agents are writing to the corpus while you read it.** Hit counts
     and roles move under you, and a sibling answering your question can put
     its answer into your results. `--until -30m` gives a stable snapshot;
     without one, a measurement is not reproducible even by you. A row with
     `live: true` is still open in a running agent, so its counts and its
     `ending` are as of your read.
   - **One conversation can be two files.** A Claude session resumed into a
     new one copies its history there: `continued_in`/`continued_from` link
     the pair. Read the newer one and count them once.

   Then: never dismiss a session from its `summary` alone
   — the summary is often just the first user message, so a bare `/model` or
   `/clear` label can hide hours of work (or, when `summary_is_recap` is true,
   Claude Code's own recap of where the session stood). Every `list` row carries
   `total_entries` and `duration_seconds`; `total_entries` is the *primary*
   signal, and the trap runs both ways — a huge `duration_seconds` on a
   2-entry session is a stale record whose file was touched days later, not
   deep work. When one session is known and the question is what else was
   happening near it, `list --around ID` returns its temporal neighbours;
   do not hand-compute a window from its timestamp.
3. **Search rare phrases, and pick the mode by how broad the query is.**
   Pass alternate phrasings together — `search "phrase a" "phrase b"` ORs them
   in one scan. "Rare" means rare *in this corpus*: ordinary English ("delete",
   "batch", "table") and vocabulary shared across projects ("App Store",
   "tethered") match most of it. Three common words matched 71% of the corpus
   in one measured run, and it cost three seconds to find that out — so when a
   query feels broad, run it in `--mode ids` and look at the count before
   refining. When the phrase is specific, go straight to `--mode snippets`
   (step 4): both modes parse the same candidate transcripts, so `ids` followed
   by `snippets` on the same query does the whole scan twice for no new
   information. Prefer multiword phrases the answer itself would contain. Summaries are scanned too, so words from
   how the work would be *titled* are good phrases; a summary-only hit returns
   `match_count 0` with the phrases in `summary_matches`. Matching is literal
   and markdown-insensitive, never semantic.
4. **Triage with `--mode snippets`.** Raw `match_count` measures how often a
   phrase *appeared*, and tool output dominates it: a README re-read or a
   tracker listing outscores the session where the thing was decided, and
   `--sort oldest` then finds the earliest *quote*. In one measured run that
   sent every "where was X decided" question to a file read. So for who-said,
   where-decided and when-first questions, search with `--role user,assistant`:
   sessions that only quote the phrase drop out before `--limit`, and
   `match_count`, `--sort matches|oldest` and the snippets count only what
   people and agents wrote. Without `--role`, check `match_roles` (trap 2) and
   use `first_authored_match`/`last_authored_match` as entry indices for step 5
   — `null` there means only tools and injected text matched.
5. **Retrieve only what you need.** Read a window with `get ID --entries A:B`,
   `--tail N` or `--head N`, or `--brief` for the usual pair — what it was
   asked to do and where it got to — in one read. To read one voice, filter by
   role: `--role user`
   is the intent trail, `--role assistant` gives conclusions without tool noise,
   `--role error` the failed calls. `--role user` is whoever the transcript says
   the user was: a person nearly always, but also what a slash command printed,
   and in a subagent or a handoff the agent that wrote the prompt, so read before
   you quote one as something they said. Interrupt markers, task notifications
   and the auto-written summary at the top of a resumed session are
   `--role system`, so **when a session was compacted its earliest intent lives
   there, not in `--role user`**. Batch several
   candidates into one call: `get ID1 ID2 ID3 --role user --head 3`.
6. **Synthesize.** Mention `skipped` sessions and parse warnings when the JSON
   reports them.

## Quick Reference

| Need | Command |
|------|---------|
| Orient in an unfamiliar history | `session-browser stats --here --format json` |
| Recent sessions in a project | `session-browser list --cwd project --limit 10` |
| Sessions from this project | `session-browser list --here --limit 10` |
| What else happened around a known session | `session-browser list --around ID --limit 15` |
| Size up a query that may be broad | `session-browser search "phrase" --cwd my-project --mode ids --limit 10` |
| Alternate phrasings, one scan | `session-browser search "phrase a" "phrase b" --mode ids` |
| Find and inspect a rare phrase in one scan | `session-browser search "rare phrase" --mode snippets --context 120 --limit 5` |
| Rank by hit count, not recency | add `--sort matches` |
| Where it was said, not where it was quoted | add `--role user,assistant` (with `--sort oldest` for when it was first said) |
| Read the matched region | `session-browser get ID --entries 38:60` |
| What was asked for, and how it ended | `session-browser get ID --brief` |
| Either half on its own | `--role user`, or `--role assistant --tail 20` |
| Original intent in a compacted session | `session-browser get ID --role system --head 3` |
| Triage several candidates at once | `session-browser get ID1 ID2 ID3 --role user --head 3` |
| Whole transcript | `session-browser get ID --output build/session.md` |
| Drop harness/scratch noise | `--exclude-cwd /private/tmp/` (repeatable, applied before `--limit`) |
| A stable snapshot while other agents are working | add `--until -30m` |
| Every time an agent ran a command, and what came back | `session-browser calls --command cue --format text` (`--errors` for failures only) — what was *run*, whichever tool ran it; a mention in an argument, a quoted string or a heredoc is not a hit |
| Which subcommands of it were used, how often | `session-browser calls --command cue --count-by` |
| What one session ran, or where it went wrong | `session-browser calls --session ID --format text`, or with `--errors` |
| What the user asked for, in every project, over some days | `session-browser messages --since -3d --no-subagents --no-commands --format text`; `--role user,assistant` for both voices. It goes by when each message was written, not by when its session last did anything |
| Sessions that worked in a directory or on a file, wherever they started | `session-browser list --touches PATH` (the same flag on `search`, `calls`, `messages` and `stats`) |
| What came after a session you know | `session-browser list --after ID`; `--before ID2` as well for the span between the two |
| Which skills the model loaded, how often | `session-browser calls 'skill": "' --tool Skill --count-by` — a slash command the user typed is not a Skill call; parsing the `.jsonl` by hand double-counts calls |
| When something was first said | `search "phrase" --sort first-said` — `--sort oldest` is by last activity; `first_said_at` is on each result |
| Today's or yesterday's sessions | `--since today`, or `--since yesterday --until yesterday` (local days) |
| What was left half-done | `session-browser list --since -1w --ending unfinished` — `ending` on every row says completed, unanswered, mid-action or interrupted (null when it cannot say) |
| When each turn happened | `get ID --format text` stamps every entry (UTC); JSON has `timestamp` |
| Every match, not the first N | omit `--limit` entirely — it is unbounded by default |
| Who said it, without reading snippets | `match_roles` on each result |
| Which session handed this one its work (via Herdr) | `get ID` reports `briefed_by` when its opening names a brief in a Claude scratchpad |
| Which sessions one handed work to | `session-browser search "<its id>/scratchpad" --role user --mode ids` |

A canonical id (`claude:76458688-…`, copyable from the TUI with `i`) goes
straight to `get ID` — no `list`/`search` first. A unique id *prefix* resolves
like a git short hash; an ambiguous one errors and lists candidates, and a full
id matching nothing suggests near misses, which recovers a typo mid-id.

Judgment `--help` does not carry:

- Whenever `--limit` drops results, `list` and `search` say so in `warnings`
  with a count and date range. **A listing with no such warning is complete.**
- **To read results, ask for `--format text`; keep JSON for keys you will
  compute on.** `search --format text` prints one header per result and each
  snippet as `[entry_index] role: …`, the index ready for `get --entries`;
  `list --format text` is one tab-separated row per
  session, entries and duration included. That is the projection agents
  otherwise write by hand over `--format json`. Its warnings go to stderr —
  read them, do not discard them; an empty result says so there too. Reach for JSON when the answer depends on a
  key text omits, such as `match_roles` or `first_authored_match`.
- **Never cut `--format json` with `head`, `tail` or `sed`.** It is
  pretty-printed, so the cut lands mid-object and you get invalid JSON with
  exit 0. To cap lines, use `--format jsonl` (`list`, `search`): line 1 is the
  envelope, whose `records` says how many lines follow, then one whole record
  per line.
- `--around ID --limit 15` is a k-nearest query — the 15 closest sessions
  regardless of window. Adjust `--window` only for a hard time cutoff.
- Judge neighbours by `offset` *and* `duration_seconds` together: a small
  offset on a very long session is a concurrent sibling, not a predecessor.
- `--sort` is not a shared filter, and `stats` has none at all.
- The user may keep an ignore file hiding noisy paths such as loop runs. Like
  ripgrep's, it is silent: ignored sessions are simply absent from `list`,
  `search` and `stats`, while `get ID` still reads one. Pass `--no-ignore`
  when the user asks about work in those paths, or when `warnings` says a
  filter came back empty because of it — not to double-check every result.
- Subagents are sessions of their own (a Claude one is `claude:agent-…`),
  and they match the same searches their parent does. A row with a
  `parent_id` is work that session delegated: group it under its parent
  rather than triaging both, and read the parent for why it was spawned.
  `get ID --tail N` on a subagent shows what it was doing when it stopped.
- A Codex **fork** holds only what came after the fork. `get` on one carries
  `forked_from` (text output leads with it): its earlier history is the first
  `entries` entries of that session, not missing.
- An entry labelled `(rewound)` (`"rewound": true` in its metadata) was undone
  by a Codex rewind: it ran, but the conversation went on from before it, so
  read the entries after it for what was actually asked.
- `--here` cannot see sessions with no recorded cwd. If its `warnings` says it
  excluded some and they matter, reach them with `--cwd`, a content search, or
  `--provider`.
- History has a floor per provider: a harness that prunes its own transcripts
  leaves nothing before a date, and an empty window then looks like "no such
  session". When the work is older than your hits, find the floor first with
  `list --provider claude --sort oldest --limit 1` (and for each other
  provider). If the work predates it, say the session is gone and date the work
  from `git log --all --grep` and the tracker instead. Searching window after
  window below the floor finds nothing, and every empty one reads as evidence.

## Baseline Failures To Avoid

| Failure | Better Move |
|---------|-------------|
| Broad query like `session-browser`, `search`, `output`, `token` | Rare multiword phrases and filters first |
| Triaging a session as noise from its `summary` | Summaries lie; check `total_entries` and `duration_seconds` from the `list` row you already have |
| Reading a huge `duration_seconds` as deep work | `total_entries` is primary — 66h on a 2-entry session is a stale record touched later |
| Reporting a count off `--repo`/`--cwd` without checking it | Both are substrings; read `top_cwds` or group hits by `cwd` before quoting a number |
| Quoting a search hit as proof a topic was discussed | Check the snippet's `role` — `tool` means the agent read it, not said it |
| A hit with `match_count: 1` inside the repo that owns the phrase | That is the shape of a file read, not a discussion; confirm with `role` and surrounding entries |
| Quoting a conclusion from a mid-session snippet | Sessions self-correct; confirm against the ending with `--role assistant --tail N` |
| Reporting how a run ended from the entry stream alone | Codex filters lifecycle text out of the entries — `<turn_aborted>`, goal-status context — so an interrupted run just stops at a tool result and every `--role` (including `system`) is silent about it. For the reason, tail its own rollout (`find ~/.codex/sessions -name '*<session-id>*'`): the closing `turn_aborted` record carries the reason and `thread_goal_updated` the goal status, which separates an intentional stop from a crash or a usage limit |
| Reading implementation docs before trying the CLI | Use `--help`, `list` and `search` unless you are changing the tool |
| Blind `get ID` to stdout | `--entries`/`--head`/`--tail` for a window, `--role` for one voice, `--output` for the whole thing |
| One `get` per candidate while triaging | Batch: `get ID1 ID2 ID3 --role user --head 3` |
| Re-running search per alternate phrase | One `search "a" "b" "c"` scans all transcripts once |
| Hand-computing a window from a timestamp to find neighbours | `list --around ID` — one call, anchor excluded, signed `offset` |
| Raising `--limit` to reach an old session | Heed the truncation warning: `--sort oldest` or a `--since`/`--until` window gets there directly |
| Raising `--limit` because scratch sessions fill the results | Subtract them: `--exclude-cwd <path>`, which runs before `--limit` |
| Assuming `--repo` always recovers a worktree's parent project | It does for the usual worktree directories; one kept elsewhere goes by its *own* name. Search unscoped and inspect `cwd` when completeness matters |
| Answer found, but its artifact doesn't match the question's nouns | Wrong workstream — vocabulary recurs across projects; treat it as unconfirmed and keep searching |
| Your own or a sibling session pollutes results | Yours and its subagents are auto-excluded; for a concurrent sibling add `--until -30m` |
| Pasting a full transcript into the final answer | Summarize it |
