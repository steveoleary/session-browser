# session-browser — Agent Instructions

A Python CLI + TUI (`session_browser/`) that discovers and retrieves prior
agent sessions across providers (Claude Code, Codex, OpenCode, Pi, Grok). Tests
live alongside the code in `session_browser/`: `tests.py` and the `test_*.py`
modules beside it.

Committed regression fixtures live in `docs/fixtures/`. Each has a
`verify_case.py` and a declared accepted state; run them with
`python -m session_browser.case_runner run`. One of them,
`fresh-agent-skill-brief`, checks the documented retrieval workflow rather than
the code — run it after changing `skills/using-session-browser/SKILL.md` or the
argparse help. Its other half hands the same questions to a fresh agent;
`docs/fixtures/fresh-agent-skill-brief/run_headless.sh` drives one run, and is
a convenience the case runner never calls. Read the friction report it
produces; the answers are not a score.

`CLAUDE.md` is a symlink to this file. There is one set of instructions on
purpose — nothing here is Claude-specific, and a second copy is a copy that
drifts. Edit `AGENTS.md`.

## Running tests

```bash
scripts/gate                                                # all that CI runs
source .venv/bin/activate
python -m pytest session_browser/ -q -n 6 --dist loadgroup  # the suite alone
```

Run `scripts/gate` before a push: the suite, ruff twice and the committed
fixtures side by side, in about a minute, then GATE PASSED or what failed. It
brings `.venv` up to `uv.lock` first; for the suite alone that is yours to do
(`uv sync`).

Without `-n` the suite (2,500 tests, 2026-12-22) runs one test at a time and
takes several minutes, past an agent harness's default 2-minute command timeout,
which kills it with exit 137 and no output. `--dist loadgroup` keeps
`test_performance.py` on one worker; without it every worker that got a part of
that file would measure the whole corpus again. For one file or one test, leave
both off: starting the workers takes longer.

## Linting

`ruff check .` — configured in `pyproject.toml`. **The baseline is zero
findings**, and two hooks hold it. A `PostToolUse` hook lints a Python file as
Claude Code's own editing tools change it. What goes past that, a file changed
from a shell or by another agent, the `pre-commit` hook refuses
(`scripts/hooks/lint-guard`): before it, CI on `main` stayed red for five weeks
over one line. `ruff check --fix` handles the safe ones.

`ruff format .` — the repo is format-clean and both hooks check it. Width is
88, ruff's default; 79 was measured first and produced *more* churn, because
more lines breached it and got exploded one-argument-per-line.

Record any pure whole-repo reformat in `.git-blame-ignore-revs` so `git blame`
skips it (GitHub honours it automatically; locally `git config
blame.ignoreRevsFile .git-blame-ignore-revs`, once per clone). Only list a
revision that really is pure — a wrong one makes a line's real author
unfindable.

The hook reports formatting rather than fixing it: rewriting a file underneath
an agent mid-edit invites it to work from a stale copy.

Three rules are switched off in `pyproject.toml` and each says why: `RUF001`/
`RUF002` (a TUI renders `×`, `›` and en dashes on purpose), `RUF005` (style),
`BLE001` (discovery reads five other tools' files; isolating a bad file is the
design, and every catch logs).

**A `# noqa` in this repo carries a reason, and one of them is perf.**
`transcript.py` suppresses `SIM105` on the per-line decode: `contextlib.suppress`
measured at **4.85x** the cost of `try`/`except` on the non-raising path, and
that path runs once per line of every transcript read. No counter in the perf
gate sees it, so the comment is the only thing defending it. `FURB166` is
suppressed twice as a genuine false positive — the slice drops a `\u` prefix,
not `0x`.

**Suppress on a measurement, not an intuition.** Two further suppressions were
added here on plausible-sounding perf reasoning and both were wrong when
measured: `enumerate()` is *faster* than a manual counter (CPython reuses the
result tuple when its refcount is 1), and collapsing a nested `if` into `and`
is identical to three decimal places, since `and` short-circuits the same way.
Both were reverted to the idiomatic form. A hot loop is exactly where intuition
about CPython is least reliable — `timeit` it before you reach for a noqa.

## Windows

It runs natively there, and CI runs the whole suite on Windows for every pull
request and every push to `main`.
What that asks of a change made on a Mac:

- **Name the encoding wherever text is opened**, read, written or piped:
  Windows' own default is not UTF-8. A test reads the source for one left out.
- **Compare, fold and show working directories through `paths.py`.** Windows
  takes either slash and any case for one directory, and the agents there write
  four or five spellings of it. A test gets Windows' rules on any machine by
  putting `ntpath` in `paths.flavour`; the `windows_paths` fixture does it.
- **Win32 calls live in `windows.py`**, and `test_windows.py` holds a fake of
  each, so what is built on them is tested on a Mac too. Declare the argument
  and result types of a new one: an undeclared call cuts a handle to 32 bits
  without a word.
- **`bless` is for macOS or Linux**, and refuses on Windows. Two kinds of number
  are Windows' own and not enforced there: how often ripgrep is started, since a
  command line is an eighth as long, and the loop opcode budgets.
- **Keep every path in the repository under 160 characters.** Windows gives a
  checkout 260 for all of it, and `uv tool install git+https://…` puts it in a
  deep folder. A test holds it.

The shell scripts in `scripts/` and the git hooks run there from Git Bash. Their
tests are skipped, since their stand-ins are shell scripts too; CI's Windows job
installs the command for real instead, from GitHub and with `install-cli.sh`.

## Performance is a gate, not a trade-off

Retrieval speed is the product here. A change that slows it down is not weighed
against its benefit by default — the default answer is no, and anything else
needs the user to say so explicitly.

The gate is `session_browser/perf_budget.py`, enforced by `test_performance.py`
in the normal suite. It counts **work** — transcripts parsed, corpus bytes read,
ripgrep invocations, SQL statements, sessions routed to worker processes,
progress callbacks — against a fixed synthetic corpus, and compares every
counter to an exact number in `docs/perf_budgets.json`. It does not time
anything, deliberately: this machine's noise floor is an order of magnitude
larger than the regressions worth catching — nearer 0.2% — and the floor is
set mostly by what else is running, which an agent cannot control. *What moves
a timing measurement, and what does not*, below, has the numbers. Counts are
identical on every machine and every run.

**When a budget fails, do not bless it to make the suite green.** Read the
`Guards:` line in the failure — it says which optimisation the workload exists
to defend. Then either fix the change, or, if the extra work is genuinely
wanted:

1. Measure the real-world cost with `benchmarks/retrieval_compare.py` (below).
2. `python -m session_browser.perf_budget bless`, and say why in the commit
   message — the new numbers land in the diff so the decision stays visible.
3. Surface the trade-off in your handoff, before the commit lands. Consent is
   still required; it is given at review time, on the evidence, rather than
   through a modal mid-run.

Adding a workload is normal; run `bless` and the new numbers get recorded.
`python -m session_browser.perf_budget show` prints current counts without
touching the budgets. To see what a change moved -- what `bless` would record --
run it bare: `python -m session_browser.perf_budget` checks every counter and
probe against the budgets, prints each that differs with its `Guards:` line,
and writes nothing.

**`bless` records what it changed, and the record is derived.** It writes a
`_blessed` block into `docs/perf_budgets.json` naming every counter that moved
and by how much (`400 -> 486 (+21.5%)`), plus anything newly budgeted, and
prints the same thing. You do not write that block and you cannot omit it, so a
regression blessed quietly still arrives in the diff with its size attached.
That is the whole mechanism: read the block, not the assurance.

The movement is measured against the file's **committed** version, not against
whatever a previous `bless` left on disk, so the block describes the diff a
reviewer is about to read. Blessing twice — which is what happens whenever
anything else in that generated file is adjusted and re-recorded — therefore
says the same thing twice instead of replacing a movement record with an empty
one.

One hook backs this up, and it asks nothing: a confirm modal interrupts a human
who has not yet seen the evidence, and fires on benign blesses too, which
teaches them to approve it unread.

- Writing `docs/perf_budgets.json` with Edit or Write is **denied**. The file is
  generated; a hand-edit leaves numbers no run produced and skips the `_blessed`
  block entirely.
- There is deliberately **no hook on the bless command itself**. One existed and
  was removed: it grepped the shell command as a flat string, so it fired on
  prose that merely mentioned the procedure. The guard lives in `bless`
  instead, which also binds a human, Codex or OpenCode — not just Claude Code.

### The second layer: loop opcode probes

The counters above work at the grain of a file, a statement, a parse, so CPU
added *inside* a loop that does the same I/O moves none of them. A second layer
closes most of that gap: one probe per hot loop drives it over a fixed input
and counts **executed Python opcodes**. Still a count, not a timing — identical
on every machine — but fine enough to see a loop body change.

They are enforced by `TestLoopOpcodeBudgets` alongside the workload budgets,
recorded in the same file under `loop_opcodes`, and re-recorded by the same
`bless`. Measured effects for scale: `contextlib.suppress` over `try`/`except`
in the per-line decode loop is **+11.8%**; a manual counter over `enumerate()`
in the opencode row loop is **+8.7%**.

Reading a loop breach differs from reading a workload breach. It is per
iteration, and `retrieval_compare.py` cannot resolve an effect this small — that
is why the probes exist, so do not reach for the comparator to justify one.
Time the two forms directly with `timeit` on a realistic input. A *fall* is
usually a win, but check first that the probe did not simply stop covering its
loop. For the three probes that drive the parse (`loop.parse_jsonl`,
`loop.claude_tool_entries`, `loop.codex_entries`), `benchmarks/parse_timeit.py
--rev <committed revision>` does that over this machine's own transcripts.

Opcode counts are a property of the interpreter. The budgets record the Python
they were taken on (`loop_python`), and on a different version the probes skip
with a message rather than failing — the one place this module goes quiet, and
it says so when it does. Re-bless after a Python upgrade.

What still is not covered: work that stays inside C. Swapping `str.find` for a
regex is about one opcode either way. The blind spot is now "in-loop CPU that
never returns to the interpreter" rather than all of it — smaller, and far more
visible in review. A green suite is still not proof a hot loop got no heavier.

## The entry cache

`session_browser/entry_cache.py` keeps each file-backed session's parsed
entries on disk, in `$XDG_CACHE_HOME/session-browser/entries`, and its module
docstring has the measurements and the file layout. What binds you:

**A cached parse is current when its name says so, and nothing else decides.**
The name carries a fingerprint of the size and mtime of every file the parse
read, plus a hash of the parser's own source (`transcript.py`, `discovery.py`,
`compressed.py`, `entry_cache.py`, `scan_memo.py`). So there is no version
constant to bump and none to forget, and the cost is yours to expect: **edit
any of those five files and the next search parses the whole history again**,
once. On the author's corpus that is about five seconds. Time a change on its
second run, not its first. The installed command pays it once per commit on
main that touches one of them, not once per edit: it does not run this checkout
(see *The `session-browser` command*, below).

`scan_memo.py` is the same idea for discovery: what `_claude_session`,
`_pi_session` and `_grok_session` read off each transcript's head and tail is remembered in
`$XDG_CACHE_HOME/session-browser/discovery`, keyed by size and mtime and named
for the same source hash, so a transcript is opened by discovery only when it
has changed. Codex and OpenCode come out of their own indexes and are not in it.
The one thing Codex's index does not hold is how a session ended, so
`fill_endings` reads that off a rollout's end only for the sessions a command
shows or filters on, and remembers it in the same directory under
`codex-endings`; the perf gate counts those reads apart, as `ending_reads` and
`ending_bytes_read`.
A per-file scan that starts reading anything beyond the transcript -- as a
subagent's sidecar already is -- has to put that file in the signature too.

**The stateless path is still the reference.** `SESSION_BROWSER_CACHE=0` runs
every command as it ran before the cache existed, and the cache is only ever an
optimisation of that: `test_entry_cache.py` holds search to the same answer
cold, warm, without ripgrep and switched off. A new kind of phrase or record
belongs in that file's `QUERIES` or `_corpus`.

**The scan of cached text is an answer, not a hint.** `search --limit` under a
metadata sort takes a cached session's match from that scan alone and loads
only the rows it shows, so the truncation warning's count and dates rest on
the scan being exact in both directions. Change how the matcher normalizes
text -- `normalize_match_text`, `MATCH_STRIP_CHARS` -- and
`_entry_text_pattern` has to say the same thing in ripgrep's terms.
`test_ripgrep_folds_onto_ascii_exactly_as_casefold_does` holds ripgrep's case
folding to `str.casefold` codepoint by codepoint, and the deferred-search tests
in `test_entry_cache.py` hold the rest.

`benchmarks/cache_agreement.py` asks the same of the history on your own
machine, which holds record shapes no fixture has thought of: discovery three
ways, every session's cached entries against a fresh parse, and each query you
give it cached, and deferred as a limited search defers it, against stateless.
It builds its caches in a temporary directory,
so it never touches the real ones; run it after changing a parser, a scanner or
either cache. To try a change by hand, use `scripts/dev`, which gives this
checkout a cache of its own. Two parser versions must not share one: storing a
parse removes every other version's, so a search with either would throw away
what the other had cached, and both would parse the whole history every time.

**Each workload in the perf gate comes in up to three states**, because they
are three amounts of work: its plain name is the steady state (everything
cached), `.cold` is the first search of a history, `.stateless` is the cache
switched off. A workload measuring the steady state warms the cache itself,
under `ledger.muted()`, and `measure()` empties the cache before each one.
`transcripts_parsed` counts real parses; `entry_cache_loads`, `_stores` and
`_bytes_read` count what replaced them, apart from `corpus_bytes_read` on
purpose -- reading the same text from somewhere else must not pass as reading
less.

**In a test:**

- The suite's cache directory is a temporary one (`conftest.py`), shared by the
  whole run. `test_entry_cache.py` gives each test its own.
- A test about the raw prefilter -- `_rg_candidate_paths`, `_file_may_match`,
  the Codex part join -- sets `SESSION_BROWSER_CACHE=0`, or it is testing a
  path that no longer runs by default.
- A test that patches a parser function and re-reads a file it has not changed
  is served the entries cached before the patch. Change the file, or switch the
  cache off.
- "Changed" means size or mtime. A test that rewrites a file in place to the
  same length can be served the earlier read on a filesystem whose timestamps
  are coarser than the gap between its two writes. Transcripts only ever grow,
  so this is a hazard for fixtures, not for users: change the length.

**Entry metadata has to survive JSON.** A tuple, a non-string key or a NaN in
`TranscriptEntry.metadata` makes `store()` refuse that session, which is then
searched statelessly from a parse held in memory for the rest of the process
(the last eight, keyed by the cache path, so a changed transcript is parsed
afresh): a CLI search parses it once instead of twice, the TUI once in
all. Slower than cached, never wrong, and silent. The gate's
`cli.search.rare.cold` workload pins `entry_cache_stores` to the session count,
so a parser that starts emitting one shows up there.

**Deleting a session sweeps the cache** (`deletion.delete_session`), and a
daily sweep removes what was cached from transcripts a provider has pruned.
Anything new that copies transcript text to disk needs the same two answers.

## Comparing a retrieval change against another revision

Before shipping a change to search behaviour or the transcript parser, check it
against a prepared checkout of the revision you are comparing to. The comparator
never touches Git, so make the worktree yourself:

```bash
git worktree add /tmp/baseline-main main
python benchmarks/retrieval_compare.py \
  --baseline-repo /tmp/baseline-main \
  --candidate-repo . \
  --home "$HOME" \
  --current-session-env CLAUDE_CODE_SESSION_ID=<your live session id> \
  --query "some term" --query "another term" \
  --provider claude --repeats 9 --report /tmp/ab.json
git worktree remove /tmp/baseline-main
```

Reading the result:

- **Equivalence is not a flag.** A signature mismatch raises immediately, so a
  run that completes has already proven both revisions return the same search
  results. `report["equivalent"]` records this; `report["passed"]` answers only
  the timing question. Do not read `passed` as "output unchanged".
- **Exclude your own live session** with `--current-session-env`, or every query
  matching it becomes unjudgeable.
- **`verdict` per query is `ok`, `slower`, `unresolvable`, or `volatile`.**
  - `unresolvable` — the ratio exceeded the 5% limit by less than this machine
    could measure, so no verdict was earned. A fixed threshold on raw medians
    would otherwise report variance as regression. Quiet the machine and run it
    again; before reaching for any flag, read *What moves a timing measurement*
    below, because none of them is the answer.
  - `volatile` — the query matched a session that was appended to mid-run, so
    the query is excluded from the aggregate. A moving session file also makes
    two identical revisions disagree, which is why each revision must reproduce
    its own result before equivalence is compared. The run still fails if
    *every* query was volatile, since then nothing was measured.
  - Both are warned about on stderr and listed in the report. Neither is
    silently dropped.
- A change that does not alter what search reads cannot show a speed
  difference. Pick queries and a workload that actually exercise the change.
- **What it times is the steady state.** Both revisions run with the same
  `$XDG_CACHE_HOME`, and the runs that prove equivalence come before any that
  are timed, so by then the candidate's entry cache holds every session. To
  time the first search of a history instead, empty
  `session-browser/entries` and `session-browser/discovery` under the cache
  directory between runs yourself; the comparator will not.

### What moves a timing measurement, and what does not

One place, because each of these was reached for first and each was wrong. The
short version: **quiet the machine; nothing else helps.**

**An idle machine is the only lever, and no flag can pull it.** Measured
2026-08-25 against the real `$HOME`. Null runs are a revision against a
worktree of itself, so every ratio should be 1.0 and only the noise floor is
interesting:

| machine state | noise floor, null runs | old-vs-new run |
| --- | --- | --- |
| an agent session working | 0.020, 0.031 | 0.071, 0.072 |
| nothing else running | 0.008, 0.011, 0.013 | 0.042 |

The limit a slowdown is judged against is 5%, so a busy machine cannot deliver
a verdict and an idle one resolves five times finer than it needs to. A
revision's own samples scatter by 1-21% of their median at the default
sampling — measured 2026-08-23 on an M1 Pro against a 1,180-session, 873 MB
`$HOME` — and which end of that band you land on is mostly machine state.

**`--repeats` is a floor on credibility, not a dial for resolution.** On the
idle machine 9 repeats scored 0.008-0.013 where 25 scored 0.024 — *worse*, a
longer sampling window admitting more drift; under load the two were
indistinguishable. The four-sample minimum is the part that matters, and it is
a refusal rather than a warning: fewer samples widen the floor, a wider floor
*accepts* more, and so the thinnest evidence would otherwise buy the loosest
test. Below four, `relative_spread` has no quartiles and returns the full range
instead — a different and much wider quantity — which is why that is a cliff
rather than a slope.

**`--scale` is not a sensitivity knob, however much it looks like one.** It was
built expecting a bigger corpus to quiet the measurement and dilute a
regression less. Fifteen null runs, 2026-08-25:

| corpus | runs | noise floor, lowest to highest |
| --- | --- | --- |
| synthetic x1 | 4 | 0.027, 0.035, 0.062, 0.095 |
| synthetic x8 | 3 | 0.035, 0.051, 0.063 |
| synthetic x16 | 4 | 0.019, 0.061, 0.065, 0.081 |
| synthetic x32 | 2 | 0.033, 0.047 |
| real `$HOME` | 2 | 0.020, 0.031 |

Neither expectation held. There is no ordering by size — run-to-run variation
at *one* size exceeds the difference between sizes, and the real `$HOME` is the
quietest corpus measured. The parse-sensitive share of a sample is flat near
47% from x1 to x32 as well, because discovery grows with the corpus rather than
being a fixed startup cost (bare interpreter and imports are only 76ms of it).
What `--scale` does control is how much work a query does, deterministically,
on any machine, and that is worth having on its own.

The trap that produced the opposite conclusion first is worth naming: one run
per size looked cleanly monotonic and did not survive replication. A noise
floor is itself a noisy quantity, so a single sample of one cannot rank two.

**Practically: an agent cannot take this measurement while it is the thing
making the noise.** A timing verdict wanted from this repo is a job for a human
on an otherwise-idle machine, or for an agent that has been handed a script to
be run after it stops. What an agent relies on instead is the counting gate and
the loop opcode probes, which are exact and identical on any machine, however
busy.

### One command instead of three: `compare_synthetic.py`

Preparing a `--home` by hand is how a comparator ends up pointed at a real
`$HOME` again, so `benchmarks/compare_synthetic.py` builds a throwaway
synthetic corpus, runs both revisions against it, and deletes it — even when
the comparison raises, which is exactly when a forgotten corpus would survive:

```bash
git worktree add /tmp/baseline-main main
python benchmarks/compare_synthetic.py \
  --baseline-repo /tmp/baseline-main --candidate-repo . \
  --repeats 9 --report /tmp/ab.json
git worktree remove /tmp/baseline-main
```

Queries are chosen by *selectivity* rather than by name — a term in no session
at all, one in ten, one in every session — so the default set spans the cost
curve and a parser change is loud in the last and invisible in the first. The
corpus manifest is merged into the report, so a ratio read back next month
still carries the scale, seed and session count behind every query, long after
the corpus is gone. A synthetic `$HOME` holds no live session, so
`--current-session-env` does not apply and `volatile` cannot arise.

Because a floor this wide is normal, the wrapper **warns when its own noise
floor sits at or above the 5% the comparator judges against**, and records
`resolved_the_limit` in the report. `ok` from such a run means nothing was
*resolvable*, not that nothing is wrong — a distinction the word `ok` cannot
carry by itself.

`benchmarks/` holds two smaller scripts as well, and neither judges anything —
they print timings for you to read, against your own corpus, with no baseline
and no verdict. `search_end_to_end.py` times whole-corpus search per query;
`search_ripgrep.py` times the raw candidate scan with ripgrep against the pure
Python fallback, by patching the ripgrep path off. Reach for them while
exploring where time goes; reach for `retrieval_compare.py` when a change needs
a decision.

A third, `tui_search.py`, is for a change to the TUI's global search — its
waves, ranking or row text — which none of the above can see, because they
drive the CLI. It runs the real app headlessly against your corpus and prints
the rows a query shows, when it settled, and with `--expect ID` the row a
session you name landed on. `--repo PATH` runs another checkout for a
before/after. A hand-rolled one is easy to get wrong: from inside this
checkout, `python -m` and `python -c` put the current directory ahead of
`PYTHONPATH`, so the "baseline" imports this checkout and agrees with itself.
`python -P` leaves the current directory out, which is what `scripts/dev` does.

## The `session-browser` command

Every agent on this machine calls `session-browser`, so it must not run the
working tree. It used to: installed editable from this checkout, it died with a
SyntaxError for everybody while one file sat in a conflicted merge, and four
agents reading old sessions at the time lost their runs to it.

```bash
scripts/install-cli.sh          # install, or repair and bring up to date
scripts/install-cli.sh --check  # what the command runs now; changes nothing
scripts/dev search "a phrase"   # run THIS checkout, uncommitted edits included
```

The command runs a copy, a clone that only ever holds commits of `main`, in
`~/.local/share/session-browser/main`. The git hooks below move it whenever
`main` moves, so **a commit on `main` is what publishes a change** to every agent
here, and nothing short of one does. A commit whose code does not import is
refused, with the error, and the command stays on the commit before it.

- Verify an uncommitted change with `scripts/dev`, never with `session-browser`,
  which is still running the last commit. Once it is on `main`, verify it there.
- Restart a running TUI to see a new commit.
- Try anything that deletes in a made-up home, never on real history. Rows move
  while sessions are being written, so the one under the cursor when you press a
  key need not be the one you read:

  ```bash
  python benchmarks/synthetic_corpus.py --home /tmp/sb-home  # 300 sessions
  HOME=/tmp/sb-home scripts/dev
  ```

- Do not install this checkout editable (`uv tool install --editable .`) or as a
  snapshot (`uv tool install .`): the first brings the breakage back, the second
  silently never updates. `--check` tells either from the real thing, and runs at
  the start of a Claude Code session here.
- Do not edit in the copy. Its files are read-only because the next commit
  replaces them. A traceback that names it is telling you about `main`.
- `git reset` and `git branch -f` run no hook, so after moving `main` with one,
  run `scripts/install-cli.sh`.

## Git hooks: the leak guard, the lint guard, and the installed command

Install once per clone — git does not clone hooks:

```bash
scripts/install-hooks.sh          # install / refresh
scripts/install-hooks.sh --check  # status, changes nothing
```

| hook | script | what it does |
| --- | --- | --- |
| `pre-commit` | `scripts/hooks/leak-guard` | reads staged file contents and staged paths |
| `pre-commit` | `scripts/hooks/lint-guard` | runs ruff over the staged Python, as CI will |
| `commit-msg` | `scripts/hooks/leak-guard-msg` | reads the prepared commit message |
| `post-commit`, `post-merge`, `post-rewrite` | `scripts/install-cli.sh --update` | moves the installed command to `main`'s last commit, if this clone installed one |

The leak guard is two hooks because at `pre-commit` time git has not written a
message yet and no amount of code there could ever see one. Each refuses a commit
carrying text this clone has been told not to publish, reporting `file:line` or
the line within the message. The message guard reads
everything above the scissors line **including `#` comment lines**, since git
strips those only under some cleanup modes and `git commit -m`/`-F` record them
verbatim — so a pattern in a comment is a refusal, not a free pass.

Both load their patterns through `scripts/hooks/leak-patterns.sh` — one place
that knows where the list lives — and both **refuse rather than pass** if they
cannot read it. The `pre-commit` half is scoped to the files the commit
touches, so one offending tracked file cannot block every unrelated commit;
whole-tree and whole-history assurance is the preflight's job. Each script's
header carries the rest of the design, next to the code it defends; the rules
that bind you are here.

**The blocked patterns are not in this repository, and that is the design.** A
guard that shipped its own blocklist would publish the exact strings it exists
to keep out — the list *is* the leak. They live in `.git/config`, never pushed:

```bash
scripts/install-hooks.sh --add-pattern 'some-internal-name'
git config --get-all hooks.leakpattern      # read them back
```

A clone with no patterns configured is a clone with nothing to hide, which is
the right default for a public repo and for anyone else who clones it.

**Both guards also know this machine's own names**: the folders agents have worked
in here, the ids of their sessions and the name of the home folder, asked of the
installed `session-browser` command (`scripts/hooks/leak-names.sh`). One that the
repository has never held is refused, since it came out of a real session. An
ordinary word refused that way is allowed, in this clone, with
`git config --add hooks.leakallow 'the-word'`.

**Neither knows that your example is real.** A fixture, a code comment, a README
example or a commit message taken from a real search or a real session carries
what no list has: a ticket id, a product, somebody's sentence. Invent the example,
and label a measured query `A B` rather than quote it.

**Ignore rules for whatever you run alongside this repo belong in
`.git/info/exclude`, not in `.gitignore`.** Local tooling — an editor's state, a
tracker, a scratch database — leaves directories in the working tree that are
nobody else's business, and a `.gitignore` entry for one publishes both the tool
and the fact that it is used here. `.git/info/exclude` has the same syntax, is
per-clone, and is never pushed:

```bash
cat >> .git/info/exclude <<'EOF'
.some-tool-state/
EOF
git check-ignore -v .some-tool-state/    # prove it took
```

The cost is that a **fresh clone ignores nothing**, so write that file before
the tool creates its directory — otherwise `git status` offers it as an
ordinary untracked path, and preflight check 6 will not catch it either (it
finds paths that are ignored *and* tracked; here the path is simply not
ignored). Any untracked directory belonging to local tooling belongs here, not
in `.gitignore`.

Optionally the hook also checks the commit author, when a clone sets
`git config hooks.expectedemail 'you@example.com'`. Unset by default, so it is
inert for everyone else. It catches committing from a machine whose global git
identity is somebody else's — the failure that no directory convention covers.

**The installer puts the guards wherever git actually runs hooks** — that is
`core.hooksPath` when set, otherwise `.git/hooks` — and it asks git rather than
inferring the location from anything else on disk. The two answers differ more
often than they look like they would, and when they did here the guards went
into one directory while git ran another: `--check` called `leak-guard` missing
although the hook git really ran had carried it all along, and the genuinely
absent `commit-msg` hook was lost in the noise of that false alarm. `--check`
now prints the directory it inspected as its first line, so a report that
disagrees with the file in front of you can be settled in one look.

**Another tool's hook sections are preserved, and installing them is not this
script's job.** The installer owns only the text between its own markers; it
rewrites that and copies everything else in the file through untouched, so a
tool managing its own marked section of the same hook can regenerate that
section without either installer erasing the other. `--check` says
`other sections present and preserved` when it sees any, and reports each
project hook separately alongside how many patterns this clone has.

**Do not repoint `core.hooksPath` by hand.** Only one directory is ever active,
so doing that silently takes the guards out of the path git uses — without
changing anything you can see in the files themselves.

Escape hatch is git's own — `git commit --no-verify`.

### The whole-repo counterpart: `scripts/preflight-public.sh`

```bash
scripts/preflight-public.sh --remote origin
```

Eight checks, exit non-zero on any failure: local branch and tag names contain
no configured identifier and the remote carries only ordinary refs; no
configured identifier appears in the working tree or **anywhere in history — in
a blob, a commit message, an annotated tag's message or a git note**; every
commit is authored by the expected identity; gitleaks is clean over full
history; nothing tracked is also ignored; no `*.log` is tracked now or
historically; and `.git-blame-ignore-revs` names only commits that still exist.

Two are written by shape rather than by name, so they keep working against
tooling the script has never heard of: check 1 fails on any remote ref outside
`refs/heads`, `refs/tags` and `refs/pull`, and check 6 asks git for files that
are both tracked and ignored. The shape rule has one hole it cannot close — a
tool hiding data in a **branch** is using a perfectly ordinary ref — so check 1
also takes a per-clone list, unset by default like the identifier patterns:

```bash
git config --add hooks.forbiddenref 'some-generated-ref-name'
```

That list is a remote-topology rule; identifier-bearing *local* ref names are
owned by `hooks.leakpattern` and check 1, and object bodies by check 3, so the
two configurations never have to duplicate each other.

**No hit is ever reported by quoting the text**, which would reproduce the
identifier in the output of the tool that exists to contain it. Each is named
by the handle you would use to fix it: a local ref by abbreviated object ID
plus the `git branch --points-at` / `git tag --points-at` command that finds
it, a working-tree hit by `file:line`, a commit message by abbreviated hash, a
tag by tag name, a note by the abbreviated hash of the commit it annotates.

`--remote` takes a name *or* a URL, so a new public repo can be checked before
the working checkout is repointed at it; omitting it skips only check 1's
remote half.

**A run with no patterns configured fails.** A preflight that passes because it
was asked to look for nothing is worse than no preflight — it manufactures the
reassurance without doing the check. Skipped checks are counted separately and
called out in the summary for the same reason: a green run with three skips has
not proved what it appears to.

The script's header documents what each check reads and why, including the
history scan's four object kinds and the traps in the tag and note walks. Two
are worth knowing before you edit it: `git rev-list` peels a tag ref to the
commit it points at, so an annotated tag's own message is visited by nothing
else and this is the only place `git tag -a -m` can ever be caught; and
removing a note does not unreach the blob that held it, so the notes scan walks
those refs' history rather than their tips.

## Bundled skill: `using-session-browser`

`skills/using-session-browser/` is the **source of truth**. Runtime copies live
in `~/.agents/skills/` (Codex + OpenCode) and `~/.claude/skills/` (Claude Code),
and are overwritten wholesale by the installer. **Never edit either copy.**

### After changing the skill, sync it

This skill rides `npx skills`, and did not always: it was copy-managed out of
`~/Projects/skills` until `steveoleary/session-browser` went public, at which
point the skills repo migrated it to the npx lane — that repo's lane rule is
*whether npx can clone the source*, so a public home repo means npx. Its row is
gone from `scripts/external-skills.txt`. Since 13 Nov 2026 every skill rides
npx and `install.sh` is deleted.

```bash
git commit -am "skill: <message>" && git push   # npx reads GitHub, so push FIRST
npx skills update -g using-session-browser      # or: npx skills add \
                                                #   steveoleary/session-browser \
                                                #   -s using-session-browser -g \
                                                #   -a claude-code -a codex -y
```

**The push is not optional any more.** The old copy path read this working
tree, so an uncommitted edit installed fine; npx reads GitHub, so an unpushed
change simply does not reach either store. That trade was accepted knowingly
when the repo went public — the other half of it is that
nothing byte-verifies the installed copy, so verify by hand. `update` can answer
"All global skills are up to date" straight after a push while the copy is still
stale; when the diff below disagrees, run the `add` form, which reinstalls
regardless. Name the skill either way: without a name `update` takes on every
skill installed here, and refuses the lot when one of them, anybody's, fails the
registry's security audit.

```bash
diff -r skills/using-session-browser ~/.claude/skills/using-session-browser
diff -r skills/using-session-browser ~/.agents/skills/using-session-browser
```

Start a fresh agent session afterward so stale injected skill text isn't reused.
