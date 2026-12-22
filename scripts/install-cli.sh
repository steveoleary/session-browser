#!/usr/bin/env bash
#
# Install the `session-browser` command so that it runs the last commit on main.
#
# Every agent on a machine calls that command, often while this checkout is
# being worked on, so it must not run the working tree. An editable install of
# the checkout did exactly that: while one file sat in a conflicted merge, every
# call on the machine died with a SyntaxError, and each save of a parser file,
# finished or not, threw away the parses everyone else's searches had cached.
#
# So the command runs a copy: a clone of this repository that only ever holds
# commits of main, in ~/.local/share/session-browser/main (under $XDG_DATA_HOME
# when that is set), installed editable. The hooks scripts/install-hooks.sh
# installs move it whenever main moves. A commit on main is what publishes a
# change, and nothing short of one can reach the command. Not even every commit
# does: one whose code will not import is refused, and the command stays on the
# commit before it.
#
# To run the working tree itself, use scripts/dev.
#
# Usage (on Windows from Git Bash):
#   scripts/install-cli.sh            install, or repair and bring up to date
#   scripts/install-cli.sh --update   bring an installed copy up to date; what the
#                                     git hooks run. Silent when there is nothing to
#                                     do, which includes never having installed one
#   scripts/install-cli.sh --check    say what the command runs, change nothing
#                                     (exit 1 if that is not main's last commit)

set -uo pipefail

branch=main

say() { printf 'install-cli: %s\n' "$*"; }
die() { printf 'install-cli: %s\n' "$*" >&2; exit 1; }

# A git hook runs with GIT_DIR, GIT_INDEX_FILE and friends naming the repository
# being committed to, and `git -C <copy>` obeys them over its own argument: the
# copy's files would be checked out through this repository's index.
# shellcheck disable=SC2046  # a list of names, split on purpose
unset $(git rev-parse --local-env-vars)

top="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
copy="${XDG_DATA_HOME:-$HOME/.local/share}/session-browser/$branch"

mode=install
case "${1:-}" in
  '') ;;
  --update) mode=update ;;
  --check) mode=check ;;
  -h|--help)
    awk 'NR<3 {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "$0"
    exit 0 ;;
  *) die "unknown option: $1" ;;
esac

if [ "$mode" = update ] && [ ! -d "$copy/.git" ]; then
  exit 0
fi

# The common directory, so a commit made in a linked worktree finds the same
# repository, and the same main, as one made in the main checkout.
source_repo="$(git -C "$top" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" \
  || die "$top is not a git repository."
wanted="$(git -C "$top" rev-parse --verify --quiet "refs/heads/$branch^{commit}")" \
  || die "this clone has no local branch '$branch'."
have=""
if [ -d "$copy/.git" ]; then
  have="$(git -C "$copy" rev-parse --verify --quiet HEAD)"
fi

short() { printf '%.7s' "$1"; }

tool_python() {
  tools="$(uv tool dir 2>/dev/null)" || return 1
  for py in bin/python Scripts/python.exe; do  # the second is where Windows has it
    [ -x "$tools/session-browser/$py" ] || continue
    printf '%s\n' "$tools/session-browser/$py"
    return
  done
  return 1
}

# Where the installed command's code really is. Asked of its own interpreter, from
# / and with -P, so a checkout in the current directory cannot answer for it.
running_from() {
  py="$(tool_python)" || return 1
  at="$(cd / && env -u PYTHONPATH "$py" -P -c \
    'import os, session_browser as s; print(end=os.path.dirname(os.path.realpath(s.__path__[0])))' \
    2>/dev/null)" || return 1
  # Git Bash writes a directory in a way of its own, and pwd below does too.
  if command -v cygpath >/dev/null 2>&1; then
    at="$(cygpath -u "$at")"
  fi
  printf '%s\n' "$at"
}

if [ "$mode" = check ]; then
  runs="$(running_from)" || {
    say "the session-browser command is not installed (or cannot start). Run scripts/install-cli.sh."
    exit 1
  }
  if [ "$runs" != "$(cd "$copy" 2>/dev/null && pwd -P)" ]; then
    say "the session-browser command runs $runs, not a copy of $branch, so an unfinished edit there can break it for every agent on this machine, or it is a snapshot that never updates. Run scripts/install-cli.sh."
    exit 1
  fi
  if [ "$have" != "$wanted" ]; then
    say "the session-browser command runs $(short "$have"), and $branch is at $(short "$wanted"). Run scripts/install-cli.sh, and scripts/install-hooks.sh if the hooks that do this are missing."
    exit 1
  fi
  say "the session-browser command runs $branch at $(short "$have"), from $copy"
  exit 0
fi

if [ "$mode" = update ] && [ "$have" = "$wanted" ]; then
  exit 0
fi

command -v uv >/dev/null 2>&1 || die "uv is not on PATH."

if [ -z "$have" ]; then
  [ ! -e "$copy" ] || die "$copy exists and is not a clone; move it away first."
  mkdir -p "$(dirname "$copy")" || die "cannot create $(dirname "$copy")."
  # Cloned beside its final name, so a clone cut short is never taken for a copy.
  partial="$copy.partial.$$"
  if ! git clone --quiet --no-checkout --no-tags --single-branch \
    --branch "$branch" "$source_repo" "$partial"; then
    rm -rf "${partial:?}"
    die "could not clone $source_repo."
  fi
  # Nobody commits in the copy, and a hooks path inherited from the user's
  # global configuration would run on every checkout in it.
  git -C "$partial" config core.hooksPath /dev/null
  mv "$partial" "$copy" || die "could not move the clone to $copy."
fi

git -C "$copy" fetch --quiet --no-tags "$source_repo" "refs/heads/$branch" \
  || die "could not fetch $branch into $copy."

# Import the new commit before anything runs it. Its files go to a directory of
# their own for that, on the interpreter the command uses. The path is part of
# the answer: an import hook could satisfy the import from somewhere else.
problem=""
if py="$(tool_python)"; then
  stage="$(mktemp -d)" || die "could not create a temporary directory."
  git -C "$copy" archive "$wanted" session_browser | tar -x -C "$stage"
  problem="$(cd / && PYTHONPATH="$stage" PYTHONDONTWRITEBYTECODE=1 "$py" -P -c '
import os, sys
import session_browser.app, session_browser.cli
here = os.path.realpath(session_browser.__path__[0])
if not here.startswith(os.path.realpath(sys.argv[1])):
    sys.exit(f"imported {here} instead of the new commit")
' "$stage" 2>&1)" && problem=""
  rm -rf "${stage:?}"
fi

deps_changed=0
if [ -z "$have" ] || ! git -C "$copy" diff --quiet "$have" "$wanted" -- pyproject.toml; then
  deps_changed=1
fi

# With new dependencies the old environment cannot vouch for the new code, so
# that import failing proves nothing; the reinstall below settles it.
if [ -n "$problem" ] && [ "$deps_changed" = 0 ]; then
  printf '%s\n' "$problem" | tail -4 >&2
  die "$branch at $(short "$wanted") does not import; the command stays on $(short "$have")."
fi

# Read-only, so an agent that follows a traceback into the copy cannot edit
# there: the next commit would silently throw the edit away.
git -C "$copy" -c advice.detachedHead=false checkout --quiet --force --detach "$wanted" \
  || die "could not check out $(short "$wanted") in $copy."
find "$copy/session_browser" -name '*.py' -exec chmod a-w {} +

runs_copy() { [ "$(running_from)" = "$(cd "$copy" && pwd -P)" ]; }

# A hook must not take back a command somebody pointed elsewhere on purpose; the
# --check at the start of an agent session is what mentions it.
if [ "$mode" = update ] && ! runs_copy; then
  exit 0
fi

if [ "$deps_changed" = 1 ] || ! runs_copy; then
  uv tool install --quiet --force --editable "$copy" \
    || die "uv could not install $copy."
fi

runs_copy || die "installed, but the command does not start from $copy. Try: session-browser --help"
say "the session-browser command now runs $branch at $(short "$wanted")"
