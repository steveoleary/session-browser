#!/usr/bin/env bash
# Say so when the `session-browser` command is not running main's last commit.
#
# scripts/install-cli.sh keeps the command on a copy of main, moved by the git
# hooks. Two ways out of that are silent. An editable install of a checkout
# works until somebody leaves a file half-edited, and then breaks every agent on
# the machine; a snapshot (`uv tool install .`) works for ever and is simply not
# the code that was committed, so behaviour "verified" through it means nothing.
# A move of main that runs no hook (`git reset`, `git branch -f`) leaves the copy
# behind as well.
#
# Emits SessionStart context only when something is wrong. Silence means the
# command runs what main says.

set -uo pipefail

script="${CLAUDE_PROJECT_DIR:-.}/scripts/install-cli.sh"
[[ -x "$script" ]] || exit 0

if ! found="$("$script" --check 2>&1)"; then
  jq -nc --arg ctx "${found#install-cli: } Until then, behaviour seen through the command is not this repository's; scripts/dev runs the checkout itself." \
    '{hookSpecificOutput:{hookEventName:"SessionStart",additionalContext:$ctx}}'
fi

exit 0
