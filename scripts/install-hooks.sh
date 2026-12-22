#!/usr/bin/env bash
#
# Install this repository's git hooks, beside whatever else already uses them.
#
# Git does not clone hooks, so they need an install step.
#
# WHICH DIRECTORY: whichever one git runs hooks from — core.hooksPath when it is
# set, otherwise $GIT_DIR/hooks. That is resolved by asking git, never by
# guessing from the presence of a directory, and --check prints the answer as
# its first line. Guessing is how a clone came to report leak-guard as missing
# while the hook git really ran had carried it all along.
#
# OTHER TOOLS' SECTIONS ARE PRESERVED. This installer owns only the text between
# its own markers: it rewrites that and copies everything else through
# untouched, so another tool that manages its own marked section of the same
# hook can regenerate that section without either installer erasing the other.
# Installing those other sections is that tool's job, not this script's.
#
# Two leak guards, because one hook cannot do both jobs:
#   pre-commit   scripts/hooks/leak-guard      staged file contents and paths
#   commit-msg   scripts/hooks/leak-guard-msg  the prepared commit message
# At pre-commit time git has not written a message yet, so the message check
# has to be a hook of its own rather than more of the first one.
#
# A third guard keeps CI from failing on what it could have been told here:
#   pre-commit   scripts/hooks/lint-guard      ruff over the staged Python
#
# And one update, in each hook that runs once main may have moved:
#   post-commit, post-merge, post-rewrite      scripts/install-cli.sh --update
# which brings the installed session-browser command up to main's last commit. It
# does nothing on a clone that never ran scripts/install-cli.sh.
#
# Re-running is safe: the existing marked sections are replaced, everything
# else in those files is left exactly as it was.
#
# Usage:
#   scripts/install-hooks.sh            install / refresh the hooks
#   scripts/install-hooks.sh --check    report status, change nothing (exit 1 if not installed)
#   scripts/install-hooks.sh --add-pattern TEXT   add a blocked pattern to THIS clone
#
# The blocked patterns are deliberately NOT tracked — see scripts/hooks/leak-guard.

set -uo pipefail

pre_begin='# --- BEGIN LEAK-GUARD (managed by scripts/install-hooks.sh) ---'
pre_end='# --- END LEAK-GUARD ---'
lint_begin='# --- BEGIN LINT-GUARD (managed by scripts/install-hooks.sh) ---'
lint_end='# --- END LINT-GUARD ---'
msg_begin='# --- BEGIN LEAK-GUARD-MSG (managed by scripts/install-hooks.sh) ---'
msg_end='# --- END LEAK-GUARD-MSG ---'
cli_begin='# --- BEGIN CLI-UPDATE (managed by scripts/install-hooks.sh) ---'
cli_end='# --- END CLI-UPDATE ---'
cli_hooks='post-commit post-merge post-rewrite'

die() { printf 'install-hooks: %s\n' "$*" >&2; exit 1; }

git rev-parse --git-dir >/dev/null 2>&1 || die "not inside a git repository."
git_dir="$(git rev-parse --absolute-git-dir)"
top="$(git rev-parse --show-toplevel)"
guard="$top/scripts/hooks/leak-guard"
msg_guard="$top/scripts/hooks/leak-guard-msg"
lint_guard="$top/scripts/hooks/lint-guard"
lib="$top/scripts/hooks/leak-patterns.sh"
names_lib="$top/scripts/hooks/leak-names.sh"

for needed in "$guard" "$msg_guard" "$lint_guard" "$lib" "$names_lib"; do
  [ -f "$needed" ] || die "missing $needed"
done

mode="install"
add_pattern=""
while [ $# -gt 0 ]; do
  case "$1" in
    --check) mode="check"; shift ;;
    --add-pattern) add_pattern="${2:?--add-pattern needs a value}"; shift 2 ;;
    --add-pattern=*) add_pattern="${1#*=}"; shift ;;
    # Anchored to the shape of the header, not to line numbers: the previous
    # fixed range silently stopped printing paragraphs as the header grew.
    -h|--help)
      awk 'NR<3 {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "$0"
      exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

pattern_count() { git config --get-all hooks.leakpattern 2>/dev/null | grep -c . || true; }

# Lines in a hook that belong to something other than us: not in a section whose
# first line names this script, not the shebang, not blank. Reported so a re-run
# visibly leaves them alone.
foreign_lines() {
  [ -f "$1" ] || { printf '0\n'; return; }
  awk '
    /^# --- BEGIN .* \(managed by scripts\/install-hooks\.sh\) ---$/ { skip = 1; next }
    skip && /^# --- END / { skip = 0; next }
    skip                 { next }
    /^#!/                { next }
    /^[[:space:]]*$/     { next }
                         { n++ }
    END                  { print n + 0 }
  ' "$1"
}

# install_section <hook> <begin> <end> <body>
install_section() {
  hook="$1"; b="$2"; e="$3"; body="$4"

  # Start from whatever is already there, minus any previous section of ours.
  tmp="$(mktemp)"
  if [ -f "$hook" ]; then
    awk -v b="$b" -v e="$e" '
      $0 == b { skip = 1; next }
      $0 == e { skip = 0; next }
      !skip   { print }
    ' "$hook" > "$tmp"
  else
    printf '#!/usr/bin/env sh\n' > "$tmp"
  fi

  # A file that existed but had no shebang would silently not run.
  head -1 "$tmp" | grep -q '^#!' || {
    printf '#!/usr/bin/env sh\n%s' "$(cat "$tmp")" > "$tmp.s" && mv "$tmp.s" "$tmp"
  }

  {
    printf '%s\n' "$b"
    printf '%s\n' "$body"
    printf '%s\n' "$e"
  } >> "$tmp"

  cp "$tmp" "$hook"
  chmod +x "$hook"
  rm -f "$tmp"
}

# Single-quoted: "$@" must survive into the hook, not be expanded here. git
# passes commit-msg the path of the prepared message as $1, and a guard that
# never receives it refuses rather than passes.
pre_body='if [ -x "$(git rev-parse --show-toplevel)/scripts/hooks/leak-guard" ]; then
  "$(git rev-parse --show-toplevel)/scripts/hooks/leak-guard" || exit 1
fi'
lint_body='if [ -x "$(git rev-parse --show-toplevel)/scripts/hooks/lint-guard" ]; then
  "$(git rev-parse --show-toplevel)/scripts/hooks/lint-guard" || exit 1
fi'
msg_body='if [ -x "$(git rev-parse --show-toplevel)/scripts/hooks/leak-guard-msg" ]; then
  "$(git rev-parse --show-toplevel)/scripts/hooks/leak-guard-msg" "$@" || exit 1
fi'
# Never a failure of the hook: git has already made the commit, and another
# tool's section may follow this one.
cli_body='if [ -x "$(git rev-parse --show-toplevel)/scripts/install-cli.sh" ]; then
  "$(git rev-parse --show-toplevel)/scripts/install-cli.sh" --update || :
fi'

if [ -n "$add_pattern" ]; then
  git config --add hooks.leakpattern "$add_pattern" \
    || die "could not add the pattern."
  printf 'Added pattern to this clone only (.git/config). Now %s configured.\n' "$(pattern_count)"
  exit 0
fi

# Where git ACTUALLY runs hooks from: core.hooksPath when set, else
# $GIT_DIR/hooks. Ask git rather than guessing from a directory's existence.
# Guessing is how a clone came to report leak-guard as missing while the hook
# git really runs carried it all along -- the check was reading a file in a
# directory git had never been told to use.
resolve_hooks_dir() {
  configured="$(git config --get core.hooksPath 2>/dev/null || true)"
  case "$configured" in
    '') printf '%s\n' "$git_dir/hooks" ;;
    /*) printf '%s\n' "$configured" ;;
    *)  printf '%s\n' "$top/$configured" ;;
  esac
}
hooks_dir="$(resolve_hooks_dir)"
pre_hook="$hooks_dir/pre-commit"
msg_hook="$hooks_dir/commit-msg"

if [ "$mode" = "check" ]; then
  status=0
  # Name the directory every line below is about. Without it, a report that
  # disagrees with the hook you are looking at gives you no way to tell which
  # of you is reading the wrong file.
  printf '%-12s %s\n' "hook path" "${hooks_dir#"$top"/}"
  report_hook() {
    if [ -f "$1" ] && grep -qF "$2" "$1"; then
      printf '%-12s %s section installed\n' "$3" "$4"
    else
      printf '%-12s %s NOT installed — run scripts/install-hooks.sh\n' "$3" "$4"
      status=1
    fi
  }
  report_hook "$pre_hook" "$pre_begin" "pre-commit" "leak-guard"
  report_hook "$pre_hook" "$lint_begin" "pre-commit" "lint-guard"
  report_hook "$msg_hook" "$msg_begin" "commit-msg" "leak-guard-msg"
  for name in $cli_hooks; do
    report_hook "$hooks_dir/$name" "$cli_begin" "$name" "cli-update"
  done
  for name in pre-commit commit-msg $cli_hooks; do
    if [ "$(foreign_lines "$hooks_dir/$name")" -gt 0 ]; then
      printf '%-12s other sections present and preserved\n' "$name"
    fi
  done
  n="$(pattern_count)"
  printf '%-12s %s configured in this clone\n' "patterns" "${n:-0}"
  [ "${n:-0}" -gt 0 ] || printf '%-12s none — the guards know only the names below until you add some\n' "patterns"
  # shellcheck source=scripts/hooks/leak-names.sh
  . "$names_lib"
  if known="$(leak_names_list)"; then
    printf '%-12s %s of this machine'"'"'s folders and sessions known\n' "names" "$(grep -c . "$known")"
  else
    printf '%-12s none — no session-browser command here to ask\n' "names"
  fi
  exit "$status"
fi

mkdir -p "$hooks_dir"

install_section "$pre_hook" "$pre_begin" "$pre_end" "$pre_body"
install_section "$pre_hook" "$lint_begin" "$lint_end" "$lint_body"
install_section "$msg_hook" "$msg_begin" "$msg_end" "$msg_body"
for name in $cli_hooks; do
  install_section "$hooks_dir/$name" "$cli_begin" "$cli_end" "$cli_body"
done
chmod +x "$guard" "$msg_guard" "$lint_guard"

printf 'Installed leak-guard and lint-guard into %s\n' "$pre_hook"
printf 'Installed leak-guard-msg into %s\n' "$msg_hook"
printf 'Installed cli-update into %s\n' "$cli_hooks"
for name in pre-commit commit-msg $cli_hooks; do
  if [ "$(foreign_lines "$hooks_dir/$name")" -gt 0 ]; then
    printf 'Preserved the other sections already in those hooks.\n'
    break
  fi
done

n="$(pattern_count)"
if [ "${n:-0}" -eq 0 ]; then
  printf '\nNo patterns configured yet — the guards know only the folders and sessions\n'
  printf 'the session-browser command lists here (scripts/hooks/leak-names.sh).\n'
  printf 'Add them to this clone (they are never tracked or pushed):\n'
  printf '  scripts/install-hooks.sh --add-pattern <text>\n'
else
  printf '%s pattern(s) configured in this clone.\n' "$n"
fi
