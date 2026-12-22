#!/usr/bin/env bash
#
# Names this machine knows and this repository does not: the folders agents have
# worked in here, the ids of their sessions, and the name of your home folder.
# Sourced by both leak guards and by the installer — never executed.
#
# The configured patterns are a list somebody has to keep, and an example copied
# out of a real session carries names nobody thought to put in it: a project, a
# worktree, a session id. The installed session-browser command knows them all,
# so this asks it. A machine without the command has only its patterns.
#
# A name the last commit already holds somewhere is not news, which is what keeps
# an ordinary word that is also a folder of yours from stopping anything. One that
# is new to the repository and fine there is allowed, in this clone, with
#
#     git config --add hooks.leakallow 'the-word'
#
# The list is kept for an hour in the .git directory, which is never pushed:
# making it takes about a second, and a commit has two guards.
#
# Usage:
#
#     . "$(git rev-parse --show-toplevel)/scripts/hooks/leak-names.sh"
#     ... | leak_new_names    # reads "place<TAB>text", prints "  place  names 'x'"

# Where the list is, made afresh when it is old. Fails when there is none.
leak_names_list() {
  _leak_list="$(git rev-parse --git-common-dir)/leak-names"
  if [ -z "$(find "$_leak_list" -mmin -60 2>/dev/null)" ] \
    && command -v session-browser >/dev/null 2>&1; then
    # Its columns: the id first, the working directory fifth. Of a directory, every
    # folder below home counts, since the telling name is as often a parent's; one
    # with no letter in it is a date, which any text may hold.
    session-browser list --no-ignore --include-current --format text 2>/dev/null \
      | LC_ALL=C awk -F '\t' -v me="${HOME##*/}" '
          BEGIN { me = tolower(me) }
          NR == 1 && length(me) > 4 { print me }
          {
            id = tolower($1); sub(/^[a-z]+:/, "", id); print id
            n = split(tolower($5), part, /[\/\\]/)
            for (i = 1; i <= n && part[i] != me; i++) continue
            for (i++; i <= n; i++)
              if (length(part[i]) > 3 && part[i] ~ /[a-z]/) print part[i]
          }' | LC_ALL=C sort -u > "$_leak_list.$$"
    # An empty answer is a command that failed: what it said last time still holds.
    if [ -s "$_leak_list.$$" ]; then
      mv -f "$_leak_list.$$" "$_leak_list"
    else
      rm -f "$_leak_list.$$"
    fi
  fi
  [ -s "$_leak_list" ] && printf '%s\n' "$_leak_list"
}

# Prints a line for each new name and where it stands, and once at the end what to
# do about them. Nothing at all when there is no new name.
leak_new_names() {
  _leak_list="$(leak_names_list)" || { cat >/dev/null; return 0; }
  # Word by word, against a table: there are thousands of session ids. A name with
  # a space in it is no word, and is looked for as it stands.
  _leak_found="$(LC_ALL=C awk -F '\t' '
    NR == FNR { if (/[^a-z0-9_.-]/) odd[$0]; else names[$0]; next }
    {
      text = tolower(substr($0, length($1) + 2))
      for (name in odd) if (index(text, name)) print $1 "\t" name
      while (match(text, /[a-z0-9_][a-z0-9_.-]*/)) {
        word = substr(text, RSTART, RLENGTH)
        text = substr(text, RSTART + RLENGTH)
        sub(/[.-]+$/, "", word)
        if (word in names) print $1 "\t" word
      }
    }' "$_leak_list" -)"
  [ -n "$_leak_found" ] || return 0

  _leak_allowed="$(git config --get-all hooks.leakallow 2>/dev/null \
    | LC_ALL=C tr '[:upper:]' '[:lower:]')"
  printf '%s\n' "$_leak_found" | cut -f 2 | sort -u | while IFS= read -r _leak_name; do
    printf '%s\n' "$_leak_allowed" | grep -qxF -e "$_leak_name" && continue
    git grep -q -I -i -w -F -e "$_leak_name" HEAD -- 2>/dev/null && continue
    printf '%s\n' "$_leak_found" | LC_ALL=C awk -F '\t' \
      -v name="$_leak_name" -v most="${LEAK_GUARD_MAX_REPORT:-6}" '
      $2 == name && ++n <= most { print "  " $1 "  names \047" name "\047" }
      END { if (n > most) print "  … and " n - most " more of \047" name "\047" }'
  done | LC_ALL=C awk '
    { print }
    END {
      if (NR) {
        print ""
        print "  A name there is a folder or a session of yours, new to this repository:"
        print "  invent one instead. An ordinary word is allowed, in this clone, with"
        print "  git config --add hooks.leakallow \047the-word\047"
      }
    }'
}
