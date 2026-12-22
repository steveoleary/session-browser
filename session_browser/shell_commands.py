"""The shell commands a recorded tool call ran.

A tool call is not a command. Agents chain a dozen into one script, wrap them
in ``timeout`` and ``bash -c``, feed them heredocs, and Codex batches several
scripts inside one piece of JavaScript. This module takes a tool-call entry
apart:

    call_scripts(tool, text)   the shell scripts one call ran, as text
    split_script(script)       the commands in one script, in source order
    call_commands(tool, text)  both, for a caller that wants only commands
    script_paths(script, cwd)  what each word of a script names, as a path
    script_dirs(script, cwd)   the directories a script stands in

Each command is a :class:`ShellCommand`: its words unquoted, and its own source
text. Nothing is executed and nothing is expanded -- ``$HOME/bin/frob`` stays
that, and its name is ``frob``.

Both halves read untrusted text at any size, so both keep to the same two
rules. They never raise: a script that is not valid shell comes out as whatever
could be read of it. And they are linear: each pass moves forward over the
text, bulk runs are taken by one regex match, and nesting stops being followed
at ``_MAX_DEPTH``.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from . import paths

# How deep nested commands are followed. Real scripts stop at four or five;
# past this the text is still consumed, only no longer taken apart. Each level
# costs a few Python frames, so the bound is also what keeps hostile nesting
# short of the recursion limit.
_MAX_DEPTH = 40


def program(word: str) -> str:
    """The name of the program that *word* starts, without its directory, or
    the ``.exe`` it may have on Windows."""
    name = word.rpartition("/")[2]
    if name[-4:].lower() == ".exe":
        name = name.rpartition("\\")[2][:-4]
    return name


@dataclass(frozen=True, slots=True)
class ShellCommand:
    """One command a script ran.

    ``argv`` is the command itself, unquoted: ``timeout 30 ~/bin/frob "a b"``
    has argv ``("~/bin/frob", "a b")`` and wrappers ``(("timeout", "30"),)``,
    each one's name and its own arguments. A word holding an expansion keeps
    its source (``$HOME``, ``$(date)``). ``text`` is the source of the whole
    command, wrappers, leading assignments and redirections included, without
    the body of a heredoc.
    """

    argv: tuple[str, ...]
    text: str
    wrappers: tuple[tuple[str, ...], ...] = ()

    @property
    def name(self) -> str:
        """The binary's basename."""
        return program(self.argv[0])

    def after(self, invocation: Sequence[str]) -> tuple[str, ...] | None:
        """The words following *invocation* here, or None if it is not what
        this command runs.

        *invocation* is a command name and any words that must come straight
        after it. The name is compared by basename; a wrapper counts as well
        as the command it wraps, with or without its own arguments, so
        ``timeout 30 frob x`` answers to ``["frob"]``, ``["timeout"]``,
        ``["timeout", "frob"]`` and ``["timeout", "30", "frob"]``.
        git's global options are looked past, so ``git -C dir log`` answers to
        ``["git", "log"]``.
        """
        name = program(invocation[0])
        rest = tuple(invocation[1:])
        for at in range(len(self.wrappers) + 1):
            chain = (*self.wrappers[at:], self.argv)
            if program(chain[0][0]) != name:
                continue
            bare = (*(wrapper[0] for wrapper in chain[:-1]), *self.argv)[1:]
            written = tuple(word for words in chain for word in words)[1:]
            for tail in (_past_git_options(name, bare), bare, written):
                if tail[: len(rest)] == rest:
                    return tail[len(rest) :]
        return None


# git's options that come before the subcommand and take the next word. The
# rest of them (--no-pager, --bare, --git-dir=X) are one word each.
_GIT_VALUED = frozenset(
    (
        "-C",
        "-c",
        "--attr-source",
        "--config-env",
        "--git-dir",
        "--namespace",
        "--super-prefix",
        "--work-tree",
    )
)


def _past_git_options(name: str, words: tuple[str, ...]) -> tuple[str, ...]:
    """*words* from git's subcommand on; unchanged for any other command, and
    for ``git --version``, which has no subcommand."""
    if name != "git":
        return words
    i = 0
    while i < len(words) and words[i].startswith("-"):
        i += 2 if words[i] in _GIT_VALUED else 1
    return words[i:] or words


# ---------------------------------------------------------------------------
# Wrappers: commands whose job is to run another command
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Wrapper:
    """What stands between a wrapper's name and the command it runs."""

    letters: str = ""  # short options that take a value
    options: frozenset[str] = frozenset()  # long ones that take the next word
    positionals: int = 0
    assignments: bool = False  # NAME=value words before the command


_TIMEOUT = _Wrapper("ks", frozenset(("kill-after", "signal")), positionals=1)
# Windows's way into Linux: "wsl -d NAME -- bash -lc ...". What manages an
# installed one (--terminate NAME) wraps nothing.
_WSL = _Wrapper(
    "dstu",
    frozenset(
        (
            "cd",
            "distribution",
            "distribution-id",
            "install",
            "manage",
            "set-default",
            "set-default-version",
            "shell-type",
            "terminate",
            "unregister",
            "user",
        )
    ),
)
# By name here and not through program(), as _SHELLS is: every command of every
# script is looked up, and that call was 5% of splitting one.
_WRAPPERS = {
    "builtin": _Wrapper(),
    "caffeinate": _Wrapper("tw"),
    "command": _Wrapper(),
    "env": _Wrapper(
        "uCPS", frozenset(("unset", "chdir", "split-string")), assignments=True
    ),
    "exec": _Wrapper("a"),
    "gtimeout": _TIMEOUT,
    "nice": _Wrapper("n", frozenset(("adjustment",))),
    "nohup": _Wrapper(),
    "stdbuf": _Wrapper("ioe", frozenset(("input", "output", "error"))),
    "sudo": _Wrapper(
        "ughpCDRrtTU",
        frozenset(
            (
                "chdir",
                "chroot",
                "close-from",
                "command-timeout",
                "group",
                "host",
                "other-user",
                "prompt",
                "role",
                "type",
                "user",
            )
        ),
        assignments=True,
    ),
    "time": _Wrapper("fo", frozenset(("format", "output")), assignments=True),
    "timeout": _TIMEOUT,
    "wsl": _WSL,
    "wsl.exe": _WSL,
    "xargs": _Wrapper(
        "adEIJLnPRSs",
        frozenset(
            (
                "arg-file",
                "delimiter",
                "max-args",
                "max-chars",
                "max-procs",
                "process-slot-var",
            )
        ),
    ),
}
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*(?:\[[^\]\s]*\])?\+?=")


def _wrapped_at(words: Sequence[str], at: int) -> int:
    """Where the command that ``words[at]`` wraps begins; *at* itself when it
    wraps none, as in a bare ``env``, or ``command -v frob``, which only asks
    about it."""
    name = words[at].rpartition("/")[2]
    wrapper = _WRAPPERS.get(name)
    if wrapper is None:
        return at
    i, n = at + 1, len(words)
    while i < n:
        word = words[i]
        if len(word) < 2 or word[0] != "-":
            break
        i += 1
        if word == "--":
            break
        if word[1] == "-":
            if "=" not in word and word[2:] in wrapper.options:
                i += 1
            continue
        if name == "command" and word[1] in "vV":
            return at
        for end, letter in enumerate(word[1:], 2):
            if letter in wrapper.letters:
                # -n 5 takes the next word; -n5 already holds its value.
                i += end == len(word)
                break
    if wrapper.assignments:
        while i < n and _ASSIGNMENT.match(words[i]):
            i += 1
    i += wrapper.positionals
    return i if i < n else at


_SHELLS = frozenset(("bash", "bash.exe", "dash", "ksh", "sh", "sh.exe", "zsh"))
# Their options that take the next word.
_SHELL_VALUED = frozenset(("--init-file", "--rcfile"))


def _shell_reads(argv: Sequence[str]) -> int | None:
    """What a command's shell reads its script from: the index of the ``-c``
    word that is one, 0 for its standard input, None when it is not a shell or
    runs a script file."""
    if argv[0].rpartition("/")[2] not in _SHELLS:
        return None
    from_word = False
    i, n = 1, len(argv)
    while i < n:
        word = argv[i]
        if word == "--" or word == "-":
            i += 1
            break
        if word[:1] not in ("-", "+"):
            break
        i += 1
        if word[:2] == "--":
            i += word in _SHELL_VALUED
            continue
        if word[0] == "-":
            if "s" in word:
                return 0
            from_word = from_word or "c" in word
        # -o pipefail, and -euo pipefail.
        i += word[-1] in "oO"
    if from_word:
        return i if i < n else None
    return 0 if i >= n else None


# ---------------------------------------------------------------------------
# Splitting a script
# ---------------------------------------------------------------------------

# ASCII whitespace by name rather than \s: to a shell a no-break space is an
# ordinary character of a word.
_BLANK = re.compile(r"(?:[ \t\r\f\v]|\\\r?\n)+")
# What can sit in an unquoted word without meaning anything to the shell.
_PLAIN = re.compile(r"[^ \t\r\f\v\n;&|<>()'\"`\\$]+")
_WORD_END = frozenset(" \t\r\f\v\n;&|<>()")
_REDIRECT = re.compile(r"&>>?|<<<|<<-?|<>|<&|>>|>&|>\||[<>]")
_DOUBLE_QUOTED = re.compile(r"[^\"\\$`]+")
_IN_BRACES = re.compile(r"[^}'\"`\\$]+")
_IN_BACKTICKS = re.compile(r"(?:[^`\\]|\\.)*+", re.DOTALL)
_BACKTICK_ESCAPE = re.compile(r"\\([`\\$])")
_ARITHMETIC = re.compile(r"[()]|\$\((?!\()")
_FUNCTION_PARENS = re.compile(r"\([ \t]*\)")
_CASE_IN = re.compile(r"in(?=[\s(]|$)")
_ESAC = re.compile(r"esac(?=[\s;&|)]|$)")
# "time" is a word the shell knows as well as a wrapper: before a compound
# command there is no simple command for it to wrap.
_TIMED_COMPOUND = re.compile(
    r"(?:[ \t]+-p)?[ \t]+(?=[({!]|(?:if|for|while|until|case|select)\s)"
)
_ANSI_QUOTED = re.compile(r"(?:[^'\\]|\\.)*+", re.DOTALL)
_ANSI_ESCAPE = re.compile(
    r"\\(?:x([0-9a-fA-F]{1,2})|u([0-9a-fA-F]{1,4})|U([0-9a-fA-F]{1,8})"
    r"|([0-7]{1,3})|(.))",
    re.DOTALL,
)
_ANSI_CHARS = {
    "a": "\a",
    "b": "\b",
    "e": "\x1b",
    "E": "\x1b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}
# Words that, first in a command, say something about what follows and are not
# themselves run. What follows is a command again.
_SKIPPED = frozenset(
    (
        "!",
        "{",
        "}",
        "coproc",
        "do",
        "done",
        "elif",
        "else",
        "fi",
        "if",
        "then",
        "until",
        "while",
    )
)


def split_script(script: str) -> list[ShellCommand]:
    """The commands *script* runs, in the order they are written.

    Commands nested in another -- in ``$(...)``, backticks, ``<(...)``, or the
    script of a ``bash -c`` -- follow the one that holds them. The body of a
    heredoc is data, unless what reads it is a shell.
    """
    return _Splitter(script, 0).split()


class _Splitter:
    """One forward pass over one script."""

    def __init__(self, script: str, depth: int):
        self.s = script
        self.n = len(script)
        self.i = 0
        self.depth = depth
        # Filled in source order. A command takes its place when its first
        # word is read and is written there when it ends, by which time the
        # commands nested in its words have come after it. A script found on
        # the way (bash -c "...") waits in its place as a splitter, run once
        # the pass is over: one inside a word that turns out to be a script
        # itself is emptied out before then. Run where they stood, nested
        # shells were read twice at every level: 11 s for 266 characters.
        self.out: list[list[ShellCommand | _Splitter]] = []
        # Heredocs whose bodies start at the next line: the delimiter, whether
        # its tabs are stripped, and whether a shell reads it.
        self.heredocs: list[list] = []

    def split(self) -> list[ShellCommand]:
        self._commands("")
        commands: list[ShellCommand] = []
        for slot in self.out:
            for item in slot:
                if isinstance(item, _Splitter):
                    commands += item.split()
                else:
                    commands.append(item)
        return commands

    def _nested_script(self, script: str) -> _Splitter:
        """A script that this one hands to another shell."""
        return _Splitter(script, self.depth)

    # -- the command level --------------------------------------------------

    def _commands(self, closer: str) -> None:
        """Read commands up to an unquoted *closer*, or to the end."""
        s, n = self.s, self.n
        self.depth += 1
        command = _Pending()
        cases = 0  # case statements open in this list
        in_pattern = False  # at a case pattern, where ")" closes nothing
        while self.i < n:
            if in_pattern:
                in_pattern = False
                if self._case_pattern():
                    cases -= 1
                continue
            c = s[self.i]
            if c in " \t\r\f\v" or (c == "\\" and _BLANK.match(s, self.i)):
                self.i = _BLANK.match(s, self.i).end()
            elif c == "\n":
                command = self._finish(command)
                self._newline()
            elif c == "#":
                self._comment()
            elif command.parens and c in "()|":
                # Inside an unquoted glob group: !(a|b), *(.om[1]).
                command.parens += (c == "(") - (c == ")")
                self.i += 1
                command.end = self.i
            elif c == ";":
                command = self._finish(command)
                self.i += 1
                if s[self.i : self.i + 1] in (";", "&", "|"):
                    self.i += 1 + (s[self.i : self.i + 2] == ";&")
                    in_pattern = cases > 0
            elif c in "<>" or (c == "&" and s.startswith(">", self.i + 1)):
                if s.startswith("(", self.i + 1) and c != "&":
                    self._add_word(command)
                else:
                    self._redirect(command)
            elif c in "&|":
                command = self._finish(command)
                self.i += 2 if s[self.i + 1 : self.i + 2] in ("&", "|") else 1
            elif c == "(":
                self._open_paren(command)
            elif c == ")":
                command = self._finish(command)
                self.i += 1
                if closer:
                    break
            elif command.words or command.header:
                self._add_word(command)
            else:
                opened = self._first_word(command)
                cases = max(cases + opened, 0)
                in_pattern = opened > 0
        self._finish(command)
        self.depth -= 1

    def _open_paren(self, command: _Pending) -> None:
        s = self.s
        if command.header:
            # zsh: "for f in *.txt(N)", or the words themselves, "for f (a b)".
            command.parens = 1
            self.i += 1
        elif command.words:
            m = _FUNCTION_PARENS.match(s, self.i)
            if m is not None and len(command.words) == 1:
                # "name() { ...": a definition runs nothing yet, and its body
                # is read as if it were called.
                self.out[command.slot] = []
                command.reset()
                self.i = m.end()
            elif s[self.i - 1] == "=":
                self._array()  # declare -a names=(a b)
                command.end = self.i
            else:
                command.parens = 1
                self.i += 1
        elif s.startswith("((", self.i):
            self._arithmetic(self.i + 2)
        elif self.depth < _MAX_DEPTH:
            self.i += 1
            self._commands(")")
        else:
            self.i += 1

    def _first_word(self, command: _Pending) -> int:
        """Read a word where a command may begin, and what it introduces.
        Returns 1 for a ``case`` whose patterns come next, -1 for the ``esac``
        that ends one, else 0."""
        s, start = self.s, self.i
        mark = len(self.out)
        word = self._word()
        if word is None:
            command.start = start
            return 0
        raw = s[start : self.i]
        m = _ASSIGNMENT.match(raw)
        if m is not None:
            if command.start < 0:
                command.start = start
            if m.end() == len(raw) and s.startswith("(", self.i):
                self._array()
            command.end = self.i
            return 0
        if raw in _SKIPPED:
            command.reset()
            return 0
        if raw == "case":
            command.reset()
            return self._case_header()
        if raw == "esac":
            command.reset()
            return -1
        if raw == "for" or raw == "select" or raw == "function":
            # The rest of the header is words, not a command: "for f in a b".
            command.reset()
            command.header = True
            self._skip(_BLANK)
            if s.startswith("((", self.i):
                self._arithmetic(self.i + 2)
            elif raw == "function":
                self._word()
                m = _FUNCTION_PARENS.match(s, self.i)
                if m is not None:
                    self.i = m.end()
                command.header = False
            return 0
        if raw == "time" and (m := _TIMED_COMPOUND.match(s, self.i)):
            command.reset()
            self.i = m.end()
            return 0
        # Commands nested in this first word were read before it had a place.
        command.slot = mark
        self.out.insert(mark, [])
        command.add(word, start, self.i, mark + 1, len(self.out))
        if raw == "[[":
            self._double_bracket(command)
        return 0

    def _add_word(self, command: _Pending) -> None:
        start, mark = self.i, len(self.out)
        word = self._word()
        if word is None:
            return
        if command.header:
            return
        if not command.words:
            command.slot = mark
            self.out.insert(mark, [])
            mark += 1
        command.add(word, start, self.i, mark, len(self.out))

    def _finish(self, command: _Pending) -> _Pending:
        """Write *command* into its place, with the commands its last words
        are a script for; returns a fresh one."""
        if command.words:
            words = command.words
            at, wrappers = 0, []
            while (inner := _wrapped_at(words, at)) > at:
                wrappers.append(tuple(words[at:inner]))
                at = inner
            argv = tuple(words[at:])
            text = self.s[command.start : command.end]
            slot = self.out[command.slot]
            slot.append(ShellCommand(argv, text, tuple(wrappers)))
            reads = _shell_reads(argv)
            if reads:
                self._script(slot, argv[reads], *command.nested[at + reads])
            elif reads == 0:
                for heredoc in command.heredocs:
                    heredoc[2] = True
                if command.here_string is not None:
                    self._script(slot, *command.here_string)
        return _Pending()

    def _script(self, slot: list, script: str, first: int, last: int) -> None:
        """A word that a shell runs. Its substitutions were read once as part
        of the word, into the slots from *first* to *last*; the script holds
        them again."""
        if self.depth < _MAX_DEPTH:
            for i in range(first, last):
                self.out[i] = []
            slot.append(self._nested_script(script))

    def _redirect(self, command: _Pending) -> None:
        s, start = self.s, self.i
        op = _REDIRECT.match(s, self.i)
        self.i = op.end()
        self._skip(_BLANK)
        kind = op.group()
        at, mark = self.i, len(self.out)
        target = self._word()
        if kind in ("<<", "<<-"):
            if target is not None and at < self.i:
                heredoc = [target, kind == "<<-", False]
                self.heredocs.append(heredoc)
                command.heredocs.append(heredoc)
        elif kind == "<<<":
            command.here_string = (target or "", mark, len(self.out))
        if command.start < 0:
            command.start = start
        command.end = self.i

    def _heredoc_bodies(self) -> None:
        s, n = self.s, self.n
        pending, self.heredocs = self.heredocs, []
        for delimiter, strip_tabs, is_script in pending:
            start = end = self.i
            while self.i < n:
                end = self.i
                stop = s.find("\n", end)
                stop = n if stop < 0 else stop
                self.i = min(stop + 1, n)
                # Only a line as long as the delimiter can be it, and testing
                # the length first keeps long data lines from being copied.
                if stop - end > len(delimiter) + 64:
                    continue
                line = s[end:stop].rstrip("\r")
                if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                    break
            else:
                end = n
            if is_script and self.depth < _MAX_DEPTH:
                self.out.append([self._nested_script(s[start:end])])

    def _case_header(self) -> int:
        self._skip(_BLANK)
        self._word()
        self._skip_lines()
        m = _CASE_IN.match(self.s, self.i)
        if m is None:
            return 0
        self.i = m.end()
        return 1

    def _case_pattern(self) -> bool:
        """Read one ``a|b)``. True when ``esac`` stood there instead."""
        s, n = self.s, self.n
        self._skip_lines()
        m = _ESAC.match(s, self.i)
        if m is not None:
            self.i = m.end()
            return True
        if s.startswith("(", self.i):
            self.i += 1
        while self.i < n and s[self.i] != ")":
            before = self.i
            self._word()
            if self.i == before:
                self.i += 1
        self.i += 1
        return False

    def _array(self) -> None:
        """``(a b c)`` straight after ``name=``."""
        s, n = self.s, self.n
        self.i += 1
        while self.i < n:
            self._skip_lines()
            before = self.i
            if s.startswith(")", self.i):
                self.i += 1
                return
            self._word()
            if self.i == before:
                self.i += 1

    def _double_bracket(self, command: _Pending) -> None:
        """The rest of ``[[ ... ]]``, whose && || < > ( ) separate nothing."""
        s, n = self.s, self.n
        while self.i < n:
            self._skip(_BLANK)
            c = s[self.i : self.i + 1]
            if c in ("", ";"):
                return
            if c == "\n":  # [[ a &&
                self._newline()
                continue
            start, mark = self.i, len(self.out)
            word = self._word()
            if self.i == start:
                self.i += 1
                word = c
            command.add(word or c, start, self.i, mark, len(self.out))
            if word == "]]":
                return

    def _newline(self) -> None:
        """Step over a newline, and the heredoc bodies that begin after it."""
        self.i += 1
        if self.heredocs:
            self._heredoc_bodies()

    def _comment(self) -> None:
        end = self.s.find("\n", self.i)
        self.i = self.n if end < 0 else end

    def _skip_lines(self) -> None:
        """Past blank space, comments and newlines."""
        s = self.s
        while True:
            self._skip(_BLANK)
            if s.startswith("\n", self.i):
                self._newline()
            elif s.startswith("#", self.i):
                self._comment()
            else:
                return

    def _skip(self, pattern: re.Pattern[str]) -> None:
        m = pattern.match(self.s, self.i)
        if m is not None:
            self.i = m.end()

    # -- the word level -----------------------------------------------------

    def _word(self) -> str | None:
        """Read one word and return it unquoted, "" where none stands. None
        for the digits of ``2>``, which belong to the redirection."""
        s, n = self.s, self.n
        m = _PLAIN.match(s, self.i)
        if m is not None:
            self.i = m.end()
            if self.i == n or s[self.i] in _WORD_END:
                word = m.group()
                if s[self.i : self.i + 1] in ("<", ">") and word.isdecimal():
                    return None
                return word
            parts = [m.group()]
        else:
            parts = []
        while self.i < n:
            c = s[self.i]
            if c in "<>" and not parts and s.startswith("(", self.i + 1):
                start = self.i
                self.i += 2
                self._nested()
                parts.append(s[start : self.i])
                continue
            if c in _WORD_END:
                break
            if c == "'":
                end = s.find("'", self.i + 1)
                end = n if end < 0 else end
                parts.append(s[self.i + 1 : end])
                self.i = min(end + 1, n)
            elif c == '"':
                parts.append(self._double_quoted())
            elif c == "\\":
                following = s[self.i + 1 : self.i + 2]
                if following != "\n":
                    parts.append(following)
                self.i = min(self.i + 2, n)
            elif c == "$":
                parts.append(self._dollar(quoted=False))
            elif c == "`":
                parts.append(self._backticks(quoted=False))
            else:
                m = _PLAIN.match(s, self.i)
                parts.append(m.group())
                self.i = m.end()
        return "".join(parts)

    def _double_quoted(self) -> str:
        s, n = self.s, self.n
        self.i += 1
        parts = []
        while self.i < n:
            c = s[self.i]
            if c == '"':
                self.i += 1
                break
            if c == "\\":
                following = s[self.i + 1 : self.i + 2]
                if following in ("$", "`", '"', "\\"):
                    parts.append(following)
                elif following != "\n":
                    parts.append(c + following)
                self.i = min(self.i + 2, n)
            elif c == "$":
                parts.append(self._dollar(quoted=True))
            elif c == "`":
                parts.append(self._backticks(quoted=True))
            else:
                m = _DOUBLE_QUOTED.match(s, self.i)
                parts.append(m.group())
                self.i = m.end()
        return "".join(parts)

    def _dollar(self, *, quoted: bool) -> str:
        """An expansion, kept as its source; the commands in it are read."""
        s, start = self.s, self.i
        following = s[start + 1 : start + 2]
        if following == "(":
            if s.startswith("((", start + 1):
                self._arithmetic(start + 3)
            else:
                self.i += 2
                self._nested()
        elif following == "{":
            self.i += 2
            if self.depth < _MAX_DEPTH:
                self._braces(quoted)
        elif following == "'" and not quoted:
            m = _ANSI_QUOTED.match(s, start + 2)
            self.i = min(m.end() + 1, self.n)
            return _ANSI_ESCAPE.sub(_ansi_char, m.group())
        elif following == '"' and not quoted:
            self.i += 1
            return self._double_quoted()
        else:
            self.i += 1
        return s[start : self.i]

    def _nested(self) -> None:
        """The commands up to the ``)`` of a substitution just opened."""
        if self.depth < _MAX_DEPTH:
            self._commands(")")

    def _braces(self, quoted: bool) -> None:
        """The rest of ``${...}``, whose default may hold a substitution."""
        s, n = self.s, self.n
        self.depth += 1
        while self.i < n:
            c = s[self.i]
            if c == "}":
                self.i += 1
                break
            if c == "$":
                self._dollar(quoted=quoted)
            elif c == '"':
                self._double_quoted()
            elif c == "`":
                self._backticks(quoted=quoted)
            elif c == "'" and not quoted:
                end = s.find("'", self.i + 1)
                self.i = n if end < 0 else end + 1
            elif c == "\\":
                self.i = min(self.i + 2, n)
            else:
                m = _IN_BRACES.match(s, self.i)
                self.i = m.end() if m is not None else self.i + 1
        self.depth -= 1

    def _arithmetic(self, at: int) -> None:
        """From inside ``((`` to its ``))``. Numbers, not commands, except for
        a ``$(...)`` among them."""
        s, depth = self.s, 2
        self.i = at
        while depth:
            m = _ARITHMETIC.search(s, self.i)
            if m is None:
                self.i = self.n
                return
            self.i = m.end()
            c = m.group()
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            else:
                self._nested()

    def _backticks(self, *, quoted: bool) -> str:
        s, start = self.s, self.i
        m = _IN_BACKTICKS.match(s, start + 1)
        if not s.startswith("`", m.end()):
            self.i += 1  # never closed: an ordinary character
            return "`"
        self.i = m.end() + 1
        if self.depth < _MAX_DEPTH:
            inner = _BACKTICK_ESCAPE.sub(r"\1", m.group())
            if quoted:
                inner = inner.replace('\\"', '"')
            self.out.append([self._nested_script(inner)])
        return s[start : self.i]


class _Pending:
    """The command being read."""

    __slots__ = (
        "end",
        "header",
        "here_string",
        "heredocs",
        "nested",
        "parens",
        "slot",
        "start",
        "words",
    )

    def __init__(self) -> None:
        self.words: list[str] = []
        # For each word, the slots of the commands read inside it.
        self.nested: list[tuple[int, int]] = []
        self.slot = -1
        self.start = -1
        self.end = 0
        self.header = False  # words of a "for", which are not a command
        self.parens = 0
        self.heredocs: list[list] = []
        # The word after <<<, and the slots of the commands read inside it.
        self.here_string: tuple[str, int, int] | None = None

    reset = __init__

    def add(self, word: str, start: int, end: int, first: int, last: int) -> None:
        self.words.append(word)
        self.nested.append((first, last))
        if self.start < 0:
            self.start = start
        self.end = end


def _ansi_char(m: re.Match[str]) -> str:
    code = m[1] or m[2] or m[3]
    if code is not None:
        value = int(code, 16)
        return chr(value) if value < 0x110000 else ""
    if m[4] is not None:
        return chr(int(m[4], 8) & 0xFF)
    return _ANSI_CHARS.get(m[5], m[5] if m[5] in "\\'\"?" else "\\" + m[5])


# ---------------------------------------------------------------------------
# The paths a script names
# ---------------------------------------------------------------------------

# What a script goes to another directory with, in a POSIX shell and PowerShell,
# and what it comes back with.
_GOES_TO = frozenset(("cd", "set-location", "pushd", "push-location"))
_COMES_BACK = frozenset(("popd", "pop-location"))


def script_paths(script: str, cwd: str | None) -> Iterator[str]:
    """What each word of *script* names when it is read as a path.

    Every word counts, whatever it is there for: an argument, a redirect's
    target, what a loop goes over, the value in ``--flag=x`` or ``ROOT=x``. So
    most of what comes out is no path at all (``/dir/--verbose``), and the
    caller looks for the one it wants. A relative word is read from *cwd*, or
    from where a ``cd`` before it in the script went, or git was told to go.
    Left out: a heredoc's body, and the bare name of a command, which is looked
    up on PATH.
    """
    reader = _WordReader(script, 0, cwd)
    reader.split()
    for word, where, at_home in reader.words:
        for part in (word, word.partition("=")[2]):
            if part and (path := paths.resolve(part, where, at_home=at_home)):
                yield path


def script_dirs(script: str, cwd: str | None) -> list[str | None]:
    """*cwd*, and each directory that a ``cd`` in *script* goes to."""
    reader = _WordReader(script, 0, cwd)
    reader.split()
    return list(dict.fromkeys(reader.stood))


class _WordReader(_Splitter):
    """The same pass, keeping each word with the directory it was read in.

    A class of its own so that ``--command``, which wants commands and reads
    far more scripts, pays nothing for it.
    """

    def __init__(self, script: str, depth: int, cwd: str | None):
        super().__init__(script, depth)
        self.where = cwd
        # False in a script that wsl ran, whose ~ is not this machine's.
        self.at_home = True
        # These two are shared with the scripts found inside this one.
        self.words: list[tuple[str, str | None, bool]] = []
        self.stood = [cwd]
        self.pushed: list[str | None] = []

    def _nested_script(self, script: str) -> _Splitter:
        inner = _WordReader(script, self.depth, self.where)
        inner.words, inner.stood = self.words, self.stood
        inner.at_home = self.at_home
        return inner

    def _commands(self, closer: str) -> None:
        where = self.where
        super()._commands(closer)
        if closer:
            self.where = where  # a subshell's cd ends with it

    def _word(self) -> str | None:
        word = super()._word()
        if word:
            self.words.append((word, self.where, self.at_home))
        return word

    def _finish(self, command: _Pending) -> _Pending:
        fresh = super()._finish(command)
        if command.words:
            ran, *scripts = self.out[command.slot]
            argv = ran.argv
            if any(program(words[0]) == "wsl" for words in ran.wrappers):
                for script in scripts:
                    script.at_home = False
            if argv[0] and "/" not in argv[0] and "\\" not in argv[0]:
                at = len(self.words) - 1
                while self.words[at][0] != argv[0]:
                    at -= 1
                del self.words[at]
            name = argv[0].lower()
            if name in _GOES_TO:
                # On its own cd goes home, and pushd to a place not said here.
                bare = "~"
                if name[0] == "p":
                    self.pushed.append(self.where)
                    bare = "-"
                to = next((w for w in argv[1:] if w == "-" or w[:1] != "-"), bare)
                self.where = (
                    None
                    if to == "-"
                    else paths.resolve(to, self.where, at_home=self.at_home)
                )
                self.stood.append(self.where)
            elif name in _COMES_BACK:
                self.where = self.pushed.pop() if self.pushed else None
            elif name == "git" and len(argv) > 3 and argv[1] == "-C":
                self._read_from(argv[2], argv[3:])
        return fresh

    def _read_from(self, directory: str, arguments: Sequence[str]) -> None:
        """Have the *arguments* just read count from *directory*, as git's do
        after a ``-C``. A redirect among them is the shell's, and stays."""
        there = paths.resolve(directory, self.where, at_home=self.at_home)
        at = len(self.words) - 1
        for word in filter(None, reversed(arguments)):
            while self.words[at][0] != word:
                at -= 1
            self.words[at] = (word, there, self.at_home)
            at -= 1


# ---------------------------------------------------------------------------
# Finding the scripts in a call
# ---------------------------------------------------------------------------

_DECODER = json.JSONDecoder()


def call_commands(tool: str, text: str) -> list[ShellCommand]:
    """Every command the call recorded as *text* ran."""
    return [c for script in call_scripts(tool, text) for c in split_script(script)]


def call_scripts(tool: str, text: str) -> list[str]:
    """The shell scripts one tool call ran, from its entry text ``tool(input)``.

    The script is the input's ``command`` (Claude, Pi, OpenCode, Grok, older
    Codex) or ``cmd`` (Codex's exec_command), a string or an argument list.
    Codex's ``exec`` instead takes JavaScript that runs any number of them.
    Every other call ran none.
    """
    if tool == "exec":
        scripts = _codex_scripts(text[len(tool) + 1 :].removesuffix(")"))
        if scripts:
            return scripts
    elif '"command"' not in text and '"cmd"' not in text:
        return []  # what nearly every Read, Edit and Write call pays
    try:
        value = _DECODER.raw_decode(text, len(tool) + 1)[0]
    except (ValueError, RecursionError):
        return []
    if type(value) is not dict:
        return []
    script = value.get("command") or value.get("cmd")
    if type(script) is list:
        words = [str(w) for w in script]
        if len(words) == 3 and words[1] in ("-lc", "-c") and _shell_reads(words) == 2:
            # ["bash", "-lc", script] is how the tool runs any command at all,
            # not a bash the agent asked for.
            script = words[2]
        else:
            script = shlex.join(words)
    return [script] if type(script) is str and script.strip() else []


# -- Codex's exec: JavaScript ------------------------------------------------
#
# Codex batches commands in JavaScript: tools.exec_command({cmd: "..."}), and on
# Windows mostly tools.shell_command({command: "..."}). Of 26,445 uses on one
# machine (2026-12-22), 94% are handed a literal. The rest are handed a name,
# for a script that sits in a list being mapped over, in a variable, or in the
# arguments of a small helper. Those are told by where the string stands.
# Following the names properly was built first: eight times this much code, to
# find 1% more commands, most of them passes of a loop.

_JS_TOKEN = re.compile(
    r"""
    (?P<skip> \s+ | //[^\n]* | /\*.*?(?:\*/|\Z) )
  | "(?P<double> (?:[^"\\\n]|\\.)*+ )"?
  | '(?P<single> (?:[^'\\\n]|\\.)*+ )'?
  | `(?P<template> (?:[^`\\]|\\.)*+ )`?
  | (?P<name> [A-Za-z_$][\w$]* )
  | (?P<punct> . )
    """,
    re.VERBOSE | re.DOTALL,
)
_JS_STRINGS = frozenset(("double", "single", "template"))
# ${code} in a template, one level of braces deep. Not \${...}, the shell's own,
# nor ${name}, which reads well as it is.
_JS_HOLE = re.compile(r"(?<!\\)\$\{(?![\w$.]*\})[^{}]*(?:\{[^{}]*\}[^{}]*)*\}")
_JS_ESCAPE = re.compile(
    r"\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4})|u\{([0-9a-fA-F]{1,6})\}"
    r"|(\r?\n)|(.))",
    re.DOTALL,
)
_JS_CHARS = {"0": "\0", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_JS_CHARS["v"] = "\v"
_JS_DECLARES = frozenset(("const", "function", "let", "var"))
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _codex_scripts(source: str) -> list[str]:
    """The shell scripts a piece of Codex JavaScript hands to exec_command, or
    on Windows to shell_command, in source order.

    What code fills in stays ``${name}``, or ``${…}`` when it is more than a
    name: one opaque word part to the shell half as well. So a template that a
    loop fills in is one script here, however many times the loop ran it.
    """
    keys = ("cmd",)
    if "shell_command" in source:
        keys = ("cmd", "command")
    elif "exec_command" not in source and "load(" not in source:
        return []
    kinds: list[str] = []
    words: list[str] = []
    for m in _JS_TOKEN.finditer(source):
        kind = m.lastgroup
        if kind == "skip":
            continue
        word = m[kind]
        if kind in _JS_STRINGS:
            if kind == "template":
                word = _JS_HOLE.sub("${…}", word)
            kind, word = "string", _js_unescape(word)
        kinds.append(kind)
        words.append(word)
    kinds += ("", "")
    words += ("", "")
    # Names the script defines. What it calls them with can become a command;
    # what it calls text() with is only shown.
    own = {
        words[i + 1]
        for i, word in enumerate(words)
        if word in _JS_DECLARES and kinds[i] == "name"
    }
    # Each string that may be a script, and whether it was handed over itself.
    # The others stand where a name's value would come from, which matters only
    # when some command is handed over by name.
    found: list[tuple[str, bool]] = []
    by_name = False
    for i in range(len(words) - 2):
        # Two words back wraps to the "" padding at the start, on purpose.
        word, before, earlier = words[i], words[i - 1], words[i - 2]
        if word in keys and kinds[i] != "punct":
            if words[i + 1] == ":" and kinds[i + 1] == "punct":
                by_name = by_name or kinds[i + 2] != "string"
            elif kinds[i] == "name" and before in ("{", ","):
                by_name = by_name or words[i + 1] in ("}", ",")
        elif kinds[i] != "string":
            continue
        elif before == ":" and earlier in keys:
            found.append((word, True))
        elif " " not in word.strip():
            continue  # a label, a file name, a process id
        elif before == "(" and earlier == ")":
            # eval(load("run"))(`script`): a helper an earlier call stored.
            found.append((word, True))
        elif before in ("[", ",", "=") or (before == "(" and earlier in own):
            found.append((word, False))
    return [word for word, handed in found if handed or by_name]


def js_strings(source: str) -> Iterator[str]:
    """Every string a piece of JavaScript holds, unescaped."""
    for m in _JS_TOKEN.finditer(source):
        if m.lastgroup in _JS_STRINGS:
            yield _js_unescape(m[m.lastgroup])


def _js_unescape(text: str) -> str:
    if "\\" not in text:
        return text
    text = _JS_ESCAPE.sub(_js_char, text)
    if _SURROGATE.search(text):
        # A character beyond U+FFFF is written as a pair of escapes.
        text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return text


def _js_char(m: re.Match[str]) -> str:
    code = m[1] or m[2] or m[3]
    if code is not None:
        value = int(code, 16)
        return chr(value) if value < 0x110000 else ""
    return "" if m[4] is not None else _JS_CHARS.get(m[5], m[5])
