"""Tests for the shell commands read out of a recorded tool call."""

from __future__ import annotations

import json
import posixpath
import random
import time

import pytest

from session_browser import paths
from session_browser.shell_commands import (
    ShellCommand,
    _Splitter,
    _WordReader,
    call_commands,
    call_scripts,
    js_strings,
    script_dirs,
    script_paths,
    split_script,
)


def argvs(script: str) -> list[tuple[str, ...]]:
    return [c.argv for c in split_script(script)]


def lines(script: str) -> list[str]:
    """Each command's words joined by spaces: enough where none holds one."""
    return [" ".join(argv) for argv in argvs(script)]


class TestSplitting:
    @pytest.mark.parametrize(
        "script",
        [
            "frob a; frob b",
            "frob a && frob b",
            "frob a || frob b",
            "frob a | frob b",
            "frob a |& frob b",
            "frob a & frob b",
            "frob a\nfrob b",
            "frob a # and ; more\nfrob b",
            "frob a >/dev/null 2>&1; 2>err.log frob b <in",
            "frob a &>all.log && frob b >| out",
            "(frob a); { frob b; }",
            "( cd_ish= ; frob a ) && frob b",
            "! frob a\n\n  \nfrob b;",
            "X=1 Y='a b' frob a; Z=2; frob b",
            "frob \\\n  a; frob b",
        ],
    )
    def test_separators_groups_and_redirections(self, script):
        assert lines(script) == ["frob a", "frob b"]

    def test_quotes_and_backslashes_hide_separators(self):
        assert argvs(r"""frob 'a; b' "c && \"d\"" e\;f g"h"'i' $'j\tk\x21'""") == [
            ("frob", "a; b", 'c && "d"', "e;f", "ghi", "j\tk!")
        ]

    def test_an_expansion_keeps_its_source(self):
        assert argvs('"$HOME/bin/frob" ${x:-"a b"} $1 a$') == [
            ("$HOME/bin/frob", '${x:-"a b"}', "$1", "a$")
        ]

    def test_a_no_break_space_is_part_of_a_word(self):
        assert argvs("frob a\u00a0b") == [("frob", "a\u00a0b")]

    @pytest.mark.parametrize(
        ("script", "expected"),
        [
            ("if frob a; then frob b; elif frob c; then :; else frob d; fi", "abcd"),
            ("while ! frob a; do frob b; done < <(frob c)", "abc"),
            ("for f in x y; do frob a; done; frob b", "ab"),
            ("for f in $(frob a); do frob b; done", "ab"),
            ("for ((i=0; i<3; i++)); do frob a; done", "a"),
            ("until frob a\ndo\n  frob b\ndone", "ab"),
            (
                'case "$x" in a|b) frob a;; (c) frob b ;& *) frob c; esac; frob d',
                "abcd",
            ),
            ("out=$(case x in x) frob a;; esac); frob b", "ab"),
            ("frobbed() { frob a; }; frob b", "ab"),
            ("function frobbed { frob a; }; frob b", "ab"),
            ("if [[ $x == a && ( -f y || z > w ) ]]; then frob a; fi", "a"),
            ("n=$((1 + $(frob a) << 2)); ((n++)); frob b", "ab"),
            ("names=(frob x\n  frob y); declare -a q=(frob\nz); frob a", "a"),
            ("time (frob a); time -p { frob b; }", "ab"),
            ("if [[ -f x &&\n  -f y ]]; then frob a; fi; frob b", "ab"),
            ("for f in *.txt(N) *(.om[1]); do frob a; done; frob b", "ab"),
            ("case x in # frob no;\n\n x) frob a;; # it's\n y) frob b; esac", "ab"),
        ],
    )
    def test_compound_commands_are_taken_apart(self, script, expected):
        ran = [argv[1] for argv in argvs(script) if argv[0] == "frob"]
        assert "".join(ran) == expected

    @pytest.mark.parametrize(
        "script",
        [
            'echo "$(frob a)"',
            "echo $(frob a)",
            "echo `frob a`",
            'echo "`frob a`"',
            "X=$(frob a) echo",
            "X=$(frob a)",
            'echo "${x:-$(frob a)}"',
            "diff <(frob a) other",
            "echo hi > $(frob a)",
            "echo $( (frob a) )",
            "bash -c 'frob a'",
            'zsh -lc "frob a"',
            "sh -euo pipefail -c 'frob a' name",
            "timeout 5 bash -c 'bash -c \"frob a\"'",
            "bash <<EOF\nfrob a\nEOF",
            "bash -s -- x <<'EOF'\nfrob a\nEOF",
            "bash <<< 'frob a'",
            'bash <<< "$(frob a)"',
            '<<< "x $(frob a)" bash',
            r'bash -c "bash <<< \"$(frob a)\""',
        ],
    )
    def test_nested_commands_are_found_once(self, script):
        assert lines(script).count("frob a") == 1

    @pytest.mark.parametrize(
        ("script", "expected"),
        [
            ("case x in x) frob a\nesac\nfrob b", ["frob a", "frob b"]),
            ("coproc frob a", ["frob a"]),
            ('bash --rcfile x -c "frob a"', ["bash --rcfile x -c frob a", "frob a"]),
            ('echo "`frob \\"a;b\\"`"', ['echo `frob \\"a;b\\"`', "frob a;b"]),
        ],
    )
    def test_words_that_only_introduce_a_command(self, script, expected):
        assert lines(script) == expected

    def test_an_array_belongs_to_its_commands_text(self):
        assert [c.text for c in split_script("declare -a q=(x y); frob")] == [
            "declare -a q=(x y)",
            "frob",
        ]

    def test_nested_commands_follow_the_one_that_holds_them(self):
        assert lines("one $(two `three`) | four") == [
            "one $(two `three`)",
            "two `three`",
            "three",
            "four",
        ]

    def test_a_substitution_in_a_double_quoted_script_is_read_once(self):
        assert [a[0] for a in argvs('bash -c "frob $(date) \\$(id)"')] == [
            "bash",
            "frob",
            "date",
            "id",
        ]

    def test_a_heredoc_is_data(self):
        script = (
            "cat > notes <<'EOF' && frob a\n"
            "frob no; it's $(frob no)\n"
            "EOF\n"
            "python3 - <<-END | frob b\n"
            "\tfrob no\n"
            "\tEND\n"
            'frob c "$(cat <<EOF\nfrob "no\nEOF\n)"\n'
            "frob d"
        )
        ran = [a[1] for a in argvs(script) if a[0] == "frob"]
        assert ran == ["a", "b", 'c "'[0], "d"]

    @pytest.mark.parametrize(
        "script",
        [
            "case x in a) cat <<EOF ;;\nit's b) frob no\nEOF\nb) frob a;;\nesac\nfrob b",
            "cat <<EOF; case x in # why\nfrob no\nEOF\na) frob a;; esac; frob b",
            "cat <<EOF | while [[ a &&\nfrob no\nEOF\n b ]]; do frob a; done; frob b",
            "cat <<EOF; names=(x\nfrob no)\nEOF\ny); frob a; frob b",
            "cat <<EOF\r\nfrob no\r\nEOF\r\nfrob a\r\nfrob b",
        ],
    )
    def test_a_heredoc_begins_at_the_next_newline_whatever_holds_it(self, script):
        assert [line for line in lines(script) if "frob" in line] == [
            "frob a",
            "frob b",
        ]

    def test_a_zsh_glob_in_a_for_is_no_command(self):
        for words in ("in *.txt(N)", "(a b)"):
            assert lines(f"for f {words}; do frob; done") == ["frob"]

    def test_text_is_the_commands_own_source(self):
        script = "cd /p && FOO=1 timeout 30 ~/bin/frob 'a b' 2>&1 <<EOF | head\nx\nEOF"
        assert [c.text for c in split_script(script)] == [
            "cd /p",
            "FOO=1 timeout 30 ~/bin/frob 'a b' 2>&1 <<EOF",
            "head",
        ]


class TestWrappers:
    @pytest.mark.parametrize(
        "prefix",
        [
            "sudo",
            "sudo -n -u root",
            "sudo --user root FOO=1",
            "env",
            "env -i -u HOME A=1 B=2",
            "/usr/bin/env",
            "command",
            "exec",
            "exec -a name",
            "nohup",
            "time",
            "time -p",
            "time A=1",
            "/usr/bin/time -l",
            "timeout 30",
            "timeout -k 5 --signal KILL 30s",
            "timeout --signal=KILL 30",
            "gtimeout 1m",
            "nice",
            "nice -n 10",
            "nice -10",
            "xargs",
            "xargs -0 -n 1 -P4 -I {}",
            "xargs -n1 -I{} --max-procs 4",
            "caffeinate -dims",
            "caffeinate -i -t 60",
            "stdbuf -oL -e 0",
            "sudo env A=1 nohup nice -n 5",
            # One option each, whose value would pass for the command.
            *(f"sudo -{letter} x" for letter in "ughpCDRrtTU"),
            *(f"env -{letter} x" for letter in "uCP"),
            *(f"xargs -{letter} x" for letter in "adEIJLnPRSs"),
            "sudo --chdir x --close-from 3",
            "env --chdir x --unset y",
            "xargs --arg-file x --delimiter y",
            "wsl",
            "wsl.exe -e",
            "wsl -d Distro -u root --",
            "wsl --distribution Distro --cd / --exec env A=1",
        ],
    )
    def test_the_wrapped_command_is_the_command(self, prefix):
        (command,) = split_script(f"{prefix} ~/bin/frob list")
        assert command.argv == ("~/bin/frob", "list")
        assert command.name == "frob"
        assert command.wrappers
        assert command.text == f"{prefix} ~/bin/frob list"

    @pytest.mark.parametrize(
        "script",
        [
            "env",
            "command -v frob",
            "command -V frob",
            "exec 3<x",
            "xargs -0",
            "wsl -l -v",
            "wsl --shutdown",
            "wsl --terminate Distro",
            "wsl -t Distro",
        ],
    )
    def test_a_wrapper_that_wraps_nothing_is_itself_the_command(self, script):
        (command,) = split_script(script)
        assert command.wrappers == ()
        assert command.name == script.split()[0]


class TestAfter:
    def test_name_is_compared_whole_and_by_basename(self):
        (command,) = split_script("~/bin/frob list --all")
        assert command.after(["frob"]) == ("list", "--all")
        assert command.after(["/opt/frob"]) == ("list", "--all")
        assert command.after(["frob", "list"]) == ("--all",)
        for other in (["fro"], ["Frob"], ["frob", "lis"], ["list"], ["frob", "--all"]):
            assert command.after(other) is None

    def test_what_ran_inside_wsl(self):
        script = 'wsl -d Distro -- bash -lc "cd ~/p && frob a"'
        assert argvs(script)[1:] == [("cd", "~/p"), ("frob", "a")]

    def test_a_wrapper_answers_too(self):
        (command,) = split_script("sudo timeout 30 frob x")
        assert command.after(["frob"]) == ("x",)
        assert command.after(["timeout"]) == ("frob", "x")
        assert command.after(["sudo", "timeout", "frob"]) == ("x",)
        assert command.after(["sudo", "frob"]) is None

    def test_a_wrapper_answers_as_it_was_written_too(self):
        (command,) = split_script("sudo -u root FOO=1 timeout 30 git -C /p log")
        assert command.wrappers == (("sudo", "-u", "root", "FOO=1"), ("timeout", "30"))
        assert command.after(["timeout", "30"]) == ("git", "-C", "/p", "log")
        assert command.after(["timeout", "30", "git", "-C"]) == ("/p", "log")
        assert command.after(["sudo", "-u", "root"])[:2] == ("FOO=1", "timeout")
        assert command.after(["sudo"])[0] == "timeout"
        assert command.after(["timeout", "3"]) is None
        assert command.after(["30"]) is None

    def test_a_program_answers_without_the_exe_windows_gives_it(self):
        (command,) = split_script(r'timeout 9 "C:\Program Files\Git\git.EXE" log -3')
        assert command.name == "git"
        assert command.after(["git", "log"]) == ("-3",)
        assert command.after(["git.exe"]) == ("log", "-3")
        assert command.after(["timeout"]) is not None
        assert split_script("frob.exe.sh")[0].name == "frob.exe.sh"
        assert argvs("bash.exe -lc 'frob a'")[1] == ("frob", "a")

    def test_gits_global_options_are_looked_past(self):
        (command,) = split_script("git -C /p -c a.b=c --no-pager log -3")
        assert command.after(["git"]) == ("log", "-3")
        assert command.after(["git", "log"]) == ("-3",)
        assert command.after(["git", "-C", "/p"]) is not None
        for option in ("--attr-source HEAD", "--config-env a.b=C"):
            (command,) = split_script(f"git {option} log")
            assert command.after(["git", "log"]) == ()
        assert split_script("git --version")[0].after(["git"]) == ("--version",)
        assert split_script("frob -C /p log")[0].after(["frob", "log"]) is None


class TestScriptPaths:
    """As macOS and Linux read them; test_windows.py has Windows's own ways."""

    @pytest.fixture(autouse=True)
    def posix(self, monkeypatch):
        monkeypatch.setattr(paths, "flavour", posixpath)
        monkeypatch.setenv("HOME", "/home/me")

    @pytest.mark.parametrize(
        "script",
        [
            "cat /a/proj/x",
            "cat proj/x ./proj/x",
            "cat 'proj/x'",
            "frob --at=/a/proj/x",
            "AT=proj/x frob",
            "AT=/a/proj/x",
            "frob > proj/x",
            "frob 2>>/a/proj/x",
            "frob &>proj/x; ls",
            "for f in y /a/proj/x; do cat $f; done",
            "all=(y /a/proj/x)",
            "[[ -e /a/proj/x ]]",
            "/a/proj/x --version",
            "timeout 9 proj/x",
            "echo $(cat proj/x)",
            'bash -c "cat proj/x"',
            "cd proj && cat x",
            "cd /; cd a/proj; cat x",
            "cd /a/b/c && cat ../../proj/x",
            'cd "/a/proj"\ncat ./x',
            "(cd /b; ls); cat proj/x",
            "n=$(cd /b && ls); cat proj/x",
            "bash -c 'cd /b'; cat proj/x",
            "bash <<EOF\ncat proj/x\nEOF",
            "pushd proj && cat x",
            "pushd /b; ls; popd; cat proj/x",
            "pushd /b; pushd /c; popd; popd; cat proj/x",
            "git -C proj add x",
            "git -C ./proj add y x -v",
            "git -C /b log > proj/x",  # the shell's, not git's
            "git log -C proj/x",
        ],
    )
    def test_a_word_is_read_from_where_the_script_stood(self, script):
        assert "/a/proj/x" in script_paths(script, "/a")

    @pytest.mark.parametrize(
        "script",
        [
            "cat > y <<EOF\n/a/proj/x\nEOF",
            "echo 'see /a/proj/x'",
            "cd /b && cat proj/x",
            "cd; cat proj/x",
            "cd - && cat proj/x",
            "pushd /b && cat proj/x",
            "pushd && cat proj/x",
            "popd && cat proj/x",
            "git -C /b add proj/x ''",
            "ssh box 'cat /a/proj/x'",
            "# /a/proj/x",
        ],
    )
    def test_what_names_no_such_path(self, script):
        assert "/a/proj/x" not in script_paths(script, "/a")

    def test_home_is_expanded_and_nothing_else(self):
        script = "ls ~ ~/b $HOME/c ${HOME}/d ~you/e $HOMEY/f"
        assert list(script_paths(script, "/a")) == [
            *("/home/me", "/home/me/b", "/home/me/c", "/home/me/d"),
            *("/a/~you/e", "/a/$HOMEY/f"),
        ]
        assert list(script_paths("cd && cat x", "/a")) == ["/home/me/x"]

    def test_two_leading_slashes_are_one(self, monkeypatch):
        assert list(script_paths("ls //b //b//c ///d //", "/a")) == [
            *("/b", "/b/c", "/d", "/"),
        ]
        monkeypatch.setenv("HOME", "/")
        assert list(script_paths("ls ~/b", "/a")) == ["/b"]

    def test_a_relative_word_needs_a_directory(self):
        assert list(script_paths("cat x /b; cd /c; cat y", None)) == [
            *("/b", "/c", "/c/y"),
        ]

    @pytest.mark.parametrize(
        ("script", "dirs"),
        [
            ("ls b", ["/a"]),
            ("cd b && ls; cd c; cd ..", ["/a", "/a/b", "/a/b/c"]),
            ("(cd /b); bash -c 'cd c; ls'", ["/a", "/b", "/a/c"]),
            ("cd -; cd x", ["/a", None]),
        ],
    )
    def test_the_directories_a_script_stands_in(self, script, dirs):
        assert script_dirs(script, "/a") == dirs

    def test_the_name_of_a_command_is_no_path(self):
        assert list(script_paths("frob; sudo -n frob; ls frob", "/a")) == [
            *("/a/sudo", "/a/-n", "/a/frob"),
        ]

    def test_it_reads_the_script_as_split_script_does(self):
        # The reader of paths is the same splitter with its ears open.
        rnd = random.Random(5)
        for _ in range(2000):
            script = "".join(rnd.choices(SHELL_PIECES, k=rnd.randint(1, 40)))
            assert all(path[0] == "/" for path in script_paths(script, "/a"))
            assert _WordReader(script, 0, "/a").split() == split_script(script)


def test_js_strings_are_unescaped():
    source = r"""const a = "/a\/b", b = 'c\n'; /* "no" */ f(`${a}/d`)"""
    assert list(js_strings(source)) == ["/a/b", "c\n", "${a}/d"]


def codex(javascript: str) -> list[str]:
    return call_scripts("exec", f"exec({javascript}\n)")


class TestCallScripts:
    @pytest.mark.parametrize(
        ("tool", "arguments"),
        [
            ("Bash", {"command": "frob a", "description": "never frob b"}),
            ("Monitor", {"command": "frob a", "timeout_ms": 5}),
            ("run_terminal_command", {"command": "frob a"}),
            ("shell", {"command": ["bash", "-lc", "frob a"], "workdir": "/p"}),
            ("shell", {"command": ["frob", "a"]}),
            ("exec_command", {"cmd": "frob a", "workdir": "/p"}),
        ],
    )
    def test_where_each_tool_keeps_its_script(self, tool, arguments):
        assert call_scripts(tool, f"{tool}({json.dumps(arguments)})") == ["frob a"]

    def test_an_argument_list_is_quoted_back(self):
        text = f"shell({json.dumps({'command': ['frob', 'a b', '$x']})})"
        assert [c.argv for c in call_commands("shell", text)] == [("frob", "a b", "$x")]

    @pytest.mark.parametrize(
        "text",
        [
            'Read({"file_path": "/p/frob"})',
            'Write({"content": "\\"command\\": \\"frob a\\""})',
            "apply_patch(*** Begin Patch\n+frob a)",
            'Bash({"command": 7})',
            'Bash({"command": "  "})',
            'Bash({"command": "frob',
            "Bash([1])",
            "Bash()",
        ],
    )
    def test_a_call_with_no_script_has_none(self, text):
        assert call_scripts(text.partition("(")[0], text) == []

    @pytest.mark.parametrize(
        ("javascript", "expected"),
        [
            (
                (
                    'const r = await tools.exec_command({cmd:"frob a",workdir:"/p"});\n'
                    "text(r.output);"
                ),
                ["frob a"],
            ),
            (
                (
                    "text(await tools.exec_command({\"cmd\": 'frob a', yield: 1}));"
                    "text(await tools.exec_command({workdir: `/p`, cmd: `frob b`}))"
                ),
                ["frob a", "frob b"],
            ),
            (
                (
                    'const cmd = "frob a";\n'
                    "const r = await tools.exec_command({cmd, workdir})"
                ),
                ["frob a"],
            ),
            (
                (
                    "const cmds = ['frob a', 'frob b']\n"
                    "const rs = await Promise.all(cmds.map(cmd =>"
                    " tools.exec_command({cmd, workdir: '/p'})));\n"
                    "rs.forEach((r, i) => text(JSON.stringify({cmd: cmds[i], r})))"
                ),
                ["frob a", "frob b"],
            ),
            (
                (
                    'const jobs = [["first", "frob a"], ["second", "frob b"]];\n'
                    "await Promise.allSettled(jobs.map(async ([label, cmd]) => {\n"
                    "  const r = await tools.exec_command({cmd}); return {label, r}; }))"
                ),
                ["frob a", "frob b"],
            ),
            (
                (
                    'const jobs = [{name: "status", cmd: "frob a"}];\n'
                    "await Promise.all(jobs.map(async x =>"
                    " ({name: x.name, ...(await tools.exec_command({cmd: x.cmd}))})))"
                ),
                ["frob a"],
            ),
            (
                (
                    'for (const {name, cmd} of [{name: "n", cmd: "frob a"}]) {\n'
                    "  text(name); await tools.exec_command({cmd}) }"
                ),
                ["frob a"],
            ),
            (
                (
                    "const run = async (cmd, ms = 10) => tools.exec_command({cmd, ms});\n"
                    "await run('frob a'); text(await run(`frob b`, 20))"
                ),
                ["frob a", "frob b"],
            ),
            (
                (
                    "async function run(label, cmd) { await tools.exec_command({cmd}) }\n"
                    'await run("one", "frob a")'
                ),
                ["frob a"],
            ),
            (
                # Two runs, and one record: the text says nothing of how many.
                (
                    "for (const f of ['x', 'y'])"
                    " await tools.exec_command({cmd: `frob ${f} --all`})"
                ),
                ["frob ${f} --all"],
            ),
            (
                (
                    'await eval(load("run"))(`frob a; ls`);'
                    ' await eval(load("sheet"))("left", 3)'
                ),
                ["frob a; ls"],
            ),
            (
                # Handed over itself or by name, in the order they are written.
                (
                    "const cmds = ['frob a', 'frob b'];\n"
                    "await tools.exec_command({cmd: 'frob c'});\n"
                    "for (const cmd of cmds) await tools.exec_command({cmd})"
                ),
                ["frob a", "frob b", "frob c"],
            ),
            (
                # No command here is handed over by name, so a list of strings
                # is only that.
                (
                    "const notes = ['frob is slow', 'try again'];\n"
                    "await tools.exec_command({cmd: 'frob a'}); text('all done')"
                ),
                ["frob a"],
            ),
            (
                # What only text() is called with is shown, not run.
                (
                    "const cmd = 'frob a'; text('frob is slow');\n"
                    "await tools.exec_command({cmd})"
                ),
                ["frob a"],
            ),
            (
                # Codex on Windows, where PowerShell runs it.
                (
                    'const a = await tools.shell_command({command:"frob a",workdir:"C:/"});\n'
                    "const more = ['frob b', 'frob c'];\n"
                    "for (const command of more) await tools.shell_command({command});\n"
                    "text(a)"
                ),
                ["frob a", "frob b", "frob c"],
            ),
            (
                # That key is any object's, unless it is handed to one.
                (
                    "const r = await tools.exec_command({cmd: 'frob a'});\n"
                    "text({command: ['frob a', 'frob b'][0], r})"
                ),
                ["frob a"],
            ),
            ("// tools.exec_command({cmd: 'no'})\n/* exec_command({cmd:'no'}) */", []),
            (
                'const p = "exec_command({cmd: \\"no\\"})"; await tools.apply_patch(p)',
                [],
            ),
            ("await tools.write_stdin({session_id: 7, chars: ''})", []),
            ("await tools.exec_command({cmd: pick(), name: 'no no'})", []),
        ],
    )
    def test_codex_scripts_are_told_by_where_they_stand(self, javascript, expected):
        assert codex(javascript) == expected

    def test_javascript_escapes_are_decoded(self):
        assert codex(
            r"""tools.exec_command({cmd: "frob \"a\" '\\n'\n\x41\u0042\u{43}\ud83d\ude00\/"})"""
        ) == ["frob \"a\" '\\n'\nABC\U0001f600/"]

    def test_what_code_fills_in_is_one_opaque_word_part(self):
        (script,) = codex(
            r"tools.exec_command({cmd: `frob ${JSON.stringify({f})}/x \${HOME} $1`})"
        )
        assert script == "frob ${…}/x ${HOME} $1"
        assert argvs(script) == [("frob", "${…}/x", "${HOME}", "$1")]


# fmt: off
SHELL_PIECES = [
    "$(", "`", "\\`", '"$(', '"', "'", "${", "${x:-", '"${x:-', "((", "$((", "$(( (",
    "(", "a(", "{ ", "case x in ", "case x in a) ", ";;", "[[ ", "\\", "$'", "x=(",
    "a|b&", "<(", "time ", "sudo ", "env ", "xargs xargs ", "bash -c '", 'bash -c "',
    'bash -c "$(', 'bash <<< "$(',
    '-c \\"', "for ", "if ", "f() ", "# ", "$", "!(", "1>", "&>", "${`", '"`', "&",
    "<<<", "a=", ")", "}", "]]", ";", "esac", "done", "frob", " in ", "|", " ", "\n",
    "\\\n", "\t", "\u00a0", "\x00", "EOF", "<<EOF\n", "bash <<EOF\n",
]
JS_PIECES = [
    "exec_command({cmd:", "exec_command(", "exec_command({cmd})", "exec_command({...",
    "exec_command({cmd:a.map(f).join('')});", 'load("a")(`b c`);', "`${", "`", '"',
    "'", '\\"', '"\\', "/", "/a", "\\/", "/[", "/*", "//", "(", "[", "{", "}", ")",
    "a+", '"a"+', "const a=b;", "const a=a+a;", "const a=[...a,...a];", "const cmd=",
    "const a=`${a} ${a}`;", "const f=x=>f(f(x));", "cmds.map(c=>", "x=>", "f(", "=>",
    "...", "a.b", "a?", "for(const a of ", "[a,", "{a:", "const [", "function f(",
    ".map(", "1", "cmd", "a", ",", ":", ";", "=", " ", "\n",
]
# fmt: on


def _paths(script: str) -> list[str]:
    return list(script_paths(script, "/a"))


class TestHostileInput:
    """A transcript can hold anything. Whatever it is, reading it ends."""

    def test_nothing_raises(self):
        rnd = random.Random(20261222)
        for _ in range(4000):
            shell = "".join(rnd.choices(SHELL_PIECES, k=rnd.randint(1, 40)))
            for command in split_script(shell):
                assert isinstance(command, ShellCommand)
                assert command.argv
                assert command.text
                command.after(["git", "log"])
            script = "".join(rnd.choices(JS_PIECES, k=rnd.randint(1, 40)))
            assert all(type(s) is str for s in codex("exec_command;" + script))

    @pytest.mark.parametrize("opened", ['bash -c "$(', 'bash <<< "$('])
    def test_nested_shells_are_read_once_a_level(self, opened, monkeypatch):
        # Each level is a word of the one around it and a script of its own.
        # Read as both, the work doubled at every level: 4,096 passes for 12.
        passes = []
        split = _Splitter.split
        monkeypatch.setattr(
            _Splitter, "split", lambda self: passes.append(self) or split(self)
        )
        assert lines(opened * 12 + "frob a" + ')"' * 12).count("frob a") == 1
        assert len(passes) == 13

    def test_a_path_does_not_grow_without_end(self):
        paths = list(script_paths("cd abc;" * 20_000, "/"))
        assert max(map(len, paths)) <= 4096

    @pytest.mark.parametrize("read", [split_script, codex, _paths])
    def test_the_work_is_linear(self, read):
        # 50,000 characters of one piece over and over. Each takes well under
        # half a second here; a scan restarted at every piece takes minutes,
        # so the bound can be far too generous for a busy machine and still
        # tell the two apart.
        pieces = JS_PIECES if read is codex else [*SHELL_PIECES, "cd a;"]
        head = "exec_command({cmd:q}); const q='x y';" if read is codex else ""
        for piece in pieces:
            started = time.perf_counter()
            read(head + piece * (50_000 // len(piece)))
            assert time.perf_counter() - started < 20, piece
