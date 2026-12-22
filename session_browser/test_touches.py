"""``--touches PATH``: what counts as working in a directory, and what does not."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

from session_browser import transcript
from session_browser.cli import run_cli
from session_browser.discovery import Session
from session_browser.touches import PathFilter
from session_browser.transcript import TranscriptEntry


@pytest.fixture(autouse=True)
def home(monkeypatch):
    monkeypatch.setenv("HOME", "/Users/test")
    for name in ("CLAUDE_CODE_SESSION_ID", "CODEX_THREAD_ID"):
        monkeypatch.delenv(name, raising=False)


def _call(tool, given) -> TranscriptEntry:
    text = given if isinstance(given, str) else json.dumps(given, ensure_ascii=False)
    return TranscriptEntry(
        "tool", f"{tool}({text})", "", {"kind": "call", "tool": tool}
    )


def _bash(command) -> TranscriptEntry:
    return _call("Bash", {"command": command})


def touches(entry, path="/Users/test/proj", cwd="/Users/test/other") -> bool:
    return PathFilter(path).named_in([entry], cwd)


class TestWhatCounts:
    @pytest.mark.parametrize(
        ("tool", "given"),
        [
            ("Read", {"file_path": "/Users/test/proj/a.py"}),
            ("Read", {"file_path": "/Users/test/proj/two words.md"}),
            ("read", {"path": "../proj/a.py", "limit": 5}),
            ("read_file", {"target_file": "~/proj/a.py"}),
            ("list_dir", {"target_directory": "/Users/test/proj"}),
            ("NotebookEdit", {"notebook_path": "/Users/test/proj/a.ipynb"}),
            ("grep", {"pattern": "x", "path": "a.py", "workdir": "../proj"}),
            ("exec_command", {"cmd": "ls", "workdir": "/Users/test/proj/src"}),
            ("exec_command", {"cmd": "cat proj/x", "workdir": "/Users/test"}),
            ("shell", {"command": ["bash", "-lc", "ls ../proj"]}),
            ("shell", {"command": ["ls", "../proj"], "workdir": "."}),
            ("browser", {"steps": [{"args": {"filename": "/Users/test/proj/a.png"}}]}),
            ("Read", {"file_path": "/users/TEST/Proj/a.py"}),
        ],
    )
    def test_a_field_that_holds_a_path(self, tool, given):
        assert touches(_call(tool, given))

    @pytest.mark.parametrize(
        "command",
        [
            "ls /Users/test/proj",
            "ls /Users/test/proj/",
            "cd ~/proj && make",
            "cat $HOME/proj/a.py ${HOME}/x",
            'git -C "${HOME}/proj" log',
            "frob --at=/Users/test/proj/a.py",
            "frob > /Users/test/proj/out.txt",
            "frob 2>> ~/proj/log",
            "cat ../proj/a.py",
            "cd .. && cat proj/a.py",
            "cd /Users/test; for d in proj more; do ls $d; done",
            "ROOT=~/proj; ls $ROOT",
            "bash -c 'cat ~/proj/a.py'",
        ],
    )
    def test_a_word_of_a_shell_command(self, command):
        assert touches(_bash(command))

    @pytest.mark.parametrize("header", ["Add File", "Update File", "Delete File"])
    @pytest.mark.parametrize("path", ["/Users/test/proj/a b.py", "../proj/a.py"])
    def test_a_patch_header(self, header, path):
        patch_text = f"*** Begin Patch\n*** {header}: {path}\n@@\n-x\n*** End Patch"
        assert touches(_call("apply_patch", patch_text))
        assert touches(
            _call("exec", f"await tools.apply_patch({json.dumps(patch_text)})")
        )
        assert touches(_bash(f"apply_patch <<'EOF'\n{patch_text}\nEOF"))

    @pytest.mark.parametrize("tool", ["apply_patch", "patch"])
    @pytest.mark.parametrize("path", ["/Users/test/proj/a b.py", "../proj/a.py"])
    def test_a_patch_in_a_json_field(self, tool, path):
        # As OpenCode records one: its newlines are escaped.
        patch_text = f"*** Begin Patch\n*** Update File: {path}\n@@\n-x\n+y\n"
        assert touches(_call(tool, {"patchText": patch_text}))
        moved = {"patchText": patch_text, "workdir": "/srv"}
        assert touches(_call(tool, moved)) is path.startswith("/")

    @pytest.mark.parametrize(
        "command",
        [
            "cd /Users/test && apply_patch <<'EOF'\n{}\nEOF",
            "cd /Users/test\napply_patch '{}'",
            "cd ..; bash -lc \"apply_patch <<'EOF'\n{}\nEOF\"",
            "bash -lc \"cd .. && apply_patch <<'EOF'\n{}\nEOF\"",
        ],
    )
    def test_a_patch_names_files_from_where_its_script_goes(self, command):
        patch_text = "*** Begin Patch\n*** Update File: proj/a.py\n@@\n-x\n+y"
        command = command.format(patch_text)
        assert touches(_bash(command))
        source = f"await tools.exec_command({{cmd: {json.dumps(command)}}})"
        assert touches(_call("exec", source))
        assert not touches(_bash(f"apply_patch <<'EOF'\n{patch_text}\nEOF"))

    def test_a_patch_that_moves_a_file(self):
        moved = "*** Begin Patch\n*** Update File: x\n*** Move to: ../proj/x\n"
        assert touches(_call("apply_patch", moved))

    @pytest.mark.parametrize(
        "javascript",
        [
            'tools.exec_command({cmd: "ls", workdir: "/Users/test/proj"})',
            "tools.exec_command({'cmd': 'ls', 'workdir': '../proj/src'})",
            'const at = "/Users/test/proj"; tools.exec_command({cmd: "ls", workdir: at})',
            'tools.exec_command({cmd: "cat proj/x", workdir: "/Users/test"})',
            'tools.exec_command({cmd: "cat ~/proj/x | head"})',
            "tools.view_image({path: `/Users/test/proj/a.png`})",
        ],
    )
    def test_codex_javascript(self, javascript):
        assert touches(_call("exec", javascript))


class TestWhatDoesNot:
    @pytest.mark.parametrize(
        "entry",
        [
            TranscriptEntry("user", "look in /Users/test/proj/a.py", ""),
            TranscriptEntry("assistant", "/Users/test/proj", ""),
            TranscriptEntry("tool", "/Users/test/proj/a.py", "", {"kind": "output"}),
            _call("Agent", {"prompt": "Work in /Users/test/proj."}),
            _call("Agent", {"prompt": "/Users/test/proj"}),
            _call("Write", {"file_path": "x", "content": "/Users/test/proj/a.py"}),
            _bash("echo 'it is in /Users/test/proj/a.py, I think'"),
            _bash("git commit -m '/Users/test/proj/a.py is fixed'"),
            _bash("claude -p 'cd /Users/test/proj and look'"),
            _bash("cat > notes.md <<'EOF'\n/Users/test/proj/a.py\nEOF"),
            _bash("ssh box 'cat ~/proj/a.py'"),
            _call("exec", "text('see /Users/test/proj/a.py for more')"),
            _call("apply_patch", "*** Begin Patch\n*** Add File: x\n+~/proj/a.py\n"),
            _call(
                "Write",
                {"content": "*** Begin Patch\n*** Add File: /Users/test/proj/x\n"},
            ),
        ],
    )
    def test_text_that_only_mentions_it(self, entry):
        assert not touches(entry)

    @pytest.mark.parametrize(
        "command",
        [
            "ls ~/proj-old ~/my-proj /Users/test/proj.bak",
            "ls /Users/test/more/proj",
            "ls proj ./proj/x",
            "(cd ..; ls); ls proj",
        ],
    )
    def test_another_directory(self, command):
        assert not touches(_bash(command))

    def test_a_command_of_the_same_name(self):
        assert not touches(_bash("proj --help"), cwd="/Users/test")
        assert touches(_bash("ls proj"), cwd="/Users/test")

    @pytest.mark.parametrize(
        "text", ["Bash(", 'Bash("proj")', 'Bash({"command": 7, "path": ["proj', "Bash"]
    )
    def test_a_broken_call(self, text):
        meta = {"kind": "call", "tool": "Bash"}
        assert not touches(TranscriptEntry("tool", text, "", meta))
        assert not touches(TranscriptEntry("tool", "proj", "", {"kind": "call"}))


class TestThePathItself:
    @pytest.mark.parametrize(
        "path",
        [
            "~/proj",
            "$HOME/proj/",
            "/Users/test/more/../proj",
            "/USERS/test/PROJ",
            "//Users/test//proj",
        ],
    )
    def test_ways_to_write_it(self, path):
        assert touches(_bash("ls ~/proj/src"), path)

    def test_it_may_be_relative_to_here(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        here = os.getcwd()
        assert touches(_bash(f"ls {here}/gone/x"), "gone")
        assert touches(_bash(f"ls {here}/x"), ".")

    def test_a_symlink_and_what_it_leads_to_are_one_place(self, tmp_path):
        (tmp_path / "wombat" / "src").mkdir(parents=True)
        (tmp_path / "link").symlink_to("wombat")
        for path in (f"{tmp_path}/link", f"{tmp_path}/link/src/.."):
            assert touches(_bash(f"ls {tmp_path}/link/x"), path)
            assert touches(_bash(f"ls {tmp_path}/wombat/x"), path)
            assert PathFilter(path).holds(f"{tmp_path}/wombat/src")
            assert not touches(_bash(f"ls {tmp_path}/wombats {tmp_path}/x"), path)
            said = _bash(f"echo '{tmp_path}/wombat/x is it'")
            assert not touches(said, path)

    def test_a_home_that_is_a_symlink(self, tmp_path, monkeypatch):
        # Calls write ~, and the current directory is where it leads.
        (tmp_path / "disk" / "proj").mkdir(parents=True)
        (tmp_path / "me").symlink_to("disk")
        monkeypatch.setenv("HOME", f"{tmp_path}/me")
        monkeypatch.chdir(tmp_path / "disk" / "proj")
        assert touches(_bash("ls ~/proj/x"), ".")
        assert not touches(_bash("ls ~/x"), ".")
        assert touches(_bash("ls ~/x"), f"{tmp_path}/disk")

    @pytest.mark.skipif(os.path.realpath("/tmp") == "/tmp", reason="/tmp is no link")
    def test_the_two_names_of_tmp(self):
        for path in ("/tmp/wombat", "/private/tmp/wombat"):
            assert touches(_bash("cd /tmp/wombat && make"), path)
            assert touches(_call("Read", {"file_path": "/private/tmp/wombat/a"}), path)
            assert not touches(_bash("ls /private/wombat /tmp/wombats"), path)

    def test_it_may_be_a_file(self):
        assert touches(_bash("cat ../proj/a.py"), "~/proj/a.py")
        assert not touches(_bash("cat ../proj/a.pyc"), "~/proj/a.py")

    def test_a_name_with_a_space(self):
        path = "/Users/test/My Proj"
        assert touches(_bash("cd /Users/test/My\\ Proj && ls"), path)
        assert touches(_bash("cat '/Users/test/My Proj/x'"), path)
        assert not touches(_bash("echo '/Users/test/My Proj/x is it'"), path)

    def test_a_name_no_scan_can_take(self, sessions):
        # Ripgrep folds case only in ASCII, so every session is read instead.
        assert touches(_bash("ls ~/döner/x"), "~/DÖNER")
        assert PathFilter("~/döner").split(sessions) == ([], [])

    def test_one_that_holds_home(self):
        # Such a call need not write the last name of the path at all.
        assert touches(_bash("ls ~/x"), "/Users/test", cwd="/srv")
        assert touches(_bash("ls $HOME/x"), "/Users", cwd="/srv")
        assert touches(_bash("ls /x"), "/", cwd=None)


def _claude(path, *inputs, said="hello") -> str:
    """A Claude transcript that said something and made (tool, input) calls."""
    blocks = [{"type": "tool_use", "name": t, "input": given} for t, given in inputs]
    records = [
        {"type": "user", "message": {"content": said}},
        *({"type": "assistant", "message": {"content": [b]}} for b in blocks),
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return str(path)


@pytest.fixture
def sessions(tmp_path):
    """One started in the project, one that went there, two that did not."""
    in_proj = ("Bash", {"command": "cd /Users/test/proj && frob add wombat"})
    contents = {
        "inside": (("Bash", {"command": "ls"}),),
        "went": (("Bash", {"command": "ls"}), in_proj),
        "spoke": (),
        "apart": (("Bash", {"command": "ls ~/proj-old"}),),
    }
    return [
        Session(
            id=name,
            provider="claude",
            cwd="/Users/test/proj/src" if name == "inside" else "/Users/test/other",
            updated_at=f"2026-06-05T10:00:0{9 - n}+00:00",
            content_path=_claude(
                tmp_path / f"{name}.jsonl", *calls, said="see /Users/test/proj"
            ),
        )
        for n, (name, calls) in enumerate(contents.items())
    ]


class TestSplit:
    @pytest.mark.parametrize("cache", ["0", "1"])
    @pytest.mark.parametrize("rg", [True, False])
    def test_the_same_with_and_without_the_cache_and_ripgrep(
        self, sessions, monkeypatch, cache, rg
    ):
        monkeypatch.setenv("SESSION_BROWSER_CACHE", cache)
        if not rg:
            monkeypatch.setattr(transcript.shutil, "which", lambda _: None)
        kept, unread = PathFilter("~/proj").split(sessions)
        assert [s.id for s in kept] == ["inside", "went"]
        assert unread == []

    def test_a_symlink_of_another_name_is_scanned_for_by_both(
        self, sessions, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        (tmp_path / "home").mkdir()
        (tmp_path / "home" / "wombat").symlink_to("/Users/test/proj")
        kept, _ = PathFilter("~/wombat").split(sessions)
        assert [s.id for s in kept] == ["inside", "went"]

    def test_one_started_inside_is_never_opened(self, sessions):
        os.unlink(sessions[0].content_path)
        kept, unread = PathFilter("~/proj").split(sessions)
        assert [s.id for s in kept] == ["inside", "went"]
        assert unread == []

    @pytest.mark.parametrize("when", ["before the scan", "after it"])
    def test_one_that_cannot_be_read_is_said_to_be(self, sessions, when):
        gone = sessions[1]
        if when == "before the scan":
            os.unlink(gone.content_path)
            kept, unread = PathFilter("~/proj").split(sessions)
        else:
            real = transcript.search_sessions

            def scan(*args, **kwargs):
                results = real(*args, **kwargs)
                os.unlink(gone.content_path)
                return results

            with patch.object(transcript, "search_sessions", scan):
                kept, unread = PathFilter("~/proj").split(sessions)
        assert [s.id for s in kept] == ["inside"]
        assert [s.id for s in unread] == ["went"]

    def test_worker_processes_give_the_same_answer(self, sessions):
        real, routed = transcript._map_in_processes, []

        def recording(worker, jobs, *rest):
            routed.append((len(jobs), done := real(worker, jobs, *rest)))
            return done

        with (
            patch.object(transcript, "_PROC_MIN_CANDIDATES", 2),
            patch.object(transcript, "_store_in_processes") as store,
            patch.object(transcript, "_map_in_processes", recording),
        ):
            store.return_value = transcript._PROC_FALLBACK
            kept, _ = PathFilter("~/proj").split(sessions)
        ((jobs, done),) = routed
        assert jobs == 1  # the three that say the name, in one batch
        assert done is not transcript._PROC_FALLBACK, "no worker process ran"
        assert [s.id for s in kept] == ["inside", "went"]
        assert all(any(s is x for x in sessions) for s in kept)


@pytest.fixture
def cli(sessions, monkeypatch, capsys):
    monkeypatch.setattr("session_browser.cli.discover_all", lambda *a, **k: sessions)

    def run(*argv, code=0):
        assert run_cli([*argv, "--format", "json"]) == code
        captured = capsys.readouterr()
        return json.loads(captured.err)["error"] if code else json.loads(captured.out)

    return run


class TestEveryCommand:
    def test_list(self, cli):
        payload = cli("list", "--touches", "~/proj")
        assert [s["id"] for s in payload["sessions"]] == [
            "claude:inside",
            "claude:went",
        ]

    def test_search(self, cli):
        payload = cli("search", "proj", "--touches", "/Users/test/proj")
        assert [r["id"] for r in payload["results"]] == ["claude:inside", "claude:went"]

    def test_stats(self, cli):
        payload = cli("stats", "--touches", "~/proj")
        assert payload["total"] == 2
        assert payload["filters"]["touches"] == "~/proj"
        assert cli("stats")["filters"]["touches"] is None

    def test_calls(self, cli):
        payload = cli("calls", "ls", "--touches", "~/proj")
        assert {c["id"] for c in payload["calls"]} == {"claude:inside", "claude:went"}

    def test_calls_of_a_named_session(self, cli):
        named = ("calls", "--session", "apart", "--session", "went")
        payload = cli(*named, "--touches", "~/proj")
        assert {c["id"] for c in payload["calls"]} == {"claude:went"}
        assert "dropped claude:apart" in payload["warnings"][0]

    def test_it_joins_the_other_filters_and_comes_before_the_limit(self, cli):
        payload = cli("list", "--touches", "~/proj", "--exclude-cwd", "proj/src")
        assert [s["id"] for s in payload["sessions"]] == ["claude:went"]
        payload = cli("list", "--touches", "~/proj-old", "--limit", "1")
        assert [s["id"] for s in payload["sessions"]] == ["claude:apart"]

    def test_only_what_the_other_filters_left_is_read(self, cli):
        with patch.object(PathFilter, "split", return_value=([], [])) as split:
            cli("list", "--touches", "~/proj", "--exclude-cwd", "other")
        assert [s.id for s in split.call_args.args[0]] == ["inside"]


class TestNothingFound:
    def test_a_mistyped_name_is_easy_to_spot(self, cli):
        payload = cli("list", "--touches", "/Users/test/prroj")
        assert payload["sessions"] == []
        nothing, near = payload["warnings"]
        assert "of the 4 session(s)" in nothing
        assert "/Users/test/prroj" in nothing
        assert "nothing is there now" in nothing
        assert "did you mean '/Users/test/proj/src'?" in near

    def test_the_wrong_parent_is_too(self, cli):
        payload = cli("stats", "--touches", "/Users/test/projects/other")
        assert "did you mean '/Users/test/other'?" in payload["warnings"][1]

    def test_a_right_name_is_not_second_guessed(self, cli):
        payload = cli("list", "--touches", "~/proj", "--exclude-cwd", "o")
        assert not [w for w in payload["warnings"] if "--touches" in w]
        payload = cli("list", "--touches", "~/proj/src", "--exclude-cwd", "src")
        (removed, nothing) = payload["warnings"]
        assert "--exclude-cwd removed" in removed
        assert "--touches matched nothing: of the 3" in nothing

    def test_a_place_that_exists_is_not_called_gone(self, cli, tmp_path):
        payload = cli("list", "--touches", str(tmp_path))
        assert "nothing is there now" not in payload["warnings"][0]

    def test_unreadable_sessions_are_reported(self, cli, sessions):
        os.unlink(sessions[1].content_path)
        payload = cli("list", "--touches", "~/proj")
        assert [s["id"] for s in payload["sessions"]] == ["claude:inside"]
        assert "left out 1 session(s)" in payload["warnings"][0]
        assert "claude:went" in payload["warnings"][0]

    def test_ignored_sessions_are_counted(self, cli, monkeypatch, tmp_path):
        (tmp_path / "session-browser").mkdir()
        (tmp_path / "session-browser" / "ignore").write_text("/Users/test/\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        payload = cli("list", "--touches", "~/proj")
        assert payload["sessions"] == []
        assert "2 that would have are hidden" in payload["warnings"][-1]

    @pytest.mark.parametrize("path", ["", "  "])
    def test_an_empty_path_is_refused(self, cli, path):
        error = cli("list", "--touches", path, code=1)
        assert error["code"] == "invalid_filter"


def test_a_command_without_the_flag_does_not_load_it():
    code = (
        "import sys; from session_browser.cli import run_cli; "
        "run_cli(['stats']); sys.exit('session_browser.touches' in sys.modules)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True
    )
    assert done.returncode == 0, done.stderr
