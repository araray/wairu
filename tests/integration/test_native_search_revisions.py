"""Exercise live search and a stale reopen through recorded Lite tool calling."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from threading import Lock

import pytest


@pytest.mark.parametrize("view", [None, "lines", "grouped"], ids=["default", "lines", "grouped"])
def test_coding_loop_reopens_a_search_hit_at_the_same_live_revision(tmp_path, monkeypatch, view):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    import wairu

    root = tmp_path / "checkout"
    root.mkdir()
    source = root / "example.txt"
    source.write_bytes(b"on the index\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", source.name], cwd=root, check=True)
    old = ("line 1\r\n" + "é" * 800 + "find-me old\n").encode()
    latest = b"find-me new\n"
    source.write_bytes(old)

    def expected(data):
        return "sha256:" + hashlib.sha256(data).hexdigest()

    query = {"pattern": "find-me", "include": "*.txt", **({"view": view} if view else {})}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.step = 0

        def result(self, messages, call, tool):
            declaration, reply = fixture.native_feedback(messages, call)
            assert declaration == ("call", tool) and reply[0] == "reply"
            return json.loads(reply[1])

        def hit(self, messages, call):
            page = self.result(messages, call, "grep")
            if view == "lines":
                hit, = page["matches"]
                return hit, hit["next_read"]
            source_file, = page["files"]
            hit, = source_file["matches"]
            assert "file" not in hit and "revision" not in hit and "next_read" not in hit
            return {**hit, "revision": source_file["revision"]}, {
                **page["read_defaults"], "path": source_file["file"], "expected_revision": source_file["revision"],
                "offset": hit["line"], "column_offset": hit["content_offset"],
            }

        def answer(self, request):
            messages = request["messages"]
            if fixture.TITLE in json.dumps(messages) and not request.get("tools"):
                return "Revision search fixture"
            step = self.step
            self.step += 1
            match step:
                case 0:
                    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in request["tools"]}
                    assert schemas["grep"]["properties"]["view"]["enum"] == ["lines", "grouped"]
                    assert schemas["grep"]["properties"]["view"]["default"] == "grouped"
                    return "search-old", "grep", query
                case 1:
                    hit, read = self.hit(messages, "search-old")
                    assert hit["revision"] == expected(old) and hit["line"] == 2 and hit["column"] == 800
                    assert hit["content"].endswith("find-me old")
                    source.write_bytes(latest)
                    return "read-stale", "read_file_lines", read
                case 2:
                    stale = json.dumps(self.result(messages, "read-stale", "read_file_lines"))
                    assert "File revision changed" in stale and "find-me new" not in stale
                    return "search-new", "grep", query
                case 3:
                    hit, read = self.hit(messages, "search-new")
                    assert hit["revision"] == expected(latest) and hit["line"] == 1
                    return "read-current", "read_file_lines", read
                case 4:
                    result = self.result(messages, "read-current", "read_file_lines")
                    assert result["lines"] == ["1|find-me new"] and result["revision"] == expected(latest)
                    return "The new match was verified."
            raise AssertionError("Unexpected request after the final answer")

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        flags[flags.index("-p") + 1] = "Find the current line and verify it against the revision you searched."
        flags[flags.index("--allowed-tools") + 1] = "grep,read_file_lines"
        entry = Path(sys.executable).with_name("wairu")
        code, timeout, output, errors = fixture.invoke(entry, flags, env, root, 55)
        assert not timeout and code == 0, (output, errors, script.failures)
        assert json.loads(output)["response"] == "The new match was verified."
        assert script.step == 5 and not script.failures
    assert source.read_bytes() == latest
    git_index = subprocess.check_output(["git", "show", f":{source.name}"], cwd=root)
    assert git_index == b"on the index\n"


def test_recorded_avui_continues_both_searches_after_reopening(tmp_path, monkeypatch):
    for package in ("openai", "avui"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    root = tmp_path / "checkout"
    root.mkdir()
    for name in ("a.txt", "c.txt"):
        (root / name).write_text(f"marker in {name}\n")
    (root / ".gitignore").write_text("/generated/\n")
    (root / "generated").mkdir()
    (root / "generated/report.txt").write_text("marker in generated output\n")
    dependency = root / ".venv/dependency.txt"
    dependency.parent.mkdir()
    dependency.write_text("marker in an installed dependency\n")
    old_continuation = "Older Grimoire follow-up used only in model history."
    overlay = tmp_path / "grimoire"
    spell = overlay / "spells/wairu/turn/continuation_direct_answer.spell.md"
    spell.parent.mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: fixture-overlay\nversion: 1.0.0\nspell_paths: [spells/]\n")

    def write_continuation(text):
        spell.write_text("---\nid: wairu/turn/continuation_direct_answer\nname: fixture follow-up\nversion: 1.0.0\n"
                         f"---\n\n# USER\n{text}\n")

    write_continuation(old_continuation)

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.step = 0

        @staticmethod
        def result(messages, call, tool):
            declaration, reply = fixture.native_feedback(messages, call)
            assert declaration == ("call", tool) and reply[0] == "reply"
            return json.loads(reply[1])

        def answer(self, request):
            messages = request["messages"]
            if fixture.TITLE in json.dumps(messages) and not request.get("tools"):
                return "Paged file searches"
            schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in request.get("tools", [])}
            assert "cursor" in schemas["glob"]["properties"] and "cursor" in schemas["grep"]["properties"]
            assert schemas["grep"]["properties"]["include_ignored"]["default"] is True
            assert all(schemas[name]["properties"]["include_dependencies"]["default"] is False
                       for name in ("glob", "grep"))
            step = self.step
            self.step += 1
            match step:
                case 0:
                    return "glob-first", "glob", {"pattern": "*.txt", "max_results": 1, "include_ignored": False}
                case 1:
                    first = self.result(messages, "glob-first", "glob")
                    assert first["matches"] == [str(root / "a.txt")] and first["truncated"]
                    return "grep-first", "grep", {"pattern": "marker", "include": "*.txt", "max_results": 1,
                                                 "include_ignored": False}
                case 2:
                    first = self.result(messages, "grep-first", "grep")
                    assert first["files"][0]["file"] == str(root / "a.txt") and first["truncated"]
                    return "The first search pages are ready."
                case 3:
                    assert any(row["content"] == old_continuation for row in messages)
                    saved = self.result(messages, "glob-first", "glob")
                    assert saved["next_search"]["include_ignored"] is False
                    assert saved["next_search"]["include_dependencies"] is False
                    return "glob-next", "glob", {**saved["next_search"], "max_results": 2}
                case 4:
                    second = self.result(messages, "glob-next", "glob")
                    assert second["matches"] == [str(root / name) for name in ("b.txt", "c.txt")]
                    assert "next_search" not in second
                    saved = self.result(messages, "grep-first", "grep")
                    assert saved["next_search"]["include_ignored"] is False and saved["next_search"]["view"] == "grouped"
                    assert saved["next_search"]["include_dependencies"] is False
                    return "grep-next", "grep", {**saved["next_search"], "max_results": 2}
                case 5:
                    second = self.result(messages, "grep-next", "grep")
                    assert [group["file"] for group in second["files"]] == [str(root / name) for name in ("b.txt", "c.txt")]
                    assert "next_search" not in second
                    return "glob-wide", "glob", {"pattern": "*.txt", "max_results": 1, "include_dependencies": True}
                case 6:
                    wide = self.result(messages, "glob-wide", "glob")
                    assert wide["matches"] == [str(dependency)]
                    assert "include_dependencies" not in wide["next_search"]
                    return "glob-wide-next", "glob", wide["next_search"]
                case 7:
                    second = self.result(messages, "glob-wide-next", "glob")
                    assert second["matches"] == [str(root / "a.txt")]
                    return "Both searches are complete."
            raise AssertionError("Unexpected model request")

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as stream:
            stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
        entry = Path(sys.executable).with_name("wairu")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--record-turns",
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL, "--session", "paged-search"]
        with Peer(command, env, root, 65, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Find the first page from both search tools.\r")
            peer.terminal(b"The first search pages are ready.")
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        (root / "b.txt").write_text("marker added between pages\n")
        write_continuation("New Grimoire follow-up after reopening.")
        stored = tmp_path / "sessions/paged-search.json"
        before = stored.read_bytes()
        with Peer(command, env, root, 65, tmp_path / "reopened.log") as peer:
            peer.terminal(b"Enter sends")
            restored = (tmp_path / "reopened.log").read_bytes()
            assert b"Find the first page from both search tools." in restored and b"The first search pages are ready." in restored
            assert old_continuation.encode() not in restored
            assert stored.read_bytes() == before
            peer.send(b"Continue both searches from their saved pages.\r")
            peer.terminal(b"Both searches are complete.")
            peer.terminal(b"turn 2")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        history = subprocess.check_output(
            [*command[:3], "session", "show", "paged-search"], cwd=root, env=env, timeout=15,
        )
        assert json.loads(history)["settled_turns"] == 2
        assert script.step == 8 and not script.failures
