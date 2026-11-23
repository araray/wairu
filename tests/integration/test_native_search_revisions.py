"""Exercise live search and a stale reopen through recorded Lite tool calling."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from threading import Lock

import pytest


def test_coding_loop_reopens_a_search_hit_at_the_same_live_revision(tmp_path, monkeypatch):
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

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.step = 0

        def result(self, messages, call, tool):
            declaration, reply = fixture.native_feedback(messages, call)
            assert declaration == ("call", tool) and reply[0] == "reply"
            return json.loads(reply[1])

        def answer(self, request):
            messages = request["messages"]
            if fixture.TITLE in json.dumps(messages) and not request.get("tools"):
                return "Revision search fixture"
            step = self.step
            self.step += 1
            match step:
                case 0:
                    return "search-old", "grep", {"pattern": "find-me", "include": "*.txt"}
                case 1:
                    hit, = self.result(messages, "search-old", "grep")["matches"]
                    assert hit["revision"] == expected(old) and hit["line"] == 2 and hit["column"] == 800
                    assert hit["content"].endswith("find-me old")
                    source.write_bytes(latest)
                    return "read-stale", "read_file_lines", hit["next_read"]
                case 2:
                    stale = json.dumps(self.result(messages, "read-stale", "read_file_lines"))
                    assert "File revision changed" in stale and "find-me new" not in stale
                    return "search-new", "grep", {"pattern": "find-me", "include": "*.txt"}
                case 3:
                    hit, = self.result(messages, "search-new", "grep")["matches"]
                    assert hit["revision"] == expected(latest) and hit["line"] == 1
                    return "read-current", "read_file_lines", hit["next_read"]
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
