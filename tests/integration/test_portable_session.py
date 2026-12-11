"""Move a native tool exchange between two real Wairu profiles."""

import json
import os
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import pytest


def test_imported_conversation_reopens_in_avui_with_local_guidance(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    import llmcore
    import wairu
    from llmcore.api import LLMCore

    from wairu.sessions.portable import _checksum

    if not getattr(LLMCore, "supports_portable_session_imports", False):
        pytest.skip("requires llmcore with reserved archive destinations")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    source_guidance = "Synthetic guidance for source checkout only."
    destination_guidance = "Synthetic guidance for destination checkout only."
    evidence = "A focused archive fixture with a durable result."
    wire_id = "transfer-read"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, request):
            messages = request["messages"]
            history = json.dumps(messages)
            if fixture.TITLE in history and not request.get("tools"):
                return "Portable session fixture"
            reply = fixture.native_feedback(messages, wire_id)
            if "Continue the imported conversation." in history:
                if destination_guidance not in history or source_guidance in history:
                    raise ValueError("Wrong workspace instructions in the destination request")
                if "The source answer is settled." not in history or len(reply) != 2:
                    raise ValueError("The destination request lost the imported transcript")
                if reply[0] != ("call", "read_file_lines") or evidence not in reply[1][1]:
                    raise ValueError("The destination request lost the native read result")
                return "The imported conversation continues."
            assert source_guidance in history and "Prepare a portable session." in history
            if reply:
                assert reply[0] == ("call", "read_file_lines") and evidence in reply[1][1]
                return "The source answer is settled."
            return wire_id, "read_file_lines", {"path": "evidence.txt", "offset": 1, "limit": 1}

    script = Script()
    entry = str(Path(sys.executable).with_name("wairu"))
    archive, alternate = tmp_path / "conversation with spaces.json", tmp_path / "second.json"
    redacted, rules = tmp_path / "shared conversation.json", tmp_path / "omit terms.txt"
    rules.write_text("portable session\n", encoding="utf-8")
    with fixture.serve(script) as endpoint:
        def profile(name, guidance):
            root = tmp_path / name
            root.mkdir()
            env, _ = fixture.configure("wairu", root, endpoint)
            env.update(TERM="xterm-256color", PYTHONPATH=os.pathsep.join(dict.fromkeys(
                str(Path(package.__file__).resolve().parents[1]) for package in (wairu, llmcore)
            )))
            checkout = root / "checkout"
            checkout.mkdir()
            (checkout / "WAIRU.md").write_text(guidance)
            return [entry, "--config", str(root / "wairu.toml")], env, checkout

        def terminal(profile, session, log):
            command, env, checkout = profile
            args = ["run", "--session", session, "--engine", "lite", "--record-turns", "--tui-backend", "avui",
                    "--provider", "deepseek", "--model", fixture.MODEL]
            return Peer([*command, *args], env, checkout, 60, tmp_path / log)

        def cli(profile, *args, succeeds=True):
            command, env, checkout = profile
            output = subprocess.run([*command, "session", *map(str, args)], env=env, cwd=checkout,
                                    capture_output=True, text=True, timeout=20)
            if succeeds:
                assert output.returncode == 0, output.stderr
                return json.loads(output.stdout)
            assert output.returncode != 0
            return output.stderr

        source = profile("source", source_guidance)
        destination = profile("destination", destination_guidance)
        (source[2] / "evidence.txt").write_text(evidence + "\n")
        with terminal(source, "original", "source.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Prepare a portable session.\r")
            peer.terminal(b"The source answer is settled.")
            peer.terminal(b"turn 1")
            peer.send(f"/session export {archive}\r".encode())
            peer.terminal(b"messages to the private archive.")
            peer.send(f'/session export --redacted --redact-file "{rules}" "{redacted}"\r'.encode())
            peer.terminal(b"messages to the redacted archive.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert stat.S_IMODE(archive.stat().st_mode) == 0o600
        data = archive.read_text()
        assert source_guidance not in data and fixture.KEY not in data
        summary = cli(destination, "inspect", archive)
        assert summary["messages"] == 5 and summary["tool_results"] == 1
        assert cli(source, "export", "original", alternate) == summary
        assert cli(source, "export", "original", alternate, succeeds=False)
        assert alternate.read_bytes() == archive.read_bytes()
        shared = cli(destination, "inspect", redacted)
        assert shared["schema"] == "wairu.session.archive.redacted.v1"
        assert shared["messages"] == 2 and shared["tool_results"] == 0 and "source" not in shared
        shared_text = redacted.read_text()
        assert "Prepare a [REDACTED]." in shared_text and "The source answer is settled." in shared_text
        assert all(term not in shared_text for term in (evidence, wire_id, source_guidance, "evidence.txt"))

        forged = tmp_path / "forged.json"
        forged.write_text(data.replace(evidence, "A changed result."))
        assert "checksum mismatch" in cli(destination, "import", forged, succeeds=False)
        envelope = json.loads(data)
        envelope["chat"]["messages"][0]["role"] = "system"
        envelope.pop("sha256")
        envelope["sha256"] = _checksum(envelope)
        forged.write_text(json.dumps(envelope))
        assert "Unsupported message role" in cli(destination, "import", forged, succeeds=False)
        envelope = json.loads(data)
        envelope["chat"]["messages"] = [row for row in envelope["chat"]["messages"] if row["role"] != "tool"]
        envelope.pop("sha256")
        envelope["sha256"] = _checksum(envelope)
        forged.write_text(json.dumps(envelope))
        assert "incomplete native tool exchange" in cli(destination, "import", forged, succeeds=False)
        assert not (tmp_path / "destination" / "sessions").exists()

        with ThreadPoolExecutor(max_workers=2) as workers:
            imports = list(workers.map(lambda _: cli(destination, "import", archive), range(2)))
        assert {item["reused"] for item in imports} == {True, False}
        ident = imports[0]["session_id"]
        assert imports[1]["session_id"] == ident and ident != "original"
        with terminal(destination, ident, "destination.log") as peer:
            peer.terminal(b"The source answer is settled.")
            peer.terminal(b"Enter sends")
            peer.send(b"Continue the imported conversation.\r")
            result = peer.terminal(b"The imported conversation continues.", b"Agent error:")
            assert result != b"Agent error:", script.failures
            peer.terminal(b"turn 2")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        repeated = cli(destination, "import", archive)
        assert repeated["reused"] and repeated["session_id"] == ident
        text_only = cli(destination, "import", redacted)
        assert text_only["session_id"] != ident and text_only["tool_results"] == 0
        assert cli(destination, "import", redacted)["session_id"] == text_only["session_id"]
    assert not script.failures
