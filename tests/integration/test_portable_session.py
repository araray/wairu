"""Move a native tool exchange between two real Wairu profiles."""

import json
import os
import stat
import subprocess
import sys
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import pytest


@pytest.mark.parametrize("images", [False, True], ids=["text", "images"])
def test_imported_conversation_reopens_in_avui_with_local_guidance(tmp_path, monkeypatch, images):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    import llmcore
    from llmcore.api import LLMCore

    import wairu
    from tests.integration.test_interactive_coding import QUEUED_IMAGE
    from wairu.sessions.portable import IMAGE_SCHEMA, _checksum

    if not getattr(LLMCore, "supports_portable_session_imports", False):
        pytest.skip("requires llmcore with reserved archive destinations")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    source_guidance = "Synthetic guidance for source checkout only."
    destination_guidance = "Synthetic guidance for destination checkout only."
    evidence = "A focused archive fixture with a durable result."
    wire_id = "transfer-read"
    provider, model = ("openai", "gpt-4o-mini") if images else ("deepseek", fixture.MODEL)
    gif = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
    expected_urls = [f"data:image/png;base64,{QUEUED_IMAGE}", f"data:image/gif;base64,{gif}"] if images else []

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
            urls = [part["image_url"]["url"] for message in messages
                    if isinstance(message["content"], list)
                    for part in message["content"] if part["type"] == "image_url"]
            assert urls == expected_urls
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
            if images:
                config = root / "wairu.toml"
                config.write_text(config.read_text().replace('default_provider="deepseek"', 'default_provider="openai"')
                                  .replace("[providers.deepseek]", '[providers.openai]\nresponses_api="never"')
                                  .replace(f'default_model="{fixture.MODEL}"', f'default_model="{model}"')
                                  .replace('thinking="disabled"\n', ""))
            checkout = root / "checkout"
            checkout.mkdir()
            (checkout / "WAIRU.md").write_text(guidance)
            return [entry, "--config", str(root / "wairu.toml")], env, checkout

        def terminal(profile, session, log):
            command, env, checkout = profile
            args = ["run", "--session", session, "--engine", "lite", "--record-turns", "--tui-backend", "avui",
                    "--provider", provider, "--model", model]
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
            if images:
                for name, data in (("fixture.png", QUEUED_IMAGE), ("fixture.gif", gif)):
                    (source[2] / name).write_bytes(b64decode(data))
                    peer.send(f"/image {name}\r".encode())
                    peer.terminal(b"Image staged")
            peer.send(b"Prepare a portable session.\r")
            peer.terminal(b"The source answer is settled.")
            peer.terminal(b"turn 1")
            export = f'/session export --include-images "{archive}"' if images else f"/session export {archive}"
            peer.send(f"{export}\r".encode())
            peer.terminal(b"messages to the private archive.")
            peer.send(f'/session export --redacted --redact-file "{rules}" "{redacted}"\r'.encode())
            peer.terminal(b"messages to the redacted archive.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert stat.S_IMODE(archive.stat().st_mode) == 0o600
        data = archive.read_text()
        assert source_guidance not in data and fixture.KEY not in data
        summary = cli(destination, "inspect", archive)
        assert summary["messages"] == (6 if images else 5) and summary["tool_results"] == 1
        export_options = ["--include-images"] if images else []
        assert cli(source, "export", "original", alternate, *export_options) == summary
        assert cli(source, "export", "original", alternate, *export_options, succeeds=False)
        assert alternate.read_bytes() == archive.read_bytes()
        if images:
            assert summary["schema"] == IMAGE_SCHEMA and summary["inline_images"] == 2 and QUEUED_IMAGE in data and gif in data
            omitted = tmp_path / "text-default.json"
            cli(source, "export", "original", omitted)
            assert QUEUED_IMAGE not in omitted.read_text()
        shared = cli(destination, "inspect", redacted)
        assert shared["schema"] == "wairu.session.archive.redacted.v1"
        assert shared["messages"] == 2 and shared["tool_results"] == 0 and "source" not in shared
        shared_text = redacted.read_text()
        assert "Prepare a [REDACTED]." in shared_text and "The source answer is settled." in shared_text
        assert all(term not in shared_text for term in (evidence, wire_id, source_guidance, "evidence.txt", QUEUED_IMAGE, gif))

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
        if images:
            envelope = json.loads(data)
            attachment = next(row for row in envelope["chat"]["messages"] if "metadata" in row)
            attachment["metadata"]["content_parts"] = [{"type": "text", "text": "Altered attachment routing"}]
            envelope.pop("sha256")
            envelope["sha256"] = _checksum(envelope)
            forged.write_text(json.dumps(envelope))
            assert "unsupported fields" in cli(destination, "import", forged, succeeds=False)
        assert not (tmp_path / "destination" / "sessions").exists()

        with ThreadPoolExecutor(max_workers=2) as workers:
            imports = list(workers.map(lambda _: cli(destination, "import", archive), range(2)))
        assert {item["reused"] for item in imports} == {True, False}
        ident = imports[0]["session_id"]
        assert imports[1]["session_id"] == ident and ident != "original"

        [listed] = cli(destination, "list")["sessions"]
        assert listed["session_id"] == ident and listed["state"] == "imported" and listed["resume_turn_id"] is None
        [matched] = cli(destination, "search", "Prepare a portable session", "--role", "user")["sessions"]
        assert matched["session_id"] == ident and matched["excerpt"] == "Prepare a portable session."
        details = cli(destination, "show", ident)
        assert details["archive"] == summary and details["turns"] == []
        assert [row["content"] for row in details["archive_history"]] == [
            "Prepare a portable session.", "The source answer is settled.",
        ]
        assert all(term not in json.dumps(details) for term in (evidence, QUEUED_IMAGE, gif))
        assert cli(source, "search", "Prepare a portable session", "--role", "user")["sessions"][0]["session_id"] == "original"
        before = len(script.requests)
        with terminal(destination, "browser", "destination.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/resume {ident}\r".encode())
            peer.terminal(b"Open the import as its own conversation")
            peer.send(b"/sessions Prepare a portable session\r")
            peer.terminal(b"Prepare a portable session.")
            peer.send(b"\x1b[C")
            peer.terminal(b"Imported archive")
            peer.terminal(b"The source answer is settled.")
            peer.terminal(b"Esc sessions")
            peer.send(b"\r")
            peer.terminal(b"The source answer is settled.")
            peer.terminal(b"Enter sends")
            assert len(script.requests) == before
            peer.send(b"Continue the imported conversation.\r")
            result = peer.terminal(b"The imported conversation continues.", b"Agent error:")
            assert result != b"Agent error:", script.failures
            peer.terminal(b"turn 2")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        repeated = cli(destination, "import", archive)
        assert repeated["reused"] and repeated["session_id"] == ident
        assert cli(destination, "show", ident)["settled_turns"] == 1
        if images:
            session = tmp_path / "destination" / "sessions" / f"{ident}.json"
            stored = json.loads(session.read_text())
            attachments = next(row["metadata"]["inline_images"] for row in stored["messages"]
                               if row.get("metadata", {}).get("inline_images"))
            attachments.reverse()
            session.write_text(json.dumps(stored))
            assert "no longer matches the imported history" in cli(destination, "import", archive, succeeds=False)
            command, env, checkout = destination
            before = len(script.requests)
            refused = subprocess.run([*command, "run", "--resume", ident, "--no-tui"], input="/quit\n",
                                     env=env, cwd=checkout, capture_output=True, text=True, timeout=25)
            assert refused.returncode != 0
            assert "no longer matches the imported history" in refused.stdout + refused.stderr
            assert len(script.requests) == before
        text_only = cli(destination, "import", redacted)
        assert text_only["session_id"] != ident and text_only["tool_results"] == 0
        assert cli(destination, "import", redacted)["session_id"] == text_only["session_id"]
    assert not script.failures


def test_repeat_import_publishes_history_after_interruption_between_store_and_catalog(tmp_path, monkeypatch):
    import llmcore

    import wairu
    from wairu.sessions.portable import SCHEMA, _checksum

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    env, _ = fixture.configure("wairu", tmp_path, "http://127.0.0.1:1")
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
        str(Path(package.__file__).resolve().parents[1]) for package in (wairu, llmcore)
    ))
    stamp = "2026-01-01T00:00:00Z"
    payload = {"schema": SCHEMA, "source": {"session": "source", "workspace_sha256": "a" * 64},
               "chat": {"llmcore_export_version": "1.0", "messages": [
                   {"role": "user", "content": "Inspect the imported boundary.", "timestamp": stamp},
                   {"role": "assistant", "content": "Earlier answer.", "timestamp": stamp},
               ]}}
    payload["sha256"] = _checksum(payload)
    archive = tmp_path / "archive.json"
    archive.write_text(json.dumps(payload))
    entry = str(Path(sys.executable).with_name("wairu"))
    flags = ["--config", str(tmp_path / "wairu.toml"), "session"]
    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions.portable import ARCHIVE_IMPORTED
record = JournalWriter.record
async def cut(self, command, kind, body, **options):
    if kind == ARCHIVE_IMPORTED:
        os._exit(79)
    return await record(self, command, kind, body, **options)
JournalWriter.record = cut
main()
"""

    def invoke(args):
        return subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=25)

    assert invoke([sys.executable, "-B", "-c", cut, *flags, "import", str(archive)]).returncode == 79
    [stored] = (tmp_path / "sessions").glob("*.json")
    assert json.loads(invoke([entry, *flags, "list"]).stdout)["sessions"] == []
    result = invoke([entry, *flags, "import", str(archive)])
    assert result.returncode == 0, result.stderr
    recovered = json.loads(result.stdout)
    assert recovered["session_id"] == stored.stem and recovered["reused"] is True
    assert list((tmp_path / "sessions").glob("*.json")) == [stored]
    [listed] = json.loads(invoke([entry, *flags, "list"]).stdout)["sessions"]
    assert listed["session_id"] == stored.stem and listed["state"] == "imported"
