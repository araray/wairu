"""Continue a foreign session through Wairu's recorded Lite entry points."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from zipfile import ZipFile

import pytest


def text(value):
    return {"type": "text", "text": value}


def wire(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def kimi_source(root):
    source = root / "kimi source"
    main = source / "agents" / "main"
    main.mkdir(parents=True)
    (source / "state.json").write_text(json.dumps({"id": "source-kimi", "title": "Original migration title"}))
    rows = [{"type": "metadata", "protocol_version": "1.5"}]
    for turn in range(2):
        def event(kind, **data):
            rows.append({"type": kind, "agentId": "main", "time": 1790000000000 + len(rows), **data})

        def step(kind, uuid, *, turn_id=turn, **data):
            event("context.append_loop_event", event={"type": kind, "turnId": str(turn_id), "uuid": uuid, **data})

        event("turn.prompt", turnId=turn, origin={"kind": "user"}, input=[
            text("Check the migratory birds." if turn == 0 else "Unsettled source prompt."),
        ])
        event("context.append_message", message={"role": "user", "content": [text("Private source guidance.")]})
        step("step.begin", "tool-step")
        step("content.part", "progress", stepUuid="tool-step", part=text("Unverified source effect."))
        step("step.end", "tool-step", finishReason="tool_calls")
        step("step.begin", "last-step")
        step("content.part", "reasoning", stepUuid="last-step", part={"type": "think", "think": "Hidden source thought."})
        step("content.part", "answer", stepUuid="last-step", part=text("The migration evidence is stable."))
        step("step.end", "last-step", finishReason="end_turn")
        if turn == 0:
            event("turn.ended", turnId=turn, reason="completed")
    (main / "wire.jsonl").write_text(wire(rows) + "{torn")
    return source


def deepseek_source(root):
    source = root / "deepseek export.zip"
    rows = [{"type": "session", "version": 4, "id": "source-deepseek",
             "createdAt": 1790000000000, "isSeeded": False, "delegationDepth": 0}]

    def event(kind, data, *, append=False):
        rows.append({"type": kind, "seq": len(rows) - 1, "time": 1790000000000 + len(rows), "data": data,
                     **({"surfaceOp": "append"} if append else {})})

    event("session/title", {"title": "Original migration title"})
    for turn in range(2):
        event("turn/start", {"turn": turn})
        event("user/message", {"source": {"kind": "runtime-context"}, "content": [text("Private source guidance.")]},
              append=True)
        event("user/message", {"source": {"kind": "user"}, "content": [
            text("Check the migratory birds." if turn == 0 else "Unsettled source prompt."),
        ]}, append=True)
        for parts in [[text("Unverified source effect."), {"type": "tool-call"}],
                      [{"type": "reasoning", "text": "Hidden source thought."}, text("The migration evidence is stable.")]]:
            event("assistant/message", {"turn": turn, "message": {
                "role": "assistant", "source": {"kind": "model"}, "content": parts,
            }}, append=True)
        if turn == 0:
            event("turn/end", {"turn": turn, "reason": {"kind": "completed"}})
    with ZipFile(source, "w") as archive:
        archive.writestr("session.v4.jsonl", wire(rows))
        archive.writestr("subagent/session.v4.jsonl", "Private worker message.")
        archive.writestr("../unexpected", "Unexpected archive entry.")
    return source


@pytest.mark.parametrize(("source_type", "make_source", "label"), [
    ("deepseek", deepseek_source, "DeepSeek Harness"), ("kimi", kimi_source, "Kimi Code"),
])
def test_imported_history_is_searchable_and_continues_in_avui(tmp_path, monkeypatch, source_type, make_source, label):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from llmcore.api import LLMCore
    from replacement_interactive import Peer

    import wairu
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.session_history import show_session

    if not getattr(LLMCore, "supports_portable_session_imports", False):
        pytest.skip("requires reserved llmcore session imports")
    source = make_source(tmp_path)
    source_file = source if source.is_file() else source / "agents" / "main" / "wire.jsonl"
    original = source_file.read_bytes()
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "WAIRU.md").write_text("Use the local migration instructions.\n")

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, request):
            history = json.dumps(request["messages"])
            if fixture.TITLE in history and not request.get("tools"):
                return "Imported conversation fixture"
            assert "Use the local migration instructions." in history
            assert "Check the migratory birds." in history and "The migration evidence is stable." in history
            for discarded in ("Private source guidance.", "Unsettled source prompt.", "Unverified source effect.",
                              "Hidden source thought.", "Private worker message."):
                assert discarded not in history
            return "Continued from the imported history."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = tmp_path / "wairu.toml"
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(config)]

        def cli(*args):
            result = subprocess.run([*command, "session", *args], env=env, cwd=workspace,
                                    capture_output=True, text=True, timeout=25)
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        preview = cli("inspect", "--from", source_type, str(source))
        assert preview["source_harness"] == label and preview["messages"] == 2
        assert preview["unsettled_messages_omitted"] == 1
        profile = config.read_text()
        if getattr(LLMCore, "supports_optional_default_provider", False):
            config.write_text(profile.replace(f'api_key="{fixture.KEY}"\n', "", 1))
        try:
            imported = cli("import", "--from", source_type, str(source))
            ident = imported["session_id"]
            assert imported == {"session_id": ident, "reused": False, **preview}
            assert cli("import", "--from", source_type, str(source)) == {**imported, "reused": True}
        finally:
            config.write_text(profile)
        [hit] = cli("search", "migratory birds", "--role", "user")["sessions"]
        assert hit["session_id"] == ident and hit["title"] == "Original migration title"
        before = cli("show", ident)
        assert before["legacy"]["source_harness"] == label and before["turns"] == []
        assert not script.requests

        flags = ["run", "--engine", "lite", "--record-turns", "--tui-backend", "avui"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        with Peer([*command, *flags], env, workspace, 60, tmp_path / "foreign-terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f'/import-sessions {source_type} "{source}"\r'.encode())
            peer.terminal(f"Found {label} history".encode())
            peer.send(f"/resume {ident}\r".encode())
            peer.terminal(b"The migration evidence is stable.")
            peer.send(b"Continue using the imported evidence.\r")
            peer.terminal(b"Continued from the imported history.")
            deadline = monotonic() + 10
            while not (after := show_session(journal, str(workspace), ident))["turns"]:
                assert monotonic() < deadline, f"Continuation was not recorded (state={after['state']})"
                sleep(0.05)
            assert after["turns"][-1]["response"] == "Continued from the imported history."
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

    assert not script.failures and source_file.read_bytes() == original
    assert not (tmp_path / "unexpected").exists()
