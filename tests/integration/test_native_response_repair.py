"""Exercise the structured correction on the installed, pinned provider route."""

import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Event, Lock

import pytest

from benchmarks import replacement as fixture
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal


_CUT = """\
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def cut(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == "response.repair_requested":
        os._exit(74)

CodingReceipts.add = cut
main()
"""


@pytest.mark.parametrize("case", ["native-restart", "native-unknown", "native-invalid", "nonobject", "unsupported"])
def test_headless_schema_repair_pins_its_wire_format_and_still_validates(tmp_path, case):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "source.txt").write_text("ORIGINAL-EVIDENCE\n", encoding="utf-8")
    schema_path = workspace / "answer.schema.json"
    document = ({"type": "array", "items": {"type": "string"}} if case == "nonobject" else {
        "type": "object", "properties": {"finding": {"type": "string"}},
        "required": ["finding"], "additionalProperties": False,
    })
    schema_path.write_text(json.dumps(document), encoding="utf-8")
    intended = ["verified"] if case == "nonobject" else {"finding": "verified"}
    native = case.startswith("native-")
    wire_format = {"type": "json_schema", "json_schema": {
        "name": "wairu_response_repair", "strict": False, "schema": document,
    }} if native else None
    dispatched, release = Event(), Event()

    def hold_reply():
        dispatched.set()
        release.wait(30)

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            number = len(self.requests)
            if number == 1:
                assert body.get("tools") and "response_format" not in body
                return "read-proof", "read_file_lines", {"path": "source.txt"}
            [feedback] = [row for row in body["messages"] if row["role"] == "tool"]
            assert feedback["tool_call_id"] == "read-proof" and "ORIGINAL-EVIDENCE" in feedback["content"]
            if number == 2:
                assert "response_format" not in body
                return "INVALID DRAFT"
            assert number in (3, 4) and not body.get("tools")
            if number == 3 and case == "native-unknown":
                return hold_reply
            return json.dumps({"finding": 7} if case == "native-invalid" else intended)

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile = Path(flags[1])
        text = profile.read_text() + 'stream_tools=false\nheadless_native_response_repair=true\n'
        instance = "deepseek" if case == "unsupported" else "schema-peer"
        if case != "unsupported":
            text = text.replace('default_provider="deepseek"', f'default_provider="{instance}"')
            text = text.replace('[providers.deepseek]', f'[providers.{instance}]\ntype="vllm"\ntransport="httpx"')
        profile.write_text(text)
        common = [*flags[:2], "--engine", "lite", "--provider", instance, "--model", fixture.MODEL,
                  "--allowed-tools", "read_file_lines", "--output-format", "jsonl"]
        start = [*common, "--record-turn", "--response-schema", str(schema_path),
                 "-p", "Read the evidence and describe the finding."]
        entry = Path(sys.executable).with_name("wairu")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if case == "native-restart":
            cut = fixture.invoke(sys.executable, ["-B", "-c", _CUT, *start], env, workspace, 45)
            assert cut[:2] == (74, False), cut
            [stream] = journal.streams(str(workspace), "coding")
            assert len(script.requests) == 2
            schema_path.unlink()
            profile.write_text(text.replace("headless_native_response_repair=true", "headless_native_response_repair=false"))
            start = [*common, "--resume-turn", stream["id"]]
        elif case == "native-unknown":
            with subprocess.Popen([str(entry), *start], cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
                try:
                    assert dispatched.wait(30)
                finally:
                    process.kill()
                    process.communicate(timeout=10)
                    release.set()
            [stream] = journal.streams(str(workspace), "coding")
            start = [*common, "--resume-turn", stream["id"]]
            refused = fixture.invoke(entry, start, env, workspace, 40)
            assert refused[:2] == (1, False), refused
            assert json.loads(refused[2].splitlines()[-1])["state"] == "provider_outcome_unknown"
            assert len(script.requests) == 3
            pending = CodingReceipts(journal, str(workspace), stream["id"])
            pending.load()
            assert pending.provider_retry_eligible
            start.extend(("--retry-provider-at", str(pending.tail)))

        code, expired, stdout, stderr = fixture.invoke(entry, start, env, workspace, 45)
        assert (code, expired) == (4 if case == "native-invalid" else 0, False), (stdout, stderr)
        sends = 4 if case == "native-unknown" else 3
        assert len(script.requests) == sends and not script.failures
        assert script.requests[-1]["body"].get("response_format") == wire_format
        if case == "native-unknown":
            assert script.requests[-2]["body"] == script.requests[-1]["body"]
        assert b"INVALID DRAFT" not in stdout
        frames = [json.loads(line) for line in stdout.splitlines()]
        if case in ("native-invalid", "nonobject", "unsupported"):
            [repair_event] = [row for row in frames if row["type"] == "response.repair_requested"]
            assert repair_event.get("format") == ("json_schema" if native else None)
        final = frames[-1]
        result = final["result"]
        assert result["response_validation"]["repair_attempts"] == 1
        if case == "native-invalid":
            assert result["response_validation"]["reason"] == "schema_mismatch"
            assert "structured_response" not in result
        else:
            assert result["structured_response"] == intended
        saved = CodingReceipts(journal, str(workspace), result["turn_id"])
        saved.load()
        assert saved.response_repair.get("response_format") == wire_format
        replay = fixture.invoke(entry, [*common, "--resume-turn", saved.id], env, workspace, 35)
        assert replay[:2] == (code, False), replay
        assert json.loads(replay[2].splitlines()[-1])["result"] == result
        assert len(script.requests) == sends


def test_native_repair_stays_within_its_guarded_route_and_budget(tmp_path):
    from tests.integration.test_guarded_coding_recovery import guarded_coding

    instance, model = "schema-budget-peer", "qwen4"
    with guarded_coding(tmp_path, "vllm", model, structured=True, structured_cutoff=True,
                        settings="headless_native_response_repair=true\n") as harness:
        cards = tmp_path / "cards"
        cards.mkdir()
        (cards / "serving.json").write_text(json.dumps({
            "provider": instance, "model_id": model, "model_type": "chat",
            "context": {"max_input_tokens": 32768, "max_output_tokens": 2048},
            "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
        }), encoding="utf-8")
        config = harness.config.read_text().replace(
            "[wairu.protocol]", 'transport="httpx"\nfallback_context_length=32768\n[wairu.protocol]',
        ).replace('default_provider="vllm"', f'default_provider="{instance}"').replace(
            "[providers.vllm]", f"[providers.{instance}]",
        )
        harness.config.write_text(config + f"\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n")
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        schema = tmp_path / "answer.schema.json"
        document = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        schema.write_text(json.dumps(document), encoding="utf-8")
        code, expired, stdout, stderr = fixture.invoke(
            harness.exe[0], [*harness.exe[1:], "--provider", instance, "--model", model, "--budget", budget,
                             "--engine", "lite", "--allowed-tools", "edit_file", "--record-turn",
                             "--response-schema", str(schema), "--output-format", "json",
                             "-p", "Set the fixture answer to one."],
            harness.env, tmp_path, 70,
        )
        assert (code, expired) == (0, False), (stdout, stderr)
        result = json.loads(stdout)
        assert result["structured_response"] == {"ok": True}
        assert harness.source.read_text() == harness.updated
        assert len(harness.calls) == 3
        assert all("response_format" not in call for call in harness.calls[:2])
        assert harness.calls[-1]["response_format"] == {"type": "json_schema", "json_schema": {
            "name": "wairu_response_repair", "strict": False, "schema": document,
        }}
        spending = harness.cli("budget", "show", budget, "--attempts")
        assert len(spending["attempts"]) == 3 and spending["held"] == 0
        assert all(attempt["state"] == "settled" and attempt["owner"] == f"coding/{result['turn_id']}"
                   and attempt["quote"]["configured_instance"] == instance and attempt["quote"]["model"] == model
                   for attempt in spending["attempts"])
