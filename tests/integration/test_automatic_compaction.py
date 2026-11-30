"""Qualify recorded prompt pressure, automatic sealing, and restart."""

import asyncio
import inspect
import json
import multiprocessing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from tests.integration.test_handoff_summary import _closed_turn, _command, conversation, sdk_routes
from wairu.sessions.coding_handoff import CATEGORY, KIND, REVIEW_CATEGORY, SUMMARY_FINISHED
from wairu.sessions.handoff_summary import QUERY

routes = sdk_routes


def prepare(routes, monkeypatch, settings, *, recovery=False, historical_image=False):
    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager
    from llmcore.providers.kimi_provider import KimiProvider

    from wairu.repl import session
    from wairu.sessions.coding_handoff import supports_handoff

    if not supports_handoff(LLMCore) or "request_guidance" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore verified handoffs and request guidance")
    path, calls = routes
    root = path.parent
    with path.open("a") as stream:
        stream.write('\n[wairu.compaction]\nkeep_recent=2\n' + settings + '\n')
        stream.write('\n[wairu.project]\nscoped_instructions=true\n')
    (root / ".git").mkdir()
    (root / "AGENTS.md").write_text("Keep the current workspace scope.")
    (root / "example.py").write_text("value = 42\n")
    (root / "sessions").mkdir()
    transcript = conversation()
    if historical_image:
        transcript.messages[1].metadata["inline_images"] = [{"data": "aW1hZ2U=", "media_type": "image/png"}]
    (root / "sessions/owner.json").write_text(transcript.model_dump_json())
    previous = _closed_turn(root, transcript.messages, provider="kimi", model="kimi-fixture", recovery=recovery)
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))

    class Prompts:
        def __init__(self, **kwargs):
            self.prompts = iter(("Please request a file.", "Confirm the evidence again.", "/quit"))

        async def prompt_async(self, label):
            return next(self.prompts)

    monkeypatch.setattr(session, "PromptSession", Prompts)
    capture = root / "captures"
    capture.mkdir()
    args = [
        "--config", str(path), "run", "--engine", "lite", "--no-tui", "--trace-dir", str(capture),
        "--trace-context",
    ]
    start = [*args, "--record-turns", "--session", "owner", "--provider", "kimi", "--model", "kimi-fixture"]
    return args, start, calls, previous, transcript, capture


async def model_reply(payload, message):
    if payload["messages"][-1]["content"].endswith(QUERY):
        assert payload["model"] == "deepseek-fixture" and not payload.get("tools")
        assert "Please request a file." not in payload["messages"][-1]["content"]
        message["content"] = json.dumps({"entries": [{
            "kind": "verification", "text": "The saved verifier reported completion.",
            "citations": [{"source": "result", "quote": "VERIFIED RESULT"}],
        }]})
    return message


def run(args):
    from wairu.cli.main import app

    response = CliRunner().invoke(app, args)
    assert response.exit_code == 0, (response.output, response.exception)
    return response.output


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("mode", ["literal", "model"])
def test_pressure_seals_a_cut_before_native_tool_loop_then_measures_the_shorter_history(routes, monkeypatch, mode):
    from wairu.repl import session

    _, start, calls, previous, initial, capture = prepare(
        routes, monkeypatch, f'auto="{mode}"\nsummary_route="deepseek:deepseek-fixture"',
    )
    saved = routes[0].parent / "sessions/owner.json"
    before = saved.read_bytes()

    class Prompts:
        def __init__(self, **kwargs):
            self.prompts = iter(("/context --track Please request a file.", "Please request a file.",
                                 "/context Confirm the evidence again.", "Confirm the evidence again.", "/quit"))

        async def prompt_async(self, label):
            prompt = next(self.prompts)
            if prompt == "Please request a file.":
                assert saved.read_bytes() == before
                assert not calls
                assert not previous.journal.streams(previous.workspace, CATEGORY)
                assert not list(capture.iterdir())
            return prompt

    monkeypatch.setattr(session, "PromptSession", Prompts)
    calls.scripted_reply = model_reply
    output = run(start)
    assert "Checked." in output
    assert "Draft tracked for the next matching prompt" in output
    assert ("literal handoff would fit" if mode == "literal" else "model summary at send time") in output
    assert "below watermark" in output
    offset = int(mode == "model")
    assert [payload["model"] for _, payload in calls] == ["deepseek-fixture"] * offset + ["kimi-fixture"] * 3

    rows = _command(["turn", "list"])
    latest, compacted = [_command(["turn", "show", row["id"]]) for row in rows[:2]]
    pressure = compacted["context_pressure"]
    assert pressure["outcome"] == "compacted"
    assert pressure["before_tokens"] > pressure["watermark_tokens"] > pressure["after_tokens"]
    assert pressure["budget"]["tool_schema_tokens"] > 0
    assert f"Pressure {pressure['before_tokens']:,} tokens" in output
    assert f"watermark {pressure['watermark_tokens']:,}" in output
    if mode == "literal":
        assert f"{pressure['after_tokens']:,} estimated tokens after" in " ".join(output.split())
    assert latest["history_handoff"] == compacted["history_handoff"] == pressure["handoff"]
    assert latest["context_pressure"]["outcome"] == "below_watermark"
    stream, = previous.journal.streams(previous.workspace, CATEGORY)
    [record] = previous.journal.events(previous.workspace, CATEGORY, stream["id"])
    body = record["body"]
    assert body["source_turn"] == previous.id and body["automatic"]["turn"] == rows[1]["id"]
    if mode == "model":
        assert body["summary"]["request"]["automatic"] is True
        assert body["text"].startswith("Automatic handoff from settled conversation history.")
    assert all(any(m["content"] == body["text"] for m in req["messages"]) for _, req in calls[offset:])
    assert "value = 42" in calls[offset + 1][1]["messages"][-2]["content"]
    assert "Keep the current workspace scope." in calls[offset][1]["messages"][-1]["content"]
    assert body["source_ids"] == [msg.id for msg in initial.messages[1:-2]]
    for path in capture.glob("*.jsonl"):
        trace = _command(["trace", "show", str(path)])
        if trace["turn_id"] == rows[1]["id"]:
            assert trace["pressure_bindings"] == [
                {"attempt": i, "journal_seq": pressure["sequence"]} for i in (1, 2)
            ]
            progression = _command(["trace", "context", str(path)])
            first = progression["attempts"][0]
            assert progression["draft_context_tracked"]
            comparison = first["draft_context"]
            assert comparison["status"] == "compared"
            assert comparison["source_count_delta"]["compacted_history"] == 1
            assert comparison["source_count_delta"]["history"] < 0
            assert comparison["estimate_delta"]["final_token_count"] < 0
            assert all("draft_context" not in row for row in progression["attempts"][1:])
            assert first["pressure_sequence"] == pressure["sequence"]
            handoff = first["input"]["history_handoff"]
            assert handoff["end"] - handoff["start"] == len(body["source_ids"])
            text = run(["trace", "context", str(path), "--tree"])
            assert f"Launch pressure decision · turn sequence {pressure['sequence']}" in text
            assert f"Observed history handoff · {len(body['source_ids'])} saved messages replaced" in text
            assert "Tracked draft → adapter input" in text
            exported = path.with_suffix(".share")
            run(["trace", "export", str(path), "--output", str(exported)])
            shared = exported.read_text()
            assert "pressure_sequence" not in shared and body["text"] not in shared
            assert "draft_context" not in shared
        else:
            assert "draft_context_tracked" not in trace


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize(("mode", "condition"), [
    ("manual", "intact"), ("manual", "unlisted"), ("manual", "legacy"),
    ("automatic", "intact"), ("automatic", "tampered"), ("automatic", "missing"),
])
def test_read_output_from_the_admitted_handoff_only(routes, monkeypatch, mode, condition):
    from wairu.sessions import coding_handoff
    from wairu.sessions.coding_receipts import CodingReceipts, RecordedOutputReader

    config, _ = routes
    _, start, calls, previous, initial, capture = prepare(
        routes, monkeypatch, 'auto="literal"' if mode == "automatic" else "auto=false", recovery=True,
    )
    sequence, artifact = next(previous.output_receipts())
    expected_id = artifact["artifact_id"]
    requested = expected_id
    if condition == "unlisted":
        other = _closed_turn(config.parent, initial.messages, parent="other", recovery=True)
        requested = next(other.output_receipts())[1]["artifact_id"]
    if condition == "legacy":
        capture_footer = coding_handoff.capture_footer

        def old_footer(turn):
            return {key: value for key, value in capture_footer(turn).items() if key != "output_access"}

        monkeypatch.setattr(coding_handoff, "capture_footer", old_footer)
    if mode == "manual":
        command = ["--config", str(config), "turn", "handoff", previous.id, "--session", "owner", "--keep-recent", "2"]
        reviewed = _command(command)
        _command([*command, "--commit", reviewed["proposal"]])
    assert not calls
    expected_error = {
        "legacy": "not linked to this turn or its admitted handoff",
        "unlisted": "not linked to this turn or its admitted handoff",
        "tampered": "Tool output bytes differ from their receipt",
        "missing": "Stored tool output is unavailable",
    }.get(condition)
    observed = []

    async def reply(payload, default):
        messages = payload["messages"]
        if messages[-1]["content"].endswith("Please request a file."):
            wire = json.dumps(messages)
            assert expected_id in wire and "private calibration" not in wire
            if condition == "unlisted":
                assert requested not in wire
            reader = next(tool["function"] for tool in payload["tools"] if tool["function"]["name"] == "read_tool_output")
            assert "this turn or its handoff" in reader["description"]
            blob = previous.output_directory / f"{expected_id}.bin"
            if condition == "tampered":
                blob.write_bytes(b"!" * artifact["retained_bytes"])
            elif condition == "missing":
                blob.unlink()
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "previous-output", "type": "function", "function": {"name": "read_tool_output",
                    "arguments": json.dumps({"artifact_id": requested, "offset": 8, "limit": 11})},
            }]}
        latest = messages[-2] if len(messages) > 1 else {}
        if latest.get("tool_call_id") == "previous-output" and latest["content"] not in observed:
            observed.append(latest["content"])
        return default

    calls.scripted_reply = reply
    assert "Checked." in run(start)
    [content] = observed
    if expected_error:
        if condition == "missing":
            assert content == "Error: [unavailable] Stored tool output is unavailable"
        else:
            assert content == "Error: [execution_failed] Tool read_tool_output failed while executing."
        _, current, *_ = _command(["turn", "list"])
        receipt = CodingReceipts(previous.journal, previous.workspace, current["id"], parent=previous.parent)
        receipt.load()
        with pytest.raises(ValueError, match=expected_error):
            asyncio.run(RecordedOutputReader(receipt, lambda: True).read(requested, offset=8, limit=11))
    else:
        page = json.loads(content)
        assert page["source_turn"] == previous.id and page["source_sequence"] == sequence
        assert page["data"] == "calibration" and (page["start"], page["end"], page["next_offset"]) == (8, 19, 19)
    for private in [*capture.glob("*.jsonl")]:
        share = private.with_suffix(".share")
        _command(["trace", "export", str(private), "--output", str(share)])
        assert expected_id not in share.read_text() and "private calibration" not in share.read_text()


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_a_second_cut_must_reduce_the_current_projection(routes, monkeypatch):
    from llmcore.models import Message

    _, start, calls, previous, initial, _ = prepare(
        routes, monkeypatch, 'auto="literal"\nsummary_route="deepseek:deepseek-fixture"\nthreshold=0.01',
    )
    calls.scripted_reply = model_reply
    path = routes[0]
    review = ["--config", str(path), "turn", "handoff", previous.id, "--session", "owner", "--keep-recent", "2"]
    first = _command([*review, "--summarize"])
    _command([*review, "--commit", first["proposal"]])
    assert first["summary"]["projection"] == "model"
    initial.messages.extend([
        Message(id="more", role="user", content="One more question."),
        Message(id="settled", role="assistant", content="Settled."),
    ])
    (path.parent / "sessions/owner.json").write_text(initial.model_dump_json())
    _closed_turn(path.parent, initial.messages, provider="kimi", model="kimi-fixture")
    calls.clear()
    assert "Checked." in run(start)
    assert [req["model"] for _, req in calls] == ["kimi-fixture"] * 3
    for row in _command(["turn", "list"])[:2]:
        closed = _command(["turn", "show", row["id"]])
        assert closed["history_handoff"]["proposal"] == first["proposal"]
        pressure = closed["context_pressure"]
        assert pressure["outcome"] == "no_reduction" and pressure["after_tokens"] >= pressure["before_tokens"]
    stream, = previous.journal.streams(previous.workspace, CATEGORY)
    assert stream["tail"] == 1


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_opening_pressure_reports_when_exact_user_text_cannot_fit(routes, monkeypatch):
    from llmcore.context import history_handoff

    from wairu.repl import session

    _, start, calls, previous, transcript, _ = prepare(
        routes, monkeypatch, 'auto="literal"\nthreshold=0.01',
    )
    # Tabs and backslashes cost more in the wire format than in the text.
    instruction = "Preserve this exact argument. " + "é\t\\" * 70
    transcript.messages[1].content = instruction
    saved = routes[0].parent / "sessions/owner.json"
    saved.write_text(transcript.model_dump_json())
    monkeypatch.setattr(history_handoff, "MAX_HANDOFF_BYTES", 400)

    class Prompts:
        def __init__(self, **kwargs):
            self.prompts = iter(("/context Confirm the evidence.", "Confirm the evidence.",
                                 "/context --recovery", "/quit"))

        async def prompt_async(self, label):
            return next(self.prompts)

    monkeypatch.setattr(session, "PromptSession", Prompts)
    output = run(start)
    assert " ".join(output.split()).count("required history exceeds the handoff byte limit") == 2
    [payload] = [payload for _, payload in calls]
    assert not any("Handoff from settled" in message["content"] for message in payload["messages"])
    current, *_ = _command(["turn", "list"])
    status = _command(["turn", "show", current["id"]])
    assert status["context_pressure"]["outcome"] == "projection_limit_exceeded"
    assert "history_handoff" not in status and not previous.journal.streams(previous.workspace, CATEGORY)
    kept = type(transcript).model_validate_json(saved.read_text())
    assert kept.messages[1].content == instruction


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
def test_available_input_uses_the_smallest_configured_lane_member(routes, monkeypatch):
    from llmcore.api import LLMCore

    args, _, _, _, _, _ = prepare(routes, monkeypatch, 'auto="literal"')
    start = [*args, "--record-turns", "--session", "owner"]
    config = routes[0]
    with config.open("a") as stream:
        stream.write(
            '\n[routing]\nenabled=true\ndefault_lane="coding"\n'
            '[routing.lanes]\ncoding="pool:local-review"\n'
            '[routing.pools.local-review]\nstrategy="priority"\n'
            'targets=["kimi:kimi-fixture", "deepseek:deepseek-fixture"]\n'
        )
    original = LLMCore.get_model_card

    def cards(self, provider, model):
        card = original(self, provider, model)
        if provider == "kimi":
            return card.model_copy(update={"context": card.context.model_copy(update={"max_input_tokens": 32768})})
        return card

    monkeypatch.setattr(LLMCore, "get_model_card", cards)
    assert "Checked." in run(start)
    _, compacted, _ = _command(["turn", "list"])
    pressure = _command(["turn", "show", compacted["id"]])["context_pressure"]
    assert pressure["outcome"] == "compacted"
    assert pressure["budget"]["context_window_tokens"] == 8192
    assert [(row["instance"], row["model"]) for row in pressure["routes"]] == [
        ("kimi", "kimi-fixture"), ("deepseek", "deepseek-fixture"),
    ]
    assert pressure["routes"][0]["window"] > pressure["routes"][1]["window"]


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
@pytest.mark.parametrize("cut", [SUMMARY_FINISHED, KIND])
def test_restart_reuses_saved_compaction_before_the_turn_could_bind_it(routes, monkeypatch, cut):
    from wairu.repl import session
    from wairu.sessions import automatic_compaction
    from wairu.sessions.journal import JournalWriter

    profile, start, calls, previous, _, _ = prepare(
        routes, monkeypatch, 'auto="model"\nsummary_route="deepseek:deepseek-fixture"',
    )
    calls.scripted_reply = model_reply
    context = multiprocessing.get_context("fork")
    reached = context.Event()
    record = JournalWriter.record

    async def stop_after_commit(self, command, kind, body, **kwargs):
        sequence = await record(self, command, kind, body, **kwargs)
        if kind == cut:
            reached.set()
            await asyncio.Event().wait()
        return sequence

    monkeypatch.setattr(JournalWriter, "record", stop_after_commit)
    host = context.Process(target=run, args=(start,))
    host.start()
    try:
        assert reached.wait(15), f"recording host exited before the cut, exit code {host.exitcode}"
        interrupted, _ = _command(["turn", "list"])
        events = _command(["turn", "show", interrupted["id"], "--events"])
        assert [event["kind"] for event in events] == ["turn.opened"]
        drafts = previous.journal.streams(previous.workspace, REVIEW_CATEGORY)
        assert len(drafts) == 1 and drafts[0]["tail"] == (2 if cut == SUMMARY_FINISHED else 3)
        handoffs = previous.journal.streams(previous.workspace, CATEGORY)
        assert len(handoffs) == int(cut == KIND)
    finally:
        if host.is_alive():
            host.kill()
        host.join(10)
    assert host.exitcode == -9

    monkeypatch.setattr(JournalWriter, "record", record)
    monkeypatch.setattr(session, "PromptSession", lambda **kwargs: SimpleNamespace(
        prompt_async=AsyncMock(return_value="/quit"),
    ))
    if cut == KIND:
        monkeypatch.setattr(automatic_compaction, "_measure", AsyncMock(side_effect=AssertionError("Repeated measurement")))
    assert "Checked." in run([*profile, "--resume-turn", interrupted["id"]])
    assert [req["model"] for _, req in calls] == ["kimi-fixture", "kimi-fixture"]
    replayed = _command(["turn", "show", interrupted["id"]])
    assert replayed["context_pressure"]["outcome"] == "compacted"
    assert replayed["context_pressure"]["summary_outcome"] == "validated"
    stream, = previous.journal.streams(previous.workspace, CATEGORY)
    [frozen] = previous.journal.events(previous.workspace, CATEGORY, stream["id"])
    assert frozen["body"]["summary"]["projection"] == "model"
    assert all(any(msg["content"] == frozen["body"]["text"] for msg in req["messages"]) for _, req in calls)
