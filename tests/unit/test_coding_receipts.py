"""A recovered result describes the observed target and the approved edit's scope."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.jobs import (
    PAGED_SWARM_RESULT_DESCRIPTION,
    PRE_PAGED_SWARM_RESULT_DESCRIPTION,
    PRE_SOURCE_SWARM_RESULT_DESCRIPTION,
    ProcessJobsPlugin,
)
from wairu.plugins.builtin.shell import ShellPlugin
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.coding_archive import _archive_outcomes, _prefix
from wairu.sessions.coding_receipts import (
    CODING_RECEIPT_VERSION,
    CodingReceipts,
    UnsettledTurn,
    decide_headless_approval,
    decide_interactive_approval,
    history_receipt,
    prepare_headless_approval,
    reconcile_edit,
    saved_history,
    valid_single_editor_offer,
    workspace_edit_review,
)
from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.mutation_preview import MutationPreview, compute_mutation_preview
from wairu.sessions.process_jobs import (
    COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES,
    FOREGROUND_SWARM_RESULT_SOURCES,
    PAGED_SWARM_RESULT_SOURCES,
    READ_SWARM_RESULT,
    SWARM_REVIEW_TOOLS,
)
from wairu.sessions.tool_dispatch import (
    _recorded_swarm_result_definition,
    _swarm_review_admitted,
    tool_outcome_ok,
)
from wairu.sessions.turn_pausing import HeadlessPauseQueued, pause_headless_turn


@pytest.mark.parametrize("decision", ["pending", "approved", "denied", "concurrent-denial"])
async def test_recovery_settles_an_ambiguous_legacy_edit_review(tmp_path, monkeypatch, decision):
    from wairu.sessions import coding_receipts
    from wairu.sessions.tool_dispatch import ToolDispatcher
    from wairu.sessions.tool_outcomes import UNITTEST_SHELL_FEEDBACK_POLICY

    monkeypatch.setattr(coding_receipts, "foreground_source_validation", lambda _: UNITTEST_SHELL_FEEDBACK_POLICY)
    target = tmp_path / "answer.py"
    original = b"value = 1\n# keep the operator note\n"
    target.write_bytes(original)
    journal = SessionJournal(tmp_path / "journal")
    turn = CodingReceipts(journal, str(tmp_path), parent="owner")
    await turn.open_interactive(llmcore_session_id="owner")
    call = {"id": "older-edit", "name": "edit_file", "arguments": {
        "path": str(target), "edits": [{"old": "value = 1\n", "new_string": "value = 2\n"}],
    }}
    await turn.add("attempt.settled", "0", step=0, calls=[call])
    # A previous build previewed the missing `new` as a deletion.
    legacy_preview = MutationPreview(
        path=str(target), revision=byte_revision(original), proposed_revision=byte_revision(b"# keep the operator note\n"),
        diff="@@ -1,2 +1 @@\n-value = 1\n # keep the operator note\n",
    )
    request, _ = await turn._offer_approval(call, 0, legacy_preview)
    rec = CodingReceipts(journal, turn.workspace, turn.id, parent=turn.parent)
    reason = "Keep the original line."

    def decide(approved):
        decide_interactive_approval(journal, turn.workspace, turn.id, turn.parent, request["request_id"], turn.tail,
                                    approved, denial_reason=None if approved else reason)

    if decision in ("approved", "denied"):
        decide(decision == "approved")
    rec.load()
    if decision == "concurrent-denial":
        add_call = rec.add_call

        async def deny_before_result(kind, *args, **kwargs):
            if kind == "tool.result" and rec.tail == turn.tail:
                decide(False)
            await add_call(kind, *args, **kwargs)

        monkeypatch.setattr(rec, "add_call", deny_before_result)

    plugin = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
    await plugin.initialize()
    tool = next(tool for tool in plugin.get_tools() if tool.name == "edit_file")
    dispatcher = ToolDispatcher(None, "owner", tools=[tool], approval_callback=AsyncMock(side_effect=AssertionError))

    async def recover():
        return await dispatcher._recorded_call(
            rec, 0, call, [(tool, None)], None, advertised_names={tool.name}, tools_executed=[], pending_approvals=[],
        )

    settled = await recover()
    assert settled["call_id"] == call["id"] and settled["success"] is False
    if decision in ("denied", "concurrent-denial"):
        assert settled["error_code"] == "denied" and settled["denial_reason"] == reason
    else:
        assert settled["error_code"] == "invalid_args" and "supply the replacement as 'new'" in settled["error"]
    tail = rec.tail
    rec.load()
    assert not rec.effects and not rec.status()["pending_approvals"]
    assert await recover() == settled and rec.tail == tail
    assert target.read_bytes() == original


def test_recovery_keeps_the_reviewed_diff_when_an_edit_is_stale_before_dispatch(tmp_path):
    from wairu.sessions.turn_recovery import _recorded_work, _recorded_work_lines

    turn = CodingReceipts(SessionJournal(tmp_path / "journal"), str(tmp_path))
    turn.opened = {"version": CODING_RECEIPT_VERSION}
    turn.steps[0] = {"calls": [{"id": "edit", "name": "patch_file"}, {"id": "other", "name": "edit_file"}]}
    turn.step_sequences[0] = 4
    key = turn.call_key(0, "edit")
    turn.requests[key] = {"sequence": 5, "diff": "--- a/quote.py\n+++ b/quote.py\n-old\n+new\n",
                          "file": {"path": str(tmp_path / "quote.py"),
                                   "before": byte_revision(b"old\n"), "after": byte_revision(b"new\n")}}

    pending = _recorded_work(turn)
    [item] = pending["edits"]
    assert item["state"] == "awaiting approval" and item["review_sequence"] == 5
    assert item["approval_sequence"] is None and item["effect_sequence"] is None
    assert "old" not in str(pending) and "new" not in str(pending)
    assert f"wairu turn diff {turn.id} --operation 1" in "\n".join(_recorded_work_lines(pending, turn.id, "cli"))

    turn.results[key] = {"executed": False, "result": {"error_code": "stale_target"}}
    turn.result_sequences[key] = 6
    stale = _recorded_work(turn)
    [item] = stale["edits"]
    assert item["state"] == "stale target" and item["review_sequence"] == 5 and item["result_sequence"] == 6
    assert item["effect_sequence"] is None and item["files"] == [{"path": "quote.py", "state": "not started"}]
    assert "stale target · step 1 · review #5 · result #6" in "\n".join(_recorded_work_lines(stale, turn.id, "cli"))


async def test_saved_history_requires_the_recorded_prefix_even_when_a_new_turn_allows_empty_history():
    from llmcore.exceptions import SessionNotFoundError
    from llmcore.models import Message

    from wairu.sessions.coding_archive import storage_binding

    storage = {"type": "json", "path": "original"}
    messages = [Message(role="user", content="Original prompt"), Message(role="assistant", content="Saved reply")]
    reader = AsyncMock(return_value=SimpleNamespace(messages=messages))
    client = SimpleNamespace(get_runtime_config=lambda _: storage, get_session=reader)
    boundary = {**history_receipt(messages, exclude_tokens=True), "storage": storage_binding(client)}

    reader.return_value.messages = [*messages, Message(role="user", content="An appended message")]
    assert (await saved_history(client, "owner", allow_empty=True, settled_boundary=boundary))["count"] == 3

    storage["path"] = "different"
    with pytest.raises(UnsettledTurn, match="original llmcore session store"):
        await saved_history(client, "owner", allow_empty=True, settled_boundary=boundary)
    storage["path"] = "original"

    reader.return_value.messages = [messages[0], Message(role="assistant", content="Replaced reply")]
    with pytest.raises(UnsettledTurn, match="differs from the recorded conversation"):
        await saved_history(client, "owner", allow_empty=True, settled_boundary=boundary)
    reader.side_effect = SessionNotFoundError("owner")
    with pytest.raises(UnsettledTurn, match="missing or shorter"):
        await saved_history(client, "owner", allow_empty=True, settled_boundary=boundary)


def test_shell_repeat_signature_requires_complete_output_and_keeps_legacy_policy():
    from wairu.sessions.tool_outcomes import LEGACY_REPEATED_TOOL_FAILURE_POLICY, failed_tool_round

    calls = [{"name": "run_command", "id": "check", "arguments": {"command": "check"}}]
    inline = {"call_id": "check", "success": True, "result": {"returncode": 1, "stderr": "failure"}}
    legacy = LEGACY_REPEATED_TOOL_FAILURE_POLICY
    assert failed_tool_round(calls, [inline], policy=legacy) == failed_tool_round(calls, [inline])
    capture = {"artifact_id": "a" * 32, "retained_bytes": 4096, "observed_bytes": 4096, "sha256": "b" * 64}
    spilled = {**inline, "output_artifacts": {"stderr": capture}}
    assert failed_tool_round(calls, [spilled])
    assert failed_tool_round(calls, [spilled], policy=legacy) is None
    capture.update(observed_bytes=8192, gap="quota")
    assert failed_tool_round(calls, [spilled]) is None


def test_pytest_collection_signature_preserves_diagnostics_and_historical_bytes():
    from wairu.sessions.tool_outcomes import CYCLE_TOOL_FAILURE_POLICY, failed_tool_round

    calls = [{"name": "run_command", "id": "check", "arguments": {"command": "pytest"}}]

    def signature(duration, *, module="fastapi", exit_code=2, collection=True, policy=None):
        output = f"E   ModuleNotFoundError: No module named '{module}'\n"
        if collection:
            output += "!!!!! Interrupted: 1 error during collection !!!!!\n"
        output += f"1 error in {duration}s\n"
        result = {"call_id": "check", "success": True, "result": {"returncode": exit_code, "stdout": output}}
        return failed_tool_round(calls, [result], **({"policy": policy} if policy is not None else {}))

    assert signature("0.17") == signature("0.19")
    assert signature("0.17") != signature("0.19", module="starlette")
    assert signature("0.17", exit_code=1) != signature("0.19", exit_code=1)
    assert signature("0.17", collection=False) != signature("0.19", collection=False)
    assert signature("0.17", policy=CYCLE_TOOL_FAILURE_POLICY) != signature("0.19", policy=CYCLE_TOOL_FAILURE_POLICY)


def test_mixed_stall_requires_the_same_proven_reads_failures_and_inputs(tmp_path):
    from wairu.sessions.tool_outcomes import (
        ORDER_INDEPENDENT_READ_POLICY, MIXED_TOOL_FAILURE_POLICY, TOOL_MIXED_STALLED,
    )

    turn = CodingReceipts(SessionJournal(tmp_path / "journal"), str(tmp_path))
    turn.opened = {"version": CODING_RECEIPT_VERSION, "repeated_tool_failure": MIXED_TOOL_FAILURE_POLICY}
    for step in (0, 1):
        calls = []
        for path in ("existing.py", "missing.py"):
            call_id = f"{path}-{step}"
            key = turn.call_key(step, call_id)
            calls.append({"id": call_id, "name": "read_file_lines", "arguments": {"path": path}})
            result = {"success": True, "result": {"revision": "same", "lines": ["1|source"]}}
            if path == "missing.py":
                result = {"success": False, "result": None, "error": "unavailable", "error_code": "unavailable"}
            turn.results[key] = {"executed": True, "result": {"call_id": call_id, **result}}
            turn.effects[key] = {"proof": {"local_read": True}}
        turn.steps[step] = {"calls": calls}
        turn._read_cycle_context[step] = (0, "history", None, "route", "runtime")
    assert turn.tool_stall_evidence(1)["reason"] == TOOL_MIXED_STALLED

    turn.opened["repeated_tool_failure"] = ORDER_INDEPENDENT_READ_POLICY
    assert turn.tool_stall_evidence(1) is None
    turn.opened["repeated_tool_failure"] = MIXED_TOOL_FAILURE_POLICY
    key = turn.call_key(1, "existing.py-1")
    proof = turn.effects.pop(key)
    assert turn.tool_stall_evidence(1) is None
    turn.effects[key] = proof
    result = turn.results[turn.call_key(1, "missing.py-1")]["result"]
    result["error_code"] = "stale_target"
    assert turn.tool_stall_evidence(1) is None
    result["error_code"] = "unavailable"
    turn._read_cycle_context[1] = (0, "history", None, "another route", "runtime")
    assert turn.tool_stall_evidence(1) is None
    turn._read_cycle_context[1] = turn._read_cycle_context[0]
    turn.steps[1]["review_notice_cursor"] = 42
    assert turn.tool_stall_evidence(1) is None


def test_read_cycle_requires_local_read_proof_and_respects_new_input(tmp_path):
    from wairu.sessions.tool_outcomes import (
        MIXED_TOOL_FAILURE_POLICY, ORDERED_READ_CYCLE_POLICY, TOOL_READ_CYCLE_STALLED,
    )

    turn = CodingReceipts(SessionJournal(tmp_path / "journal"), str(tmp_path))
    turn.opened = {"version": CODING_RECEIPT_VERSION, "repeated_tool_failure": ORDERED_READ_CYCLE_POLICY}
    keys = []
    for step in range(4):
        call_id = f"read-{step}"
        key = turn.call_key(step, call_id)
        keys.append(key)
        turn.steps[step] = {"calls": [{
            "id": call_id, "name": "read_file_lines", "arguments": {"path": f"{step % 2}.py"},
        }]}
        turn.results[key] = {"executed": True, "result": {
            "call_id": call_id, "success": True, "result": {"revision": "same"},
        }}
        turn.effects[key] = {"proof": {"local_read": True}}
        turn._read_cycle_context[step] = (None, None, None)
    assert turn.tool_stall_evidence(3)["reason"] == TOOL_READ_CYCLE_STALLED
    turn.opened["repeated_tool_failure"] = MIXED_TOOL_FAILURE_POLICY
    turn._read_cycle_context = {step: (None, None, None, "first:model", "runtime") for step in range(4)}
    assert turn.tool_stall_evidence(3)["reason"] == TOOL_READ_CYCLE_STALLED
    turn.steering_steps[2] = [{"command_id": "steer"}]
    assert turn.tool_stall_evidence(3) is None
    turn.steering_steps.clear()
    turn.steps[1]["review_notice_cursor"] = 5
    assert turn.tool_stall_evidence(3) is None
    del turn.steps[1]["review_notice_cursor"]
    turn._read_cycle_context[2] = (None, None, None, "second:model", "runtime")
    assert turn.tool_stall_evidence(3) is None
    turn._read_cycle_context[2] = turn._read_cycle_context[0]
    del turn.effects[keys[2]]
    assert turn.tool_stall_evidence(3) is None


def test_failure_cycle_requires_settled_reads_and_a_stable_notice_cursor(tmp_path):
    from wairu.sessions.tool_outcomes import REPEATED_TOOL_FAILURE_POLICY, TOOL_FAILURE_CYCLE_STALLED

    turn = CodingReceipts(SessionJournal(tmp_path / "journal"), str(tmp_path))
    turn.opened = {"version": CODING_RECEIPT_VERSION, "repeated_tool_failure": REPEATED_TOOL_FAILURE_POLICY}
    for step in range(4):
        name = "patch_files" if step % 2 else "read_file_lines"
        result = ({"status": "stopped", "error": "busy", "files": [{"state": "before"}]}
                  if step % 2 else {"revision": "same"})
        key = turn.call_key(step, str(step))
        turn.steps[step] = {"calls": [{"id": str(step), "name": name, "arguments": {}}], "review_notice_cursor": 42}
        turn.results[key] = {"executed": True, "result": {"call_id": str(step), "success": True, "result": result}}
        if name == "read_file_lines":
            turn.effects[key] = {"proof": {"local_read": True}}
        turn._read_cycle_context[step] = (None, None, None, "route", "runtime", 42)
    assert turn.tool_stall_evidence(3)["reason"] == TOOL_FAILURE_CYCLE_STALLED

    expected_context = turn._read_cycle_context[2]
    turn._read_cycle_context[2] = (*expected_context[:-1], 43)
    assert turn.tool_stall_evidence(3) is None
    turn._read_cycle_context[2] = expected_context
    turn.steering_steps[2] = [{"command_id": "correction"}]
    assert turn.tool_stall_evidence(3) is None
    turn.steering_steps.clear()

    first, second = (turn.results[turn.call_key(step, str(step))] for step in (1, 3))
    for row in (first, second):
        row["pending"] = {"tool_name": "patch_files"}
    assert turn.tool_stall_evidence(3) is None
    for row in (first, second):
        row.pop("pending")
        row["result"]["result"]["files"][0]["state"] = "after"
    assert turn.tool_stall_evidence(3) is None


@pytest.mark.skipif(os.name != "posix", reason="Requires the local job supervisor")
@pytest.mark.parametrize("settings", [
    {"background_reviews": True}, {"enabled": True}, {"enabled": True, "background_reviews": False},
])
async def test_background_review_catalog_respects_config_and_recorded_admission(settings):
    plugin = ProcessJobsPlugin(settings)
    await plugin.initialize()
    plugin.jobs = object()
    tools = {tool.name: tool for tool in plugin.get_tools()}
    reviews = tools.keys() & SWARM_REVIEW_TOOLS
    assert reviews == (SWARM_REVIEW_TOOLS if plugin.background_reviews else set())
    assert ("start_job" in tools) == settings.get("enabled", False)
    latest = SimpleNamespace(opened={"default_swarm_reviews": True, "swarm_result_reader": True})
    previous = SimpleNamespace(opened={"swarm_result_reader": True})
    legacy = SimpleNamespace(opened={})
    assert all(_swarm_review_admitted(tools[name], latest) for name in reviews)
    assert {name for name in reviews if _swarm_review_admitted(tools[name], previous)} == (
        reviews if settings.get("enabled") else set()
    )
    assert {name for name in reviews if _swarm_review_admitted(tools[name], legacy)} == (
        reviews - {READ_SWARM_RESULT} if settings.get("enabled") else set()
    )
    if READ_SWARM_RESULT in reviews:
        reader = tools[READ_SWARM_RESULT]
        prior = _recorded_swarm_result_definition(reader, latest)
        assert prior.description == PRE_SOURCE_SWARM_RESULT_DESCRIPTION and "read_bytes" not in prior.parameters
        assert prior.handler is reader.handler
        latest.opened["swarm_result_sources"] = True
        prior = _recorded_swarm_result_definition(reader, latest)
        assert prior.description == PRE_PAGED_SWARM_RESULT_DESCRIPTION
        assert "read_bytes" in prior.parameters and "source_cursor" not in prior.parameters
        latest.opened["swarm_result_sources"] = PAGED_SWARM_RESULT_SOURCES
        prior = _recorded_swarm_result_definition(reader, latest)
        assert prior.description == PAGED_SWARM_RESULT_DESCRIPTION and "source_cursor" in prior.parameters
        assert not {"council_read_id", "council_seats"} & prior.parameters.keys()
        latest.opened["swarm_result_sources"] = COUNCIL_ARCHIVE_SWARM_RESULT_SOURCES
        prior = _recorded_swarm_result_definition(reader, latest)
        assert "batch_id" not in prior.parameters and prior.parameters["job_id"] == {"type": "string", "required": True}
        assert {"council_read_id", "council_seats"} <= prior.parameters.keys()
        latest.opened["swarm_result_sources"] = FOREGROUND_SWARM_RESULT_SOURCES
        assert _recorded_swarm_result_definition(reader, latest) is reader
        assert {"batch_id", "council_read_id", "council_seats"} <= reader.parameters.keys()


@pytest.mark.parametrize(("source", "older_unknown", "unknown_step"), [
    (None, False, 2), ("capacity_queue", False, None), ("spend_ledger", False, None),
    ("rate_limit", False, None), ("capacity_queue", True, 2), ("spend_ledger", True, 2),
])
def test_archive_preserves_earlier_uncertainty_when_the_latest_request_was_unsent(source, older_unknown, unknown_step):
    pending = {"step": 2, "attempt_sequence": 7, **({"source": source} if source else {})}
    retries = {7: pending, **({4: {"step": 2}} if older_unknown else {})}
    turn = SimpleNamespace(inflight=None, pending_provider_retry=pending, provider_retries=retries,
                           effects={}, session_hook=None)
    outcomes = _archive_outcomes(turn)
    assert outcomes["unconfirmed"] == {"model_step": unknown_step, "effects": [], "session_hook": False}
    if source in ("capacity_queue", "spend_ledger"):
        assert outcomes["provider_not_sent"] == {"step": 2, "attempt_sequence": 7, "source": source}
    else:
        assert "provider_not_sent" not in outcomes


def test_idle_retry_links_pending_and_dispatched_successors():
    from wairu.sessions.turn_usage import idle_retry_links

    def db(successors):
        return SimpleNamespace(execute=lambda sql, parameters: iter(successors))

    turn = SimpleNamespace(id="turn", tail=40, provider_retries={
        30: {"step": 2, "attempt_sequence": 25, "sequence": 30, "source": "stream_idle"},
    })
    original = {"request_sequence": 25, "state": "unconfirmed"}
    idle_retry_links(db([]), turn, [original])
    assert original["idle_retry"] == {
        "authorization_sequence": 30, "original_attempt_sequence": 25,
        "possible_additional_charge": True,
    }

    retry_row = {"request_sequence": 38, "state": "unconfirmed"}
    idle_retry_links(db([{"seq": 38, "step": 2, "owner": 30}]), turn, [original, retry_row])
    assert original["idle_retry"] == {
        "authorization_sequence": 30, "original_attempt_sequence": 25,
        "possible_additional_charge": True, "retry_attempt_sequence": 38,
    }
    assert retry_row["idle_retry"] == original["idle_retry"]

    # A started event bound to a different retry or step is not a successor.
    other = {"request_sequence": 31, "state": "unconfirmed"}
    idle_retry_links(db([{"seq": 31, "step": 3, "owner": 30}]), turn, [original, other])
    assert "retry_attempt_sequence" not in original["idle_retry"]
    assert "idle_retry" not in other

    # The reducer can restore the pending retry, so one authorization may
    # start twice on the same step: a refused-before-send start, then a
    # later start once the saved input is available again.
    refusal = {"request_sequence": 38, "state": "not sent"}
    later = {"request_sequence": 41, "state": "in progress"}
    idle_retry_links(db([{"seq": 38, "step": 2, "owner": 30},
                         {"seq": 41, "step": 2, "owner": 30}]),
                    turn, [original, refusal, later])
    assert refusal["idle_retry"] == {
        "authorization_sequence": 30, "original_attempt_sequence": 25,
        "possible_additional_charge": True, "retry_attempt_sequence": 38,
    }
    assert later["idle_retry"] == {
        "authorization_sequence": 30, "original_attempt_sequence": 25,
        "possible_additional_charge": True, "retry_attempt_sequence": 41,
    }
    assert original["idle_retry"] == {
        "authorization_sequence": 30, "original_attempt_sequence": 25,
        "possible_additional_charge": True, "retry_attempt_sequence": 41,
    }
    assert refusal["state"] == "not sent" and later["state"] == "in progress"


def test_versioned_editor_offer_matches_the_approved_postimage(tmp_path):
    request = {"approved": True, "request_id": "review", "file": {
        "path": str(tmp_path / "file"), "before": "absent", "after": byte_revision(b"first\r\nlast"),
    }}
    offer = {"request_id": "review", "failed_edits": 0}
    assert valid_single_editor_offer(offer, request)
    versioned = {**offer, "versioned": {"version": 1, "texts": ["first\r\nlast"]}}
    assert valid_single_editor_offer(versioned, request)
    assert not valid_single_editor_offer(versioned, {**request, "file": {**request["file"], "before": None}})
    for operation in (
        {"version": 1, "texts": ["first\nlast"]},
        {"version": 1, "texts": [None]},
        {"version": 1, "texts": ["first\r\nlast", "extra"]},
        {"version": True, "texts": ["first\r\nlast"]},
    ):
        assert not valid_single_editor_offer({**offer, "versioned": operation}, request)


@pytest.mark.parametrize(
    "plugin,name,args,ok",
    [
        (FilesPlugin, "patch_file", {"old_string": "old", "new_string": "new"}, True),
        (ShellPlugin, "write_file", {"content": "new"}, True),
        (FilesPlugin, "edit_file", {"edits": [{"old": "old", "new": "new"}]}, True),
        (
            FilesPlugin,
            "edit_file",
            {"edits": [{"old": "missing"}, {"old": "old", "new": "new"}]},
            False,
        ),
    ],
)
async def test_compare_approved_postimage_and_preserve_partial_failure(
    tmp_path, plugin, name, args, ok
):
    root = tmp_path / "workspace"
    root.mkdir()
    target = root / "file"
    if name != "write_file":
        target.write_text("old")
    args = {"path": str(target), **args}
    session_plugin = plugin({"allowed_dirs": [str(root)]})
    await session_plugin.initialize()
    tool = next(t for t in session_plugin.get_tools() if t.name == name)
    preview = compute_mutation_preview(name, args, definition=tool)
    proof = {
        "path": preview.path,
        "before": preview.revision,
        "after": preview.proposed_revision,
        "failed_edits": preview.failed_edits,
    }
    call = {"id": "call", "name": name, "arguments": args}
    with pytest.raises(UnsettledTurn):
        reconcile_edit(call, tool, proof)

    await tool.handler(**args, expected_revision=preview.revision)
    observed = reconcile_edit(call, tool, proof)
    assert observed["recovery"] == "post_image_observed"
    assert tool_outcome_ok(name, observed) is ok
    # A lookalike remote tool must never gain local file-receipt semantics.
    with pytest.raises(UnsettledTurn):
        reconcile_edit(
            call, SimpleNamespace(name=name, handler=lambda: None, execution_target="remote"), proof
        )

    class CustomPlugin(plugin):
        pass

    # An extension can inherit this method and customize how its owner resolves paths.
    derived = CustomPlugin({"allowed_dirs": [str(root)]})
    await derived.initialize()
    inherited = next(t for t in derived.get_tools() if t.name == name)
    with pytest.raises(UnsettledTurn):
        reconcile_edit(call, inherited, proof)
    outside = tmp_path / "other"
    target.rename(outside)
    target.symlink_to(outside)
    with pytest.raises(UnsettledTurn):
        reconcile_edit(call, tool, proof)

async def test_recovery_diagnostic_does_not_consume_the_pending_approval(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner")
    await turn.add("approval.requested", "0/call", step=0, call_id="call",
                   request_id="pending", tool="patch_file", file=None)
    request_sequence = turn.tail
    await turn.add("recovery.blocked", str(turn.tail), state="history_changed", detail="Review storage")
    with pytest.raises(JournalConflict, match="Stale approval cursor"):
        decide_interactive_approval(journal, workspace, turn.id, "owner", "pending", request_sequence, True)
    cursor = turn.tail
    receipt = decide_interactive_approval(journal, workspace, turn.id, "owner", "pending", cursor, True)
    assert receipt["reviewed_at"] == cursor and receipt["sequence"] == cursor + 1
    assert decide_interactive_approval(journal, workspace, turn.id, "owner", "pending", cursor, True) == receipt


async def test_workspace_edit_permission_does_not_answer_an_existing_offer(tmp_path):
    turn = CodingReceipts(SessionJournal(tmp_path / "journal"), str(tmp_path), parent="owner")
    await turn.open_interactive(llmcore_session_id="owner")
    call = {"id": "edit", "name": "patch_file", "arguments": {"path": "answer.py"}}
    preview = MutationPreview(path=str(tmp_path / "answer.py"), revision=byte_revision(b"old"),
                              proposed_revision=byte_revision(b"new"))
    with pytest.raises(RuntimeError, match="Disconnected"):
        await turn.interactive_approval(call, 0, preview, AsyncMock(side_effect=RuntimeError("Disconnected")))
    prompt = AsyncMock(return_value=False)
    assert not await turn.interactive_approval(call, 0, preview, prompt, workspace_edits=True)
    prompt.assert_awaited_once()
    [decision] = turn.approvals.values()
    assert "source" not in decision


def test_workspace_edit_permission_checks_the_entire_patch_scope(tmp_path):
    root = tmp_path / "checkout"
    turn = SimpleNamespace(interactive=True, step_scoped=True, stream_category="coding", planning=False,
                           workspace=str(root), opened={})
    old, new = byte_revision(b"old"), byte_revision(b"new")
    first = {"path": str(root / "a.py"), "before": old, "after": new, "mode": 0o644}
    second = {"path": str(root / "b.py"), "before": "absent", "after": new, "mode": None}
    request = {"tool": "patch_files", "files": [first, second]}
    assert workspace_edit_review(turn, request)
    for change in (
        {"path": str(tmp_path / "other.py")},
        {"path": str(root / ".git" / "config")},
        {"path": str(root / ".wairu" / "policy.toml")},
        {"path": f"{root}/../other.py"},
        {"before": old, "after": "absent", "mode": 0o644},
    ):
        assert not workspace_edit_review(turn, {**request, "files": [first, {**second, **change}]})
    assert not workspace_edit_review(turn, {"tool": "run_command", "file": first})
    turn.opened["editor_buffer_guard"] = True
    assert not workspace_edit_review(turn, request)


async def test_goal_round_admission_fences_pause_and_stops_at_the_round_limit(tmp_path):
    from wairu.sessions.conversation_goals import ROUNDS_PER_RUN, ConversationGoal

    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "owner"
    goal = ConversationGoal(journal, workspace, parent)
    started = goal.control("start", "Check the source.")
    round_ = goal.next_round(started["id"])
    held = CodingReceipts(journal, workspace, round_.turn_id, parent=parent)
    goal.control("pause")
    with pytest.raises(JournalConflict, match="changed before the round opened"):
        await held.open_interactive(submission=round_, display_prompt=round_.text, llmcore_session_id=parent)
    assert not journal.streams(workspace, "coding")

    goal.control("resume")
    for number in range(1, ROUNDS_PER_RUN + 1):
        round_ = goal.next_round(started["id"])
        turn = CodingReceipts(journal, workspace, round_.turn_id, parent=parent)
        await turn.open_interactive(submission=round_, display_prompt=round_.text, llmcore_session_id=parent)
        assert goal.next_round(started["id"]) is None
        assert turn.opened["goal_round"] == {"goal_id": started["id"], "ordinal": number}
        await turn.add("turn.closed", "", response="Work remains.")
    assert goal.next_round(started["id"]) is None and goal.read()["phase"] == "limit"


async def test_goal_round_allowance_is_pinned_until_an_explicit_resume(tmp_path):
    from wairu.sessions.conversation_goals import ConversationGoal, format_conversation_goal

    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "owner"
    store = ConversationGoal(journal, workspace, parent, rounds_per_run=5)
    started = store.control("start", "Find the current value.", rounds=1)
    selection = store.next_round(started["id"])
    turn = CodingReceipts(journal, workspace, selection.turn_id, parent=parent)
    await turn.open_interactive(submission=selection, display_prompt=selection.text, llmcore_session_id=parent)
    reopened = ConversationGoal(journal, workspace, parent, rounds_per_run=6)
    pending = reopened.read()
    assert pending["phase"] == "pending" and pending["limit"] == 1 and pending["turn"] == turn.id
    with pytest.raises(ValueError, match=f"Recover recorded turn {turn.id}"):
        reopened.control("resume", rounds=2)
    assert reopened.read() == pending
    await turn.add("turn.closed", "", response="One check remains.")

    current = reopened.read()
    assert current["limit"] == 1 and current["rounds"] == 1 and current["phase"] == "limit"
    assert "/goal resume --rounds N" in format_conversation_goal(current, armed=False)
    assert reopened.next_round(started["id"]) is None
    with pytest.raises(ValueError, match="positive integer"):
        reopened.control("resume", rounds=0)
    assert reopened.read() == current
    resumed = reopened.control("resume", rounds=2)
    assert resumed["rounds"] == 1 and resumed["limit"] == 3 and resumed["turn"] == turn.id
    assert reopened.next_round(started["id"]).ordinal == 2
    assert reopened.control("resume")["limit"] == 7

    invalid_config = ConversationGoal(journal, workspace, parent, rounds_per_run=True)
    assert invalid_config.control("pause")["state"] == "paused"
    with pytest.raises(ValueError, match="conversation_rounds_per_run"):
        invalid_config.control("resume")
    assert invalid_config.control("resume", rounds=1)["limit"] == 2


@pytest.mark.parametrize(
    ("text", "rounds", "objective"),
    [
        ("Check the parser's behavior.", None, "Check the parser's behavior."),
        ("--rounds 12 Check the parser's behavior.\nKeep the output.", 12, "Check the parser's behavior.\nKeep the output."),
        ("--rounds=3", 3, ""),
    ],
)
def test_conversation_goal_round_option_preserves_the_objective(text, rounds, objective):
    from wairu.sessions.conversation_goals import parse_conversation_goal_rounds

    assert parse_conversation_goal_rounds(text) == (rounds, objective)


async def test_goal_resume_stays_armed_while_another_turn_is_pending(tmp_path, monkeypatch):
    from wairu.repl.session import REPLSession
    from wairu.sessions.conversation_goals import ConversationGoal, format_conversation_goal
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter

    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "owner"
    goal = ConversationGoal(journal, workspace, parent)
    started = goal.control("start", "Review the candidate.")
    selection = goal.next_round(started["id"])
    first = CodingReceipts(journal, workspace, selection.turn_id, parent=parent)
    await first.open_interactive(submission=selection, display_prompt=selection.text, llmcore_session_id=parent)
    await first.add("turn.closed", "", response="Candidate reviewed.\nGOAL_READY_FOR_REVIEW")
    assert goal.read()["phase"] == "review"

    goal.control("resume", rounds=1)
    writer = JournalWriter(journal, workspace, parent, INTERACTIVE_DARWIN_RECORDING)
    pending = DarwinRecording(writer)
    await pending.open({"prompt": "Investigate the parent's open question."},
                       FlyDarwinRoute("fixture", "model", "0" * 64), None)
    session = REPLSession(engine="auto", record_turns=True)
    session.conversation_goal_armed = started["id"]
    monkeypatch.setattr(session, "_conversation_goal", lambda: goal)

    status = goal.read()
    assert status["phase"] == "active" and status["waiting_turn"] == writer.id
    assert status["last_round"] == {"turn_id": first.id, "ordinal": 1, "at": first.tail, "outcome": "review"}
    assert goal.queue_view()["goal"] == status
    message = format_conversation_goal(status, armed=True)
    assert writer.id in message and first.id in message and "/recovery" in message
    assert await session.next_conversation_goal_round() is None
    assert session.conversation_goal_armed == started["id"]

    await pending.abandon(pending.cursor)
    next_round = await session.next_conversation_goal_round()
    assert next_round.ordinal == 2 and next_round.goal_id == started["id"]
    assert "waiting_turn" not in goal.read()


async def test_goal_reports_a_missing_required_check_even_with_a_ready_marker(tmp_path):
    from wairu.sessions.conversation_goals import ConversationGoal, format_conversation_goal
    from wairu.sessions.required_check import required_check_report

    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "owner"
    goal = ConversationGoal(journal, workspace, parent)
    started = goal.control("start", "Verify the candidate.")
    selection = goal.next_round(started["id"])
    turn = CodingReceipts(journal, workspace, selection.turn_id, parent=parent)
    await turn.open_interactive(submission=selection, display_prompt=selection.text, llmcore_session_id=parent,
                                required_check="python -m pytest -q")
    check = required_check_report(turn)
    assert check["status"] == "missing"
    await turn.add("turn.closed", "", response="Ready.\nGOAL_READY_FOR_REVIEW", required_check=check)

    stopped = goal.read()
    assert stopped["phase"] == "stopped" and stopped["last_round"]["outcome"] == "verification_unsatisfied"
    assert goal.next_round(started["id"]) is None and "waiting_turn" not in stopped
    report = format_conversation_goal(stopped, armed=False)
    assert "Required verification did not pass" in report and f"wairu turn show {turn.id}" in report
    with pytest.raises(ValueError, match="after reviewing a settled round"):
        goal.control("complete")


async def test_conversation_goal_waits_for_a_pending_darwin_turn(tmp_path):
    from wairu.sessions.conversation_goals import ConversationGoal
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter

    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "owner"
    goal = ConversationGoal(journal, workspace, parent, rounds_per_run=2)
    writer = JournalWriter(journal, workspace, parent, INTERACTIVE_DARWIN_RECORDING)
    pending = DarwinRecording(writer)
    await pending.open({"prompt": "Review the current source."}, FlyDarwinRoute("fixture", "model", "0" * 64), None)

    with pytest.raises(ValueError, match=f"Recover recorded turn {writer.id}"):
        goal.control("start", "Check a second result.")
    entries, active = goal.change_upcoming("add", value="Check the exact result after the review.")
    assert len(entries) == 1 and active is None
    with pytest.raises(ValueError, match="Settle the current goal or turn"):
        goal.change_upcoming("start")
    view = goal.queue_view()
    goal.change_attached("start", None, None, at=view["at"])
    assert goal.next_queued_round() is None and goal.read() is None

    await pending.abandon(pending.cursor)
    selection = goal.next_queued_round()
    round_ = CodingReceipts(journal, workspace, selection.turn_id, parent=parent)
    await round_.open_interactive(submission=selection, display_prompt=selection.text, llmcore_session_id=parent)
    assert round_.opened["goal_round"] == {"goal_id": entries[0]["id"], "ordinal": 1}
    assert goal.read()["limit"] == 2
    await round_.add("turn.closed", "", response="Work remains.")

    writer = JournalWriter(journal, workspace, parent, INTERACTIVE_DARWIN_RECORDING)
    another = DarwinRecording(writer)
    await another.open({"prompt": "Review a new result."}, FlyDarwinRoute("fixture", "model", "0" * 64), None)
    assert goal.next_round(entries[0]["id"]) is None
    for action in ("resume", "complete"):
        with pytest.raises(ValueError, match=f"Recover recorded turn {writer.id}"):
            goal.control(action)
    assert goal.read()["rounds"] == 1


async def test_upcoming_goal_edits_leave_current_admission_valid_and_promote_once(tmp_path):
    from wairu.sessions.conversation_goals import ConversationGoal

    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "owner"
    goal = ConversationGoal(journal, workspace, parent)
    assert goal.upcoming() == [] and not journal.path.exists()
    entries, started = goal.change_upcoming("add", value="Work on the source.")
    assert entries == [] and started["objective"] == "Work on the source."
    selection = goal.next_round(started["id"])
    [first], next_goal = goal.change_upcoming("add", value="Review it independently.")
    assert next_goal is None
    entries, _ = goal.change_upcoming("add", value="Check the verifier.")
    second = entries[-1]["id"]
    moved, _ = goal.change_upcoming("move", second, "1", expected=entries)
    with pytest.raises(JournalConflict, match="upcoming goals changed"):
        goal.change_upcoming("remove", first["id"], expected=entries)
    goal.change_upcoming("edit", second, "Check the real verifier.", expected=moved)
    check = CodingReceipts(journal, workspace, selection.turn_id, parent=parent)
    await check.open_interactive(submission=selection, display_prompt=selection.text, llmcore_session_id=parent)
    assert "Check the" not in selection.text
    with pytest.raises(ValueError, match="Recover recorded turn"):
        goal.control("complete")
    await check.add("turn.closed", "", response="Source reviewed.\nGOAL_READY_FOR_REVIEW")
    assert goal.read()["phase"] == "review"
    reopened = ConversationGoal(journal, workspace, parent)
    assert len(reopened.upcoming()) == 2 and reopened.next_round(started["id"]) is None
    assert ConversationGoal(journal, workspace, "other").upcoming() == []
    promoted = reopened.control("complete")
    assert promoted["id"] == second and promoted["objective"] == "Check the real verifier."
    assert reopened.next_round(second).ordinal == 1 and reopened.upcoming() == [first]
    with pytest.raises(ValueError, match="settled round"):
        reopened.control("complete")
    assert reopened.control("cancel")["state"] == "cancelled"
    assert reopened.upcoming() == [first] and reopened.next_round(second) is None
    waiting, started = reopened.change_upcoming("start")
    assert waiting == [] and started["id"] == first["id"]


@pytest.mark.parametrize("condition", ["owner", "cancellation-wins", "retention-fails"])
async def test_chat_mcp_observation_respects_owner_and_cancellation(tmp_path, monkeypatch, condition):
    from wairu.repl.recovery import TurnRecovery
    from wairu.sessions.turn_cancellation import queue_cancel

    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path.resolve())
    monkeypatch.setattr("wairu.repl.recovery.default_journal", lambda: journal)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner")
    call = {"id": "call", "name": "fixture__write", "arguments": {}}
    await turn.add("attempt.settled", "0", step=0, calls=[call])
    await turn.add_call("effect.started", 0, "call", call_id="call", proof={"mcp_contract": "a" * 64})
    effect = turn.tail
    await turn.add("recovery.blocked", str(turn.tail), state="outcome_unknown", detail="Reply lost")
    at = turn.tail
    observed = tmp_path / "proved outcome.json"
    if condition == "retention-fails":
        def fail_retention(*args):
            raise OSError("test quota")

        monkeypatch.setattr("wairu.sessions.mcp_output.publish_snapshot", fail_retention)
        observed.write_text('{"success":true,"result":"' + "x" * 10_000 + '"}')
    else:
        observed.write_text('{"success":true,"result":{"saved":true}}')
    command = f'{turn.id} {effect} {at} "{observed}"'
    with pytest.raises(ValueError, match="different interactive session"):
        await TurnRecovery(SimpleNamespace(session_id="other")).command("resolve-mcp", command)
    recovery = TurnRecovery(SimpleNamespace(session_id="owner"))
    if condition == "cancellation-wins":
        queue_cancel(journal, workspace, turn.id, uuid4().hex, at)
        with pytest.raises(JournalConflict, match="Cancellation is queued"):
            await recovery.command("resolve-mcp", command)
        turn.load()
        assert turn.tail == at and not turn.results
    elif condition == "retention-fails":
        with pytest.raises(ValueError, match="Could not retain"):
            await recovery.command("resolve-mcp", command)
        turn.load()
        assert turn.tail == at and not turn.results
    else:
        assert f"at #{at + 1}" in await recovery.command("resolve-mcp", command)
        turn.load()
        assert turn.status()["calls"][0]["mcp_owner_result"] == {
            "effect_sequence": effect, "reviewed_at": at, "result_sequence": at + 1,
        }
        observed.write_text('{"success":true,"result":{"saved":1}}')
        with pytest.raises(ValueError, match="already has a recorded result"):
            await recovery.command("resolve-mcp", command)


@pytest.mark.parametrize("approved", [True, False])
async def test_companion_decision_wins_if_the_local_editor_reply_fails(tmp_path, approved):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner")
    call = {"id": "call", "name": "patch_file", "arguments": {}}

    async def unavailable():
        [request] = turn.requests.values()
        decide_interactive_approval(
            journal, workspace, turn.id, "owner", request["request_id"], turn.tail, approved,
            arguments_sha256=request["arguments_sha256"],
        )
        raise UnsettledTurn("awaiting_editor_approval", "The editor connection failed")

    assert await turn.interactive_approval(call, 0, None, unavailable) is approved
    assert turn.approval_sequences["0/call"] == turn.requests["0/call"]["sequence"] + 1


async def test_archive_checks_exact_prefix_and_complete_native_pairs():
    from llmcore.models import ChatSession, Message

    source = ChatSession()
    request = Message(
        session_id=source.id, role="assistant", content="", tool_calls=[
            {"id": "read", "type": "function",
             "function": {"name": "read_file", "arguments": "{}"}},
        ],
    )
    reply = Message(session_id=source.id, role="tool", tool_call_id="read", content="old bytes")
    client = SimpleNamespace(get_session=AsyncMock(return_value=source))
    opening = {"llmcore_session_id": source.id}
    source.messages.append(request)
    with pytest.raises(ValueError, match="incomplete tool pairs"):
        await _prefix(client, {**opening, "history": history_receipt(source.messages)})
    source.messages.append(reply)
    opening["history"] = history_receipt(source.messages)
    archive_digest = history_receipt(source.messages, exclude_tokens=True)["digest"]
    request.tokens, reply.tokens = 4, 2
    source.messages.append(Message(session_id=source.id, role="user", content="Interrupted"))
    assert await _prefix(client, opening) == [request, reply]
    opening["archive_history_digest"] = archive_digest
    assert await _prefix(client, opening) == [request, reply]
    reply.content = "changed bytes"
    with pytest.raises(ValueError, match="unavailable or has changed"):
        await _prefix(client, opening)


async def _open_headless_review_turn(tmp_path, *, command="ls"):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    turn = CodingReceipts(journal, workspace)
    await turn.add("turn.opened", "", version=CODING_RECEIPT_VERSION,
                   llmcore_session_id=f"headless-{turn.id}", headless_cancellation=True,
                   headless_pause=True, headless_review=True)
    call = {"id": "call", "name": "run_command", "arguments": {"command": command}}
    await turn.add("attempt.settled", "0", step=0, calls=[call])
    await turn._offer_approval(call, 0, None)
    return journal, workspace, turn


def _count_replays(journal):
    original = journal.replay_in
    replays = []

    def counting(*args, **kwargs):
        replays.append(1)
        return original(*args, **kwargs)

    journal.replay_in = counting
    return replays


def _count_read_transactions(journal):
    original = journal._acquire_read_transaction
    reads = []

    def counting(timeout, *, default_caller=False):
        reads.append(1)
        return original(timeout, default_caller=default_caller)

    journal._acquire_read_transaction = counting
    return reads


async def test_headless_approval_poll_reads_pause_and_event_in_one_snapshot(tmp_path):
    journal, workspace, turn = await _open_headless_review_turn(tmp_path)
    [request] = turn.requests.values()
    reads = _count_read_transactions(journal)

    rows = await asyncio.to_thread(turn._headless_approval_snapshot)
    assert rows == [] and turn.approvals == {}
    assert len(reads) == 1

    prepared = prepare_headless_approval(SessionJournal(journal.path.parent), workspace, turn.id)
    cursor = turn.tail
    assert prepared.decide(cursor, True, arguments_sha256=request["arguments_sha256"])["approved"] is True

    rows = await asyncio.to_thread(turn._headless_approval_snapshot)
    assert len(reads) == 2
    assert turn._adopt_approval_rows(request, rows) is True
    assert turn.approvals["0/call"]["approved"] is True

    SessionJournal(journal.path.parent).append(
        stream=turn.id, workspace=workspace, parent=turn.parent, category=turn.category,
        expected_tail=turn.tail, command="recovery.blocked/poll-fixture", kind="recovery.blocked",
        body={"state": "outcome_unknown", "detail": "Reply lost"},
    )
    rows = await asyncio.to_thread(turn._headless_approval_snapshot)
    with pytest.raises(UnsettledTurn, match="The pending approval boundary changed"):
        turn._adopt_approval_rows(request, rows)


async def test_headless_approval_poll_pause_wins_over_committed_decision(tmp_path):
    journal, workspace, turn = await _open_headless_review_turn(tmp_path)
    [request] = turn.requests.values()
    reads = _count_read_transactions(journal)

    prepared = prepare_headless_approval(SessionJournal(journal.path.parent), workspace, turn.id)
    cursor = turn.tail
    committed = prepared.decide(cursor, True, arguments_sha256=request["arguments_sha256"])

    with turn.claim():
        receipt = await pause_headless_turn(
            SessionJournal(journal.path.parent), workspace, turn.id, uuid4().hex, committed["sequence"],
        )
    assert receipt["state"] == "queued"

    with pytest.raises(HeadlessPauseQueued, match="Operator pause queued for this turn"):
        await asyncio.to_thread(turn._headless_approval_snapshot)
    assert len(reads) == 1 and turn.approvals == {}

    rows = journal.events(workspace, "coding", turn.id, after=cursor, limit=10)
    assert [event["kind"] for event in rows] == ["approval.decided"]
    assert rows[0]["body"]["request_id"] == request["request_id"]
    assert turn.effects == {} and "0/call" not in turn.approvals
    assert committed["approved"] is True


async def test_prepared_headless_approval_replays_once_for_read_and_decision(tmp_path):
    journal, workspace, turn = await _open_headless_review_turn(tmp_path)
    replays = _count_replays(journal)

    prepared = prepare_headless_approval(journal, workspace, turn.id)
    assert len(replays) == 1
    review = prepared.read()
    assert len(replays) == 1
    [request] = turn.requests.values()
    assert review == {
        **request, "through_seq": turn.tail, "workspace": workspace, "state": "pending",
        "arguments": {"command": "ls"},
    }

    cursor = turn.tail
    receipt = prepared.decide(cursor, True, arguments_sha256=review["arguments_sha256"])
    assert len(replays) == 1
    assert prepared.decide(cursor, True, arguments_sha256=review["arguments_sha256"]) == receipt
    assert len(replays) == 1
    assert receipt == {
        "request_id": request["request_id"], "step": 0, "call_id": "call", "file": None,
        "approved": True, "reviewed_at": cursor, "turn_id": turn.id, "sequence": cursor + 1,
    }
    assert decide_headless_approval(
        journal, workspace, turn.id, request["request_id"], cursor, True,
        arguments_sha256=review["arguments_sha256"],
    ) == receipt


async def test_prepared_headless_approval_retries_idempotently_and_fences_stale_identity(tmp_path):
    journal, workspace, turn = await _open_headless_review_turn(tmp_path)
    replays = _count_replays(journal)
    prepared = prepare_headless_approval(journal, workspace, turn.id)
    cursor = turn.tail
    with pytest.raises(JournalConflict, match="Stale approval cursor"):
        prepared.decide(cursor - 1, True)
    receipt = prepared.decide(cursor, True)
    assert len(replays) == 1
    assert prepared.decide(cursor, True) == receipt
    assert len(replays) == 1
    assert prepared.read()["state"] == "allowed"
    turn.load()
    await turn.add("recovery.blocked", str(turn.tail), state="outcome_unknown", detail="Reply lost")
    with pytest.raises(JournalConflict, match="The approval already has a different decision"):
        prepared.decide(turn.tail, True)

    with pytest.raises(JournalConflict, match="The approval differs from the reviewed proposal"):
        prepared.decide(cursor, True, arguments_sha256="a" * 64)
    with pytest.raises(ValueError, match="Unknown approval request in this turn"):
        prepare_headless_approval(journal, workspace, turn.id, "0" * 32)
    with pytest.raises(ValueError, match="current journal cursor"):
        prepared.decide(cursor, "yes")


async def test_prepared_decision_validates_operator_denials(tmp_path):
    from wairu.sessions.tool_outcomes import OPERATOR_DENIAL_SOURCE

    journal, workspace, turn = await _open_headless_review_turn(tmp_path)
    [request] = turn.requests.values()
    prepared = prepare_headless_approval(journal, workspace, turn.id)
    cursor = turn.tail
    with pytest.raises(ValueError, match="A reason can only accompany an operator denial"):
        prepared.decide(cursor, True, denial_reason="Not safe")
    denied = prepared.decide(cursor, False, denial_reason="Not safe")
    assert denied["approved"] is False and denied["denial_reason"] == "Not safe"
    assert denied["source"] == OPERATOR_DENIAL_SOURCE and "shell_grant" not in denied
    assert prepared.decide(cursor, False, denial_reason="Not safe") == denied
    assert prepared.read()["state"] == "denied"
    assert decide_headless_approval(
        journal, workspace, turn.id, request["request_id"], cursor, False, denial_reason="Not safe",
    ) == denied


async def test_prepared_review_is_detached_from_the_validated_projection(tmp_path):
    journal, workspace, turn = await _open_headless_review_turn(tmp_path)
    prepared = prepare_headless_approval(journal, workspace, turn.id)
    review = prepared.read()
    digest = review["arguments_sha256"]
    review["arguments"]["command"] = "echo cached"
    review["file"] = {"path": "notes.txt", "before": "absent", "after": "draft"}
    cursor = turn.tail
    receipt = prepared.decide(cursor, True)
    assert receipt["approved"] is True
    assert prepared.read()["arguments"] == {"command": "ls"}
    assert prepared.read()["file"] is None
    turn.load()
    assert turn.requests["0/call"]["arguments_sha256"] == digest


async def test_prepared_decision_follows_the_ordinary_path_when_the_journal_advances(tmp_path):
    journal, workspace, turn = await _open_headless_review_turn(tmp_path)
    prepared = prepare_headless_approval(journal, workspace, turn.id)
    [request] = turn.requests.values()
    stale_cursor = turn.tail
    await turn.add("recovery.blocked", str(turn.tail), state="outcome_unknown", detail="Reply lost")
    with pytest.raises(JournalConflict, match="Stale approval cursor"):
        prepared.decide(stale_cursor, True)

    other = prepare_headless_approval(journal, workspace, turn.id)
    concurrent_cursor = turn.tail
    concurrent = decide_headless_approval(
        journal, workspace, turn.id, request["request_id"], concurrent_cursor, True,
        arguments_sha256=request["arguments_sha256"],
    )
    assert other.decide(concurrent_cursor, True, arguments_sha256=request["arguments_sha256"]) == concurrent
