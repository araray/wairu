"""Check recorded shell selectors, result provenance, and the read boundary."""

import json
import os
import shlex
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
from llmcore.models import Message

from wairu.sessions.required_check import (
    HEADLESS_CHECKPOINT_TURN_VERSION,
    INTERACTIVE_REQUIRED_CHECK_TURN_VERSION,
    OPTIONAL_PREVIEW_EVIDENCE_POLICY_OFFSET,
    REQUIRED_CHECK_TIMEOUT_EVIDENCE_POLICY_OFFSET,
    REQUIRED_CHECK_TEXT_READ_EVIDENCE_VERSION,
    REQUIRED_CHECK_TURN_VERSION,
    VERIFIER_ARGUMENTS_NOTE,
    base_check_evidence_policy,
    check_reminder_needed,
    focused_correction_editor,
    matches_turn_verifier_call,
    matches_verifier_call,
    required_check_annotation,
    required_check_evidence_version,
    scoped_verifier_schema,
    valid_required_check_evidence,
    verifier_arguments,
    verifier_prompt_command,
)
from wairu.sessions.saved_commands import (
    MAX_SAVED_COMMANDS,
    SavedCommandReader,
    approval_evidence_allowed,
    command_text_allowed,
    saved_command_roster,
    shell_command_evidence_allowed,
    shell_evidence_allowed,
    valid_saved_command_roster,
)
from wairu.sessions.saved_text_reads import active_saved_evidence_cut
from wairu.sessions.tool_dispatch import _validate_coding_group, format_tool_result_content


def test_later_feedback_retry_keeps_only_its_bound_history_reader_scope():
    earlier = {"sequence": 11, "handoff": {"source_digest": "sha256:" + "a" * 64},
               "saved_text_reads": [{"ref": "page"}]}
    later = {"sequence": 24, "feedback": {"call": "shorter output"}}
    turn = SimpleNamespace(
        opened={"worker": {}, "compaction": {"rolling_reopen_text_reads": True}},
        provider_attempt={"context_retry_sequence": 24, "context_handoff_sequence": 11},
        context_retry=later, context_retry_handoff=earlier, rolling_cut=None,
    )

    cut, origin = active_saved_evidence_cut(turn)
    assert cut == {**earlier, "source_digest": earlier["handoff"]["source_digest"]}
    assert origin == "context_retry_sequence"

    turn.provider_attempt["context_handoff_sequence"] = 10
    assert active_saved_evidence_cut(turn)[0] == {}


def test_coordination_review_accepts_receipt_ids_and_rejects_credential_fields(monkeypatch):
    monkeypatch.setenv("FIXTURE_TOKEN", "fixture-opaque-credential")
    client = SimpleNamespace(config={})
    assert approval_evidence_allowed(client, {"question": "Inspect the earlier result.",
                                             "roster": "a" * 64, "budget": "f" * 32})
    assert not approval_evidence_allowed(client, {"options": ["Use fixture-opaque-credential"]})
    assert not approval_evidence_allowed(client, {"question": "Use Authorization: Bearer b8261da4"})
    assert not approval_evidence_allowed(client, {"api_key": "unknown"})


@pytest.mark.skipif(os.name != "posix", reason="POSIX executable path recovery")
def test_reviewed_shell_admits_only_the_exact_active_executable_prefix(monkeypatch):
    executable = "/mnt/workspace/runtime/buildagents/primary/wairu/python"
    monkeypatch.setattr(sys, "executable", executable)
    command = f"{executable} -B script.py"
    assert not shell_evidence_allowed(None, command)
    assert shell_command_evidence_allowed(None, command)
    assert shell_command_evidence_allowed(None, f'"{executable}" -B script.py')
    assert not shell_command_evidence_allowed(None, f"{executable}-other script.py")
    assert not shell_command_evidence_allowed(None, f"echo {executable}")
    assert not shell_command_evidence_allowed(None, f"{executable} --token private")
    assert not shell_command_evidence_allowed(None, f"{executable} {'A' * 40}")
    with monkeypatch.context() as scoped:
        scoped.setenv("FIXTURE_TOKEN", "primary/wairu")
        assert not shell_command_evidence_allowed(None, command)
    with monkeypatch.context() as scoped:
        quoted = executable.replace("primary", "pri'mary")
        scoped.setattr(sys, "executable", quoted)
        command = f"{shlex.quote(quoted)} script.py"
        assert shell_command_evidence_allowed(None, command)
        scoped.setenv("FIXTURE_TOKEN", "pri'mary/wairu")
        assert not shell_command_evidence_allowed(None, command)
    opaque_part = f"/mnt/workspace/{'A' * 40}/python"
    monkeypatch.setattr(sys, "executable", opaque_part)
    assert not shell_command_evidence_allowed(None, f"{opaque_part} script.py")


def recorded_commands(commands):
    turn = SimpleNamespace(id="a" * 32, steps={}, results={}, result_sequences={}, compact_feedback={},
                           offloaded_feedback={}, saved_command_refs={}, call_key=lambda step, call: (step, call),
                           workspace="/recorded/checkout", opened={"required_check": commands[0]},
                           approvals={}, effects={}, effect_sequences={})
    messages = []
    for step, command in enumerate(commands):
        arguments = {"command": command}
        call = {"name": "run_command", "id": "repeat", "arguments": arguments}
        assistant = Message(id=f"a-{step}", role="assistant", content="", tool_calls=[{
            "id": call["id"], "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(arguments)},
        }])
        result = {"tool_name": "run_command", "call_id": "repeat", "success": True, "result": {
            "returncode": step, "stdout": f"stdout from build {step}", "stderr": "", "timed_out": step == 2,
        }}
        feedback = Message(id=f"r-{step}", role="tool", tool_call_id="repeat", content=format_tool_result_content(result))
        messages.extend((assistant, feedback))
        key = turn.call_key(step, "repeat")
        turn.steps[step] = {"request_id": assistant.id, "calls": [call]}
        turn.results[key] = {"shell_completion": step + 10, "result": result, "local_shell_workspace": turn.workspace}
        turn.result_sequences[key] = step + 50
    return turn, messages


def test_verifier_prompt_arguments_matches_verifier_arguments_contract():
    command = 'echo "build  stage"  done'
    cases = [
        {},
        {"required_check_timeout": 240},
        {"required_check_tail_lines": 5},
        {"required_check_timeout": 240, "required_check_tail_lines": 5},
    ]
    expected_options = [
        set(),
        {"timeout"},
        {"output_tail_lines"},
        {"timeout", "output_tail_lines"},
    ]
    for case_options, option_keys in zip(cases, expected_options):
        opening = dict(required_check=command, **case_options)
        rendered = verifier_prompt_command(command, opening.get("required_check_tail_lines"),
                                           opening.get("required_check_timeout"))
        prompt_command, _, prompt_json = rendered.partition("\n\n")
        assert json.loads(prompt_command) == command
        assert prompt_json.startswith(VERIFIER_ARGUMENTS_NOTE)
        decoded = json.loads(prompt_json[len(VERIFIER_ARGUMENTS_NOTE):])
        assert decoded == verifier_arguments(opening, command)
        assert decoded["command"] == command
        assert set(decoded) == {"command", *option_keys}

    other = "make other-check"
    other_opening = dict(required_check="make other-check")
    other_rendered = verifier_prompt_command(other, other_opening.get("required_check_tail_lines"),
                                             other_opening.get("required_check_timeout"))
    other_json = json.loads(other_rendered.partition("\n\n")[2][len(VERIFIER_ARGUMENTS_NOTE):])
    assert other_json == verifier_arguments(opening, other)
    assert verifier_arguments(opening, other) == {"command": other}


def test_verifier_shell_scope_distinguishes_the_exact_argument_sets():
    opening = {"required_check": "make verify", "required_check_timeout": 30, "required_check_tail_lines": 2,
               "checkpoints": [{"after_rounds": 3, "ready_after": "make ready", "command": "make smoke"}]}
    schema, _ = scoped_verifier_schema(opening)
    assert schema["properties"]["command"]["enum"] == ["make verify", "make smoke", "make ready"]
    catalog = {"run_command": schema}

    def verify(arguments):
        _validate_coding_group([{"name": "run_command", "arguments": arguments}], catalog, verifier_opening=opening)

    verify({"command": "make verify", "timeout": 30, "output_tail_lines": 2})
    verify({"command": "make smoke"})
    verify({"command": "make ready"})
    for invalid in ({"command": "make other"}, {"command": "make verify"}, {"command": "make smoke", "timeout": 30},
                    {"command": "make verify", "timeout": 30.0, "output_tail_lines": 2}):
        with pytest.raises(ValueError):
            verify(invalid)


def cut_for(turn, messages, digest="sha256:" + "f" * 64):
    entries = saved_command_roster(turn, messages, digest)
    return {"sequence": 200, "step": len(messages) + 1, "source_digest": digest,
            "source_ids": [message.id for message in messages], "saved_commands": entries,
            "text": "\n".join(json.dumps({"source": entry["source"], "result_for": entry["call_id"],
                                          "saved_command": entry["ref"]}) for entry in entries)}


def test_roster_keeps_the_verifier_and_recent_exact_local_receipts():
    turn, messages = recorded_commands([f"make check-{i}" for i in range(25)])
    turn.results[24, "repeat"].pop("local_shell_workspace")
    messages[-3].content = "unmatched tool feedback"
    cut = cut_for(turn, messages)
    entries = cut["saved_commands"]
    assert len(entries) == MAX_SAVED_COMMANDS
    assert [entry["step"] for entry in entries] == [0, *range(8, 23)]
    assert valid_saved_command_roster(turn, cut)
    assert not saved_command_roster(turn, [messages[0], messages[3]], cut["source_digest"])
    tampered = deepcopy(cut)
    tampered["saved_commands"][0]["receipt"] += 1
    assert not valid_saved_command_roster(turn, tampered)
    tampered = deepcopy(cut)
    tampered["text"] = tampered["text"].replace('"result_for": "repeat"', '"result_for": "different"', 1)
    assert not valid_saved_command_roster(turn, tampered)


def test_shell_evidence_checks_active_config_and_disallowed_environment_credentials(monkeypatch):
    client = SimpleNamespace(config={"providers": {"openrouter": {"api_key": "masked fixture value"}}})
    monkeypatch.setenv("OPENROUTER_API_KEY_NEW", "another fixture value")
    assert not shell_evidence_allowed(client, "make", "printed another fixture value")
    assert not shell_evidence_allowed(client, "echo masked fixture value")
    assert shell_evidence_allowed(client, "make", "Build succeeded.")


async def test_saved_command_reads_exact_pages_and_rechecks_projection_and_secret_grants():
    turn, messages = recorded_commands(["make 'café'", "make unit", "make slow"])
    cut = turn.rolling_cut = cut_for(turn, messages)
    turn.provider_attempt = {"rolling_cut_sequence": cut["sequence"]}
    enabled = True
    known = set()
    reader = SavedCommandReader(turn, lambda: enabled, lambda text: command_text_allowed(text, known))
    first, _, slow = cut["saved_commands"]
    page = await reader.read(first["ref"])
    assert page["data"] == "make 'café'" and page["cwd"] == turn.workspace and page["exit_code"] == 0
    split = await reader.read(first["ref"], offset=9, limit=1)
    assert split["encoding"] == "base64" and split["next_offset"] == 10
    feedback = await reader.read(slow["ref"], part="feedback")
    assert feedback["timed_out"] is True and "stdout from build 2" in feedback["data"]

    with pytest.raises(ValueError, match="selector is unavailable"):
        await reader.read("0" * 32)
    known.add("stdout from build 0")
    with pytest.raises(ValueError, match="secret handling"):
        await reader.read(first["ref"], part="feedback", offset=0, limit=1)
    known.clear()
    known.add("café")
    with pytest.raises(ValueError, match="secret handling"):
        await reader.read(first["ref"], limit=1)
    enabled = False
    with pytest.raises(ValueError, match="selector is unavailable"):
        await reader.read(first["ref"])
    enabled = True
    turn.rolling_cut = cut_for(turn, messages, digest="sha256:" + "1" * 64)
    turn.rolling_cut["sequence"] += 1
    with pytest.raises(ValueError, match="selector is unavailable"):
        await reader.read(first["ref"])
    current = turn.rolling_cut["saved_commands"][0]["ref"]
    with pytest.raises(ValueError, match="selector is unavailable"):
        await reader.read(current)
    turn.provider_attempt = {"rolling_cut_sequence": turn.rolling_cut["sequence"]}
    known.clear()
    assert (await reader.read(current))["data"] == "make 'café'"
    assert not command_text_allowed("utility --password 'synthetic value'")


async def test_saved_command_selector_continues_across_cuts_for_the_same_receipt():
    turn, messages = recorded_commands(["make 'café'", "make unit", "make slow"])
    prior = turn.rolling_cut = cut_for(turn, messages)
    prior_refs = [entry["ref"] for entry in prior["saved_commands"]]
    # A later cut keeps the same receipts but issues new selectors for its own digest.
    current = cut_for(turn, messages, digest="sha256:" + "1" * 64)
    current["sequence"] = prior["sequence"] + 1
    turn.saved_command_refs = {entry["ref"]: entry["receipt"] for entry in prior["saved_commands"]}
    turn.rolling_cut = current
    enabled, known = True, set()
    reader = SavedCommandReader(turn, lambda: enabled, lambda text: command_text_allowed(text, known))

    # The attempt is still bound to the new cut, so the older selector resolves
    # through the derived binding to the same receipt and echoes the requested ref.
    turn.provider_attempt = {"rolling_cut_sequence": current["sequence"]}
    page = await reader.read(prior_refs[0])
    assert page["ref"] == prior_refs[0] and page["result_sequence"] == current["saved_commands"][0]["receipt"]
    assert page["data"] == "make 'café'" and page["cwd"] == turn.workspace

    # Without the derived bindings from replaying the validated rosters, a cold
    # reader must not accept the stale selector.
    turn.saved_command_refs = {}
    with pytest.raises(ValueError, match="selector is unavailable"):
        await reader.read(prior_refs[0])
    turn.saved_command_refs = {entry["ref"]: entry["receipt"] for entry in prior["saved_commands"]}

    # An attempt bound to the earlier cut stays rejected.
    turn.provider_attempt = {"rolling_cut_sequence": prior["sequence"]}
    with pytest.raises(ValueError, match="selector is unavailable"):
        await reader.read(prior_refs[0])
    turn.provider_attempt = {"rolling_cut_sequence": current["sequence"]}

    # An unknown ref never resolves, even with bindings present.
    with pytest.raises(ValueError, match="selector is unavailable"):
        await reader.read("b" * 32)

    # Once the bound receipt is evicted from the current roster, the prior
    # selector stops resolving; current selectors only work for live receipts.
    evicted = deepcopy(current)
    evicted["saved_commands"] = current["saved_commands"][1:]
    evicted["text"] = "\n".join(json.dumps({"source": entry["source"], "result_for": entry["call_id"],
                                            "saved_command": entry["ref"]})
                               for entry in evicted["saved_commands"])
    turn.rolling_cut = evicted
    with pytest.raises(ValueError, match="selector is unavailable"):
        await reader.read(prior_refs[0])

    # Receipts that the current roster still carries keep resolving through their
    # prior selectors even after another receipt was evicted.
    feedback = await reader.read(prior_refs[1], part="feedback")
    assert "stdout from build 1" in feedback["data"] and feedback["result_sequence"] == 51

    # Denied grants and secret-bearing reads stay rejected for historical selectors.
    turn.rolling_cut = current
    enabled = False
    with pytest.raises(ValueError, match="selector is unavailable"):
        await reader.read(prior_refs[0])
    enabled = True
    known.add("café")
    with pytest.raises(ValueError, match="secret handling"):
        await reader.read(prior_refs[0], limit=1)


def annotated_cut(turn, messages, annotation):
    digest = "sha256:" + "f" * 64
    entries = saved_command_roster(turn, messages, digest)
    quotes = []
    for entry in entries:
        quote = {"source": entry["source"], "result_for": entry["call_id"], "saved_command": entry["ref"]}
        if annotation and entry["ref"] == annotation[0]:
            quote["required_check"] = annotation[1]
        quotes.append(json.dumps(quote))
    return {"sequence": 200, "step": len(messages) + 1, "source_digest": digest,
            "source_ids": [message.id for message in messages], "saved_commands": entries,
            "text": "\n".join(quotes)}


def test_required_check_annotation_quotes_the_exact_latest_receipt():
    turn, messages = recorded_commands(["make build", "make check"])
    turn.opened = {"required_check": "make check"}
    digest = "sha256:" + "f" * 64
    roster = saved_command_roster(turn, messages, digest)
    annotation = required_check_annotation(turn, roster)
    ref, seen = annotation
    entry = next(row for row in roster if row["ref"] == ref)
    assert (entry["step"], entry["receipt"]) == (1, 51)
    assert seen == {"status": "failed", "step": 1, "result_sequence": 51, "exit_code": 1, "timed_out": False}

    assert valid_saved_command_roster(turn, annotated_cut(turn, messages, annotation))

    # A changed status or receipt is refused during cut replay.
    for key, value in (("status", "passed"), ("result_sequence", 1)):
        forged = annotated_cut(turn, messages, annotation)
        forged["text"] = forged["text"].replace(
            f'"{key}": {json.dumps(seen[key])}', f'"{key}": {json.dumps(value)}', 1)
        assert not valid_saved_command_roster(turn, forged)

    # Without the annotation the old cut shape stays valid, but a different
    # roster receipt cannot carry the annotation.
    unannotated = annotated_cut(turn, messages, None)
    assert valid_saved_command_roster(turn, unannotated)
    misattributed = deepcopy(unannotated)
    first = json.loads(misattributed["text"].splitlines()[0])
    first["required_check"] = seen
    misattributed["text"] = json.dumps(first) + "\n" + "\n".join(misattributed["text"].splitlines()[1:])
    assert not valid_saved_command_roster(turn, misattributed)

    # A different same-text shell call is not the required check: the exact
    # configured verifier arguments pick the prioritized receipt.
    turn.opened = {"required_check": "make check", "required_check_timeout": 240}
    for step, timeout in ((0, 60), (1, 240)):
        turn.steps[step]["calls"][0]["arguments"]["timeout"] = timeout
        assistant = next(m for m in messages if m.role == "assistant" and m.id == f"a-{step}")
        assistant.tool_calls[0]["function"]["arguments"] = json.dumps({"command": "make check", "timeout": timeout})
    roster = saved_command_roster(turn, messages, digest)
    assert roster[0]["step"] == 1
    assert required_check_annotation(turn, roster)[0] == roster[0]["ref"]


def test_roster_admits_an_output_tail_lines_verifier_argument():
    turn, messages = recorded_commands(["make check"])
    turn.opened = {"required_check": "make check", "required_check_tail_lines": 40}
    turn.steps[0]["calls"][0]["arguments"]["output_tail_lines"] = 40
    messages[0].tool_calls[0]["function"]["arguments"] = json.dumps({"command": "make check", "output_tail_lines": 40})
    roster = saved_command_roster(turn, messages, "sha256:" + "f" * 64)
    assert [entry["step"] for entry in roster] == [0]
    assert required_check_annotation(turn, roster)[0] == roster[0]["ref"]


def test_annotation_without_a_configured_verifier_is_none():
    turn, messages = recorded_commands(["make build", "make check"])
    turn.opened = {}
    roster = saved_command_roster(turn, messages, "sha256:" + "f" * 64)
    assert roster
    assert required_check_annotation(turn, roster) is None


def test_annotation_rejects_forged_field_types():
    turn, messages = recorded_commands(["make build", "make check"])
    turn.opened = {"required_check": "make check"}
    cut = annotated_cut(turn, messages, required_check_annotation(
        turn, saved_command_roster(turn, messages, "sha256:" + "f" * 64)))
    assert valid_saved_command_roster(turn, cut)
    # Canonical JSON comparison keeps Python equality booleans from passing:
    # a bool exit code, a numeric timed_out flag and a float receipt sequence
    # are all distinct JSON values.
    for old, new in (("\"exit_code\": 1", "\"exit_code\": true"),
                     ("\"timed_out\": false", "\"timed_out\": 0"),
                     ("\"result_sequence\": 51", "\"result_sequence\": 51.0")):
        forged = deepcopy(cut)
        assert old in forged["text"]
        forged["text"] = forged["text"].replace(old, new, 1)
        assert not valid_saved_command_roster(turn, forged)


def test_annotation_quote_without_a_selector_is_rejected():
    turn, messages = recorded_commands(["make build", "make check"])
    turn.opened = {"required_check": "make check"}
    roster = saved_command_roster(turn, messages, "sha256:" + "f" * 64)
    annotation = required_check_annotation(turn, roster)
    corrupted = annotated_cut(turn, messages, annotation)
    lines = corrupted["text"].splitlines()
    target = next(line for line in lines if annotation[0] in line)
    corrupted["text"] = "\n".join(line.replace(annotation[0], "") if line is target else line for line in lines)
    assert not valid_saved_command_roster(turn, corrupted)


def test_roster_pins_the_exact_verifier_beyond_capacity():
    turn, messages = recorded_commands(
        ["make check", "make check", *(f"make target-{i}" for i in range(17))])
    turn.opened = {"required_check": "make check", "required_check_timeout": 240}
    turn.steps[0]["calls"][0]["arguments"]["timeout"] = 240
    messages[0].tool_calls[0]["function"]["arguments"] = json.dumps({"command": "make check", "timeout": 240})
    # A later same-text call under a different configuration is not the verifier.
    turn.steps[1]["calls"][0]["arguments"]["timeout"] = 60
    messages[2].tool_calls[0]["function"]["arguments"] = json.dumps({"command": "make check", "timeout": 60})
    cut = cut_for(turn, messages)
    entries = cut["saved_commands"]
    assert len(entries) == MAX_SAVED_COMMANDS
    assert entries[0]["step"] == 0
    assert [entry["step"] for entry in entries[1:]] == list(range(4, len(turn.steps)))
    annotation = required_check_annotation(turn, entries)
    assert annotation is not None and annotation[0] == entries[0]["ref"]
    assert valid_saved_command_roster(turn, annotated_cut(turn, messages, annotation))
    assert valid_saved_command_roster(turn, cut)


def preview_turn(opening):
    turn, _ = recorded_commands(["make check", "make other"])
    turn.opened = {"required_check": "make check", **opening}
    turn.checkpoints = set()
    turn.check_reminder_step = None
    return turn


def preview_call(arguments):
    return {"name": "run_command", "id": "preview", "arguments": arguments}


@pytest.mark.asyncio
async def test_automatic_verification_needs_a_repair_only_while_the_candidate_is_still_changed(monkeypatch):
    from wairu.sessions import required_edits
    from wairu.sessions.required_check import check_still_needs_repair

    turn, _ = recorded_commands(["make check"])
    turn.opened.update(version=HEADLESS_CHECKPOINT_TURN_VERSION, observe_required_check_edits=True)
    turn.ordinary_tool_round_limit = 4
    key = (0, "repeat")
    approved = {"path": "answer.py", "result_sequence": 8, "state": "after"}
    changed = {**approved, "state": "diverged"}
    turn.effects[key] = {"required_edit_inputs": [approved]}
    turn.results[key]["required_edit_inputs"] = [changed]
    current = [changed]
    monkeypatch.setattr(required_edits, "observe_verifier_edits", lambda _turn: current)
    assert check_reminder_needed(turn)
    assert await check_still_needs_repair(turn)
    current[0] = approved
    assert not await check_still_needs_repair(turn)
    current[0] = changed
    turn.effect_sequences[1, "edit"] = turn.result_sequences[key] + 1
    assert not await check_still_needs_repair(turn)


def test_timeout_recheck_uses_the_admitted_policy_and_a_later_effect():
    turn, _ = recorded_commands(["make check"])
    turn.ordinary_tool_round_limit = 4
    turn.opened.update(version=HEADLESS_CHECKPOINT_TURN_VERSION, required_check_timeout=3)
    check = (0, "repeat")
    turn.steps[0]["calls"][0]["arguments"]["timeout"] = 3
    turn.results[check]["result"]["result"].update(returncode=-1, timed_out=True)
    evidence = required_check_evidence_version(turn.opened["version"], timeout=True, optional_preview=True)
    turn.opened["required_check_evidence"] = evidence

    assert valid_required_check_evidence(turn.opened)
    assert not valid_required_check_evidence({**turn.opened, "version": REQUIRED_CHECK_TURN_VERSION})
    assert not check_reminder_needed(turn)

    later = (1, "read-or-edit")
    turn.effect_sequences[later] = turn.result_sequences[check] + 1
    turn.effects[later] = {"proof": {"local_read": True}}
    assert not check_reminder_needed(turn)
    turn.effects[later] = {"proof": {"local_read": False}}
    assert check_reminder_needed(turn)

    # This is the saved evidence value on the previous timed-out opening.
    turn.opened["required_check_evidence"] = 631
    assert valid_required_check_evidence(turn.opened)
    assert not check_reminder_needed(turn)


def test_scheduled_verifier_takes_precedence_over_a_focused_correction():
    turn = preview_turn({
        "version": HEADLESS_CHECKPOINT_TURN_VERSION,
        "repair_reserve_correction": True,
        "headless_repair_focus": {"editor": "patch_file"},
    })
    turn.ordinary_tool_round_limit = 5
    turn.checkpoints = {0}
    turn.results[0, "repeat"]["result"]["result"]["returncode"] = 1

    assert focused_correction_editor(turn, 4) == "patch_file"
    turn.check_reminder_step = 4
    assert focused_correction_editor(turn, 4) is None


@pytest.mark.parametrize("colored", [False, True])
def test_focused_repair_compares_complete_pytest_failures_without_elapsed_time(colored):
    from wairu.sessions.repair_focus import repeated_failure_basis

    node = "test_quote.py::test_discount"
    header = "====== short test summary info ======\n"
    def failure(elapsed, *, assertion="assert 34 == 30", stderr="", cases=True):
        summary = f"1 failed, 1 passed in {elapsed}"
        if colored:
            summary = f"\x1b[31m{summary}\x1b[0m"
        return {"tool_name": "run_command", "success": True, "result": {
            "returncode": 1, "timed_out": False, "stderr": stderr,
            "stdout": f"E    {assertion}\n{header}FAILED {node} - {assertion}\n{summary}\n",
            **({"pytest_failed_cases": [node]} if cases else {}),
        }}

    prior = failure("0.03s")
    assert repeated_failure_basis(prior, prior) == "exact"
    assert repeated_failure_basis(failure("61.51s (0:01:01)"), prior) == "pytest_elapsed_only"
    assert repeated_failure_basis(failure("0.21s", assertion="assert 35 == 30"), prior) is None
    assert repeated_failure_basis(failure("0.21s", stderr="Different diagnostic\n"), prior) is None
    assert repeated_failure_basis(failure("0.21s", cases=False), prior) is None
    incomplete = failure("0.21s")
    incomplete["result"]["output_artifacts"] = {"stdout": {"retained_bytes": 4}}
    assert repeated_failure_basis(incomplete, prior) is None


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_focused_correction_reconstructs_only_revision_verified_source(ending):
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.repair_focus import focused_correction_text

    path = "/recorded/checkout/answer.py"
    lines = ["first", "value = 'old'", "last"]
    before = ending.join(lines) + ending
    after = before.replace("'old'", "'new'")
    page = {"path": path, "revision": byte_revision(before.encode()), "offset": 1, "total_lines": len(lines),
            "lines": [f"{number}|{line}" for number, line in enumerate(lines, 1)], "truncated": False}
    revision = byte_revision(after.encode())
    source = {"path": "answer.py", "revision": revision, "edit_result_sequence": 20}
    proof = {"path": path, "before": page["revision"], "after": revision}
    call = {"id": "patch", "name": "patch_file", "arguments": {"old_string": "'old'", "new_string": "'new'"}}
    key = (2, "patch")
    turn = SimpleNamespace(
        opened={"repair_correction_source_bytes": 4096}, result_sequences={key: 20},
        results={key: {"step": 2, "executed": True, "result": {
            "call_id": "patch", "tool_name": "patch_file", "success": True, "result": {"revision": revision},
        }}}, approvals={key: {"approved": True}}, effects={key: {"proof": proof}}, steps={2: {"calls": [call]}},
    )

    assert focused_correction_text(turn, page, source) == after
    assert focused_correction_text(turn, {**page, "truncated": True}, source) is None
    assert focused_correction_text(turn, {**page, "lines": [*page["lines"][:-1], "3|other"]}, source) is None
    turn.opened["repair_correction_source_bytes"] = len(after.encode()) - 1
    assert focused_correction_text(turn, page, source) is None
    turn.opened["repair_correction_source_bytes"] = 4096
    call["arguments"]["new_string"] = "'unsettled'"
    assert focused_correction_text(turn, page, source) is None


def test_verifier_shell_defaults_match_only_unpinned_ordinary_steps():
    turn = preview_turn({})
    args = {"command": "make check", "timeout": 0, "output_tail_lines": 0}
    call = preview_call(dict(args))
    assert matches_turn_verifier_call(turn, 0, call)
    assert call["arguments"] == args
    for key in ("timeout", "output_tail_lines"):
        assert matches_turn_verifier_call(turn, 0, preview_call({"command": "make check", key: 0}))
        for value in (False, 0.0, -1, 1):
            assert not matches_turn_verifier_call(turn, 0, preview_call({**args, key: value}))
    assert not matches_turn_verifier_call(turn, 0, preview_call({**args, "command": "make check extra"}))
    assert not matches_turn_verifier_call(turn, 0, preview_call({**args, "other": 0}))
    turn.checkpoints = {1}
    turn.check_reminder_step = 2
    assert not matches_turn_verifier_call(turn, 1, call)
    assert not matches_turn_verifier_call(turn, 2, call)
    for key in ("required_check_timeout", "required_check_tail_lines"):
        assert not matches_turn_verifier_call(preview_turn({key: 10}), 0, call)


def test_optional_preview_tail_matches_only_ordinary_steps():
    opening = {
        "version": REQUIRED_CHECK_TURN_VERSION,
        "required_check_timeout": 240,
        "required_check_evidence": required_check_evidence_version(
            REQUIRED_CHECK_TURN_VERSION, (), timeout=True, optional_preview=True),
    }
    turn = preview_turn(opening)
    tail = {"command": "make check", "timeout": 240, "output_tail_lines": 60}
    exact = {"command": "make check", "timeout": 240}
    # The bounded preview tail is accepted on an ordinary step.
    assert matches_turn_verifier_call(turn, 0, preview_call(tail))
    # The strict replay match still wins for an exact call.
    assert matches_turn_verifier_call(turn, 0, preview_call(exact))
    # Pinned mismatches fail: a different timeout, another extra option,
    # and a tail outside the valid range.
    assert not matches_turn_verifier_call(turn, 0, preview_call({**tail, "timeout": 241}))
    assert not matches_turn_verifier_call(turn, 0, preview_call({**tail, "cwd": " elsewhere"}))
    assert not matches_turn_verifier_call(turn, 0, preview_call({"command": "make check", "timeout": 240,
                                                                "output_tail_lines": -1}))
    # The reserved check step (the check reminder) never gets the fallback.
    turn.check_reminder_step = 1
    assert not matches_turn_verifier_call(turn, 1, preview_call(tail))
    turn.check_reminder_step = None
    # A checkpoint step never gets the fallback either.
    turn.checkpoints = {1}
    assert not matches_turn_verifier_call(turn, 1, preview_call(tail))
    turn.checkpoints = set()


def test_optional_preview_fails_under_old_evidence_and_old_scopes_survive():
    old_opening = {
        "version": REQUIRED_CHECK_TURN_VERSION,
        "required_check_timeout": 240,
        "required_check_evidence": required_check_evidence_version(REQUIRED_CHECK_TURN_VERSION, (), timeout=True),
    }
    turn = preview_turn(old_opening)
    tail = {"command": "make check", "timeout": 240, "output_tail_lines": 60}
    # Old timeout evidence keeps strict replay matching only.
    assert not matches_turn_verifier_call(turn, 0, preview_call(tail))
    assert matches_verifier_call(preview_call({"command": "make check", "timeout": 240}),
                                 "make check", opening=turn.opened)
    # The old tail-lines scope is unchanged.
    tail_opening = {"version": REQUIRED_CHECK_TURN_VERSION, "required_check_tail_lines": 5,
                    "required_check_evidence": required_check_evidence_version(
                        REQUIRED_CHECK_TURN_VERSION, (), timeout=False)}
    tail_turn = preview_turn(tail_opening)
    tail_turn.opened = {"required_check": "make check", "required_check_tail_lines": 5}
    assert matches_verifier_call(preview_call({"command": "make check", "output_tail_lines": 5}),
                                 "make check", opening=tail_turn.opened)
    assert not matches_verifier_call(preview_call({"command": "make check", "output_tail_lines": 60}),
                                     "make check", opening=tail_turn.opened)


def test_optional_preview_evidence_decoding():
    base = required_check_evidence_version(REQUIRED_CHECK_TURN_VERSION, (), timeout=True)
    preview = required_check_evidence_version(
        REQUIRED_CHECK_TURN_VERSION, (), timeout=True, optional_preview=True)
    assert preview == base + OPTIONAL_PREVIEW_EVIDENCE_POLICY_OFFSET
    # Without timeout the optional offset is never applied.
    assert required_check_evidence_version(
        REQUIRED_CHECK_TURN_VERSION, (), optional_preview=True) == required_check_evidence_version(
        REQUIRED_CHECK_TURN_VERSION, ())
    headless = {"version": REQUIRED_CHECK_TURN_VERSION, "required_check_timeout": 240,
                "required_check_evidence": preview}
    assert base_check_evidence_policy(headless) == REQUIRED_CHECK_TEXT_READ_EVIDENCE_VERSION
    assert valid_required_check_evidence(headless)
    # A pinned tail-line setting rejects the optional-preview opening ID.
    assert not valid_required_check_evidence({**headless, "required_check_tail_lines": 5})
    # Interactive turn versions reject the optional-preview opening ID.
    assert not valid_required_check_evidence({**headless, "version": INTERACTIVE_REQUIRED_CHECK_TURN_VERSION})
    # The timeout-only ID still requires a timeout.
    timeout_only = headless["required_check_evidence"] - OPTIONAL_PREVIEW_EVIDENCE_POLICY_OFFSET
    assert valid_required_check_evidence({**headless, "required_check_evidence": timeout_only})
    no_timeout = {key: value for key, value in headless.items() if key != "required_check_timeout"}
    assert not valid_required_check_evidence({**no_timeout, "required_check_evidence": timeout_only})
    # Non-evidence and unknown IDs stay rejected.
    assert not valid_required_check_evidence({**headless, "required_check_evidence": "preview"})
    assert not valid_required_check_evidence({**headless, "required_check_evidence": timeout_only
                                              + REQUIRED_CHECK_TIMEOUT_EVIDENCE_POLICY_OFFSET})
