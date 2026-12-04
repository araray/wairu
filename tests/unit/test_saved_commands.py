"""Check recorded shell selectors, result provenance, and the read boundary."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from llmcore.models import Message

from wairu.sessions.saved_commands import (
    MAX_SAVED_COMMANDS,
    SavedCommandReader,
    command_text_allowed,
    saved_command_roster,
    shell_evidence_allowed,
    valid_saved_command_roster,
)
from wairu.sessions.tool_dispatch import format_tool_result_content


def recorded_commands(commands):
    turn = SimpleNamespace(id="a" * 32, steps={}, results={}, result_sequences={}, compact_feedback={},
                           offloaded_feedback={}, saved_command_refs={}, call_key=lambda step, call: (step, call),
                           workspace="/recorded/checkout", opened={"required_check": commands[0]})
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
