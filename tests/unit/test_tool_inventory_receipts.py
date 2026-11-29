"""Saved tool inventories expose typed evidence and preserve workspace scope."""

import json
from uuid import uuid4

import pytest
from llmcore.models import Tool

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.tool_inventory_receipts import (
    capture_tool_inventory,
    read_tool_inventory,
    valid_tool_inventory,
)


def test_saved_inventory_handles_old_and_selected_attempts_and_verifies_the_receipt(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    turn = uuid4().hex
    workspace = str(tmp_path)

    def append(number, kind, body):
        journal.append(workspace=workspace, parent="owner", stream=turn, category="coding", command=str(number),
                       expected_tail=number - 1, kind=kind, body=body)

    append(1, "turn.opened", {})
    assert read_tool_inventory(journal, workspace, turn)["selected_attempt"] is None
    append(2, "attempt.started", {"step": 1, "private": "private input text"})
    assert read_tool_inventory(journal, workspace, turn)["state"] == "unobserved"
    with pytest.raises(ValueError, match="does not identify an attempt"):
        read_tool_inventory(journal, workspace, turn, 1)

    private = "a private schema default"
    request = Tool(name="read", description=private, parameters={"type": "string", "default": private})
    catalog = [
        {"name": "read", "source": "files", "exposure": "eligible", "risk": "low", "approval": "no per-call prompt"},
        {"name": "shell", "source": "shell", "exposure": "persona blocked", "risk": "high", "approval": "ask"},
    ]
    sources = [
        {"name": "media", "build": "bundled", "profile": "disabled", "platform": "supported",
         "backend": "off in profile", "authentication": "not applicable", "owner_grant": "inactive"},
        {"name": "mcp:index", "build": "MCP SDK installed", "profile": "enabled", "platform": "stdio executable missing",
         "backend": "executable unavailable", "authentication": "not observed", "owner_grant": "no exemptions"},
    ]
    runtime = "a" * 64
    receipt = capture_tool_inventory(runtime, "fixture", "text", [request], catalog, sources)
    assert valid_tool_inventory(receipt)
    append(3, "attempt.not_sent", {"step": 1})
    append(4, "attempt.started", {"step": 1, "tool_inventory": receipt, "completion": {"runtime": runtime}})
    append(5, "attempt.settled", {"step": 1, "text": private})
    before = read_tool_inventory(journal, workspace, turn, 4)
    assert before["selected_attempt"] == 4 and before["through_seq"] == 5 and before["state"] == "captured"
    assert before["outcome"] == "reply recorded" and before["outcome_sequence"] == 5
    assert read_tool_inventory(journal, workspace, turn)["outcome"] == "not sent"
    assert before["attempts"] == [
        {"sequence": 2, "step": 1, "captured": False}, {"sequence": 4, "step": 1, "captured": True},
    ]
    assert receipt["requested"] == [{"name": "read", "definition_sha256": contract_digest(request.model_dump())}]
    assert [row["exposure"] for row in receipt["catalog"]] == ["prepared", "persona blocked"]
    assert receipt["sources"] == sources and private not in json.dumps(before)

    foreign = HostService(journal, str(tmp_path / "foreign"), read_only=True)
    with pytest.raises(HostError) as err:
        foreign.call("turn.tools", {"turn_id": turn, "attempt": 4})
    assert err.value.error["code"] == "not_found"
    append(6, "attempt.started", {"step": 2})
    append(7, "attempt.reconciled", {"step": 2, "attempt_sequence": 4, "text": private})
    with pytest.raises(ValueError, match="belongs to a different start"):
        read_tool_inventory(journal, workspace, turn, 6)
    with journal.transaction(write=True) as db:
        db.execute("UPDATE events SET body=json_set(body,'$.step',7) WHERE stream=? AND seq=4", (turn,))
    with pytest.raises(ValueError, match="attempt receipt failed verification"):
        read_tool_inventory(journal, workspace, turn, 4)


def test_saved_inventory_bounds_large_catalogs_and_keeps_order():
    tools = [Tool(name=f"tool_{index}", description="test", parameters={}) for index in range(140)]
    receipt = capture_tool_inventory("a" * 64, "fixture", "text", tools, [], None)
    assert valid_tool_inventory(receipt)
    assert not receipt["sources_observed"] and receipt["counts"] == {"requested": 140, "catalog": 0, "sources": 0}
    assert [row["name"] for row in receipt["requested"]] == [tool.name for tool in tools[:128]]
    tools[-1] = Tool(name="tool_changed", description="test", parameters={})
    changed = capture_tool_inventory("a" * 64, "fixture", "text", tools, [], None)
    assert changed["requested"] == receipt["requested"] and changed["request_sha256"] != receipt["request_sha256"]
