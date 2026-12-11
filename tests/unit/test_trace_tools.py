"""Tool catalog transitions preserve capture boundaries and privacy."""

import json
import shlex

import pytest
from typer.testing import CliRunner

from tests.unit.test_trace_context import manifest, write_context_trace
from wairu.cli.main import app
from wairu.sessions.trace import inspect_trace_command
from wairu.sessions.trace_context import validate_manifest
from wairu.sessions.trace_export import export_shareable_trace
from wairu.sessions.trace_tools import format_tool_surfaces, inspect_tool_surfaces


def tool(position, name, identity, revision=1):
    return [position, name, f"{identity:032x}" if identity is not None else None,
            f"{revision + 100:032x}" if revision is not None else None]


def attempt(number, *tools, **scope):
    return {
        "provider_attempt": f"{number + 1000:032x}", "attempt": number, "route_ordinal": 1,
        "configured_instance": "fixture", "model": "small", "outcome": "returned",
        "context_manifest": manifest([], list(tools)), **scope,
    }


def trace(*attempts):
    return {"context_comparison": True, "closed": True, "provider_attempts": list(attempts)}


def test_revisions_and_changes_follow_the_observed_identity():
    report = trace(
        attempt(1, tool(1, "read_file", 1), tool(2, None, 3)),
        attempt(2, tool(1, "grep", 2), tool(2, "read_file", 1, revision=2)),
        attempt(3, tool(1, None, 3), tool(2, "read_file", 1)),
    )
    audit = inspect_tool_surfaces(report)
    first, second, third = audit["attempts"]
    assert second["previous_attempt"] == 1 and third["previous_attempt"] == 2
    revised, removed, added = second["changes"]
    assert revised["change"] == "declaration_changed"
    assert revised["before"]["reference"] == revised["after"]["reference"] == "1.1"
    assert revised["after"]["declaration_revision"] == 2
    assert removed["change"] == "removed" and removed["before"]["reference"] == "1.2"
    assert added["change"] == "added" and added["after"]["label"] == "grep"
    assert third["catalog"]["declarations"][0]["reference"] == "1.2"
    assert third["catalog"]["declarations"][1]["declaration_revision"] == 1
    assert first["comparison"] == "baseline"
    assert "Declaration changed · read_file #1.1 · revision 2 (previous revision 1)" in format_tool_surfaces(audit)
    assert "Private tool #1.2" in format_tool_surfaces(audit)
    selection = inspect_tool_surfaces(report, report["provider_attempts"][1]["provider_attempt"])
    assert selection["selected_attempt"] == 2 and selection["attempts"] == [second]
    assert f"{1:032x}" not in json.dumps(audit) and f"{102:032x}" not in json.dumps(audit)


def test_partial_catalog_and_unlinked_declarations_limit_absence_claims():
    clipped = attempt(2)
    base = manifest([], [])
    clipped["context_manifest"] = validate_manifest({**base, "tools": {
        "total": 17, "omitted": [9, 9],
        "blocks": [tool(i, None, i + 20) for i in range(1, 18) if i != 9],
    }})
    report = inspect_tool_surfaces(trace(
        attempt(1, tool(1, "grep", 2)), clipped,
        attempt(3, tool(1, "grep", 2), tool(2, "read_file", None)),
        attempt(4, tool(1, "grep", 2, revision=None)),
        attempt(5, tool(1, "grep", 2), tool(2, "grep", 2)),
        attempt(6, tool(1, "grep", 2)),
    ))
    _, partial, restored, unknown, duplicate, unique = report["attempts"]
    assert partial["catalog"]["state"] == "partial" and partial["catalog"]["omitted"] == [9, 9]
    assert partial["changes"][0]["change"] == "only_observed_before"
    assert next(row for row in restored["changes"] if row["after"])["change"] == "only_observed_after"
    assert not restored["catalog"]["identity_coverage_complete"]
    assert unknown["changes"][0]["change"] == "comparison_unavailable"
    assert duplicate["changes"][0]["change"] == unique["changes"][0]["change"] == "comparison_unavailable"
    assert all(row["identity"] == "ambiguous" for row in duplicate["catalog"]["declarations"])
    assert "Unobserved positions 9 to 9" in format_tool_surfaces(report)


def test_audit_keeps_missing_observations_and_council_scopes_distinct():
    report = trace(
        attempt(1, tool(1, "grep", 1), participant="seat", seat=1, round=1),
        attempt(2, participant="seat", seat=2, round=1),
        attempt(3, participant="seat", seat=1, round=1, context_manifest=None),
        attempt(4, participant="seat", seat=1, round=1),
        attempt(5, participant="seat", seat=1, round=2),
    )
    report.update(closed=False, missing_events=2, provider_capture={"missing_observations": 1})
    audit = inspect_tool_surfaces(report)
    one, other_seat, missing, empty, next_round = audit["attempts"]
    assert one["comparison"] == other_seat["comparison"] == next_round["comparison"] == "baseline"
    assert missing["previous_attempt"] == 1 and missing["catalog"]["state"] == "unavailable"
    assert empty["previous_attempt"] == 3 and empty["catalog"]["total"] == 0
    assert empty["comparison"] == "unavailable" and empty["changes"] == []
    text = format_tool_surfaces(audit)
    assert "2 trace records · 1 provider observations" in text and "round 1 · seat 2" in text
    assert "Capture is open or incomplete" in text and "Removed" not in text


def test_cli_and_slash_read_the_same_private_catalog(tmp_path):
    path = tmp_path / "two requests.jsonl"
    write_context_trace(path)
    runner = CliRunner()
    result = runner.invoke(app, ["trace", "tools", str(path), "2"])
    assert result.exit_code == 0, result.output
    audit = json.loads(result.stdout)
    assert audit["schema"] == "wairu.trace.tools.v1"
    assert audit["attempts"][0]["changes"][0]["after"]["declaration_revision"] == 2
    terminal = runner.invoke(app, ["trace", "tools", str(path), "2", "--tree"])
    assert terminal.exit_code == 0
    assert terminal.stdout.strip() == inspect_trace_command(f"tools {shlex.quote(str(path))} 2")
    export = tmp_path / "shareable.jsonl"
    export_shareable_trace(path, export)
    with pytest.raises(ValueError, match="private trace recorded with --trace-context"):
        inspect_trace_command(f"tools {shlex.quote(str(export))}")
    with pytest.raises(ValueError, match="attempt number or ID"):
        inspect_trace_command(f"tools {shlex.quote(str(path))} 99")
