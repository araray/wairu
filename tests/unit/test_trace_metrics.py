"""Exercise multi-capture metrics against the native and portable readers."""

import json
import shlex

from typer.testing import CliRunner

from tests.unit.test_trace import write_provider_trace
from tests.unit.test_trace_find import recorded_capture
from wairu.cli.main import app
from wairu.sessions.recorded_provider import format_provider_phase
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import inspect_trace_command
from wairu.sessions.trace_export import export_shareable_trace
from wairu.sessions.trace_metrics import inspect_trace_metrics

MS = 1_000_000


def write_measured_trace(path, *, run, duration, destination, closed=True):
    route = {
        "provider_request": "e" * 32, "provider_attempt": "f" * 32, "route_ordinal": 1,
        "attempt": 1, "streaming": True, "dropped_before": 0, "provider": "deepseek",
        "configured_instance": "review", "model": "team/parser", "destination_revision": destination,
    }
    rows = [
        (0, "run.started", {}),
        (10, "attempt.started", {"attempt": 1}),
        (15, "provider.observation", {**route, "observation_sequence": 1, "observed_ns": 0, "phase": "resolved"}),
        (20, "provider.observation", {**route, "observation_sequence": 2, "observed_ns": 5 * MS,
                                      "phase": "adapter_entered"}),
        (20 + duration, "provider.observation", {
            **route, "observation_sequence": 3, "observed_ns": (duration + 5) * MS,
            "phase": "finished", "outcome": "returned", "prompt_tokens": 10, "completion_tokens": 0,
        }),
        (30 + duration, "attempt.returned", {"attempt": 1, "first_stream_text_at_ns": (20 + duration // 2) * MS}),
    ]
    if closed:
        rows.append((40 + duration, "run.closed", {"dropped": 0}))
    path.write_text("".join(json.dumps({
        "schema": "wairu.trace.v3", "run": run * 32, "kind": kind, "seq": index,
        "elapsed_ns": time * MS, **fields,
    }) + "\n" for index, (time, kind, fields) in enumerate(rows, 1)))


def test_metrics_group_routes_and_pool_samples_without_mixing_shareable_exports(tmp_path):
    fast, slow, changed, copy, fallback, portable, broken = (
        tmp_path / name for name in ("fast run", "slow", "moved", "copy", "fallback", "portable", "broken")
    )
    revision = "a" * 64
    write_measured_trace(fast, run="1", duration=40, destination=revision)
    write_measured_trace(slow, run="2", duration=140, destination=revision, closed=False)
    write_measured_trace(changed, run="3", duration=300, destination="b" * 64)
    copy.write_bytes(fast.read_bytes())
    write_provider_trace(fallback)
    export_shareable_trace(fast, portable)
    broken.write_text("not a capture\n")
    files = [fast, slow, changed, copy, fallback, portable, broken]
    report = inspect_trace_metrics(files)
    assert [row["state"] for row in report["captures"]] == [
        "read", "read", "read", "duplicate", "read", "read", "invalid",
    ]
    assert report["captures"][1]["closed"] is False
    assert report["captures"][4]["missing_provider_observations"] == 1
    assert report["captures"][5]["timing"] == "redacted"
    assert report["provider_attempts"] == {
        "native": {"attempts": 5, "outcomes": {"failed": 1, "returned": 3, "unconfirmed": 1},
                   "statuses": {"429": 1}, "fallback_attempts": 1},
        "shareable": {"attempts": 1, "outcomes": {"returned": 1}, "statuses": {}, "fallback_attempts": 0},
    }
    assert report["native_unconfirmed"] == {"observations": 1, "verified_saved_replies": 0, "without_verified_reply": 1}
    timing = report["timing"]
    assert timing["provider_adapter"] == {
        "measured": 3, "unmeasured": 2, "min_ns": 40 * MS, "p50_ns": 140 * MS,
        "p95_ns": 300 * MS, "max_ns": 300 * MS, "sum_ns": 480 * MS,
    }
    assert timing["first_stream_text"]["measured"] == 3 and timing["first_stream_text"]["p50_ns"] == 80 * MS
    route = report["routes"][0]
    assert route["destination_revision"] == revision and route["attempts"] == 2
    assert route["resolution_to_finish"]["p95_ns"] == 145 * MS
    assert route["tokens"] == {
        "prompt_tokens": {"reported": 2, "total": 20},
        "completion_tokens": {"reported": 2, "total": 0},
        "cached_prompt_tokens": {"reported": 0, "total": None},
    }
    runner = CliRunner()
    result = runner.invoke(app, ["trace", "metrics", *map(str, files)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == report
    text = inspect_trace_command("metrics " + shlex.join(list(map(str, files))))
    assert "p50 140.0 ms · p95 300.0 ms" in text
    assert "20 input (2/2 reported) · 0 output (2/2 reported)" in text
    assert "Shareable provider observations" in text and "open or interrupted" in text
    assert "copy · duplicate" in text and "broken · invalid" in text


def write_route_trace(path, *, run, rows):
    """Write a native capture with host and provider rows in elapsed-ms order."""
    path.write_text("".join(json.dumps({
        "schema": "wairu.trace.v3", "run": run * 32, "kind": kind, "seq": index,
        "elapsed_ns": time * MS, **fields,
    }) + "\n" for index, (time, kind, fields) in enumerate(rows, 1)))


def test_metrics_distinguish_buffered_adapter_from_schedule_release(tmp_path):
    finished, pending = (tmp_path / name for name in ("finished", "pending"))
    route = {
        "provider_request": "e" * 32, "provider_attempt": "f" * 32, "route_ordinal": 1,
        "attempt": 1, "streaming": False, "dropped_before": 0,
    }
    rows = [
        (0, "run.started", {}),
        (1, "attempt.started", {"attempt": 1}),
        (2, "provider.observation", {**route, "observation_sequence": 1, "observed_ns": 0,
                                     "phase": "resolved"}),
        (4, "provider.observation", {**route, "observation_sequence": 2, "observed_ns": 2 * MS,
                                     "phase": "adapter_entered"}),
        (14, "provider.observation", {**route, "observation_sequence": 3, "observed_ns": 12 * MS,
                                      "phase": "schedule_releasing"}),
    ]
    write_route_trace(pending, run="1", rows=rows)
    write_route_trace(finished, run="2", rows=[*rows,
        (18, "provider.observation", {**route, "observation_sequence": 4, "observed_ns": 16 * MS,
                                      "phase": "finished", "outcome": "returned"}),
        (20, "attempt.returned", {"attempt": 1}),
        (25, "run.closed", {"dropped": 0}),
    ])

    timing = inspect_trace_metrics([finished, pending])["timing"]
    assert timing["provider_adapter"]["sum_ns"] == 14 * MS
    assert timing["scheduled_adapter"]["sum_ns"] == 20 * MS
    assert timing["schedule_release"]["sum_ns"] == 4 * MS
    assert timing["schedule_release"]["unmeasured"] == 1
    assert format_provider_phase("schedule_releasing") == "releasing provider slot"

    remote = export_shareable_trace(pending, tmp_path / "portable")
    [attempt] = remote["attempts"]
    assert attempt["outcome"] == "unconfirmed"
    assert attempt["directions"]["response"] == {
        "boundary": "adapter_response", "representation": "semantic_metadata",
        "completeness": "partial", "payload": "withheld",
    }


def test_metrics_route_first_stream_text_requires_streaming_evidence(tmp_path):
    delivered, buffered, ambiguous, gapped = (tmp_path / name for name in ("d", "b", "a", "g"))
    revision = "c" * 64
    route = {"provider_request": "e" * 32, "provider_attempt": "f" * 32, "route_ordinal": 1,
             "attempt": 1, "streaming": True, "dropped_before": 0, "provider": "deepseek",
             "configured_instance": "review", "model": "team/parser", "destination_revision": revision}

    # One clean streaming route: intact host window, resolved and finished phases.
    write_route_trace(delivered, run="1", rows=[
        (0, "run.started", {}),
        (10, "attempt.started", {"attempt": 1}),
        (15, "provider.observation", {**route, "observation_sequence": 1, "observed_ns": 0, "phase": "resolved"}),
        (25, "provider.observation", {**route, "observation_sequence": 2, "observed_ns": 5 * MS,
                                      "phase": "finished", "outcome": "returned"}),
        (30, "attempt.returned", {"attempt": 1, "first_stream_text_at_ns": 30 * MS}),
        (40, "run.closed", {"dropped": 0}),
    ])

    # Buffered attempt: the host sample exists but never enters the denominator.
    write_route_trace(buffered, run="2", rows=[
        (0, "run.started", {}),
        (10, "attempt.started", {"attempt": 1}),
        (15, "provider.observation", {**route, "streaming": False, "observation_sequence": 1,
                                      "observed_ns": 0, "phase": "resolved"}),
        (25, "provider.observation", {**route, "streaming": False, "observation_sequence": 2,
                                      "observed_ns": 5 * MS, "phase": "finished", "outcome": "returned"}),
        (30, "attempt.returned", {"attempt": 1, "first_stream_text_at_ns": 20 * MS}),
        (40, "run.closed", {"dropped": 0}),
    ])

    # Ambiguous fallback: two provider routes share the host attempt.
    fallback_route = {**route, "provider_request": "a" * 32, "provider_attempt": "b" * 32,
                      "route_ordinal": 2,
                      "configured_instance": "fallback", "provider": "kimi"}
    write_route_trace(ambiguous, run="3", rows=[
        (0, "run.started", {}),
        (10, "attempt.started", {"attempt": 1}),
        (15, "provider.observation", {**route, "observation_sequence": 1, "observed_ns": 0,
                                      "phase": "resolved"}),
        (20, "provider.observation", {**route, "observation_sequence": 2, "observed_ns": 5 * MS,
                                      "phase": "finished", "outcome": "failed"}),
        (25, "provider.observation", {**fallback_route, "observation_sequence": 3, "observed_ns": 6 * MS,
                                      "phase": "resolved"}),
        (35, "provider.observation", {**fallback_route, "observation_sequence": 4, "observed_ns": 9 * MS,
                                      "phase": "finished", "outcome": "returned"}),
        (40, "attempt.returned", {"attempt": 1, "first_stream_text_at_ns": 25 * MS}),
        (50, "run.closed", {"dropped": 0}),
    ])

    # Incomplete evidence: a missing provider observation spoils the host sample.
    write_route_trace(gapped, run="4", rows=[
        (0, "run.started", {}),
        (10, "attempt.started", {"attempt": 1}),
        (15, "provider.observation", {**route, "observation_sequence": 2, "observed_ns": 0, "phase": "resolved"}),
        (25, "provider.observation", {**route, "observation_sequence": 3, "observed_ns": 5 * MS,
                                      "phase": "finished", "outcome": "returned"}),
        (30, "attempt.returned", {"attempt": 1, "first_stream_text_at_ns": 30 * MS}),
        (40, "run.closed", {"dropped": 0}),
    ])

    report = inspect_trace_metrics([delivered, buffered, ambiguous, gapped])
    routes = report["routes"]
    assert [row["attempts"] for row in routes] == [4, 1]
    primary, fallback = routes
    assert primary["attempts"] == 4 and fallback["attempts"] == 1
    assert "route_ordinal" not in primary and "route_ordinal" not in fallback
    assert primary["first_stream_text"] == {
        "measured": 1, "unmeasured": 2, "min_ns": 20 * MS, "p50_ns": 20 * MS,
        "p95_ns": 20 * MS, "max_ns": 20 * MS, "sum_ns": 20 * MS,
    }
    assert fallback["first_stream_text"] == {"measured": 0, "unmeasured": 1}
    assert report["timing"]["first_stream_text"]["measured"] == 4

    from wairu.sessions.trace_metrics import format_trace_metrics

    text = format_trace_metrics(report)
    measured_route_text = "First streamed text · p50 20.0 ms · p95 20.0 ms · max 20.0 ms · 1 measured · 2 unmeasured"
    assert measured_route_text in text
    routes_text = text.split("Native routes", 1)[1]
    assert "First streamed text · 0 measured · 1 unmeasured" in routes_text
    assert text.count("First streamed text") == 3


def test_recent_metrics_keep_catalog_binding_and_conversation_scope(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr("wairu.sessions.trace_catalog.default_journal", lambda: journal)
    valid, replaced = tmp_path / "valid", tmp_path / "replaced"
    recorded_capture(journal, valid, tmp_path, "owner", "a" * 32, model="visible-model")
    recorded_capture(journal, replaced, tmp_path, "owner", "b" * 32, model="replaced-model")
    recorded_capture(journal, tmp_path / "other", tmp_path, "other", "c" * 32, model="other-model")
    original = replaced.rename(tmp_path / "old")
    replaced.write_bytes(original.read_bytes())
    replaced.chmod(0o600)

    result = CliRunner().invoke(app, ["trace", "metrics", "--session", "owner", "--limit", "2"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert [row["state"] for row in report["captures"]] == ["binding_changed", "read"]
    assert {route["model"] for route in report["routes"]} == {"visible-model"}
    text = inspect_trace_command("metrics --recent", conversation="owner")
    assert "replaced · binding changed" in text and "review-seat:visible-model" in text
    assert "other-model" not in text and "replaced-model" not in text


def test_accounting_timing_measures_lookups_and_only_same_capture_recovery(tmp_path):
    def lookup(at, source, status, milliseconds):
        return {
            "journal_seq": at, "step": 0, "source": source, "status_code": status,
            "outcome": "received" if status == 200 else "refused", "lookup_ns": milliseconds * MS,
        }

    def capture(path, run, rows, gaps=0):
        events = [(0, "run.started", {"turn": "d" * 32}), *rows]
        events.append((80, "run.closed", {"dropped": gaps}))
        with path.open("w") as stream:
            for sequence, (elapsed, kind, fields) in enumerate(events, 1):
                if kind is not None:
                    stream.write(json.dumps({
                        "schema": "wairu.trace.v3", "run": run * 32, "seq": sequence,
                        "kind": kind, "elapsed_ns": elapsed * MS, **fields,
                    }) + "\n")

    original, successor, shareable = (tmp_path / name for name in ("original", "successor", "shareable"))
    capture(original, "1", [
        (10, "accounting.lookup", lookup(1, "dispatch", 404, 2)),
        (20, "accounting.lookup", lookup(1, "recovery", 404, 3)),
        (45, "accounting.lookup", lookup(1, "recovery", 200, 4)),
        (50, "accounting.lookup", lookup(2, "dispatch", 404, 3)),
        (52, None, {}),
        (60, "accounting.lookup", lookup(2, "recovery", 200, 2)),
        (65, "accounting.lookup", lookup(3, "dispatch", 404, 2)),
    ], gaps=1)
    capture(successor, "2", [(5, "accounting.lookup", lookup(3, "recovery", 200, 1))])
    export_shareable_trace(original, shareable)
    report = inspect_trace_metrics([original, successor, shareable])
    assert report["accounting"] == {
        "native": {"lookups": 7, "sources": {"dispatch": 3, "recovery": 4}, "http_status": {"200": 3, "404": 4}},
        "shareable": {"lookups": 6, "sources": {"dispatch": 3, "recovery": 3}, "http_status": {"200": 2, "404": 4}},
    }
    assert report["timing"]["accounting_lookup"]["measured"] == 7
    assert report["timing"]["accounting_lookup"]["sum_ns"] == 17 * MS
    assert report["timing"]["accounting_recovery"] == {
        "measured": 1, "unmeasured": 3, "min_ns": 35 * MS, "p50_ns": 35 * MS, "p95_ns": 35 * MS,
        "max_ns": 35 * MS, "sum_ns": 35 * MS,
    }
    assert "adopted_replies" not in report
    text = inspect_trace_command(f"metrics {shlex.join([str(original), str(successor)])}")
    assert "Native OpenRouter accounting · 7 lookups · 3 dispatch · 4 recovery" in text
    assert "p95 35.0 ms" in text
