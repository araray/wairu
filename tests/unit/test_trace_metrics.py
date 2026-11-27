"""Exercise multi-capture metrics against the native and portable readers."""

import json
import shlex

from typer.testing import CliRunner

from tests.unit.test_trace import write_provider_trace
from tests.unit.test_trace_find import recorded_capture
from wairu.cli.main import app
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
