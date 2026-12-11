"""Search native and portable captures without inferring withheld values."""

import json
import os
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from typer.testing import CliRunner

from tests.unit.test_trace import write_provider_trace
from wairu.cli.main import app
from wairu.sessions.journal import SessionJournal, default_journal
from wairu.sessions.trace import TraceRecorder, inspect_trace_command
from wairu.sessions.trace_export import export_shareable_trace, read_trace_report
from wairu.sessions.trace_find import (
    find_trace_attempts,
    forget_trace_query,
    list_trace_queries,
    save_trace_query,
    trace_find_command,
)


def captures(tmp_path):
    native = tmp_path / "native sample.jsonl"
    shareable = tmp_path / "portable.jsonl"
    write_provider_trace(native)
    export_shareable_trace(native, shareable)
    return native, shareable


def recorded_capture(journal, path, workspace, conversation, turn_id, *, model):
    write_provider_trace(path, turn_id=turn_id, model=model)
    with path.open() as stream:
        run = json.loads(stream.readline())["run"]
    info = path.stat()
    journal.append(stream=run, workspace=str(workspace), parent=conversation, category="trace-capture",
                   expected_tail=0, command="open", kind="capture.opened", body={
                       "path": str(path), "turn": turn_id, "device": info.st_dev, "inode": info.st_ino,
                   })
    return run


def test_search_pages_preserve_the_same_attempt_coordinates(tmp_path):
    paths = captures(tmp_path)
    report = find_trace_attempts(paths, ["rate-limits"], limit=1)
    assert report["matched"] == 2 and report["undetermined"] == 2 and report["next_offset"] == 1
    assert report["captures"][0]["missing_provider_observations"] == 1
    [native] = report["matches"]
    assert (native["capture"], native["attempt"]) == (1, 1)
    assert native["fields"]["http-status"] == {"state": "observed", "value": 429}
    assert native["fields"]["model"]["value"] == "review"
    page = find_trace_attempts(paths, ["rate-limits"], offset=1, limit=1)
    [portable] = page["matches"]
    assert (portable["capture"], portable["attempt"]) == (2, 1)
    assert portable["fields"]["model"] == {"state": "redacted", "value": None}
    assert page["coverage"]["model"] == {"observed": 2, "redacted": 2} and page["next_offset"] is None
    assert "destination_revision" not in json.dumps(page) and "fallback-seat" not in json.dumps(portable)


def test_three_valued_filters_keep_absence_redaction_and_reconstruction_distinct(tmp_path):
    native, portable = captures(tmp_path)
    report = find_trace_attempts([native, portable], ["model!=review", "outcome=failed"])
    assert report["matched"] == 0 and report["undetermined"] == 1
    report = find_trace_attempts([native, portable], ["model=@redacted", "http-status=@unavailable"])
    [result] = report["matches"]
    assert (result["capture"], result["attempt"]) == (2, 2)
    assert result["fields"]["outcome"] == {"state": "reconstructed", "value": "unconfirmed"}
    report = find_trace_attempts([native, portable], ["duration-ms=0"])
    assert report["matched"] == 1 and report["coverage"]["duration-ms"] == {
        "reconstructed": 1, "unavailable": 1, "redacted": 2,
    }


def _write_wire_capture(path):
    recorder = TraceRecorder(path, provider_attempts=True, trace_context=True, trace_http=True)
    scope = {"attempt": 1, "provider_request": "a" * 32, "provider_attempt": "b" * 32}
    provider = {**scope, "route_ordinal": 1, "streaming": False, "dropped_before": 0}
    manifest = {"version": 1, "estimated_budget": {"available_context_tokens": 4096, "final_token_count": 5000},
                "truncation_observed": False,
                **{kind: {"total": 0, "blocks": [], "omitted": []} for kind in ("messages", "tools")}}
    try:
        recorder._event("provider.observation", **provider, phase="adapter_entered", observation_sequence=1,
                        observed_ns=0, http_observation="enabled", context_manifest=manifest)
        for exchange, status, size in ((1, 429, 128), (2, 200, 512)):
            start = (exchange - 1) * 3
            for ordinal, (phase, fields) in enumerate((
                ("request", {"byte_count": size, "fragments": 1}),
                ("headers", {"status_code": status, "response_mode": "buffered"}),
                ("end", {"outcome": "eof", "byte_count": 10, "fragments": 1}),
            ), start + 1):
                recorder._event("provider.transport", **scope, **fields, exchange=exchange, http_phase=phase,
                                http_sequence=ordinal, http_elapsed_ns=ordinal, http_dropped_before=0)
        recorder._event("provider.observation", **provider, phase="finished", observation_sequence=2, observed_ns=8,
                        outcome="returned", status_code=200)
    finally:
        recorder.close(0)


def test_search_keeps_exchange_conditions_on_the_same_request(tmp_path):
    path = tmp_path / "retries.jsonl"
    _write_wire_capture(path)
    query = ["http-rate-limits", "request-bytes<=128", "estimated-headroom-tokens<0"]
    report = find_trace_attempts([path], query)
    assert report["matched"] == 1 and report["undetermined"] == 0, report
    [match] = report["matches"]
    assert match["matching_exchanges"] == [1]
    assert match["fields"]["http-status"]["value"] == 200
    assert match["fields"]["estimated-headroom-tokens"] == {"state": "reconstructed", "value": -904}
    assert "Matched exchanges 1" in inspect_trace_command(f"find {path} --where http-rate-limits")
    separated = find_trace_attempts([path], ["http-rate-limits", "request-bytes>128"])
    assert (separated["matched"], separated["undetermined"]) == (0, 0)
    assert find_trace_attempts([path], ["rate-limits"])["matched"] == 0

    portable = tmp_path / "portable"
    export_shareable_trace(path, portable)
    report = find_trace_attempts([portable], ["exchange-status=503"])
    assert (report["matched"], report["undetermined"]) == (0, 1)
    assert find_trace_attempts([portable], ["estimated-input-tokens=@redacted"])["matched"] == 1

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["dropped"] = 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows if not (
        row.get("exchange") == 1 and row.get("http_phase") == "request"
    )))
    report = find_trace_attempts([path], query)
    assert (report["matched"], report["undetermined"]) == (0, 1)
    assert report["captures"][0]["missing_file_events"] == 1
    assert find_trace_attempts([path], ["http-rate-limits"])["matched"] == 1
    with pytest.raises(ValueError, match="Use equality or an ordered comparison"):
        find_trace_attempts([path], ["exchange-status!=429"])


async def test_avui_opens_the_matching_request_before_other_retries(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from wairu.tui.trace_browser import TraceBrowser

    path = tmp_path / "retries.jsonl"
    _write_wire_capture(path)
    search = find_trace_attempts([path], ["http-rate-limits"])
    [match] = search["matches"]
    browser = TraceBrowser(read_trace_report(path), str(tmp_path), lambda: None, path=path, attempt=match["attempt"],
                           matching_exchanges=match["matching_exchanges"])
    assert "Matching HTTP exchanges · 1" in browser._attempt_detail(0)
    requests = []

    async def inspect_prompt(self, attempt, exchange, run):
        requests.append(exchange)

    monkeypatch.setattr(TraceBrowser, "_read_prompt", inspect_prompt)
    for _ in range(2):
        browser._select_prompt(browser.row_keys[0])
        await browser.lookup
    assert requests == [1, 2]


def test_saved_predicates_are_workspace_local_and_keep_their_resolved_meaning(tmp_path):
    paths = captures(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    workspace = {"journal": journal, "workspace": tmp_path}
    assert not list_trace_queries(**workspace)["queries"] and not journal.path.exists()
    original = save_trace_query("routes", ["fallbacks"], **workspace)
    assert save_trace_query("routes", ["route>1"], **workspace) == original
    saved = save_trace_query("followup", ["@routes", "unconfirmed"], **workspace)
    assert saved["where"] == ["route>1", "outcome=unconfirmed"]
    save_trace_query("routes", ["route=1"], **workspace)
    result = find_trace_attempts(paths, ["@followup"], **workspace)
    assert result["matched"] == 2 and all(row["attempt"] == 2 for row in result["matches"])
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="Unknown workspace trace query"):
        find_trace_attempts(paths, ["@followup"], journal=journal, workspace=other)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda n: save_trace_query(f"filter-{n}", ["failures"], **workspace), range(6)))
    assert len(list_trace_queries(**workspace)["queries"]) == 8
    forget_trace_query("routes", **workspace)
    assert find_trace_attempts(paths, ["@followup"], **workspace)["matched"] == 2
    with pytest.raises(ValueError, match="Unknown workspace trace query"):
        find_trace_attempts(paths, ["@routes"], **workspace)


def test_search_reports_invalid_captures_and_applies_one_shared_byte_budget(tmp_path, monkeypatch):
    native, portable = captures(tmp_path)
    broken = tmp_path / "broken.jsonl"
    broken.write_text("Invalid capture\n")
    monkeypatch.setattr("wairu.sessions.trace_find._MAX_BYTES", broken.stat().st_size + native.stat().st_size)
    report = find_trace_attempts([broken, native, portable])
    assert [item["state"] for item in report["captures"]] == ["invalid", "read", "byte_limit"]
    assert report["matched"] == 2
    with pytest.raises(ValueError, match="Choose 1 to 16 captures"):
        find_trace_attempts([native] * 17)
    with pytest.raises(ValueError, match="Use FIELD=VALUE"):
        find_trace_attempts([native], ["body=token"])


def test_shareable_reads_stop_at_the_accepted_extent(tmp_path):
    _, portable = captures(tmp_path)
    size = portable.stat().st_size
    with portable.open("ab") as stream:
        stream.write(b"changed after the search opened the file\n")
    assert len(read_trace_report(portable, extent=size)["attempts"]) == 2
    with pytest.raises(ValueError, match="shareable trace length"):
        read_trace_report(portable)
    with pytest.raises(ValueError, match="shareable trace length"):
        read_trace_report(portable, extent=size - 1)


def test_cli_and_slash_share_presets_and_multi_capture_results(tmp_path, monkeypatch):
    native, portable = captures(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    runner = CliRunner()
    assert runner.invoke(app, ["trace", "find", "--where", "rate-limits", "--save", "throttle"]).exit_code == 0
    results = runner.invoke(app, ["trace", "find", str(native), str(portable), str(native), str(portable),
                                  "--where", "@throttle", "--limit", "1", "--tree"])
    assert results.exit_code == 0, (results.stdout, results.exception)
    quoted_paths = " ".join(shlex.quote(str(path)) for path in (native, portable, native, portable))
    assert results.stdout.strip() == inspect_trace_command(f"find {quoted_paths} --where @throttle --limit 1")
    assert "4 matches · 4 undetermined" in results.stdout
    assert "@throttle" in inspect_trace_command("queries")
    assert runner.invoke(app, ["trace", "queries", "--forget", "throttle"]).exit_code == 0
    assert "No saved queries" in inspect_trace_command("queries")


def test_recent_trace_search_uses_catalog_scope_and_refuses_file_replacement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr("wairu.sessions.trace_catalog.default_journal", lambda: journal)
    command = "find --recent --where rate-limits"
    assert "0 matches" in inspect_trace_command(command, conversation="owner")
    valid = recorded_capture(journal, tmp_path / "valid", tmp_path, "owner", "a" * 32, model="review")
    replaced = tmp_path / "replaced"
    bad = recorded_capture(journal, replaced, tmp_path, "owner", "b" * 32, model="replaced")
    recorded_capture(journal, tmp_path / "foreign", tmp_path, "other", "c" * 32, model="foreign-conversation")
    recorded_capture(journal, tmp_path / "workspace", tmp_path / "child", "owner", "d" * 32, model="foreign-workspace")
    original = replaced.rename(tmp_path / "moved")
    replaced.write_bytes(original.read_bytes())
    replaced.chmod(0o600)

    search = trace_find_command(shlex.split(command), conversation="owner", interactive_recent=True)
    assert [(row["run"], row["state"]) for row in search.report["captures"]] == [(bad, "binding_changed"), (valid, "read")]
    assert search.report["matched"] == 1 and search.report["undetermined"] == 1
    [match] = search.report["matches"]
    assert (match["capture"], match["attempt"]) == (2, 1)
    assert list(search.snapshots) == [2] and search.snapshots[2]["run"] == valid
    text = inspect_trace_command(command, conversation="owner")
    assert "recent conversation captures · 2 captures" in text and "duration-ms 0 (reconstructed)" in text
    assert "foreign-" not in text and f"/trace open {valid}" in text
    with pytest.raises(ValueError, match="Use /trace find --recent"):
        inspect_trace_command("find valid --recent", conversation="owner")


def test_avui_recent_trace_search_opens_the_selected_attempt_and_returns(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    journal = default_journal()
    earlier = tmp_path / "earlier"
    recorded_capture(journal, earlier, tmp_path, "owner", "a" * 32, model="earlier-review")
    recorded_capture(journal, tmp_path / "later", tmp_path, "owner", "b" * 32, model="later-review")
    script = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

session = ReviewSession()
session.session_id = "owner"
asyncio.run(WairuAvui(session).run())
"""

    def select_from_snapshot():
        earlier.rename(tmp_path / "moved-after-search")
        return b"\x1b[B\r"

    run_terminal_case([sys.executable, "-B", "-c", script], {**os.environ, "TERM": "xterm-256color"}, [
        (b"Enter sends", b"/trace find --recent --where fallbacks\r"),
        (b"Capture 2 / Attempt 2", select_from_snapshot),
        (b"Attempt 2 \xc2\xb7 route 2 \xc2\xb7 fallback-seat/earlier-review", b"\x1b"),
        (b"Trace search", b"\x1b"),
        (b"Enter sends", b"/quit\r"),
    ], cwd=tmp_path, dimensions=(30, 116), line_input=False)


def test_real_avui_saves_and_runs_a_trace_query(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    captures(tmp_path)
    script = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

asyncio.run(WairuAvui(ReviewSession()).run())
"""
    env = {**os.environ, "HOME": str(tmp_path), "TERM": "xterm-256color"}
    run_terminal_case([sys.executable, "-B", "-c", script], env, [
        (b"Enter sends", b"/trace find --where rate-limits --save throttle"),
        (b"Saved trace query @throttle", b'/trace find "native sample.jsonl" portable.jsonl --where @throttle'),
        (b"2 matches", b"/quit"),
    ], cwd=tmp_path, dimensions=(30, 108))
