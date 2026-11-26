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
from wairu.sessions.trace import inspect_trace_command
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

    run_terminal_case([sys.executable, "-B", "-c", script], os.environ.copy(), [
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
    run_terminal_case([sys.executable, "-B", "-c", script], {**os.environ, "HOME": str(tmp_path)}, [
        (b"Enter sends", b"/trace find --where rate-limits --save throttle"),
        (b"Saved trace query @throttle", b'/trace find "native sample.jsonl" portable.jsonl --where @throttle'),
        (b"2 matches", b"/quit"),
    ], cwd=tmp_path, dimensions=(30, 108))
