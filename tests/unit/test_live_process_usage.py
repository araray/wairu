"""Procfs parsing and attribution boundaries for live shell observations."""

import pytest

from wairu.sessions import live_process_usage


def _stat(proc, pid, session, name, *, state="S", birth=2, cpu=100, rss=80):
    directory = proc / str(pid)
    directory.mkdir()
    fields = ["0"] * 22
    fields[0] = state
    fields[3] = str(session)
    fields[11], fields[12] = str(cpu), "5"
    fields[19], fields[21] = str(birth), str(rss)
    (directory / "stat").write_text(f"{pid} ({name}) {' '.join(fields)}\n")


def test_scan_keeps_only_private_session_and_parses_names_with_parentheses(tmp_path, monkeypatch):
    _stat(tmp_path, 101, 101, "shell ) name\n")
    _stat(tmp_path, 104, 101, "worker()", state="R", birth=8, cpu=40, rss=128)
    _stat(tmp_path, 200, 200, "unrelated", state="R", cpu=90_000_000)
    birth, members, limited = live_process_usage._scan_session(tmp_path, 101)
    assert birth == 2 and not limited
    assert members.keys() == {(101, 2), (104, 8)}
    assert members[104, 8].state == "running"
    assert (members[104, 8].cpu_ticks, members[104, 8].rss_pages) == (45, 128)
    assert live_process_usage._scan_session(tmp_path, 104) is None

    monkeypatch.setattr(live_process_usage, "_SCAN_LIMIT", 1)
    _, bounded, limited = live_process_usage._scan_session(tmp_path, 101)
    assert limited and (101, 2) in bounded and len(bounded) <= 2


def test_avui_resource_refresh_does_not_replace_unchanged_output(monkeypatch):
    pytest.importorskip("avui")
    from wairu.sessions.local_process import LiveShellOutput
    from wairu.tui.shell_checks import LiveShellOutputView

    capture = LiveShellOutput("turn", 0, 9)
    capture.append(1, b"Build initiated.\n")
    view = LiveShellOutputView(capture, "stdout", lambda: None)
    view._refresh()

    def unexpected_write(*args):
        pytest.fail("A resource sample refreshed the command text")

    monkeypatch.setattr(type(view.body), "set_text", unexpected_write)
    capture.observe_process_sample({"members": 2, "rss_sum_kib": 4096, "cpu_delta_us": 10_000})
    view._refresh()
    assert "RSS sum 4.0 MiB" in view.resources.text


def test_supervised_live_sample_expires_and_checks_counts(monkeypatch):
    import json

    from wairu.sessions import process_jobs

    sample = {"basis": "linux_proc_session", "members": 2, "at_ms": 2100,
              "cpu_observed_us": 100, "rss_sum_kib": 4096, "states": {"sleeping": 1, "running": 1},
              "scan_limited": False, "interval_ms": 1000, "comparable_members": 1, "cpu_delta_us": 10}
    assert live_process_usage.valid_process_sample(sample)
    assert not live_process_usage.valid_process_sample({**sample, "members": 1})
    assert not live_process_usage.valid_process_sample({**sample, "cpu_delta_us": 101})
    assert not live_process_usage.valid_process_sample({**sample, "states": {"unknown": 2}})

    now = 8_000_000_000
    monkeypatch.setattr(process_jobs.time, "monotonic_ns", lambda: now)
    for lag, expected in ((1_000_000_000, sample), (5_000_000_001, None), (-1, None)):
        record = json.dumps({"observed_ns": now - lag, "sample": sample})
        assert process_jobs.ProcessJobs._fresh_process_sample(record) == expected
