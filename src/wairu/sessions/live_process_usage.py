"""Bounded Linux procfs snapshots of a live shell's private session."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import NamedTuple

from wairu.sessions.journal import format_elapsed_us

_SCAN_LIMIT = 2048
_STATE = {
    b"R": "running", b"S": "sleeping", b"D": "uninterruptible", b"T": "stopped",
    b"t": "stopped", b"Z": "zombie", b"I": "idle",
}
_STATE_NAMES = {*_STATE.values(), "other"}
_SAMPLE_FIELDS = {"basis", "at_ms", "members", "states", "rss_sum_kib", "cpu_observed_us", "scan_limited"}
_INTERVAL_FIELDS = {"interval_ms", "comparable_members", "cpu_delta_us"}


def valid_process_sample(sample: object) -> bool:
    if not isinstance(sample, dict) or sample.keys() not in (_SAMPLE_FIELDS, _SAMPLE_FIELDS | _INTERVAL_FIELDS):
        return False
    numeric = sample.keys() - {"basis", "states", "scan_limited"}
    if (
        sample["basis"] != "linux_proc_session" or type(sample["scan_limited"]) is not bool
        or any(type(sample[key]) is not int or not 0 <= sample[key] < 2**63 for key in numeric)
    ):
        return False
    states = sample["states"]
    members = sample["members"]
    return (
        1 <= members <= _SCAN_LIMIT + 1 and isinstance(states, dict) and states.keys() <= _STATE_NAMES
        and all(type(count) is int and 0 < count <= members for count in states.values())
        and sum(states.values()) == members
        and ("interval_ms" not in sample or (
            0 < sample["interval_ms"] <= sample["at_ms"] and 1 <= sample["comparable_members"] <= members
            and sample["cpu_delta_us"] <= sample["cpu_observed_us"]
        ))
    )


class _Process(NamedTuple):
    session: int
    birth: int
    state: str
    cpu_ticks: int
    rss_pages: int


def _read_stat(path: Path) -> _Process | None:
    try:
        with path.open("rb") as stream:
            _, separator, rest = stream.read(4096).rpartition(b") ")
        if not separator:
            return None
        fields = rest.split()
        # /proc/PID/stat starts with pid and a parenthesized name. The remaining
        # fields begin at state (3), followed by session (6), utime (14),
        # stime (15), starttime (22), and rss (24) at their respective offsets.
        return _Process(int(fields[3]), int(fields[19]), _STATE.get(fields[0], "other"),
                        int(fields[11]) + int(fields[12]), max(0, int(fields[21])))
    except (OSError, IndexError, ValueError):
        return None


def _sampling_root() -> Path | None:
    proc = Path("/proc")
    try:
        # NSpid reports IDs starting at the namespace that mounted this procfs.
        # A procfs from an ancestor could assign our shell PID to another task.
        with (proc / "self/status").open("rb") as stream:
            for line in stream:
                if line.startswith(b"NSpid:"):
                    return proc if line.split()[1:] == [str(os.getpid()).encode()] else None
    except OSError:
        pass
    return None


def _scan_session(proc: Path, sid: int):
    leader_path = proc / str(sid) / "stat"
    leader = _read_stat(leader_path)
    if leader is None or leader.session != sid:
        return None
    members = {(sid, leader.birth): leader}
    limited = False
    visited = 0
    try:
        with os.scandir(proc) as entries:
            for entry in entries:
                if not entry.name.isascii() or not entry.name.isdecimal():
                    continue
                if visited == _SCAN_LIMIT:
                    limited = True
                    break
                visited += 1
                pid = int(entry.name)
                if pid != sid and (task := _read_stat(proc / entry.name / "stat")) and task.session == sid:
                    members[pid, task.birth] = task
    except OSError:
        return None
    final = _read_stat(leader_path)
    if final is None or (final.session, final.birth) != (sid, leader.birth):
        return None
    members[sid, final.birth] = final
    return final.birth, members, limited


def _running_child(pid: int) -> bool:
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None
    except (AttributeError, OSError):
        return False


async def _observe_shell_session(sid: int, emit: Callable[[dict], None]) -> None:
    proc = await asyncio.to_thread(_sampling_root)
    if proc is None:
        return
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    started_ns = time.monotonic_ns()
    previous = {}
    birth = None
    last_ns = 0
    while True:
        await asyncio.sleep(1)
        if not _running_child(sid):
            return
        scanned = await asyncio.to_thread(_scan_session, proc, sid)
        if scanned is None or (birth is not None and scanned[0] != birth) or not _running_child(sid):
            return
        birth, members, limited = scanned
        at_ns = time.monotonic_ns()
        deltas = [point.cpu_ticks - previous[key].cpu_ticks for key, point in members.items() if key in previous]
        emit({
            "basis": "linux_proc_session",
            "at_ms": (at_ns - started_ns) // 1_000_000,
            "members": len(members),
            "states": dict(Counter(point.state for point in members.values())),
            "rss_sum_kib": sum(point.rss_pages for point in members.values()) * page_bytes // 1024,
            "cpu_observed_us": sum(point.cpu_ticks for point in members.values()) * 1_000_000 // ticks_per_second,
            "scan_limited": limited,
            **({"interval_ms": (at_ns - last_ns) // 1_000_000, "comparable_members": len(deltas),
                "cpu_delta_us": sum(max(0, delta) for delta in deltas) * 1_000_000 // ticks_per_second} if deltas else {}),
        })
        last_ns, previous = at_ns, members


@asynccontextmanager
async def observe_local_process(pid: int, emit: Callable[[dict], None] | None):
    observer = asyncio.create_task(_observe_shell_session(pid, emit)) if sys.platform == "linux" and emit else None
    try:
        yield
    finally:
        if observer is not None:
            observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)


def format_live_process_activity(sample: dict) -> str:
    count = sample["members"]
    members = f"{count} proc" if count == 1 else f"{count} procs"
    cpu = f"CPU Δ {format_elapsed_us(sample['cpu_delta_us'])}" if "cpu_delta_us" in sample else "CPU sampling"
    return f"{members} · RSS sum {sample['rss_sum_kib'] / 1024:.1f} MiB · {cpu}"
