"""Workspace-scoped storage for explicitly retained HTTP body prefixes."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import re
import stat
import tempfile
import threading
import time
import zlib
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from wairu.sessions.journal import default_journal
from wairu.sessions.tool_artifacts import RANGE_LIMIT, _private_directory, _sync_directory
from wairu.sessions.trace_context import _select_attempt
from wairu.sessions.trace_http_contract import END_STATES, MAX_EXCHANGES

logger = logging.getLogger(__name__)
BODY_LIMIT = 1024 * 1024
RUN_LIMIT = 8 * BODY_LIMIT
WORKSPACE_LIMIT = 256 * BODY_LIMIT
_MAX_BODIES = 256
_MAX_RUNS = 256
_ROW_LIMIT = 2048
_COMPRESSION_MIN = 1024
_LATEST_EXPIRY = (2**63 - 1) // 1_000_000_000 + 86_400
_ID = re.compile(r"[0-9a-f]{32}")
_BODY_FILE = re.compile(r"[0-9a-f]{32}-[1-8]-(request|response)\.body")
_TEMP_FILE = re.compile(r"\.body-[a-z0-9_]+")
_OPEN = os.O_NOFOLLOW | os.O_NONBLOCK if os.name == "posix" else 0
_GAPS = (None, "body_limit", "run_limit", "pending_limit", "capture_gap", "source_unavailable")
_ACTIVE_RETRY = 2


def body_policy(value, started_ns):
    if (
        not isinstance(value, dict) or value.keys() != {"version", "expires_at"}
        or type(value["version"]) is not int or value["version"] != 1
        or type(value["expires_at"]) is not int or type(started_ns) is not int
        or not 0 <= started_ns <= 2**63 - 1
        or not 60 <= value["expires_at"] - started_ns // 1_000_000_000 <= 86_400
    ):
        raise ValueError("Invalid HTTP body retention policy")
    return value


def _private_file(descriptor):
    info = os.fstat(descriptor)
    _check_private_file(info)
    return info


def _check_private_file(info):
    if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077
        or (hasattr(os, "getuid") and info.st_uid != os.getuid())):
        raise ValueError("HTTP body retention requires a private regular file")


def _workspace_root(*, create=False, workspace=None, state=None):
    if os.name != "posix":
        raise OSError("Local HTTP body retention requires POSIX file locking")
    state = state if state is not None else default_journal().path.parent
    workspace = workspace if workspace is not None else Path.cwd().resolve()
    digest = hashlib.sha256(os.fsencode(workspace)).hexdigest()
    root = state / "trace-http-bodies"
    if create:
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private_directory(root, create=create)
    _private_directory(root / digest, create=create)
    return root / digest


@contextmanager
def _lease(path, *, wait=False, directory_fd=None):
    import fcntl

    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | _OPEN, 0o600, dir_fd=directory_fd)
    try:
        _private_file(descriptor)
        fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield descriptor
    finally:
        os.close(descriptor)


def _json_line(stream):
    line = stream.readline(_ROW_LIMIT + 1)
    if len(line) > _ROW_LIMIT or not line.endswith(b"\n"):
        raise ValueError("Invalid HTTP body receipt")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("Invalid HTTP body receipt")
    return value


def _read_binding(directory=None, *, directory_fd=None):
    path = directory / "run.json" if directory is not None else "run.json"
    with os.fdopen(os.open(path, os.O_RDONLY | _OPEN, dir_fd=directory_fd), "rb") as stream:
        _private_file(stream.fileno())
        binding = _json_line(stream)
        if (binding.keys() != {"device", "inode", "expires_at"}
            or not all(type(value) is int and value > 0 for value in binding.values())
            or binding["expires_at"] > _LATEST_EXPIRY):
            raise ValueError("Invalid HTTP body capture binding")
        return binding


def _publish(path, receipt, data=b"", *, sync_parent=True):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".body-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            if receipt is not None:
                stream.write(json.dumps(receipt, separators=(",", ":")).encode("ascii") + b"\n")
            if stream.write(data) != len(data):
                raise OSError("Short HTTP body write")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
            if sync_parent:
                _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass
class _Inventory:
    used: int = 0
    runs: int = 0
    removed: int = 0
    next_check: float | None = None

    def check_at(self, timestamp):
        self.next_check = timestamp if self.next_check is None else min(timestamp, self.next_check)

    def reserve_unknown(self):
        self.used += RUN_LIMIT + _MAX_BODIES * _ROW_LIMIT
        self.runs += 1


@contextmanager
def _open_capture_directory(directory, *, directory_fd=None):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | _OPEN, dir_fd=directory_fd)
    try:
        info = os.fstat(descriptor)
        if info.st_mode & 0o077 or info.st_uid != os.getuid():
            raise ValueError("HTTP body capture directory is not private")
        yield descriptor
    finally:
        os.close(descriptor)


def _inventory(workspace_fd, *, measure=True):
    inventory = _Inventory()
    for directory in os.listdir(workspace_fd):
        if not _ID.fullmatch(directory):
            continue
        try:
            with _open_capture_directory(directory, directory_fd=workspace_fd) as fd, _lease("lease", directory_fd=fd):
                try:
                    expiry = _read_binding(directory_fd=fd)["expires_at"]
                except FileNotFoundError:
                    expiry = 0  # Interrupted installation has no readable data.
                expired = time.time() >= expiry
                if not expired:
                    inventory.check_at(expiry)
                    if not measure:
                        continue
                used = 0
                remove = []
                with os.scandir(fd) as files:
                    for file in files:
                        body = _BODY_FILE.fullmatch(file.name)
                        temporary = _TEMP_FILE.fullmatch(file.name)
                        if not (body or temporary or file.name in ("run.json", "lease")):
                            raise ValueError("Unknown file in HTTP body capture")
                        if body and not expiry:
                            raise ValueError("HTTP body capture has no retention binding")
                        info = file.stat(follow_symlinks=False)
                        _check_private_file(info)
                        if temporary or (expired and body):
                            remove.append(file.name)
                        elif body:
                            used += info.st_size
                for name in remove:
                    os.unlink(name, dir_fd=fd)
                if expired:
                    if remove:
                        os.fsync(fd)  # Commit the body removal before dropping its binding.
                    if expiry:
                        os.unlink("run.json", dir_fd=fd)
                    os.unlink("lease", dir_fd=fd)
                    os.rmdir(directory, dir_fd=workspace_fd)
                    os.fsync(workspace_fd)
                    inventory.removed += 1
                else:
                    inventory.used += used
                    inventory.runs += 1
        except BlockingIOError:
            inventory.reserve_unknown()
            inventory.check_at(time.time() + _ACTIVE_RETRY)
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            inventory.reserve_unknown()
            logger.debug("Skipped an invalid or unavailable HTTP body capture", exc_info=True)
    return inventory


def prune_http_bodies():
    try:
        root = _workspace_root()
    except FileNotFoundError:
        return {"removed_runs": 0, "remaining_runs": 0}
    with _open_capture_directory(root) as fd, _lease("inventory.lock", directory_fd=fd, wait=True):
        inventory = _inventory(fd)
    return {"removed_runs": inventory.removed, "remaining_runs": inventory.runs}


@dataclass(slots=True)
class _Prefix:
    data: bytearray = field(default_factory=bytearray, repr=False)
    gap: str | None = None


class HttpBodyWriter:
    """Bounded memory and a separate disk worker keep provider forwarding independent."""

    def __init__(self, run, device, inode, expires_at, *, workspace=None, reclaim_expired=False):
        self.run, self.device, self.inode, self.expires_at = run, device, inode, expires_at
        self._root = Path(workspace if workspace is not None else Path.cwd()).resolve()
        self._state_root = default_journal().path.parent
        self._reclaim_expired = reclaim_expired
        # Each admitted direction can enqueue at most one seal. Pending and
        # in-flight prefixes share a memory allowance independent of disk usage.
        self._queue = queue.Queue(maxsize=_MAX_BODIES)
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._pending_bytes = 0
        self._prefixes: dict[str, _Prefix | None] = {}
        self._thread = threading.Thread(target=self._work, name="wairu-http-bodies", daemon=True)
        self._thread.start()

    def submit(self, frame):
        with self._lock:
            if self._closed.is_set() or time.time() >= self.expires_at:
                return
            name = _body_name(frame.attempt_id, frame.exchange, frame.direction)
            if name not in self._prefixes:
                if len(self._prefixes) >= _MAX_BODIES:
                    return
                self._prefixes[name] = _Prefix()
            prefix = self._prefixes[name]
            if prefix is None:
                return
            if frame.data is None:
                self._prefixes[name] = None
                self._queue.put_nowait((name, prefix, frame))
            else:
                self._append(prefix, frame)

    def close(self):
        with self._lock:
            if not self._closed.is_set():
                self._closed.set()
                try:
                    self._queue.put_nowait(None)
                except queue.Full:
                    pass  # A closed full queue is drained before the worker exits.
        self._thread.join(timeout=2)

    @contextmanager
    def _open(self):
        root = _workspace_root(create=True, workspace=self._root, state=self._state_root)
        directory = root / self.run
        with ExitStack() as owned:
            with _open_capture_directory(root) as fd, _lease("inventory.lock", directory_fd=fd, wait=True):
                inventory = _inventory(fd)
                if (inventory.runs >= _MAX_RUNS or
                    inventory.used + RUN_LIMIT + _MAX_BODIES * _ROW_LIMIT > WORKSPACE_LIMIT):
                    raise ValueError("HTTP body workspace capacity is exhausted")
                if time.time() >= self.expires_at:
                    raise ValueError("HTTP body retention expired")
                if self._reclaim_expired:
                    from wairu.sessions.trace_body_reaper import ensure_reaper

                    ensure_reaper(root.parent)
                directory.mkdir(mode=0o700)
                owned.enter_context(_lease(directory / "lease"))
            # The active capture lease already reserves its full quota.
            # Binding publication only needs to serialize within this capture.
            _publish(directory / "run.json", {
                "device": self.device, "inode": self.inode, "expires_at": self.expires_at,
            })
            yield directory

    def _work(self):
        try:
            with self._open() as directory:
                remaining = RUN_LIMIT
                needs_sync = False
                try:
                    while time.time() < self.expires_at:
                        if self._closed.is_set() and self._queue.empty():
                            break
                        try:
                            item = self._queue.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        if item is None:
                            break
                        name, prefix, frame = item
                        pending = len(prefix.data)
                        needs_sync = True
                        remaining -= self._seal(directory / name, prefix, frame, remaining)
                        prefix.data.clear()
                        with self._lock:
                            self._pending_bytes -= pending
                        if self._queue.empty():
                            needs_sync = False
                            _sync_directory(directory)
                finally:
                    # Close and expiry can end a burst before the queue clears.
                    if needs_sync:
                        _sync_directory(directory)
        except (OSError, ValueError) as exc:
            logger.debug("HTTP body storage unavailable (%s)", type(exc).__name__)
        finally:
            with self._lock:
                self._closed.set()
                self._prefixes.clear()
                while not self._queue.empty():
                    self._queue.get_nowait()

    def _append(self, prefix, frame):
        if prefix.gap:
            return
        if frame.offset != len(prefix.data):
            prefix.gap = "capture_gap"
            return
        kept = min(len(frame.data), BODY_LIMIT - len(prefix.data), RUN_LIMIT - self._pending_bytes)
        prefix.data.extend(frame.data[:kept])
        self._pending_bytes += kept
        if kept < len(frame.data):
            prefix.gap = "body_limit" if len(prefix.data) == BODY_LIMIT else "pending_limit"

    @staticmethod
    def _seal(path, prefix, frame, remaining):
        _check_outcome(frame.direction, frame.outcome)
        retained = len(prefix.data)
        if type(frame.offset) is not int or frame.offset < retained:
            raise ValueError("Invalid HTTP body terminal offset")
        gap = prefix.gap
        if frame.outcome == "unavailable":
            if retained or frame.offset:
                raise ValueError("An unavailable HTTP body cannot contain bytes")
            gap = "source_unavailable"
        elif frame.offset > retained and not gap:
            gap = "body_limit" if retained == BODY_LIMIT else "capture_gap"
        storage = {}
        payload = prefix.data
        if remaining and retained >= _COMPRESSION_MIN:
            encoded = zlib.compress(prefix.data, level=1)
            # Include envelope overhead when either storage format fits the body.
            if len(encoded) <= remaining and (retained > remaining or len(encoded) + 48 < retained):
                payload = encoded
                storage = {"encoding": "zlib", "stored": len(encoded)}
        if len(payload) > remaining:
            del prefix.data[remaining:]
            retained, gap = remaining, "run_limit"
        receipt = {"retained": retained, "observed": frame.offset, "outcome": frame.outcome,
                   "gap": gap, "sha256": hashlib.sha256(prefix.data).hexdigest(), **storage}
        _publish(path, receipt, payload, sync_parent=False)
        return len(payload)


def _check_outcome(direction, outcome):
    allowed = ("buffered", "unavailable") if direction == "request" else END_STATES
    if outcome not in allowed:
        raise ValueError("Invalid retained HTTP body outcome")


def _body_name(attempt, exchange, direction):
    if not (isinstance(attempt, str) and _ID.fullmatch(attempt) and type(exchange) is int
            and 1 <= exchange <= MAX_EXCHANGES and direction in ("request", "response")):
        raise ValueError("Choose a recorded HTTP exchange and request or response")
    return f"{attempt}-{exchange}-{direction}.body"


def _read_body(path, direction, *, directory_fd=None):
    with os.fdopen(os.open(path, os.O_RDONLY | _OPEN, dir_fd=directory_fd), "rb") as stream:
        _private_file(stream.fileno())
        receipt = _json_line(stream)
        fields = {"retained", "observed", "outcome", "gap", "sha256"}
        compressed = receipt.keys() == fields | {"encoding", "stored"}
        if not compressed and receipt.keys() != fields:
            raise ValueError("Invalid retained HTTP body receipt")
        retained, observed = receipt["retained"], receipt["observed"]
        _check_outcome(direction, receipt["outcome"])
        if (type(retained) is not int or type(observed) is not int or not 0 <= retained <= min(observed, BODY_LIMIT)
            or receipt["gap"] not in _GAPS or (retained < observed and receipt["gap"] is None)
            or (receipt["outcome"] == "unavailable" and (observed or receipt["gap"] != "source_unavailable"))):
            raise ValueError("Invalid retained HTTP body range")
        if compressed:
            stored = receipt.pop("stored")
            if receipt.pop("encoding") != "zlib" or type(stored) is not int or not 0 < stored < retained:
                raise ValueError("Invalid HTTP body storage encoding")
            payload = stream.read(stored + 1)
            if len(payload) != stored:
                raise ValueError("HTTP body bytes differ from their receipt")
            decoder = zlib.decompressobj()
            try:
                data = decoder.decompress(payload, retained + 1)
            except zlib.error as exc:
                raise ValueError("Invalid compressed HTTP body") from exc
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise ValueError("Invalid compressed HTTP body")
        else:
            data = stream.read(retained + 1)
        if len(data) != retained or hashlib.sha256(data).hexdigest() != receipt.pop("sha256"):
            raise ValueError("HTTP body bytes differ from their receipt")
        return receipt, data


def _read_body_trace(path, *, on_record=None):
    from wairu.sessions.trace import inspect_trace

    with os.fdopen(os.open(path, os.O_RDONLY | _OPEN), "rb") as stream:
        info = _private_file(stream.fileno())
        return inspect_trace(stream, extent=info.st_size, on_record=on_record), info


@contextmanager
def _open_retained_capture(trace, info, policy, *, workspace=None, state=None):
    with ExitStack() as stack:
        try:
            run = _workspace_root(workspace=workspace, state=state) / trace["run"]
            directory = stack.enter_context(_open_capture_directory(run))
            binding = _read_binding(directory_fd=directory)
        except FileNotFoundError:
            yield None, "capture_unavailable"
        else:
            expected = {"device": info.st_dev, "inode": info.st_ino, "expires_at": policy["expires_at"]}
            yield (directory, "bound") if binding == expected else (None, "different_trace")


def _read_direction(directory, name, direction, observed):
    try:
        receipt, data = _read_body(name, direction, directory_fd=directory)
    except FileNotFoundError:
        if observed is None:
            return {"state": "unobserved"}, None
        state = "unsealed" if direction == "response" and observed["state"] == "unconfirmed" else "not_retained"
        return {"state": state}, None
    complete = receipt["outcome"] in ("buffered", "eof") and receipt["gap"] is None
    return {**receipt, "state": "complete" if complete else "prefix" if data else "unavailable"}, data


def _load_http_body(path, selector, exchange, direction, *, expected_run=None, include_run=False,
                    require_transport=False, include_host=False, include_response_timing=False, include_route=False):
    starts = {}
    if include_host:
        from wairu.sessions.trace_links import model_start_link

        def observe(row):
            if link := model_start_link(row, turn_bound=True):
                key = link["attempt"]
                starts[key] = None if key in starts else link
        trace, info = _read_body_trace(path, on_record=observe)
    else:
        trace, info = _read_body_trace(path)
    if expected_run is not None and trace["run"] != expected_run:
        raise ValueError("The selected trace capture changed")
    if (policy := trace.get("http_bodies")) is None:
        raise ValueError("The trace has no HTTP body retention policy")
    number, attempt = _select_attempt(trace.get("provider_attempts", ()), selector)
    name = _body_name(attempt["provider_attempt"], exchange, direction)
    result = {"attempt": number, "exchange": exchange, "direction": direction, "expires_at": policy["expires_at"]}
    if include_run:
        result["run"] = trace["run"]
    if include_route:
        result["provider"] = attempt.get("provider")
        result["instance"] = attempt.get("configured_instance")
        result["route_outcome"] = attempt["outcome"]

    def unavailable(state):
        return {**result, "state": state}, None

    if time.time() >= policy["expires_at"]:
        return unavailable("expired")
    http = attempt.get("http", {})
    if http.get("status") == "unsupported":
        return unavailable("unsupported")
    observed = next((row for row in http.get("exchanges", ()) if row["exchange"] == exchange), None)
    if include_route and observed:
        result["endpoint"] = observed["request"].get("endpoint")
    if direction == "response" and observed:
        result.update({key: observed["response"][key] for key in ("status_code", "content_encoding", "response_mode")
                       if key in observed["response"]})
    with _open_retained_capture(trace, info, policy) as (directory, state):
        if directory is None:
            return unavailable(state)
        receipt, data = _read_direction(directory, name, direction, observed[direction] if observed else None)
        if receipt["state"] == "not_retained" and _body_writer_active(directory):
            receipt["writer_active"] = True
    if time.time() >= policy["expires_at"]:
        return unavailable("expired")
    check_transport = receipt["state"] == "complete" or direction == "response" and receipt["state"] == "prefix"
    if require_transport and check_transport and not _matches_transport(
        receipt, observed[direction] if observed else None,
    ):
        return unavailable("transport_mismatch" if observed else "transport_unobserved")
    result.update(receipt)
    if include_response_timing and observed and direction == "response":
        request_time = observed["request"].get("elapsed_ns")
        if request_time is not None:
            response = observed["response"]
            # The reader needs times and cumulative byte positions, never the
            # request or the text of a response frame.
            result["response_clock"] = {
                "headers_ns": response.get("headers_elapsed_ns"),
                "request_ns": request_time,
                "samples": [(row["byte_count"], row["elapsed_ns"])
                            for row in (*observed["samples"], response) if "byte_count" in row],
            }
    if include_host and trace.get("turn_id") and (link := starts.get(attempt["attempt"])):
        result["host_start"] = {
            "turn_id": trace["turn_id"], "step": link["step"], "sequence": link["journal_seq"],
            "worker": trace.get("worker"), "route_outcome": attempt["outcome"],
        }
    return result, data


def inspect_http_body(path, selector, exchange, direction, *, output=None, offset=0, limit=RANGE_LIMIT):
    result, data = _load_http_body(path, selector, exchange, direction)
    if output is not None:
        if data is None or result["state"] == "unavailable":
            status = result["state"].replace("_", " ")
            raise ValueError(f"HTTP body {status}")
        if not (0 <= offset < len(data) or offset == len(data) == 0) or not 1 <= limit <= RANGE_LIMIT:
            raise ValueError("The HTTP body range is outside the retained bytes or read limit")
        selected = data[offset:offset + limit]
        _publish(output, None, selected)
        result.update(offset=offset, written=len(selected))
    return result


def _body_writer_active(directory):
    import fcntl

    try:
        with os.fdopen(os.open("lease", os.O_RDONLY | _OPEN, dir_fd=directory), "rb") as lease:
            _private_file(lease.fileno())
            fcntl.flock(lease.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except (OSError, ValueError):
        return None
    return False


def _matches_transport(receipt, observed):
    return (observed is not None and receipt["outcome"] == observed["state"]
            and receipt["observed"] == observed.get("byte_count"))


def _audit_direction(directory, number, attempt, exchange, direction, *, summarize_requests):
    observed = exchange[direction]
    row = {"attempt": number, "exchange": exchange["exchange"], "direction": direction,
           "transport_state": observed["state"],
           **({"transport_bytes": observed["byte_count"]} if "byte_count" in observed else {})}
    name = _body_name(attempt, exchange["exchange"], direction)
    try:
        receipt, data = _read_direction(directory, name, direction, observed)
    except ValueError:
        return {**row, "state": "corrupt"}
    except OSError:
        return {**row, "state": "unreadable"}
    if "outcome" in receipt and observed["state"] not in ("unconfirmed", "unavailable"):
        receipt["transport_matches"] = _matches_transport(receipt, observed)
    if (summarize_requests and direction == "request" and receipt["state"] == "complete"
            and receipt.get("transport_matches")):
        from wairu.sessions.trace_prompts import summarize_retained_request

        receipt["wire_summary"] = summarize_retained_request(data)
    return {**row, **receipt}


def summarize_http_retention(trace, info, *, selector=None, workspace=None, state=None, summarize_requests=False):
    """Verify the retained bodies associated with one observed trace prefix."""
    base = {"schema": "wairu.trace.retention.v1", "run": trace["run"], "capture_closed": trace["closed"]}
    if (policy := trace.get("http_bodies")) is None:
        return {**base, "state": "disabled"}
    try:
        _check_private_file(info)
    except ValueError:
        return {**base, "state": "trace_unreadable"}
    base["expires_at"] = policy["expires_at"]
    if time.time() >= policy["expires_at"]:
        return {**base, "state": "expired"}
    attempts = trace.get("provider_attempts", ())
    if selector is None:
        selected = enumerate(attempts, 1)
    else:
        selected = (_select_attempt(attempts, selector),)
    candidates = []
    http_states = Counter()
    missing = total = 0
    for number, attempt in selected:
        http = attempt.get("http", {})
        http_states[http.get("status", "unavailable")] += 1
        missing += http.get("missing_observations", 0)
        exchanges = http.get("exchanges", ())
        total += 2 * len(exchanges)
        for exchange in exchanges[:max(0, (_MAX_BODIES - len(candidates)) // 2)]:
            candidates.extend((number, attempt["provider_attempt"], exchange, direction)
                              for direction in ("request", "response"))
    base.update(observed_directions=total, missing_http_observations=missing, attempt_http_states=dict(http_states))
    if selector is None:
        base["unlinked_exchanges"] = sum(len(row["exchanges"]) for row in trace.get("unlinked_http_attempts", ()))
    try:
        with _open_retained_capture(trace, info, policy, workspace=workspace, state=state) as (directory, status):
            if directory is None:
                return {**base, "state": status}
            active = _body_writer_active(directory)
            rows = [_audit_direction(directory, *candidate, summarize_requests=summarize_requests)
                    for candidate in candidates]
    except (OSError, ValueError):
        return {**base, "state": "store_unreadable"}
    if time.time() >= policy["expires_at"]:
        return {**base, "state": "expired"}
    return {**base, "state": "inspected", "writer_active": active,
            "counts": dict(Counter(row["state"] for row in rows)), "omitted_directions": total - len(rows),
            "mismatched_transport_directions": sum(row.get("transport_matches") is False for row in rows),
            "directions": rows}


def inspect_http_retention(path, selector=None):
    trace, info = _read_body_trace(path)
    return summarize_http_retention(trace, info, selector=selector)


def format_http_retention(report):
    lines = [f"Private HTTP retention · {report['state'].replace('_', ' ')}"]
    if expires := report.get("expires_at"):
        lines.append(f"Expires · {datetime.fromtimestamp(expires, UTC):%Y-%m-%d %H:%M:%S UTC}")
    if "observed_directions" in report:
        lines.append(f"Observed directions · {report['observed_directions']:,}")
        if (missing := report["missing_http_observations"]) or report.get("unlinked_exchanges"):
            lines.append(f"Transport coverage · {missing:,} missing observations · "
                         f"{report.get('unlinked_exchanges', 0):,} unlinked exchanges")
    if report["state"] != "inspected":
        return "\n".join(lines)
    active = report["writer_active"]
    lines.append("Body writer · " + ("active" if active is True else "idle" if active is False else "unavailable"))
    if counts := report["counts"]:
        lines.append(" · ".join(f"{value:,} {state.replace('_', ' ')}" for state, value in sorted(counts.items())))
    if omitted := report["omitted_directions"]:
        lines.append(f"Additional directions · {omitted:,} · select an attempt to inspect")
    for row in report["directions"]:
        label = f"  Attempt {row['attempt']}.{row['exchange']} {row['direction']} · {row['state'].replace('_', ' ')}"
        if "retained" in row:
            label += f" · {row['retained']:,} of {row['observed']:,} bytes"
        if gap := row.get("gap"):
            label += f" · {gap.replace('_', ' ')}"
        if row.get("transport_matches") is False:
            label += " · transport differs"
        lines.append(label)
    return "\n".join(lines)
