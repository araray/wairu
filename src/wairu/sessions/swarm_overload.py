"""Persist opt-in transport backpressure for an exact workspace route."""

from dataclasses import dataclass
from math import isfinite
from sqlite3 import Connection


@dataclass(frozen=True)
class RouteOverload:
    failures: int
    window_seconds: float = 10.0
    cooldown_seconds: float = 5.0

    def __post_init__(self):
        if type(self.failures) is not int or not 0 <= self.failures <= 2**31 - 1:
            raise ValueError("Overload failures must be a non-negative integer")
        for seconds in (self.window_seconds, self.cooldown_seconds):
            if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
                raise ValueError("Overload window and cooldown must be positive finite seconds")


def enable_overload(db: Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_route_overloads (
        workspace TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
        failures INTEGER NOT NULL, window_seconds REAL NOT NULL, cooldown_seconds REAL NOT NULL,
        recent_failures INTEGER NOT NULL DEFAULT 0, first_failure_at REAL NOT NULL DEFAULT 0,
        probe_after REAL NOT NULL DEFAULT 0, PRIMARY KEY(workspace,provider,model))""")
    # Keep the gate effective for older coordinators that share the journal.
    db.execute("""CREATE TRIGGER IF NOT EXISTS protect_swarm_overload_probe
        BEFORE UPDATE OF state ON swarm_slots WHEN OLD.state!='active' AND NEW.state='active'
        AND EXISTS (SELECT 1 FROM swarm_route_overloads o WHERE o.workspace=NEW.workspace
            AND o.provider=NEW.provider AND o.model=NEW.model AND o.probe_after>0
            AND (o.probe_after>COALESCE(NEW.started_at, CAST(strftime('%s','now') AS REAL))
                OR EXISTS (SELECT 1 FROM swarm_slots s WHERE s.workspace=o.workspace
                    AND s.provider=o.provider AND s.model=o.model AND s.state='active')))
        BEGIN SELECT RAISE(ABORT,'Route is waiting for an overload probe'); END""")


def configure_overload(db: Connection, key, policy: RouteOverload | None) -> None:
    if policy is None or not policy.failures:
        db.execute("DELETE FROM swarm_route_overloads WHERE workspace=? AND provider=? AND model=?", key)
        return
    db.execute("""INSERT INTO swarm_route_overloads (workspace,provider,model,failures,window_seconds,cooldown_seconds)
        VALUES(?,?,?,?,?,?) ON CONFLICT(workspace,provider,model) DO UPDATE SET
        failures=excluded.failures,window_seconds=excluded.window_seconds,cooldown_seconds=excluded.cooldown_seconds""",
        (*key, policy.failures, policy.window_seconds, policy.cooldown_seconds),
    )


def overload_gate(route) -> tuple[int, float]:
    probe_after = route["overload_probe_after"]
    if probe_after:
        return 1, max(route["blocked_until"], probe_after)
    return route["capacity"], route["blocked_until"]


def overload_status(db: Connection, workspace: str, now: float) -> dict[tuple[str, str], dict]:
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='swarm_route_overloads' AND type='table'").fetchone():
        return {}
    rows = db.execute("SELECT * FROM swarm_route_overloads WHERE workspace=?", (workspace,))
    return {(row["provider"], row["model"]): {
        **{field: row[field] for field in ("failures", "window_seconds", "cooldown_seconds", "probe_after")},
        "recent_failures": row["recent_failures"] if now - row["first_failure_at"] <= row["window_seconds"] else 0,
        "state": "cooling" if row["probe_after"] > now else "probing" if row["probe_after"] else "ready",
    } for row in rows}


def observe_overload(db: Connection, key, *, state: str, started: float, now: float) -> None:
    row = db.execute("SELECT * FROM swarm_route_overloads WHERE workspace=? AND provider=? AND model=?", key).fetchone()
    if row is None:
        return
    probe_after = row["probe_after"]
    if probe_after and started < probe_after:
        return  # Earlier in-flight calls cannot settle or extend this probe.
    if state == "completed":
        if not row["recent_failures"] or (not probe_after and started <= row["first_failure_at"]):
            return
        failures, first, probe_after = 0, 0.0, 0.0
    else:
        first = row["first_failure_at"]
        failures = row["recent_failures"]
        if not failures or now - first > row["window_seconds"]:
            first, failures = now, 0
        failures = min(row["failures"], failures + 1)
        if probe_after or failures == row["failures"]:
            probe_after = now + row["cooldown_seconds"]
    db.execute("""UPDATE swarm_route_overloads SET recent_failures=?,first_failure_at=?,probe_after=?
        WHERE workspace=? AND provider=? AND model=?""", (failures, first, probe_after, *key))
