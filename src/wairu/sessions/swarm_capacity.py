"""Workspace and account limits for instances that share provider capacity."""

from __future__ import annotations

import re
from collections.abc import Set
from sqlite3 import Connection

ACCOUNT_SCOPE = ""  # A canonical workspace is never empty.


def enable_capacity(db: Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_capacity_groups (
        workspace TEXT NOT NULL, name TEXT NOT NULL, max_active INTEGER NOT NULL CHECK(max_active > 0),
        PRIMARY KEY(workspace,name))""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_capacity_instances (
        workspace TEXT NOT NULL, provider TEXT NOT NULL, name TEXT NOT NULL,
        PRIMARY KEY(workspace,provider),
        FOREIGN KEY(workspace,name) REFERENCES swarm_capacity_groups(workspace,name) ON DELETE CASCADE)""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_capacity_members
        ON swarm_capacity_instances(workspace,name)""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_account_cooldowns (
        workspace TEXT NOT NULL CHECK(workspace=''), name TEXT NOT NULL, blocked_until REAL NOT NULL,
        PRIMARY KEY(workspace,name),
        FOREIGN KEY(workspace,name) REFERENCES swarm_capacity_groups(workspace,name) ON DELETE CASCADE)""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_slot_accounts (
        slot TEXT PRIMARY KEY REFERENCES swarm_slots(id) ON DELETE CASCADE,
        workspace TEXT NOT NULL CHECK(workspace=''), name TEXT NOT NULL,
        FOREIGN KEY(workspace,name) REFERENCES swarm_capacity_groups(workspace,name) ON DELETE CASCADE)""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_slots_live
        ON swarm_slots(workspace,provider,state,seq) WHERE state='active' OR state='queued'""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_slots_account_live
        ON swarm_slots(provider,state,workspace,seq) WHERE state='active' OR state='queued'""")
    # Older coordinators still write these slots. Deny an over-cap claim even
    # if the caller has not learned to wait in a shared capacity queue.
    db.execute("""CREATE TRIGGER IF NOT EXISTS enforce_swarm_capacity
        BEFORE UPDATE OF state ON swarm_slots WHEN OLD.state!='active' AND NEW.state='active'
        AND EXISTS (
            SELECT 1 FROM swarm_capacity_instances i
            JOIN swarm_capacity_groups g USING(workspace,name)
            WHERE i.workspace=NEW.workspace AND i.provider=NEW.provider
              AND g.max_active <= (
                  SELECT count(*) FROM swarm_capacity_instances m
                  JOIN swarm_slots s ON s.workspace=m.workspace AND s.provider=m.provider
                  WHERE m.workspace=i.workspace AND m.name=i.name AND s.state='active'
              )
        ) BEGIN SELECT RAISE(ABORT,'Shared provider capacity is full'); END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS enforce_swarm_account_capacity
        BEFORE UPDATE OF state ON swarm_slots WHEN OLD.state!='active' AND NEW.state='active'
        AND EXISTS (
            SELECT 1 FROM swarm_capacity_instances i
            JOIN swarm_capacity_groups g USING(workspace,name)
            WHERE i.workspace='' AND i.provider=NEW.provider
              AND g.max_active <= (
                  SELECT count(*) FROM swarm_capacity_instances m
                  JOIN swarm_slots s ON s.provider=m.provider
                  WHERE m.workspace='' AND m.name=i.name AND s.state='active'
              )
        ) BEGIN SELECT RAISE(ABORT,'Account provider capacity is full'); END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS enforce_swarm_account_cooldown
        BEFORE UPDATE OF state ON swarm_slots WHEN OLD.state!='active' AND NEW.state='active'
        AND EXISTS (
            SELECT 1 FROM swarm_capacity_instances i JOIN swarm_account_cooldowns c USING(workspace,name)
            WHERE i.workspace='' AND i.provider=NEW.provider
              AND c.blocked_until > COALESCE(NEW.started_at, CAST(strftime('%s','now') AS REAL))
        ) BEGIN SELECT RAISE(ABORT,'Account provider is cooling down'); END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS bind_swarm_slot_account
        AFTER UPDATE OF state ON swarm_slots WHEN OLD.state!='active' AND NEW.state='active'
        BEGIN
            INSERT INTO swarm_slot_accounts(slot,workspace,name)
            SELECT NEW.id,workspace,name FROM swarm_capacity_instances WHERE workspace='' AND provider=NEW.provider;
        END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS release_swarm_slot_account
        AFTER UPDATE OF state ON swarm_slots WHEN OLD.state='active' AND NEW.state!='active'
        BEGIN DELETE FROM swarm_slot_accounts WHERE slot=NEW.id; END""")


def _capacity_exists(db: Connection) -> bool:
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='swarm_capacity_groups' AND type='table'"
    ).fetchone() is not None


def _account_cooldowns_exist(db: Connection) -> bool:
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_account_cooldowns'"
    ).fetchone() is not None


def account_cooldown(db: Connection, provider: str) -> float:
    if not _account_cooldowns_exist(db):
        return 0.0
    row = db.execute(
        """SELECT c.blocked_until FROM swarm_capacity_instances i
        JOIN swarm_account_cooldowns c USING(workspace,name) WHERE i.workspace='' AND i.provider=?""", (provider,),
    ).fetchone()
    return row["blocked_until"] if row else 0.0


def account_for_slot(db: Connection, slot: str) -> str | None:
    if not _account_cooldowns_exist(db):
        return None
    row = db.execute("SELECT name FROM swarm_slot_accounts WHERE slot=?", (slot,)).fetchone()
    return row["name"] if row else None


def cool_account(db: Connection, account: str, until: float) -> None:
    db.execute(
        """INSERT INTO swarm_account_cooldowns VALUES('',?,?)
        ON CONFLICT(workspace,name) DO UPDATE SET blocked_until=max(blocked_until,excluded.blocked_until)""",
        (account, until),
    )


def list_capacity(db: Connection, scope: str) -> list[dict]:
    if not _capacity_exists(db):
        return []
    workspace_join = "AND s.workspace=m.workspace" if scope else ""
    rows = db.execute(
        f"""SELECT g.name,g.max_active,GROUP_CONCAT(DISTINCT m.provider) AS instances,
            SUM(s.state='active') AS active,SUM(s.state='queued') AS queued
        FROM swarm_capacity_groups g JOIN swarm_capacity_instances m USING(workspace,name)
        LEFT JOIN swarm_slots s ON s.provider=m.provider {workspace_join}
          AND (s.state='active' OR s.state='queued')
        WHERE g.workspace=? GROUP BY g.name ORDER BY g.name""",
        (scope,),
    )
    cooldowns = dict(db.execute("SELECT name,blocked_until FROM swarm_account_cooldowns")) if (
        scope == ACCOUNT_SCOPE and _account_cooldowns_exist(db)
    ) else {}
    return [
        {"name": row["name"], "limit": row["max_active"], "instances": sorted(row["instances"].split(",")),
         "active": row["active"] or 0, "queued": row["queued"] or 0,
         **({"scope": "account"} if scope == ACCOUNT_SCOPE else {}),
         **({"blocked_until": cooldowns[row["name"]]} if row["name"] in cooldowns else {})}
        for row in rows
    ]


def _valid_label(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value))


def replace_capacity(
    db: Connection, workspace: str, name: str, limit: int, instances: list[str],
) -> dict:
    if not _valid_label(name):
        raise ValueError("Use a group name of 1 to 64 letters, digits, dots, hyphens or underscores")
    if type(limit) is not int or not 1 <= limit <= 2**31 - 1:
        raise ValueError("Shared capacity requires a positive concurrency limit")
    if not instances or any(not _valid_label(instance) for instance in instances):
        raise ValueError("Supply configured provider instance names")
    if len(instances) != len(set(instances)):
        raise ValueError("Each provider instance can appear only once")
    existing = dict(db.execute(
        "SELECT provider,name FROM swarm_capacity_instances WHERE workspace=? AND name!=?",
        (workspace, name),
    ))
    for instance in instances:
        if instance in existing:
            raise ValueError(f"Provider instance {instance} already belongs to {existing[instance]}")
    db.execute(
        """INSERT INTO swarm_capacity_groups VALUES(?,?,?)
        ON CONFLICT(workspace,name) DO UPDATE SET max_active=excluded.max_active""",
        (workspace, name, limit),
    )
    db.execute("DELETE FROM swarm_capacity_instances WHERE workspace=? AND name=?", (workspace, name))
    db.executemany(
        "INSERT INTO swarm_capacity_instances(workspace,provider,name) VALUES(?,?,?)",
        [(workspace, instance, name) for instance in instances],
    )
    return next(group for group in list_capacity(db, workspace) if group["name"] == name)


def remove_capacity(db: Connection, workspace: str, name: str) -> bool:
    return _capacity_exists(db) and db.execute(
        "DELETE FROM swarm_capacity_groups WHERE workspace=? AND name=?", (workspace, name),
    ).rowcount == 1


def capacity_limits(db: Connection, workspace: str, provider: str) -> list[tuple[str, str, int]]:
    rows = db.execute(
        """SELECT i.workspace,g.name,g.max_active FROM swarm_capacity_instances i
        JOIN swarm_capacity_groups g USING(workspace,name) WHERE i.workspace IN (?,'') AND i.provider=?""",
        (workspace, provider),
    )
    return [(row["workspace"], row["name"], row["max_active"]) for row in rows]


def capacity_blockers(
    db: Connection, scope: str, group: str, limit: int, seq: int, now: float,
    *, planned: Set[int] = frozenset(),
) -> set[tuple[str, str]]:
    # A queued request competes only when its route and its other applicable quota have room.
    workspace_join = "AND s.workspace=m.workspace" if scope else ""
    contenders = db.execute(
        f"""SELECT s.workspace,s.batch,s.state,s.seq FROM swarm_capacity_instances m
        JOIN swarm_slots s ON s.provider=m.provider {workspace_join}
        JOIN swarm_routes r ON r.workspace=s.workspace AND r.provider=s.provider AND r.model=s.model
        LEFT JOIN swarm_route_overloads o ON o.workspace=s.workspace AND o.provider=s.provider AND o.model=s.model
        WHERE m.workspace=? AND m.name=? AND (s.state='active' OR s.state='queued') AND (
            s.state='active' OR (
                s.seq<? AND r.blocked_until<=? AND COALESCE(o.probe_after,0)<=?
                AND (CASE WHEN o.probe_after>0 THEN 1 ELSE r.capacity END) > (
                    SELECT count(*) FROM swarm_slots a WHERE a.workspace=s.workspace
                      AND a.provider=s.provider AND a.model=s.model AND a.state='active'
                )
                AND NOT EXISTS (
                    SELECT 1 FROM swarm_capacity_instances account
                    JOIN swarm_account_cooldowns cooling USING(workspace,name)
                    WHERE account.workspace='' AND account.provider=s.provider AND cooling.blocked_until>?
                )
                AND NOT EXISTS (
                    SELECT 1 FROM swarm_capacity_instances peer
                    JOIN swarm_capacity_groups quota USING(workspace,name)
                    WHERE peer.provider=s.provider
                      AND peer.workspace=CASE WHEN m.workspace='' THEN s.workspace ELSE '' END
                      AND quota.max_active <= (
                          SELECT count(*) FROM swarm_capacity_instances member
                          JOIN swarm_slots busy ON busy.provider=member.provider
                            AND (member.workspace='' OR busy.workspace=member.workspace)
                          WHERE member.workspace=peer.workspace AND member.name=peer.name AND busy.state='active'
                      )
                )
            )
        )""",
        (scope, group, seq, now, now, now),
    ).fetchall()
    if len(contenders) >= limit or any(row["state"] == "queued" and row["seq"] not in planned for row in contenders):
        return {(row["workspace"], row["batch"]) for row in contenders}
    return set()
