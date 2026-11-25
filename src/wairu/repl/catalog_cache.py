"""Bounded advisory model IDs in the private local journal."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from wairu.config import get_user_config_path
from wairu.sessions.journal import contract_digest, default_journal

_MAX_IDS = 4096
_MAX_BYTES = 1100000
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}")


@dataclass(frozen=True)
class SavedCatalog:
    scope: str
    observed_at: int
    ids: tuple[str, ...]


def cache_profile(config_path) -> str:
    profile = Path(config_path) if config_path is not None else get_user_config_path()
    return contract_digest({"catalog_profile": str(profile.resolve())})


def _safe_model_id(value) -> bool:
    return isinstance(value, str) and _SAFE_ID.fullmatch(value) is not None and "://" not in value


def read_saved_catalogs(profile, scopes) -> dict[str, SavedCatalog]:
    result = {}
    try:
        with default_journal().transaction() as db:
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='model_catalog_cache'").fetchone() is None:
                return result
            rows = db.execute("""SELECT provider, scope, observed_at, ids FROM model_catalog_cache
                                 WHERE profile=? AND ids IS NOT NULL AND length(ids)<=?""", (profile, _MAX_BYTES))
            for row in rows:
                provider = row["provider"]
                if provider not in scopes or row["scope"] != scopes[provider]:
                    continue
                at = row["observed_at"]
                if type(at) is not int or not 0 < at <= 253402300799:
                    continue
                try:
                    ids = json.loads(row["ids"])
                except (TypeError, ValueError):
                    continue
                if (isinstance(ids, list) and len(ids) <= _MAX_IDS and all(_safe_model_id(model) for model in ids)
                        and len(set(ids)) == len(ids)):
                    result[provider] = SavedCatalog(row["scope"], at, tuple(ids))
    except (OSError, ValueError, sqlite3.Error):
        return {}
    return result


def write_saved_catalog(profile, provider, started_ns, snapshot: SavedCatalog | None) -> bool:
    """Write at most one listing per profile and provider, fencing older refreshes."""
    scope = observed_at = ids = None
    bounded = True
    if snapshot is not None:
        safe = sorted({model for model in snapshot.ids if _safe_model_id(model)})
        bounded = len(safe) <= _MAX_IDS
        if bounded:
            scope, observed_at = snapshot.scope, snapshot.observed_at
            ids = json.dumps(safe, separators=(",", ":"))
    try:
        with default_journal().transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS model_catalog_cache (
                           profile TEXT NOT NULL, provider TEXT NOT NULL, started_ns INTEGER NOT NULL,
                           scope TEXT, observed_at INTEGER, ids TEXT, PRIMARY KEY(profile, provider))""")
            db.execute("""INSERT INTO model_catalog_cache (profile,provider,started_ns,scope,observed_at,ids)
                          VALUES (?,?,?,?,?,?) ON CONFLICT(profile,provider) DO UPDATE SET
                          started_ns=excluded.started_ns,scope=excluded.scope,observed_at=excluded.observed_at,
                          ids=excluded.ids WHERE model_catalog_cache.started_ns<=excluded.started_ns""",
                       (profile, provider, started_ns, scope, observed_at, ids))
    except (OSError, ValueError, sqlite3.Error):
        return False
    return bounded
