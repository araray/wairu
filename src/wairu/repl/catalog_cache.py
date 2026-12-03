"""Bounded advisory model listings in the private local journal."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, DecimalException
from pathlib import Path

from wairu.config import get_user_config_path
from wairu.sessions.journal import contract_digest, default_journal

_MAX_IDS = 4096
_MAX_BYTES = 1100000
_MAX_DETAILS_BYTES = 1500000
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}")
CATALOG_CAPABILITIES = ("tools", "vision", "reasoning")
CATALOG_RATE_LABELS = {
    "prompt": "in", "completion": "out", "input_cache_read": "cache read",
    "input_cache_write": "cache write", "input_cache_write_1h": "cache write (1h)",
}


@dataclass(frozen=True)
class CatalogModelDetails:
    capabilities: tuple[str, ...]
    context_tokens: int | None
    output_tokens: int | None
    token_rates: tuple[tuple[str, str], ...] = ()

    @staticmethod
    def bounded_limit(value) -> int | None:
        return value if type(value) is int and 0 < value <= 2**31 - 1 else None


def catalog_token_rates(values, *, per_token=False) -> tuple[tuple[str, str], ...]:
    """Normalize the advertised token rates to local, display-safe USD per million."""
    if not isinstance(values, Mapping):
        return ()
    rates = []
    for rate_key in CATALOG_RATE_LABELS:
        value = values.get(rate_key)
        if type(value) not in (str, int, float):
            continue
        try:
            token = str(value)
            if len(token) > 64:
                continue
            amount = Decimal(token)
            if not amount.is_finite() or amount < 0:
                continue
            price = amount.scaleb(6 if per_token else 0).normalize()
        except (DecimalException, ValueError):
            continue
        if not price:
            if not amount:
                rates.append((rate_key, "0"))
            continue
        # Very small or large values stay in scientific notation instead of expanding zeros.
        rates.append((rate_key, format(price, "f") if -12 <= price.adjusted() <= 8 else str(price)))
    return tuple(rates)


@dataclass(frozen=True)
class SavedCatalog:
    scope: str
    observed_at: int
    ids: tuple[str, ...]
    details: dict[str, CatalogModelDetails] = field(default_factory=dict)


def cache_profile(config_path) -> str:
    profile = Path(config_path) if config_path is not None else get_user_config_path()
    return contract_digest({"catalog_profile": str(profile.resolve())})


def _safe_model_id(value) -> bool:
    return isinstance(value, str) and _SAFE_ID.fullmatch(value) is not None and "://" not in value


def _detail_column(db) -> bool:
    return any(row["name"] == "details" for row in db.execute("PRAGMA table_info(model_catalog_cache)"))


def _decode_details(encoded, started_ns, ids) -> dict[str, CatalogModelDetails]:
    try:
        snapshot = json.loads(encoded) if encoded else None
    except (TypeError, ValueError, RecursionError):
        return {}
    if not isinstance(snapshot, list) or len(snapshot) != 2 or snapshot[0] != started_ns:
        return {}
    rows = snapshot[1]
    if not isinstance(rows, dict):
        return {}
    token_rates = rows.get("_token_rates")
    if not isinstance(token_rates, dict):
        token_rates = {}
    result = {}
    for model in ids:
        row = rows.get(model)
        if not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], list):
            continue
        flags = tuple(cap for cap in CATALOG_CAPABILITIES if cap in row[0])
        context = CatalogModelDetails.bounded_limit(row[1])
        output = CatalogModelDetails.bounded_limit(row[2])
        rates = catalog_token_rates(token_rates.get(model))
        if flags or context is not None or output is not None or rates:
            result[model] = CatalogModelDetails(flags, context, output, rates)
    return result


def read_saved_catalogs(profile, scopes) -> dict[str, SavedCatalog]:
    result = {}
    try:
        with default_journal().transaction() as db:
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='model_catalog_cache'").fetchone() is None:
                return result
            if _detail_column(db):
                rows = db.execute("""SELECT provider, scope, started_ns, observed_at, ids,
                                     CASE WHEN length(details)<=? THEN details END AS details
                                     FROM model_catalog_cache
                                     WHERE profile=? AND ids IS NOT NULL AND length(ids)<=?""",
                                  (_MAX_DETAILS_BYTES, profile, _MAX_BYTES))
            else:
                rows = db.execute("""SELECT provider, scope, started_ns, observed_at, ids, NULL AS details
                                     FROM model_catalog_cache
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
                    details = _decode_details(row["details"], row["started_ns"], ids)
                    result[provider] = SavedCatalog(row["scope"], at, tuple(ids), details)
    except (OSError, ValueError, sqlite3.Error):
        return {}
    return result


def write_saved_catalog(profile, provider, started_ns, snapshot: SavedCatalog | None) -> bool:
    """Write at most one listing per profile and provider, fencing older refreshes."""
    scope = observed_at = ids = details = None
    bounded = True
    if snapshot is not None:
        safe = sorted({model for model in snapshot.ids if _safe_model_id(model)})
        bounded = len(safe) <= _MAX_IDS
        if bounded:
            scope, observed_at = snapshot.scope, snapshot.observed_at
            ids = json.dumps(safe, separators=(",", ":"))
            rows: dict[str, object] = {
                model: (row.capabilities, row.context_tokens, row.output_tokens)
                for model in safe if (row := snapshot.details.get(model)) is not None
            }
            if rates := {model: dict(row.token_rates) for model in rows
                         if (row := snapshot.details[model]).token_rates}:
                # The private key cannot be a model ID. Old readers can still use the other rows.
                rows["_token_rates"] = rates
            if rows:
                details = json.dumps([started_ns, rows], separators=(",", ":"))
                if len(details) > _MAX_DETAILS_BYTES:
                    details = None
    try:
        with default_journal().transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS model_catalog_cache (
                           profile TEXT NOT NULL, provider TEXT NOT NULL, started_ns INTEGER NOT NULL,
                           scope TEXT, observed_at INTEGER, ids TEXT, details TEXT, PRIMARY KEY(profile, provider))""")
            if not _detail_column(db):
                db.execute("ALTER TABLE model_catalog_cache ADD COLUMN details TEXT")
            db.execute("""INSERT INTO model_catalog_cache (profile,provider,started_ns,scope,observed_at,ids,details)
                          VALUES (?,?,?,?,?,?,?) ON CONFLICT(profile,provider) DO UPDATE SET
                          started_ns=excluded.started_ns,scope=excluded.scope,observed_at=excluded.observed_at,
                          ids=excluded.ids,details=excluded.details
                          WHERE model_catalog_cache.started_ns<=excluded.started_ns""",
                       (profile, provider, started_ns, scope, observed_at, ids, details))
    except (OSError, ValueError, sqlite3.Error):
        return False
    return bounded
