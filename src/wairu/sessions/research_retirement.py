"""Retire a completed study's private corpus without opening a model client."""

import asyncio
import os
from pathlib import Path

from wairu.sessions.journal import contract_digest
from wairu.sessions.research_corpus import assert_run_scoped, research_collection_name


def _storage_binding(config) -> tuple[dict, str] | None:
    options = dict(config.get("storage.vector", {}))
    kind = str(options.get("type", "")).lower()
    if kind == "chromadb":
        from llmcore.storage.constants import is_in_memory_path

        path = options.get("path")
        if not path or is_in_memory_path(path):
            return None
        options["path"] = str(Path(path).expanduser().resolve())
        target = {"path": options["path"]}
    elif kind == "pgvector":
        from psycopg.conninfo import conninfo_to_dict

        dsn = options.get("db_url") or os.environ.get("LLMCORE_STORAGE_VECTOR_DB_URL")
        if not dsn:
            return None
        connection = conninfo_to_dict(dsn)
        routing = ("host", "hostaddr", "port", "dbname", "user", "options", "service", "target_session_attrs")
        target = {
            "connection": {
                key: connection.get(key, os.environ.get(f"PG{key.upper()}")) for key in routing
            },
            "service_file": os.environ.get("PGSERVICEFILE"),
            "tables": [options.get("collections_table_name"), options.get("vectors_table_name")],
        }
    else:
        return None
    return options, contract_digest({"type": kind, **target})


def research_retirement(config, session_id: str) -> dict | None:
    """Record the target's identity without serializing connection options."""
    binding = _storage_binding(config)
    return _receipt(*binding, session_id) if binding is not None else None


def _receipt(options: dict, identity: str, session_id: str) -> dict:
    collection = assert_run_scoped(
        research_collection_name(session_id), default_collection=options.get("default_collection") or "default",
    )
    return {"collection": collection, "storage": identity}


async def retire_research_corpus(retirement: dict, *, config_path: Path | None, session_id: str) -> None:
    from llmcore import LLMCore
    from llmcore.storage.manager import VECTOR_STORAGE_MAP

    config = await asyncio.to_thread(LLMCore.load_config, str(config_path) if config_path else None)
    binding = await asyncio.to_thread(_storage_binding, config)
    if binding is None or retirement != _receipt(*binding, session_id):
        raise ValueError("Restore the original vector storage settings and run research --resume.")
    options, _ = binding
    kind = str(options["type"]).lower()
    if kind == "chromadb" and not await asyncio.to_thread(Path(options["path"]).is_dir):
        raise ValueError("The original vector storage directory is unavailable. Reopen it and run research --resume.")
    backend = VECTOR_STORAGE_MAP[kind]()
    try:
        await backend.initialize(options)
        collection = retirement["collection"]
        if collection in await backend.list_collections():
            deleted = await backend.delete_collection(collection, force=True)
            if not deleted and collection in await backend.list_collections():
                raise ValueError("The vector backend did not retire the research collection.")
    finally:
        await backend.close()
