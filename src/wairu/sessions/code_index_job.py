"""Run the built-in workspace index under Wairu's local job supervisor."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from wairu.config.resolver import resolve_config
from wairu.plugins.code_index import WorkspaceCodeIndex
from wairu.plugins.registry import workspace_plugin_config, workspace_semantiscan_config
from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.process_jobs import ProcessJobs


class IndexRequestError(ValueError):
    """The index request has no valid workspace or indexing profile."""


@dataclass(frozen=True)
class IndexRequest:
    cwd: str
    checkout: str
    target: str
    collection: str
    config: str | None
    profile_stamp: str


def _profile(config: str | Path | None):
    path = Path(config).expanduser().resolve(strict=True) if config else None
    effective = resolve_config(path, scope="runtime")
    if path is not None and not any(
        layer.source == "cli" and layer.state == "loaded" for layer in effective.layers
    ):
        raise IndexRequestError("The selected Wairu configuration could not be loaded.")
    section = effective.values.get("wairu", {})
    settings = workspace_semantiscan_config(workspace_plugin_config(section.get("plugins")))
    return path, effective, settings


def _configuration_stamp(effective) -> str:
    paths = [layer.path for layer in effective.layers]
    paths.append(Path.home() / ".config/llmcore/config.toml")
    try:
        from dotenv import find_dotenv
    except ImportError:
        pass
    else:
        if dotenv_file := find_dotenv(usecwd=True):
            paths.append(Path(dotenv_file))
    identities = []
    for path in paths:
        try:
            revision = path.stat()
        except FileNotFoundError:
            identities.append([str(path), None])
        else:
            identities.append(
                [
                    str(path),
                    revision.st_dev,
                    revision.st_ino,
                    revision.st_size,
                    revision.st_mtime_ns,
                    revision.st_ctime_ns,
                ]
            )
    return contract_digest({"layers": identities})


def _prepare(config, target, collection):
    path, effective, settings = _profile(config)
    root, cwd, allowed_dirs = settings["_workspace_scope"]
    index = WorkspaceCodeIndex(root, cwd, allowed_dirs)
    target_path = index.target_directory(target or settings.get("target_path", "."))
    collection = collection or settings.get("collection", "default")
    index.collection_stream(collection)
    request = IndexRequest(
        str(cwd),
        str(root),
        str(target_path),
        collection,
        str(path) if path else None,
        _configuration_stamp(effective),
    )
    return request, effective, settings


def prepare_index_request(
    config: str | Path | None, target: str = "", collection: str = ""
) -> IndexRequest:
    request, _, _ = _prepare(config, target, collection)
    return request


def start_index_job(request: IndexRequest, *, owner: str, timeout: int = 1800) -> dict:
    jobs = ProcessJobs(default_journal(), request.cwd, owner)
    admission = jobs.start(
        [sys.executable, "-P", "-m", __name__, json.dumps(asdict(request))],
        label=f"Code index · {request.collection}",
        timeout_seconds=timeout,
    )
    return {**admission, "collection": request.collection}


async def _client(config: str | Path | None, effective: dict):
    from llmcore.api import LLMCore

    from wairu.integrations.grimoire_runtime import build_grimoire_runtime

    runtime = await asyncio.to_thread(
        build_grimoire_runtime,
        effective.get("wairu", {}).get("grimoire", {}),
    )
    return await LLMCore.create(
        config_file_path=str(config) if config else None,
        **runtime.llmcore_options(),
    )


async def run_index_build(
    request: IndexRequest,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    from wairu.plugins.builtin.semantiscan import SemantiscanPlugin

    actual, effective, settings = await asyncio.to_thread(
        _prepare,
        request.config,
        request.target,
        request.collection,
    )
    if actual != request:
        raise IndexRequestError(
            "The checkout, target or indexing profile changed before the build started."
        )
    plugin = SemantiscanPlugin(settings)
    await plugin.initialize()
    client = await _client(request.config, effective.values)
    try:
        if await asyncio.to_thread(_configuration_stamp, effective) != request.profile_stamp:
            raise IndexRequestError("The indexing profile changed while opening the backend.")
        plugin.set_llmcore(client)
        report = await plugin.build_workspace_index(
            request.target, request.collection, progress=progress
        )
    finally:
        try:
            await plugin.shutdown()
        finally:
            await client.close()
    report["error_count"] = len(report.pop("errors", []))
    report["warning_count"] = len(report.pop("warnings", []))
    return report


async def run_index_search(
    config: str | Path | None,
    query: str,
    *,
    collection: str = "",
    strategy: str = "",
    top_k: int = 0,
) -> dict:
    from wairu.plugins.builtin.semantiscan import SemantiscanPlugin

    path, effective, settings = await asyncio.to_thread(_profile, config)
    plugin = SemantiscanPlugin(settings)
    await plugin.initialize()
    strategy = strategy or plugin.strategy
    client = None if strategy == "sparse" else await _client(path, effective.values)
    try:
        if client is not None:
            plugin.set_llmcore(client)
        return await plugin.search_code(
            query, top_k=top_k, collection=collection, strategy=strategy
        )
    finally:
        try:
            await plugin.shutdown()
        finally:
            if client is not None:
                await client.close()


def main() -> int:
    last = 0.0

    def emit(event, **body):
        print(json.dumps({"event": event, **body}), flush=True)

    def progress(files_seen, total_files):
        nonlocal last
        now = time.monotonic()
        if now - last >= 0.5 or files_seen == total_files:
            emit("index.progress", files_seen=files_seen, total_files=total_files)
            last = now

    try:
        request = IndexRequest(**json.loads(sys.argv[1]))
        report = asyncio.run(run_index_build(request, progress=progress))
    except IndexRequestError as exc:
        report = {"status": "error", "error": str(exc)}
    except Exception as exc:
        report = {"status": "error", "error": f"Index build failed ({type(exc).__name__})."}
    emit("index.finished", **report)
    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
