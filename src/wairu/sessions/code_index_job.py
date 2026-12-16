"""Run the built-in workspace index under Wairu's local job supervisor."""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import sys
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from wairu.config.resolver import resolve_config
from wairu.plugins.code_index import CodeIndexUnavailable, WorkspaceCodeIndex, keyword_snapshot_api
from wairu.plugins.registry import workspace_plugin_config, workspace_semantiscan_config
from wairu.sessions.journal import contract_bytes, contract_digest, default_journal
from wairu.sessions.process_jobs import ProcessJobs, job_command_digest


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
    config_scope: str = "runtime"
    backend_stamp: str | None = None
    keyword_only: bool = False

    def __post_init__(self):
        if type(self.keyword_only) is not bool or (self.keyword_only and self.backend_stamp is not None):
            raise IndexRequestError("Invalid keyword-only index request.")


@dataclass(frozen=True)
class IndexLaunch:
    request: IndexRequest
    timeout_seconds: int

    @property
    def argv(self) -> list[str]:
        body = asdict(self.request)
        if not self.request.keyword_only:
            body.pop("keyword_only")
        return [sys.executable, "-P", "-m", __name__, json.dumps(body)]

    @property
    def label(self) -> str:
        return f"Code index · {self.request.collection}"

    @property
    def digest(self) -> str:
        return job_command_digest(self.argv, self.request.cwd, self.label, self.timeout_seconds)

    @property
    def review(self) -> dict:
        return {
            "command_sha256": self.digest,
            "arguments": {
                "target_path": self.request.target,
                "collection": self.request.collection,
                "timeout_seconds": self.timeout_seconds,
                **({"keyword_only": True} if self.request.keyword_only else {}),
            },
        }

    def start(self, jobs: ProcessJobs, *, job_id: str | None = None) -> dict:
        if self.request.cwd != jobs.workspace:
            raise IndexRequestError("The approved directory differs from the job workspace.")
        return jobs.start(
            self.argv,
            label=self.label,
            timeout_seconds=self.timeout_seconds,
            job_id=job_id,
        )


approved_index_launch: ContextVar[IndexLaunch | None] = ContextVar(
    "approved_index_launch", default=None
)


def _profile(config: str | Path | None, scope="runtime"):
    path = Path(config).expanduser().resolve(strict=True) if config else None
    effective = resolve_config(path, scope=scope)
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


def _prepare(config, target, collection, scope="runtime", *, keyword_only=False):
    path, effective, settings = _profile(config, scope)
    root, cwd, allowed_dirs = settings["_workspace_scope"]
    index = WorkspaceCodeIndex(root, cwd, allowed_dirs)
    target_path = index.target_directory(target or settings.get("target_path", "."))
    collection = collection or settings.get("collection", "default")
    index.collection_stream(collection)
    keyword_snapshot_api()
    request = IndexRequest(
        str(cwd),
        str(root),
        str(target_path),
        collection,
        str(path) if path else None,
        _configuration_stamp(effective),
        scope,
        keyword_only=keyword_only,
    )
    return request, effective, settings


def prepare_index_request(
    config: str | Path | None, target: str = "", collection: str = "", *, keyword_only: bool = False,
) -> IndexRequest:
    request, _, _ = _prepare(config, target, collection, keyword_only=keyword_only)
    return request


def start_index_job(request: IndexRequest, *, owner: str, timeout: int = 1800) -> dict:
    jobs = ProcessJobs(default_journal(), request.cwd, owner)
    admission = IndexLaunch(request, timeout).start(jobs)
    return {**admission, "collection": request.collection}


def _backend_stamp(client, settings: dict, *, create_key: bool = False) -> str:
    config = client.get_runtime_config()
    defaults = config.get("llmcore", {})
    backend = {
        "vector": config.get("storage", {}).get("vector", {}),
        "default_embedding_model": defaults.get("default_embedding_model"),
        "embedding": config.get("embedding", {}),
    }
    chunking = (settings.get("semantiscan_config") or {}).get("chunking", {})
    if chunking.get("contextual_enabled"):
        backend.update(
            default_provider=defaults.get("default_provider"),
            default_model=defaults.get("default_model"),
            providers=config.get("providers", {}),
        )
    with default_journal().transaction(write=create_key) as db:
        if create_key:
            db.execute(
                "CREATE TABLE IF NOT EXISTS code_index_authority (id INTEGER PRIMARY KEY, key BLOB NOT NULL)"
            )
            db.execute(
                "INSERT OR IGNORE INTO code_index_authority VALUES (1, ?)",
                (secrets.token_bytes(32),),
            )
        row = db.execute("SELECT key FROM code_index_authority WHERE id = 1").fetchone()
    if row is None:
        raise IndexRequestError("The approved indexing profile cannot be verified.")
    return hmac.digest(row["key"], contract_bytes(backend), "sha256").hex()


def prepare_session_index(
    client, bound_settings: dict, arguments: dict, *, scope: str
) -> IndexLaunch:
    from wairu.sessions.tool_routes import provider_tool_budgeted

    timeout = arguments.get("timeout_seconds", 1800)
    if type(timeout) is not int or not 1 <= timeout <= 86400:
        raise IndexRequestError("Choose a whole-second job timeout from 1 to 86400.")
    keyword_only = arguments.get("keyword_only", False)
    if type(keyword_only) is not bool:
        raise IndexRequestError("Set keyword_only to true or false.")
    if provider_tool_budgeted() and not keyword_only:
        raise IndexRequestError("Budgeted turns can only start local index builds. Set keyword_only=true.")
    request, _, settings = _prepare(
        client.get_config_file_path(),
        arguments.get("target_path", ""),
        arguments.get("collection", ""),
        scope,
        keyword_only=keyword_only,
    )
    if settings != bound_settings:
        raise IndexRequestError(
            "The indexing settings differ from the session. Reopen it before starting a rebuild."
        )
    if not keyword_only:
        request = replace(request, backend_stamp=_backend_stamp(client, settings, create_key=True))
    return IndexLaunch(request, timeout)


async def _client(config: str | Path | None, effective: dict):
    from llmcore.api import LLMCore

    from wairu.credentials import llmcore_credential_options
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime

    runtime = await asyncio.to_thread(
        build_grimoire_runtime,
        effective.get("wairu", {}).get("grimoire", {}),
    )
    return await LLMCore.create(
        config_file_path=str(config) if config else None,
        **llmcore_credential_options(LLMCore.create),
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
        request.config_scope,
        keyword_only=request.keyword_only,
    )
    if actual != replace(request, backend_stamp=None):
        raise IndexRequestError(
            "The checkout, target or indexing profile changed before the build started."
        )
    plugin = SemantiscanPlugin(settings)
    await plugin.initialize()
    client = None
    try:
        if not request.keyword_only:
            client = await _client(request.config, effective.values)
            if await asyncio.to_thread(_configuration_stamp, effective) != request.profile_stamp:
                raise IndexRequestError("The indexing profile changed while opening the backend.")
            if request.backend_stamp is not None and not hmac.compare_digest(
                request.backend_stamp,
                await asyncio.to_thread(_backend_stamp, client, settings),
            ):
                raise IndexRequestError("The background backend differs from the session's index backend.")
            plugin.set_llmcore(client)
        report = await plugin.build_workspace_index(
            request.target, request.collection, progress=progress, keyword_only=request.keyword_only,
        )
    finally:
        try:
            await plugin.shutdown()
        finally:
            if client is not None:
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
    receipt: Path | None = None,
    generation: str | None = None,
    path: str = "",
) -> dict:
    from wairu.plugins.builtin.lsp import LanguageNavigationPlugin
    from wairu.plugins.builtin.semantiscan import SemantiscanPlugin

    if path and generation is not None:
        raise ValueError("A search path requires current files. Omit the retained generation.")
    config_path, effective, settings = await asyncio.to_thread(_profile, config)
    plugin = SemantiscanPlugin(settings)
    await plugin.initialize()
    selected = plugin.search_strategy(query, strategy)
    client = navigation = None
    invalid_navigation = False
    started = time.monotonic()

    async def start_client():
        nonlocal client
        client = await _client(config_path, effective.values)
        return client

    plugin.set_search_client(start_client)
    try:
        if not path and generation is None and selected == "lexical" and (strategy or plugin.strategy) in {"auto", "local"}:
            navigation_settings = workspace_plugin_config(effective.values.get("wairu", {}).get("plugins")).get("lsp", {})
            if navigation_settings.get("servers"):
                try:
                    navigation = LanguageNavigationPlugin(navigation_settings)
                    await navigation.initialize()
                except (OSError, ValueError):
                    navigation = None
                    invalid_navigation = True
                else:
                    plugin.set_navigator(lambda: navigation.navigator)
        if generation is None:
            report = await plugin.search_code(query, top_k=top_k, collection=collection, strategy=strategy, path=path)
        else:
            report = await plugin.search_retained(query, generation, top_k=top_k, collection=collection, strategy=strategy)
        if invalid_navigation and "degradation" in report:
            report["degradation"].append("lsp_invalid_configuration")
        if receipt is not None and report.get("status") == "success":
            from wairu.sessions.code_search_receipt import save_code_search_receipt

            report["receipt"] = await asyncio.to_thread(
                save_code_search_receipt, receipt, settings["_workspace_scope"][0], report,
                elapsed_ms=round((time.monotonic() - started) * 1000),
            )
        return report
    finally:
        try:
            await plugin.shutdown()
        finally:
            if navigation is not None:
                await navigation.shutdown()
            if client is not None:
                await client.close()


def run_index_list(
    config: str | Path | None, *, collection: str = "", before: int | None = None, limit: int = 20,
) -> dict:
    _, _, settings = _profile(config)
    index = WorkspaceCodeIndex(*settings["_workspace_scope"])
    return index.list_generations(collection or settings.get("collection", "default"), before=before, limit=limit)


def run_keyword_index_list(config: str | Path | None, *, before: int | None = None) -> dict:
    _, _, settings = _profile(config)
    index = WorkspaceCodeIndex(*settings["_workspace_scope"])
    return index.list_keyword_generations(default_journal(), before=before)


async def run_index_prune(
    config: str | Path | None,
    *,
    collection: str,
    keep: int,
    dry_run: bool,
    discard_closed_swarm_retries: bool = False,
    discard_saved_swarm_followups: bool = False,
) -> dict:
    from wairu.plugins.builtin.semantiscan import SemantiscanPlugin

    path, effective, settings = await asyncio.to_thread(_profile, config)
    plugin = SemantiscanPlugin(settings)
    await plugin.initialize()
    client = None
    try:
        preview = await plugin.prune_workspace_index(
            collection, keep=keep, dry_run=True,
            discard_closed_swarm_retries=discard_closed_swarm_retries,
            discard_saved_swarm_followups=discard_saved_swarm_followups,
        )
        eligible = [row for row in preview["generations"] if row["status"] == "eligible"]
        if dry_run or not eligible:
            if not dry_run and preview["generations"]:
                preview["status"] = "partial"
            return {**preview, "dry_run": dry_run}
        if any(row.get("vector_index", True) for row in eligible):
            try:
                client = await _client(path, effective.values)
            except Exception:
                pass
            else:
                plugin.set_llmcore(client)
        return await plugin.prune_workspace_index(
            collection, keep=keep, dry_run=False,
            discard_closed_swarm_retries=discard_closed_swarm_retries,
            discard_saved_swarm_followups=discard_saved_swarm_followups,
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
    except (IndexRequestError, CodeIndexUnavailable) as exc:
        report = {"status": "error", "error": str(exc)}
    except Exception as exc:
        report = {"status": "error", "error": f"Index build failed ({type(exc).__name__})."}
    emit("index.finished", **report)
    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
