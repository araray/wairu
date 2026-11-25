"""Check the installed preview contracts using local, fixed inputs."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory

DISTRIBUTIONS = ("avui", "confy", "grimoire", "llmcore", "semantiscan", "wairu")


def _roles() -> bool:
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.council_roles import BASE_SPELL, bind_voter

    runtime = build_grimoire_runtime({}, validate=True)
    selector = "wairu/council/roles/verifier"
    base = runtime.render_system(BASE_SPELL)
    bound = bind_voter(runtime, selector, base)
    pinned = bind_voter(runtime, f"{selector}@{bound['sha256']}", base)
    return bound == pinned and bool(bound["instructions"])


def _runtime_runes() -> bool:
    from grimoire.bind.wairu import replace_wairu_runtime_runes

    return callable(replace_wairu_runtime_runes)


def _guarded_chat() -> bool:
    from llmcore.api import LLMCore

    from wairu.sessions.spending import require_guarded_chat

    require_guarded_chat(LLMCore, stream=True, scheduled=True)
    return (
        LLMCore.supports_guarded_chat_pools
        and LLMCore.supports_scheduled_recorded_streams
        and LLMCore.supports_saved_guarded_streams
        and LLMCore.supports_guarded_context_recovery
        and LLMCore.supports_guarded_pool_context_recovery
        and LLMCore.supports_saved_stream_tool_results
        and LLMCore.supports_saved_buffered_tool_results
        and callable(LLMCore.preview_chat_destination)
        and callable(LLMCore.get_saved_chat_completion)
    )


def _native_sdk() -> bool:
    from openai import AsyncOpenAI

    return callable(AsyncOpenAI)


def _tool_proposal_validation() -> bool:
    from llmcore.api import LLMCore

    return LLMCore.supports_tool_proposal_validation is True and all(
        "validate_tool_proposal" in signature(method).parameters
        for method in (LLMCore.chat, LLMCore.chat_with_usage)
    )


def _terminal() -> bool:
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.geometry import Size

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.workflows import Workflows
    from wairu.tui.workflow_inspector import WorkflowInspector

    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = Workflows(SessionJournal(root / "journal.sqlite"), root)
        fixture_id = "0" * 32
        backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
        inspector = WorkflowInspector(store, fixture_id, backend=backend)
        return inspector.graph is not None and callable(getattr(inspector.app, "suspend_for", None))


def _indexed_evidence() -> bool:
    from chromadb import PersistentClient
    from semantiscan import read_exact_chunks, search_exact_chunks, verify_exact_generation
    from semantiscan.adapters import open_local_chroma

    return all(
        callable(api)
        for api in (
            PersistentClient,
            read_exact_chunks,
            search_exact_chunks,
            verify_exact_generation,
            open_local_chroma,
        )
    )


def _managed_docker() -> bool:
    from docker import DockerClient
    from llmcore.agents.sandbox.managed_docker import DockerManagedExecution
    from llmcore.agents.sandbox.managed_workspace import pack_workspace

    return (
        callable(DockerClient) and callable(DockerManagedExecution.start_process)
        and callable(DockerManagedExecution.lookup_start) and callable(pack_workspace)
        and callable(DockerManagedExecution.list_artifacts) and callable(DockerManagedExecution.read_artifact)
        and callable(DockerManagedExecution.list_operations)
        and callable(DockerManagedExecution.connect_ssh)
    )


def _layered_config() -> bool:
    from confy.loader import Config

    config = Config(
        defaults={"preview": {"rows": [{"marker": 7}]}},
        prefix="WAIRU_PREVIEW_PROBE",
        load_dotenv_file=False,
        track_provenance=True,
    )
    return (
        config.app("preview").rows[0].marker == 7 and config.provenance("preview.rows") is not None
    )


def _mcp() -> bool:
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client
    from mcp.server.fastmcp import FastMCP

    from wairu.plugins.mcp_resources import expand_resource_template

    return (
        all(callable(api) for api in (ClientSession, stdio_client, FastMCP))
        and expand_resource_template("memo://record/{name}", {"name": "one two"}) == "memo://record/one%20two"
    )


def _acp_editor() -> bool:
    from acp.schema import ClientCapabilities, FileSystemCapabilities

    from wairu.host.acp import WairuAcp

    with TemporaryDirectory() as directory:
        editor = WairuAcp(directory)
        capabilities = ClientCapabilities(fs=FileSystemCapabilities(read_text_file=True))
        response = asyncio.run(editor.initialize(1, capabilities))
        return response.protocol_version == 1 and response.agent_capabilities.load_session and editor.read_buffer


def _probe(check: Callable[[], bool]) -> dict[str, str]:
    try:
        if check():
            return {"status": "available"}
        return {"status": "unavailable", "reason": "contract_mismatch"}
    except Exception as exc:
        # Error strings from dependencies can contain private paths or settings.
        return {"status": "unavailable", "reason": type(exc).__name__}


def preview_report() -> dict:
    packages = {}
    for name in DISTRIBUTIONS:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    capabilities = {
        name: _probe(check)
        for name, check in (
            ("layered_config", _layered_config),
            ("versioned_voter_role", _roles),
            ("atomic_runtime_runes", _runtime_runes),
            ("guarded_chat", _guarded_chat),
            ("native_openai_sdk", _native_sdk),
            ("native_tool_proposal_validation", _tool_proposal_validation),
            ("avui_workflow", _terminal),
            ("exact_index_apis", _indexed_evidence),
            ("mcp_sdk", _mcp),
            ("acp_editor", _acp_editor),
            ("managed_docker", _managed_docker),
        )
    }
    available = all(row["status"] == "available" for row in capabilities.values())
    return {
        "schema": "wairu.preview.check.v1",
        "ready": available and all(packages.values()),
        "packages": packages,
        "capabilities": capabilities,
    }


def main() -> int:
    report = preview_report()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
