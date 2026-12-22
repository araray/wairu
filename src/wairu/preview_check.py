"""Check the installed preview contracts using local, fixed inputs."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sysconfig
import tomllib
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, distribution
from inspect import iscoroutinefunction, signature
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import url2pathname

DISTRIBUTIONS = ("avui", "confy", "grimoire", "llmcore", "semantiscan", "wairu")
EDITABLE_DISTRIBUTIONS = ("confy", "grimoire", "llmcore", "wairu")
RENAMED_DISTRIBUTIONS = {"confy", "grimoire", "llmcore"}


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


def _published_personas() -> bool:
    from grimoire import Grimoire
    from grimoire.personas import PersonaDraft

    return callable(Grimoire.persona_catalog) and callable(PersonaDraft.model_validate)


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


def _pool_bootstrap_without_default() -> bool:
    from llmcore.api import LLMCore

    return (getattr(LLMCore, "supports_optional_default_provider", False) is True
            and "require_default_provider" in signature(LLMCore.create).parameters)


def _native_sdk() -> bool:
    from openai import AsyncOpenAI

    return callable(AsyncOpenAI)


def _private_provider_loading() -> bool:
    from llmcore.api import LLMCore
    from llmcore.providers.manager import ProviderManager

    return (
        iscoroutinefunction(LLMCore.ensure_configured_provider_async)
        and iscoroutinefunction(ProviderManager.create)
        and "provider_api_key_resolver" in signature(LLMCore.create).parameters
    )


def _tool_proposal_validation() -> bool:
    from llmcore.api import LLMCore

    return LLMCore.supports_tool_proposal_validation is True and all(
        "validate_tool_proposal" in signature(method).parameters
        for method in (LLMCore.chat, LLMCore.chat_with_usage)
    )


def _recorded_tool_feedback() -> bool:
    from llmcore.api import LLMCore

    from wairu.sessions.tool_dispatch import native_tool_feedback_supported

    required = {"retain_tool_requests", "required_tool_result_ids"}
    return native_tool_feedback_supported(LLMCore) and all(
        required <= signature(method).parameters.keys() for method in (LLMCore.chat, LLMCore.chat_with_usage)
    )


def _recorded_openrouter_trailer() -> bool:
    from llmcore.providers.openrouter_provider import OpenRouterProvider
    from llmcore.sessions.completion import NativeStreamEvidence

    evidence = NativeStreamEvidence(
        allow_tools=False, allow_usage_trailer=OpenRouterProvider.supports_usage_trailer_replay,
    )
    envelope = {"id": "preview", "model": "preview/model"}
    replay = {"replay_reasoning_details": [{"type": "reasoning.encrypted", "data": "fixture"}]}
    terminal = {**envelope, "choices": [{"delta": replay, "finish_reason": "stop"}]}
    trailer = {**envelope, "choices": [{"delta": replay, "finish_reason": None}]}
    return (
        evidence.observe(terminal, "")
        and not evidence.observe(trailer, "", reported_usage=True)
        and evidence.require_terminal() == ("stop", None)
    )


def _recorded_tool_cutoff() -> bool:
    from llmcore.api import LLMCore
    from llmcore.sessions.completion import NativeStreamEvidence

    if "accept_truncated_tool_stream" not in signature(LLMCore.chat).parameters:
        return False
    evidence = NativeStreamEvidence(allow_tools=True)
    partial = {"index": 0, "id": "preview", "type": "function",
               "function": {"name": "read_file", "arguments": "{"}}
    evidence.observe({"choices": [{"delta": {"tool_calls": [partial]}}]}, "")
    evidence.observe({"choices": [{"delta": {}, "finish_reason": "length"}]}, "")
    return evidence.require_terminal(accept_truncated_tools=True) == ("length", None) and evidence.truncated_tools


def _recorded_request_observers() -> bool:
    from llmcore.routing.context_manifest import (
        AttemptContextPolicy,
        PreparedTextProbe,
        capture_context_packing,
    )

    policy = AttemptContextPolicy(
        b"0" * 32, capture_preparation=True, http_observer=lambda _: None,
        http_progress_observer=lambda _: None, stream_activity_observer=lambda _: None,
        text_probe=PreparedTextProbe(None, None), prepared_query_observer=lambda *_: None,
    )
    return policy.capture_preparation and callable(capture_context_packing)


def _darwin_act_resume() -> bool:
    from llmcore.agents.cognitive.models import ActResumeCheckpoint
    from llmcore.agents.cognitive.phases.cycle import CognitiveCycle

    return (CognitiveCycle.supports_act_resume is True and callable(ActResumeCheckpoint.capture)
            and "act_resume" in signature(CognitiveCycle.run_streaming).parameters)


def _darwin_source_history() -> bool:
    from llmcore.agents.cognitive.phases.cycle import CognitiveCycle
    from llmcore.api import LLMCore

    from wairu.sessions.darwin_source_history import source_history_enabled
    from wairu.sessions.swarm_darwin import supports_hosted_source_history

    return source_history_enabled({}, CognitiveCycle, observe_edits=True) and supports_hosted_source_history(
        LLMCore.describe_hosted_tool_engine,
    )


def _darwin_native_decision_resume() -> bool:
    from llmcore.agents.cognitive.models import NativeDecisionCheckpoint
    from llmcore.agents.cognitive.phases.cycle import CognitiveCycle

    return (CognitiveCycle.supports_native_decision_resume is True
            and callable(NativeDecisionCheckpoint.from_response)
            and "decision_resume" in signature(CognitiveCycle.run_streaming).parameters)


def _darwin_observe_resume() -> bool:
    from llmcore.agents.cognitive.models import ObserveResumeCheckpoint
    from llmcore.agents.cognitive.phases.cycle import CognitiveCycle

    return (CognitiveCycle.supports_observe_resume is True
            and getattr(CognitiveCycle, "supports_unregistered_observe_resume", False) is True
            and "result" in ObserveResumeCheckpoint.model_fields
            and "observe_resume" in signature(CognitiveCycle.run_streaming).parameters)


def _terminal() -> bool:
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.geometry import Size

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.workflows import Workflows
    from wairu.tui.theme_view import _palette_theme
    from wairu.tui.workflow_inspector import WorkflowInspector

    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = Workflows(SessionJournal(root / "journal.sqlite"), root)
        fixture_id = "0" * 32
        backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
        inspector = WorkflowInspector(store, fixture_id, backend=backend)
        if not callable(getattr(inspector.app, "set_theme", None)):
            return False
        theme = _palette_theme(inspector.app, "high-contrast")
        inspector.app.set_theme(theme)
        return (inspector.graph is not None and callable(getattr(inspector.app, "suspend_for", None))
                and inspector.app.theme is theme)


def _next_views() -> bool:
    """Exercise the actual picker. AVUI builds with different behavior share a version."""
    from avui import Application
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Point, Rect, Size

    from wairu.repl.appearance import NEXT_VIEWS
    from wairu.tui.theme_view import ThemeController, ThemePicker
    from wairu.tui.views.design import VIEWS

    if tuple(VIEWS) != NEXT_VIEWS:
        return False
    with TemporaryDirectory() as directory:
        path = Path(directory) / "profile.toml"
        path.write_text('[wairu.interactive]\nnext_theme="farol"\n', encoding="utf-8")
        backend = HeadlessBackend(HeadlessConfig(Size(120, 36)))
        app = Application(id="wairu-views", backend=backend)
        controller = ThemeController(app, path, next_profile=True)
        for name in NEXT_VIEWS:
            controller.preview(name)
        choices = ThemePicker(controller, lambda *_: None).choices
        choices.arrange(Rect(Point(0, 0), Size(80, len(controller.names))))
        return choices.cursor_key == "farol" and choices.visible_range.first == 0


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


def _indexed_opening_context() -> bool:
    from semantiscan.retrieval.keyword_snapshot import keyword_line_window

    lines = ["def load_project_config():", "    return None", "",
             "def loadProjectConfig():", "    return True"]
    return keyword_line_window("loadProjectConfig", lines, max_lines=3) == (2, 5)


def _persona_memory() -> bool:
    from semantiscan.memory.persona import PersonaGitSource, PersonaMemory, PersonaProposalSource

    return all(callable(api) for api in (
        PersonaMemory.preview, PersonaMemory.erase, PersonaMemory.resolve_revisions,
        PersonaGitSource.from_record, PersonaProposalSource.from_record,
    ))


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


def _host_research() -> bool:
    return asyncio.run(_check_host_research())


async def _check_host_research() -> bool:
    from llmcore.api import LLMCore
    from tomlkit import dumps

    from wairu.plugins.builtin.web import WebPlugin
    from wairu.plugins.registry import configure_host_research

    with TemporaryDirectory() as directory:
        root = Path(directory)
        profile = root / "profile.toml"
        archive = str(root / "archive")
        profile.write_text(dumps({"wairu": {"research": {"host_store_dir": archive}}}), encoding="utf-8")
        config = LLMCore.load_config(str(profile), load_dotenv_file=False)
        web = WebPlugin()
        await web.initialize()
        try:
            return (
                await configure_host_research(web, config, "preview", store_dir=archive)
                and config.get("wairu.research.host_store_dir") == archive
                and "research_read" in {tool.name for tool in web.get_tools()}
            )
        finally:
            await web.shutdown()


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


def _editable_metadata_issue(installed) -> dict[str, str] | None:
    """A package can import live sources while keeping stale wheel metadata."""
    try:
        provenance = json.loads(installed.read_text("direct_url.json") or "{}")
        if provenance.get("dir_info", {}).get("editable") is not True:
            return None
        url = urlsplit(provenance["url"])
        if url.scheme != "file" or not url.path:
            return {"reason": "editable_source_unavailable"}
        location = url.path if url.netloc in ("", "localhost") else f"//{url.netloc}{url.path}"
        with (Path(url2pathname(location)) / "pyproject.toml").open("rb") as stream:
            declared = tomllib.load(stream).get("project", {}).get("version")
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return {"reason": "editable_source_unavailable"}
    if declared is not None and declared != installed.version:
        return {"reason": "editable_version_drift", "checkout_version": declared, "installed_version": installed.version}
    return None


def _installed_launcher(name: str, expected_version: str | None) -> bool:
    if expected_version is None:
        return False
    script = Path(sysconfig.get_path("scripts")) / (f"{name}.exe" if os.name == "nt" else name)
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "FORCE_COLOR", "CLICOLOR_FORCE"):
        env.pop(key, None)
    env.update(NO_COLOR="1", TERM="dumb", PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1")
    reply = subprocess.run([str(script), "--version"], env=env, capture_output=True, text=True, timeout=15, check=True)
    return f"wairu version {expected_version}" in reply.stdout.splitlines()


def preview_report(*, editable: bool = False, index_evidence: bool = False, avui: bool = False) -> dict:
    packages = {}
    distributions = {}
    conflicts = {}
    editable_issues = {}
    required = EDITABLE_DISTRIBUTIONS if editable else DISTRIBUTIONS
    if editable and index_evidence:
        required += ("semantiscan",)
    if editable and avui:
        required += ("avui",)
    for name in required:
        aliases = (name, f"namandu-{name}") if name in RENAMED_DISTRIBUTIONS else (name,)
        installed = {}
        for alias in aliases:
            try:
                installed[alias] = distribution(alias)
            except PackageNotFoundError:
                continue
        packages[name] = None
        if len(installed) == 1:
            ((owner, metadata),) = installed.items()
            distributions[name], packages[name] = owner, metadata.version
            if issue := _editable_metadata_issue(metadata):
                editable_issues[name] = issue
        elif installed:
            conflicts[name] = list(installed)
    checks = {
        "classic_launcher": lambda: _installed_launcher("wairu", packages["wairu"]),
        "next_launcher": lambda: _installed_launcher("wairu-next", packages["wairu"]),
        "layered_config": _layered_config,
        "host_research": _host_research,
        "versioned_voter_role": _roles,
        "published_personas": _published_personas,
        "atomic_runtime_runes": _runtime_runes,
        "guarded_chat": _guarded_chat,
        "pool_bootstrap_without_default": _pool_bootstrap_without_default,
        "private_provider_loading": _private_provider_loading,
        "native_tool_proposal_validation": _tool_proposal_validation,
        "recorded_tool_feedback": _recorded_tool_feedback,
        "recorded_openrouter_trailer": _recorded_openrouter_trailer,
        "recorded_tool_cutoff": _recorded_tool_cutoff,
        "recorded_request_observers": _recorded_request_observers,
        "darwin_act_resume": _darwin_act_resume,
        "darwin_native_decision_resume": _darwin_native_decision_resume,
        "darwin_observe_resume": _darwin_observe_resume,
    }
    if index_evidence or not editable:
        checks.update(
            exact_index_apis=_indexed_evidence,
            indexed_opening_context=_indexed_opening_context,
            persona_memory=_persona_memory,
        )
    if avui or not editable:
        checks.update(avui_workflow=_terminal, avui_next_views=_next_views)
    if not editable:
        checks.update(
            native_openai_sdk=_native_sdk,
            mcp_sdk=_mcp,
            acp_editor=_acp_editor,
            managed_docker=_managed_docker,
            darwin_source_history=_darwin_source_history,
        )
    capabilities = {name: _probe(check) for name, check in checks.items()}
    available = all(row["status"] == "available" for row in capabilities.values())
    return {
        "schema": "wairu.preview.check.v1",
        "ready": available and all(packages.values()) and not editable_issues,
        "packages": packages,
        "distributions": distributions,
        "package_conflicts": conflicts,
        "editable_metadata_issues": editable_issues,
        "capabilities": capabilities,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editable", action="store_true", help="Check the four-repository editable profile")
    parser.add_argument("--index-evidence", action="store_true", help="Require Semantiscan in the editable profile")
    parser.add_argument("--avui", action="store_true", help="Require the NEXT terminal in the editable profile")
    args = parser.parse_args()
    report = preview_report(editable=args.editable, index_evidence=args.index_evidence, avui=args.avui)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
