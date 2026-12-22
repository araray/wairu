"""Completion, focused help and the credential input boundary."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory

from wairu.repl.catalog_cache import (
    CatalogModelDetails,
    SavedCatalog,
    cache_profile,
    catalog_token_rates,
    read_saved_catalogs,
    write_saved_catalog,
)
from wairu.repl.command_input import OperatorHistory, SlashCompleter
from wairu.repl.commands import CommandSpec, REPLCommandHandler
from wairu.sessions.journal import default_journal


def test_commandcode_route_scope_preserves_default_and_binds_messages_preference():
    from wairu.repl.model_catalog import provider_config_scope, require_provider_scopes

    gateway = {"type": "commandcode", "transport": "httpx"}
    config = {"providers": {"gateway": gateway}}
    client = SimpleNamespace(config=config)
    old_scope = provider_config_scope(client, "gateway")
    gateway["messages_api"] = "exclusive"
    assert provider_config_scope(client, "gateway") == old_scope
    gateway["messages_api"] = "all"
    with pytest.raises(ValueError, match="different provider configuration"):
        require_provider_scopes(config, {"gateway": old_scope})
    preferred_scope = provider_config_scope(client, "gateway")
    gateway["messages_api"] = "ALL"
    require_provider_scopes(config, {"gateway": preferred_scope})


def test_saved_catalog_is_advisory_profile_data_and_credential_changes_fence_old_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    profile = cache_profile(tmp_path / "one.toml")
    other = cache_profile(tmp_path / "two.toml")
    scope = "adapter-at-first-gateway"
    scopes = {"example": scope}
    snapshot = SavedCatalog(scope, 1795634568, ("team/chat-v1", "https://example.test/?secret=test"))
    assert not read_saved_catalogs(profile, scopes)
    assert not default_journal().path.exists()
    assert write_saved_catalog(profile, "example", 1, snapshot)
    assert read_saved_catalogs(profile, scopes) == {
        "example": SavedCatalog(scope, 1795634568, ("team/chat-v1",)),
    }
    assert not read_saved_catalogs(profile, {"example": "different-gateway"})
    assert not read_saved_catalogs(other, scopes)
    assert write_saved_catalog(other, "example", 1, snapshot)
    assert write_saved_catalog(profile, "example", 3, None)
    assert write_saved_catalog(profile, "example", 2, snapshot)
    assert not read_saved_catalogs(profile, scopes)
    assert read_saved_catalogs(other, scopes)


def test_saved_model_details_follow_the_listing_across_cache_versions(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    profile = cache_profile(tmp_path / "fixture.toml")
    journal = default_journal()
    ids = ("team/chat-v1",)
    scopes = {"example": "gateway"}
    with journal.transaction(write=True) as db:
        db.execute("""CREATE TABLE model_catalog_cache (
                      profile TEXT, provider TEXT, started_ns INTEGER,
                      scope TEXT, observed_at INTEGER, ids TEXT, PRIMARY KEY(profile, provider))""")
        db.execute("INSERT INTO model_catalog_cache VALUES (?,?,?,?,?,?)",
                   (profile, "example", 1, "gateway", 1795634568, '["team/chat-v1"]'))
    assert read_saved_catalogs(profile, scopes)["example"] == SavedCatalog("gateway", 1795634568, ids)
    details = {"team/chat-v1": CatalogModelDetails(("tools", "vision"), 65536, None)}
    snapshot = SavedCatalog("gateway", 1795634569, ids, details)
    assert write_saved_catalog(profile, "example", 2, snapshot)
    assert read_saved_catalogs(profile, scopes)["example"] == snapshot
    rates = catalog_token_rates({
        "prompt": "0", "completion": "1.25e-6", "input_cache_read": "NaN", "input_cache_write": "-1",
        "input_cache_write_1h": None, "unrelated": "1.0",
    }, per_token=True)
    assert rates == (("prompt", "0"), ("completion", "1.25"))
    priced = SavedCatalog("gateway", 1795634570, ids, {
        ids[0]: CatalogModelDetails(("tools", "vision"), 65536, None, rates),
    })
    assert write_saved_catalog(profile, "example", 3, priced)
    assert read_saved_catalogs(profile, scopes)["example"] == priced
    with journal.transaction(write=True) as db:
        db.execute("UPDATE model_catalog_cache SET started_ns=4, observed_at=1795634571 WHERE profile=?", (profile,))
    assert read_saved_catalogs(profile, scopes)["example"] == SavedCatalog("gateway", 1795634571, ids)


@pytest.mark.parametrize("invalidate", [False, True])
async def test_late_model_list_cannot_replace_newer_state(tmp_path, monkeypatch, invalidate):
    from wairu import credentials
    from wairu.repl import model_catalog

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(credentials, "credential_states", lambda _, **kwargs: {"gateway": "environment"})
    client = SimpleNamespace(config={"providers": {"gateway": {"type": "openai"}}})
    profile = cache_profile(tmp_path / "wairu.toml")
    session = SimpleNamespace(_llmcore=client, _model_catalogs={}, _catalog_cache_profile=profile)
    fetching = asyncio.Event()
    finish = asyncio.Event()

    async def fetch(*args, **kwargs):
        if fetching.is_set():
            return {"current-model": ("low",)}, {}
        fetching.set()
        await finish.wait()
        return {"old-model": ("high",)}, {}

    monkeypatch.setattr(model_catalog, "_fetch", fetch)
    older = asyncio.create_task(model_catalog.refresh_catalogs(session, "gateway"))
    try:
        await asyncio.wait_for(fetching.wait(), timeout=3)
        if invalidate:
            await model_catalog.invalidate_catalog(session, "gateway")
        else:
            [latest] = await model_catalog.refresh_catalogs(session, "gateway")
            assert latest.count == 1 and not latest.problem
    finally:
        finish.set()
        [discarded] = await older
    assert "superseded" in discarded.problem
    expected = set() if invalidate else {"current-model"}
    assert model_catalog.discovered_models(session, "gateway") == expected
    scopes = {"gateway": model_catalog.provider_config_scope(client, "gateway")}
    saved = read_saved_catalogs(profile, scopes)
    assert {model for snapshot in saved.values() for model in snapshot.ids} == expected


@pytest.mark.parametrize("columns", [123, 87, 80, 56])
async def test_next_help_uses_the_transcript_width(columns, monkeypatch):
    from io import StringIO

    from rich.console import Console

    from wairu.repl import commands

    stream = StringIO()
    monkeypatch.setattr(commands, "console", Console(file=stream, width=123))
    ui = SimpleNamespace(command_help_width=columns)
    handler = REPLCommandHandler(SimpleNamespace(next_profile=True, _ui=ui))
    handler.registry.register(CommandSpec(
        "demo", lambda _: None, aliases=("alias-with-a-very-long-name",),
        help="Read the [sample] without expanding markup", source="demo[plugin]",
    ))
    assert await handler.handle("/help")
    lines = stream.getvalue().splitlines()
    assert max(map(len, lines)) == columns
    start = next(i for i, line in enumerate(lines) if line.startswith("│ /tasks, /task "))
    end = next(i for i, line in enumerate(lines) if line.startswith("│ /theme "))
    summary = lines[start:end]
    if columns < 60:
        assert "Browse" not in summary[0]
        assert summary[1].startswith("│ Browse jobs")
    else:
        index = summary[0].index("Browse jobs")
        assert index <= 30
        assert all(line[1:index].isspace() for line in summary[1:])
    assert "reviews." in summary[-1]
    assert "[sample]" in stream.getvalue() and "demo[plugin]" in stream.getvalue()


@pytest.mark.parametrize(("name", "milestone"), [("memory", "F6"), ("persona", "F7"), ("engine", "F5")])
async def test_next_help_distinguishes_milestones_from_shortcuts(name, milestone, capsys):
    from wairu.repl.session import REPLSession

    handler = REPLCommandHandler(REPLSession(next_profile=True))
    registry = handler.registry
    assert milestone not in registry.resolve(name).help
    assert milestone not in dict(registry.complete("/" + name))["/" + name]
    assert milestone not in dict(registry.complete("/help " + name))["/help " + name]
    assert milestone not in next(line for line in handler._format_help().splitlines()
                                 if line.startswith("[cyan]/" + name + "[/cyan]"))
    await handler._cmd_help(name)
    detail = capsys.readouterr().out
    assert "/" + name in detail and milestone not in detail
    assert "F6 browses presets" in registry.resolve("swarm").help
    assert "press F3" in registry.resolve("council").help

    # The NEXT registry must not mutate the shared decorator or later classic sessions.
    classic = REPLCommandHandler(REPLSession())
    assert milestone in classic.registry.resolve(name).help


async def test_registry_drives_help_and_alias_completion(capsys):
    handler = REPLCommandHandler(None)
    handler.registry.register(CommandSpec("example", lambda args: True, ("ext",), "Example", "test"))
    completer = SlashCompleter(handler.registry)
    assert [entry.text for entry in completer.get_completions(Document("/ex", 3), None)] == [
        "/example", "/exit", "/export", "/export-md", "/ext",
    ]
    helps = handler.registry.complete("/help /ex")
    assert [value for value, _ in helps] == ["/help /example", "/help /exit", "/help /export", "/help /export-md", "/help /ext"]
    assert helps[0][1] == "Example" and helps[-1][1] == "Alias for /example · Example"
    assert [entry.text for entry in completer.get_completions(Document("/usage l", 8), None)] == ["/usage last"]
    assert [entry.text for entry in completer.get_completions(Document("/skills p"), None)] == [
        "/skills packs", "/skills pick", "/skills publish",
    ]
    assert [entry.text for entry in completer.get_completions(Document("/council po"), None)] == [
        "/council poll", "/council polls",
    ]
    assert [entry.text for entry in completer.get_completions(Document("/council ask --question-f"), None)] == [
        "/council ask --question-file",
    ]
    assert [entry.text for entry in completer.get_completions(Document("/council ask --roster-from l"), None)] == [
        "/council ask --roster-from latest",
    ]
    assert [entry.text for entry in completer.get_completions(Document("/council ask --sw"), None)] == [
        "/council ask --swarm-draft",
        "/council ask --swarm-evidence",
        "/council ask --swarm-passages-only",
    ]
    assert not list(completer.get_completions(Document("/usage l", 4), None))
    prefix = "/model default sa"
    [completion] = completer.get_completions(Document(prefix + " openrouter:vendor/model", len(prefix)), None)
    assert completion.text == "/model default save" and completion.start_position == -len(prefix)
    assert [entry.text for entry in completer.get_completions(Document("/model default sa"), None)] == [
        "/model default save",
    ]
    assert not list(completer.get_completions(Document("/auth add fixture-key"), None))
    names = [line.split("[cyan]/", 1)[1].split(",", 1)[0].split("[/cyan]", 1)[0]
             for line in handler._format_help().splitlines() if line.startswith("[cyan]/")]
    assert names == sorted(names)
    assert await handler.handle("/help /models")
    output = capsys.readouterr().out
    assert "INSTANCE:MODEL" in output and "/models" in output
    assert await handler.handle("/mode")
    assert "Matches /model" in capsys.readouterr().out


def test_council_draft_keeps_plain_questions_and_checks_structured_options(tmp_path, monkeypatch):
    from wairu.repl.council_draft import CouncilDraft, parse_council_draft

    assert parse_council_draft("What's the safest rollout?") == CouncilDraft("What's the safest rollout?")
    assert parse_council_draft('--question "Choose a path" --option "Keep it" --option "Remove it" --budget local') == (
        CouncilDraft("Choose a path", ("Keep it", "Remove it"), budget="local")
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "decision brief.md").write_bytes(b"Ship now?\r\n\r\nHold the migration until Friday.\r\n")
    assert parse_council_draft('--question-file "decision brief.md" --preset pair') == (
        CouncilDraft("Ship now?\n\nHold the migration until Friday.", preset="pair")
    )
    assert parse_council_draft('--question "What next?" --option A --option B --roster-from latest') == (
        CouncilDraft("What next?", ("A", "B"), roster_from="latest")
    )
    assert parse_council_draft('--question Q --require-citations --cite "one=doc one.txt:1-2" --cite two=README.md:3-5') == (
        CouncilDraft("Q", cite=("one=doc one.txt:1-2", "two=README.md:3-5"), require_citations=True)
    )
    assert parse_council_draft("--question Q --swarm-evidence batch --member 2 --member 1@3") == (
        CouncilDraft("Q", swarm_evidence="batch", members=("2", "1@3"))
    )
    assert parse_council_draft("--question Q --finding a:1@2 --finding b:3@4") == (
        CouncilDraft("Q", findings=("a:1@2", "b:3@4"))
    )
    assert parse_council_draft("--finding a:1@2 --finding b:3@4") == (
        CouncilDraft("", findings=("a:1@2", "b:3@4"))
    )
    assert parse_council_draft("--finding a:1@2 --swarm-passages-only") == (
        CouncilDraft("", findings=("a:1@2",), swarm_passages_only=True)
    )
    with pytest.raises(ValueError, match="applies to checked Swarm findings"):
        parse_council_draft("--worktree writer --swarm-passages-only")
    assert parse_council_draft("--question Q --finding a:1@2 --max-rounds 50 --review-between-rounds") == (
        CouncilDraft("Q", findings=("a:1@2",), max_rounds=50, review_between_rounds=True)
    )
    assert parse_council_draft("--question Q --preset pair --review-between-rounds") == (
        CouncilDraft("Q", preset="pair", review_between_rounds=True)
    )
    from wairu.sessions.council_swarm_draft import SWARM_REPAIR_QUESTION

    selector = f"{'f' * 32}/1@2#8"
    assert parse_council_draft(f"--swarm-draft '{selector}' --repair-only") == (
        CouncilDraft(SWARM_REPAIR_QUESTION, ("approve", "changes-requested"), swarm_draft=selector, repair_only=True)
    )
    with pytest.raises(ValueError, match="requires --swarm-draft"):
        parse_council_draft("--repair-only")
    scoped = parse_council_draft(f"--swarm-draft '{selector}' --draft-path 'a b.py' --draft-path c.py")
    assert scoped.draft_paths == ("a b.py", "c.py") and "selected file patches" in scoped.question
    with pytest.raises(ValueError, match="one checked Swarm draft"):
        parse_council_draft(f"--swarm-draft '{selector}' --finding a:1@2")
    for draft in ("--question Q --max-rounds 0", "--question Q --max-rounds 51"):
        with pytest.raises(ValueError, match="allows up to 50 council rounds"):
            parse_council_draft(draft)
    for roster in ("--preset pair", "--roster-from latest"):
        with pytest.raises(ValueError, match="supplies its own round limit"):
            parse_council_draft(f"--question Q {roster} --max-rounds 2")
    with pytest.raises(ValueError, match="Use /council ask"):
        parse_council_draft('--question "" --finding a:1@2')
    with pytest.raises(ValueError, match="Use --member with --swarm-evidence"):
        parse_council_draft("--question Q --member 1")
    with pytest.raises(ValueError, match="either --preset or --roster-from"):
        parse_council_draft("--question Q --preset pair --roster-from latest")
    with pytest.raises(ValueError, match="distinct nonempty"):
        parse_council_draft('--question Q --option A --option " A "')
    with pytest.raises(ValueError, match="Use /council ask"):
        parse_council_draft('--question Q --question-file "decision brief.md"')
    with pytest.raises(ValueError, match="plain text"):
        parse_council_draft("What follows an escape?\x1b[1A")


async def test_tools_schema_budget_can_override_disable_and_restore_the_profile(capsys):
    from types import SimpleNamespace

    from wairu.repl.session import REPLSession

    session = REPLSession(engine="lite", tool_schema_budget_override=3200)
    session._config = {"wairu": {"protocol": {"tool_schema_budget": 2800}}}
    dispatcher = session._tool_dispatcher = SimpleNamespace(tool_schema_budget=3200, coding_loop=True)
    handler = REPLCommandHandler(session)

    assert await handler.handle("/tools schema-budget")
    assert "3200 estimated tokens" in capsys.readouterr().out
    assert await handler.handle("/tools schema-budget 0")
    assert "· off" in capsys.readouterr().out
    assert dispatcher.tool_schema_budget == 0 and dispatcher.coding_loop is False
    assert await handler.handle("/tools schema-budget -2")
    assert "non-negative integer" in capsys.readouterr().out and session.tool_schema_budget == 0
    assert await handler.handle("/tools schema-budget default")
    assert "2800 estimated tokens" in capsys.readouterr().out
    assert dispatcher.tool_schema_budget == session.tool_schema_budget == 2800 and dispatcher.coding_loop is True


async def test_verify_command_keeps_shell_quoting_and_saves_only_the_current_checkout(tmp_path, monkeypatch, capsys):
    from wairu.repl.session import REPLSession
    from wairu.sessions.required_check import read_workspace_check, read_workspace_check_selection
    from wairu.sessions.session_history import SessionSelection

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    session = REPLSession(engine="lite", record_turns=True)
    handler = REPLCommandHandler(session)
    journal = default_journal()
    assert await handler.handle("/verify")
    assert "off for new turns" in capsys.readouterr().out and not journal.path.exists()
    assert await handler.handle("/verify reserve")
    assert "Set a shell command" in capsys.readouterr().out
    command = "python -m pytest -k 'smoke and not slow'"
    assert await handler.handle(f"/verify {command}")
    assert command in capsys.readouterr().out and not journal.path.exists()
    assert await handler.handle("/verify save")
    assert "Workspace verifier saved." in capsys.readouterr().out
    assert read_workspace_check(journal, str(tmp_path)) == command
    assert read_workspace_check(journal, str(tmp_path / "other")) is None
    assert await handler.handle("/tools limit 1") and await handler.handle("/verify reserve")
    assert "at least two tool rounds" in capsys.readouterr().out and not session.reserve_check_round
    assert await handler.handle("/tools limit 3") and await handler.handle("/verify reserve")
    assert "Final tool round reserved" in capsys.readouterr().out and session.reserve_check_round
    assert await handler.handle("/verify --tail-lines 8")
    assert "8 final lines per stream" in capsys.readouterr().out and session.check_tail_lines == 8
    assert await handler.handle("/verify --tail-lines 2001")
    assert "1 to 2000" in capsys.readouterr().out and session.check_tail_lines == 8
    assert await handler.handle("/tools limit 0")
    assert "at least two tool rounds" in capsys.readouterr().out and session.tool_round_limit == 3
    assert await handler.handle("/verify save")
    assert read_workspace_check_selection(journal, str(tmp_path)).output_tail_lines == 8
    assert await handler.handle("/verify off")
    assert "off for new turns" in capsys.readouterr().out
    session.select_conversation(SessionSelection("different", None))
    assert session.session_selection.required_check_override is False
    assert await handler.handle("/verify default")
    assert session.required_check == command and session.reserve_check_round and session.check_tail_lines == 8
    assert await handler.handle("/verify unreserve")
    assert session.required_check == command and not session.reserve_check_round and session.check_tail_lines == 8
    assert await handler.handle("/verify --tail-lines 0") and session.check_tail_lines is None
    assert await handler.handle("/verify " + "x" * 8193)
    assert "8192" in capsys.readouterr().out and session.required_check == command
    assert await handler.handle("/verify off") and await handler.handle("/verify save")
    assert "Workspace verifier cleared." in capsys.readouterr().out
    assert read_workspace_check(journal, str(tmp_path)) is None


async def test_add_dir_binds_grants_to_one_conversation_and_fences_recorded_turns(tmp_path, monkeypatch, capsys):
    from wairu.repl.session import REPLSession
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import JournalConflict, SessionJournal
    from wairu.sessions.reference_dirs import read_reference_dirs

    workspace, extra = tmp_path / "workspace", tmp_path / "reference repo"
    workspace.mkdir()
    extra.mkdir()
    monkeypatch.chdir(workspace)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    session = REPLSession(engine="lite", record_turns=True, session_id="owner")
    handler = REPLCommandHandler(session)
    assert await handler.handle("/add-dir")
    assert "No reference directories" in capsys.readouterr().out and not journal.path.exists()
    assert await handler.handle("/add-dir ../reference repo")
    assert str(extra) in capsys.readouterr().out.replace("\n", "")
    assert read_reference_dirs(journal, str(workspace), "owner") == (str(extra),)
    assert read_reference_dirs(journal, str(workspace), "fresh") == ()
    assert read_reference_dirs(journal, str(extra), "owner") == ()

    turn = CodingReceipts(journal, str(workspace), parent="owner")
    opening = {"llmcore_session_id": "owner", "display_prompt": "Read the reference."}
    with pytest.raises(JournalConflict, match="Reference directories changed"):
        await turn.open_interactive(reference_dirs=(), **opening)
    await turn.open_interactive(reference_dirs=(str(extra),), **opening)
    assert await handler.handle(f"/add-dir remove {extra}")
    assert "Settle the pending turn" in capsys.readouterr().out
    assert read_reference_dirs(journal, str(workspace), "owner") == (str(extra),)
    await turn.add("attempt.started", "0", step=0)
    await turn.add("attempt.settled", "0", step=0, text="Read complete.", calls=[])
    await turn.add("turn.closed", "", response="Read complete.")
    extra.rmdir()
    assert await handler.handle(f"/add-dir remove {extra}")
    assert "No reference directories" in capsys.readouterr().out
    assert read_reference_dirs(journal, str(workspace), "owner") == ()


async def test_malformed_credential_command_never_reaches_the_auth_handler(capsys, monkeypatch):
    from wairu import credentials

    async def handle(*args):
        raise AssertionError("Malformed input should have been rejected")

    monkeypatch.setattr(credentials, "handle_credentials", handle)
    handler = REPLCommandHandler(SimpleNamespace())
    marker = "fixture-accidental-key"
    assert await handler.handle("/auth add openai " + marker)
    assert await handler.handle("/login openai " + marker)
    assert await handler.handle("//logout openai " + marker)
    assert await handler.handle('/provider "credentials" openai ' + marker)
    assert await handler.handle(f"/auth session openai --env-file keys.env --env-var KEY {marker}")
    assert await handler.handle(f"/auth add openai --env-file keys.env --env-file {marker}")
    assert await handler.handle(f"/auth remove openai --env-file keys.env --env-var {marker}")
    printed = capsys.readouterr().out
    assert "hidden prompt" in printed and marker not in printed


def test_route_completion_uses_only_bound_public_metadata(monkeypatch):
    from wairu import credentials
    from wairu.repl import provider_check
    from wairu.repl.model_catalog import ModelCatalog, provider_config_scope
    from wairu.repl.route_picker import RouteChoice
    from wairu.repl.startup_route import StartupRoute

    def unexpected(*_args, **_kwargs):
        raise AssertionError("Completion should not reload config or check credentials")

    monkeypatch.setattr(credentials, "_load_provider_config", unexpected)
    monkeypatch.setattr(credentials, "credential_states", unexpected)
    monkeypatch.setattr(provider_check, "_load_provider_config", unexpected)
    route = "thinkingmachines/inkling-2-mini"
    instance = SimpleNamespace(default_model="fixture-default", get_name=lambda: "openrouter", get_supported_parameters=lambda model: {
        "effort": {}, "reasoning_effort": {},
    })
    client = SimpleNamespace(
        config={"providers": {"openrouter": {"type": "openrouter", "api_key": "fixture-private-key"}}},
        get_available_providers=lambda: ["openrouter"], get_provider=lambda name: instance,
        list_chat_model_cards=lambda instance: [], get_chat_model_card=lambda instance, model: None,
    )
    session = SimpleNamespace(
        config_path=None,
        _llmcore=client, _completion_providers={"other": {"type": "deepseek"}, "lab": {"type": "vllm"}},
        _mcp_sources=[SimpleNamespace(server=SimpleNamespace(name="catalog"))],
        _mcp_server_configs=[SimpleNamespace(name="catalog", enabled=True), SimpleNamespace(name="doc server", enabled=False)],
        _model_catalogs={"openrouter": ModelCatalog(provider_config_scope(client, "openrouter"), {route: ("none", "high")})},
        get_session_info=lambda: {"provider": "openrouter", "model": route},
    )
    complete = REPLCommandHandler(session).registry.complete
    monkeypatch.setattr("wairu.repl.startup_route.read_named_routes", lambda _: {
        "deep": StartupRoute(RouteChoice("openrouter", route, "high"), "b" * 64, True),
    })
    assert [text for text, _ in complete("/status atte")] == ["/status attempts"]
    assert [text for text, _ in complete("/s attempts openr")] == ["/s attempts openrouter"]
    assert [text for text, _ in complete("/status attempts openrouter --l")] == ["/status attempts openrouter --limit"]
    assert [text for text, _ in complete("/status attempts --t")] == ["/status attempts --turn"]
    assert [text for text, _ in complete("/s latency openr")] == ["/s latency openrouter"]
    assert [text for text, _ in complete("/status latency openrouter --l")] == ["/status latency openrouter --limit"]
    assert [text for text, _ in complete("/status attempts --turn " + "a" * 32 + " --b")] == [
        "/status attempts --turn " + "a" * 32 + " --before",
    ]
    assert [text for text, _ in complete("/provider refresh op")] == ["/provider refresh openrouter"]
    assert [text for text, _ in complete("/provider list op")] == ["/provider list openrouter"]
    assert [text for text, _ in complete("/provider check openrouter --chat --pr")] == [
        "/provider check openrouter --chat --profile",
    ]
    probe = f"/provider check openrouter:{route} --tools"
    assert complete(probe + " --effort h") == [(probe + " --effort high", "Reasoning effort for this probe")]
    assert [text for text, _ in complete(probe + " --effort high --pr")] == [probe + " --effort high --profile"]
    assert not complete(probe + " --profile --effort h")
    assert not complete(probe + " --effort high --effort h")
    assert complete("/mcp reconnect ca") == [("/mcp reconnect catalog", "Reconnect an enabled server")]
    assert complete("/mcp enable doc") == [("/mcp enable 'doc server'", "Enable a configured server")]
    assert complete("/mcp disable ca") == [("/mcp disable catalog", "Disable a configured server")]
    add = "/provider add lab https://gateway.example/v1 team/model --no-key"
    assert [text for text, _ in complete(add + " --pro")] == [add + " --protocol"]
    assert complete(add + " --protocol openai-r") == [(add + " --protocol openai-responses", "OpenAI Responses")]
    assert not complete(add + " --key")
    assert not complete(add + " fixture-private-key --pro")
    assert not complete(add.replace("/v1", "/v1?token=fixture-private-key") + " --pro")
    edit = "/providers edit lab"
    assert complete("/providers edit la") == [(edit, "OpenAI-compatible gateway")]
    assert complete(edit + " --protocol openai-r") == [(edit + " --protocol openai-responses", "OpenAI Responses")]
    assert not complete(edit + " --prompt-key --key")
    assert not complete(edit + " --url https://gateway.example/v1?token=fixture-private-key --mo")
    assert [text for text, _ in complete("/auth session ot")] == ["/auth session other"]
    assert [text for text, _ in complete("/auth save ot")] == ["/auth save other"]
    assert not complete("/auth add openrouter fixture-private-key")
    assert [text for text, _ in complete("/auth session openrouter --env-")] == [
        "/auth session openrouter --env-file", "/auth session openrouter --env-var",
    ]
    import_key = '/auth add openrouter --env-file "my keys.env"'
    assert [text for text, _ in complete(import_key + " --env-")] == [import_key + " --env-var"]
    assert not complete("/auth session openrouter --env-file ")
    assert [text for text, _ in complete("/model openr")] == ["/model openrouter:"]
    assert complete("/models use de") == [("/models use deep", f"openrouter:{route} · effort high")]
    assert [text for text, _ in complete("/model forget de")] == ["/model forget deep"]
    assert [text for text, _ in complete("/models pick openr")] == ["/models pick openrouter"]
    assert complete("/models openrouter:think") == [(f"/models openrouter:{route}", "Provider-listed model")]
    assert [text for text, _ in complete("/model openrouter/think")] == [f"/model openrouter/{route}"]
    assert [text for text, _ in complete("/model thinkingmachines/in")] == [f"/model {route}"]
    assert [text for text, _ in complete("/model openrouter:" + route + " --effort h")] == [
        f"/model openrouter:{route} --effort high",
    ]
    assert [text for text, _ in complete("/effort n")] == ["/effort none"]
    assert not complete("/model openrouter:fixture-private-key --e")

    assert complete("/swarm on --ro") == [("/swarm on --route", "Grant a configured worker route")]
    assert [text for text, _ in complete("/swarm on --requ")] == [
        "/swarm on --require-edit-path", "/swarm on --require-reads",
    ]
    assert not complete("/swarm on --require-edit-path ")
    named_path = '/swarm on --require-edit-path "assignment=first file.py"'
    assert [text for text, _ in complete(named_path + " --require-edit-p")] == [named_path + " --require-edit-path"]
    assert [text for text, _ in complete("/swarm on --route openrouter:think")] == [
        f"/swarm on --route openrouter:{route}",
    ]

    swarm = '/swarm launch --task "Inspect the tests"'
    assert [text for text, _ in complete(swarm + " --mo")] == [swarm + " --model"]
    assert [text for text, _ in complete(swarm + " --wor")] == [swarm + " --worktree"]
    assert [text for text, _ in complete(swarm + " --require-edit-p")] == [swarm + " --require-edit-path"]
    assert [text for text, _ in complete(swarm + " --member-role 1=wairu/subagents/roles/rec")] == [
        swarm + " --member-role 1=wairu/subagents/roles/recovery",
    ]
    assert [text for text, _ in complete(swarm + " --model openrouter:think")] == [
        f"{swarm} --model openrouter:{route}",
    ]
    continuation = '/swarm launch --continue-worker first "Recheck --draft"'
    assert [text for text, _ in complete(continuation + " --ta")] == [continuation + " --task"]
    assert not complete('/swarm launch --task "Still typing --mo')
    template = '/swarm launch --template "Review {{item}}"'
    assert [text for text, _ in complete(template + " --it")] == [template + " --item"]
    assert not complete(swarm + " --budget workspace --bu")
    assert not complete(continuation + " --code-in")
    assert not complete(continuation + " --bu")
    follow = '/swarm follow worker "Add the regression" --require-edit-path "first file.py"'
    assert [text for text, _ in complete(follow + " --require-edit-p")] == [follow + " --require-edit-path"]
    follow_partial = '/swarm follow worker "Add the regression"'
    assert [text for text, _ in complete(follow_partial + " --finish-p")] == [follow_partial + " --finish-partial"]
    assert not complete(follow + " --require-edit-path ")
    council = '/council run --question "Which route?"'
    assert [text for text, _ in complete(council + " --seat reviewer=openrouter:think")] == [
        f"{council} --seat reviewer=openrouter:{route}",
    ]
    assert [text for text, _ in complete(council + f" --facilitator=openrouter:{route}?effort=h")] == [
        f"{council} --facilitator=openrouter:{route}?effort=high",
    ]
    assert not complete(council + f" --facilitator=openrouter:{route}?effort=m")
    client.get_chat_model_card = lambda instance, model: SimpleNamespace(capabilities=SimpleNamespace(reasoning=True))
    assert [text for text, _ in complete(f"/swarm on --route openrouter:{route}?effort=h")] == [
        f"/swarm on --route openrouter:{route}?effort=high",
    ]
    assert [text for text, _ in complete(council + f" --facilitator=openrouter:{route}?effort=h")] == [
        f"{council} --facilitator=openrouter:{route}?effort=high",
    ]
    assert complete(council + " --order conc") == [(council + " --order concurrent", "Order of council ballots")]
    client.supports_guarded_chat_pools = True
    client.routing = SimpleNamespace(pools=lambda: {"review": ["fixture-private-target"], "bad name": []})
    assert complete(swarm + " --model pool:") == [
        (swarm + " --model pool:review", "Guarded provider pool · requires a budget"),
    ]
    assert [text for text, _ in complete(council + " --seat reviewer=pool:r")] == [
        council + " --seat reviewer=pool:review",
    ]
    retry = "/council retry-ballots " + "a" * 32
    assert [text for text, _ in complete(retry + " --replace reviewer=openrouter:think")] == [
        f"{retry} --replace reviewer=openrouter:{route}",
    ]
    assert not complete(retry + " --replace reviewer=pool:r")
    assert [text for text, _ in complete(retry + " --exp")] == [retry + " --expect-retry"]
    assert [text for text, _ in complete(retry + " --no-prior-o")] == [retry + " --no-prior-output-feedback"]
    assert not complete(swarm + " --model pool:review?effort=h")

    client.config["providers"]["openrouter"]["base_url"] = "https://different.example/v1"
    session.get_session_info = lambda: {"provider": "openrouter", "model": "fixture-default"}
    assert not complete("/model openrouter:think")
    assert not complete("/model openrouter:" + route + " --effort h")

    scope = provider_config_scope(client, "openrouter")
    session._llmcore = None
    session._completion_providers["openrouter"] = {"type": "openrouter"}
    session._completion_catalog_scopes = {"openrouter": scope}
    session._model_catalogs["openrouter"] = ModelCatalog(scope, {"fixture-only/special": None})
    assert complete("/model openrouter:fixture-only/") == [
        ("/model openrouter:fixture-only/special", "Provider-listed model"),
    ]
    session._completion_catalog_scopes.clear()
    assert not complete("/model openrouter:fixture-only/")


def test_roster_preset_completions_use_local_names(monkeypatch):
    from wairu.sessions import council_presets

    config = {"wairu": {"swarm": {"presets": {"review-team": {}}}, "council": {}}}
    monkeypatch.setattr("wairu.config.resolver.resolve_config", lambda *args, **kwargs: SimpleNamespace(values=config))
    monkeypatch.setattr(council_presets, "council_presets_for_profile", lambda path, section: {
        "presets": {"review-panel": {}},
    })
    complete = REPLCommandHandler(SimpleNamespace(config_path=None)).registry.complete
    assert [text for text, _ in complete("/swarm launch --preset re")] == ["/swarm launch --preset review-team"]
    assert [text for text, _ in complete("/swarm presets re")] == ["/swarm presets review-team"]
    assert [text for text, _ in complete("/council run --preset re")] == ["/council run --preset review-panel"]
    assert [text for text, _ in complete("/council presets --forget re")] == ["/council presets --forget review-panel"]


def test_saved_swarm_completions_use_workspace_admissions(tmp_path, monkeypatch):
    from wairu.sessions.journal import SessionJournal

    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    handler = REPLCommandHandler(SimpleNamespace())
    complete = handler.registry.complete
    batch, other = "a" * 32, "b" * 32
    assert complete("/swarm status ") == []
    assert not journal.path.exists()
    for address, workspace in [(batch, str(tmp_path)), (other, str(tmp_path / "elsewhere"))]:
        journal.append(
            stream=address, workspace=workspace, parent="parent", category="swarm",
            expected_tail=0, command="open", kind="batch.opened",
            body={"description": "Audit readers", "items": ["Read the source", "Review\n the tests"]},
        )

    completer = SlashCompleter(handler.registry)
    [match] = completer.get_completions(Document("/swarm status aa"), None)
    assert match.text == f"/swarm status {batch}"
    assert "Audit readers · 2 workers" in match.display_meta_text
    assert [text for text, _ in complete("/swarm watch ")] == ["/swarm watch history", f"/swarm watch {batch}"]
    assert [text for text, _ in complete("/swarm brief a")] == [f"/swarm brief {batch}"]
    assert [text for text, _ in complete("/council ask --swarm-evidence a")] == [
        f"/council ask --swarm-evidence {batch}",
    ]
    assert complete("/council ask --swarm-evidence b") == []
    assert [text for text, _ in complete(f"/swarm brief {batch} --f")] == [f"/swarm brief {batch} --focus"]
    assert [text for text, _ in complete(f"/swarm brief {batch} --r")] == [f"/swarm brief {batch} --read-bytes"]
    assert complete(f"/swarm brief {batch} --read-bytes 4096 --r") == []
    assert complete(f"/swarm brief {batch} --member 1 --member ") == [
        (f"/swarm brief {batch} --member 1 --member 2", "Review the tests"),
    ]
    assert complete("/swarm usage b") == []
    assert complete(f"/swarm result {other} ") == []
    assert complete(f"/swarm result {batch} 2") == [(f"/swarm result {batch} 2", "Review the tests")]
    assert complete(f"/swarm compare {batch} 1 ") == [(f"/swarm compare {batch} 1 2", "Review the tests")]


def test_file_history_ignores_potential_secret_input(tmp_path):
    path = tmp_path / "history"
    FileHistory(str(path)).append_string("/login openai old-unsafe-entry")
    history = OperatorHistory(str(path))
    history.append_string("Review the tests")
    history.append_string("  /LoGin openai accidental-entry")
    history.append_string('/providers "add" lab https://example.org/v1?key=accidental-entry model')
    history.append_string('/providers "edit" lab --url https://example.org/v1?key=accidental-entry')
    history.append_string('/provider "credentials" lab accidental-entry')
    history.append_string("/btw private side question")
    history.append_string("/side another private question")
    history.append_string('/dictate "unsubmitted recording.wav"\nAn unsent paragraph')
    history.append_string("/draft save private\nPark this unsent caption")
    history.append_string("/auth list")
    assert "accidental-entry" not in path.read_text()
    assert "An unsent paragraph" not in path.read_text()
    assert "Park this unsent caption" not in path.read_text()
    assert list(history.load_history_strings()) == ["Review the tests"]


async def test_classic_dictation_requires_an_explicit_path_on_the_command_line(capsys):
    from pathlib import Path

    from wairu.repl.session import REPLSession

    class Session:
        can_edit_terminal_draft = True
        prepare_dictation = REPLSession.prepare_dictation
        transcribe_draft_audio = AsyncMock(return_value="Review the build.")

        def stage_next_prompt(self, draft):
            self.draft = draft

    session = Session()
    handler = REPLCommandHandler(session)
    assert await handler.handle("/dictate\nrecording.wav")
    assert "Use /dictate PATH" in capsys.readouterr().out
    session.transcribe_draft_audio.assert_not_awaited()

    assert await handler.handle('/dictate "release notes.wav"\nExisting draft.')
    session.transcribe_draft_audio.assert_awaited_once_with(Path("release notes.wav"))
    assert session.draft == "Existing draft.\n\nReview the build."


async def test_new_saves_old_session_and_keeps_pending_turn_address(tmp_path, monkeypatch, capsys):
    from wairu.repl.session import REPLSession

    monkeypatch.setenv("HOME", str(tmp_path))
    session = REPLSession(provider="deepseek", model="test-model", record_turns=True)
    session._pending_recorded_turn = AsyncMock(return_value="pending-turn-id")
    session._session_dir.mkdir(parents=True)

    assert await REPLCommandHandler(session).handle("/reload")
    assert session.fresh_conversation is None
    assert "Settle the pending turn with /recovery" in capsys.readouterr().out

    assert not await REPLCommandHandler(session).handle("/new")
    assert session.fresh_conversation.provider == "deepseek"
    assert session.fresh_conversation.previous_session == session.session_id
    assert session.fresh_conversation.pending_turn == "pending-turn-id"
    assert (session._session_dir / f"{session.session_id}.json").is_file()
    assert "Pending turn pending-turn-id remains" in capsys.readouterr().out

    session.fresh_conversation = None
    session._save_session = AsyncMock(return_value=False)
    assert await REPLCommandHandler(session).handle("/new")
    assert session.fresh_conversation is None
    assert "still open" in capsys.readouterr().out


async def test_markdown_export_skips_internal_rows_and_will_not_overwrite(tmp_path, capsys):
    export_path = tmp_path / "case notes.md"
    session = SimpleNamespace(session_id="first", get_transcript=lambda: [
        {"role": "system", "content": "private assembly"},
        {"role": "user", "content": "Was that safe?"},
        {"role": "tool", "content": "private tool result"},
        {"role": "user", "kind": "steering", "content": "Focus on the final change."},
        {"role": "assistant", "content": "The final change was **reviewed**."},
    ])
    handler = REPLCommandHandler(session)
    assert await handler.handle(f'/export "{export_path}"')
    saved = export_path.read_text()
    assert "## User steering" in saved and "**reviewed**" in saved
    assert "private" not in saved
    assert await handler.handle(f'/export "{export_path}"')
    assert export_path.read_text() == saved
    assert "already exists" in capsys.readouterr().out


async def test_copy_uses_the_latest_completed_reply_without_echoing_it(monkeypatch, capsys):
    reply = "A **reviewed** reply.\nSecond line."
    rows = [
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "assistant", "content": reply},
        {"role": "tool", "content": "Internal result"},
        {"role": "assistant", "kind": "tool_text", "content": "Waiting on a tool"},
        {"role": "user", "content": "Follow-up"},
        {"role": "assistant", "kind": "diagnostic", "content": "Provider unavailable"},
    ]
    handler = REPLCommandHandler(SimpleNamespace(get_transcript=lambda: rows))
    copy = AsyncMock(return_value="desktop")
    monkeypatch.setattr("wairu.tui.clipboard.copy_text", copy)
    assert await handler.handle("/copy")
    copy.assert_awaited_once_with(reply, suspend=None)
    output = capsys.readouterr().out
    assert "Copied reply to clipboard" in output and reply not in output
    assert await handler.handle("/copy unexpected")
    assert "without arguments" in capsys.readouterr().out
    rows.clear()
    assert await handler.handle("/copy")
    assert "No completed assistant reply" in capsys.readouterr().out
    copy.assert_awaited_once()


async def test_compact_keeps_preview_and_commit_options_distinct(capsys):
    compact = AsyncMock(return_value={
        "proposal": "a" * 64, "estimate": {"source_tokens": 300, "handoff_tokens": 40},
        "source_ids": ["one", "two"], "retained_messages": 9, "text": "An extract.",
    })
    handler = REPLCommandHandler(SimpleNamespace(compact_history=compact))
    assert await handler.handle('/compact --commit ""')
    assert await handler.handle("/compact --keep-recent 0")
    assert await handler.handle("/compact --preview --commit " + "a" * 64)
    compact.assert_not_awaited()
    assert await handler.handle("/compact --preview --keep-recent 9")
    compact.assert_awaited_once_with(keep_recent=9, preview=True, commit=None, summarize=False,
                                     focus=None, offload_images=False)
    assert "300 → 40" in capsys.readouterr().out


async def test_compact_focus_preserves_plain_text_and_renders_declined_draft(capsys):
    compact = AsyncMock(return_value={
        "proposal": None, "estimate": {"source_tokens": 30, "handoff_tokens": 42},
        "summary": {"outcome": "no_additional_reduction", "projection": None},
    })
    handler = REPLCommandHandler(SimpleNamespace(compact_history=compact))
    focus = "Keep the reviewer's decision about café storage."
    assert await handler.handle(f"/compact {focus}")
    assert compact.await_args.kwargs["focus"] == focus
    report = capsys.readouterr().out
    assert "Handoff declined" in report and "no additional reduction" in report
    assert "/compact --commit" not in report

    compact.reset_mock()
    assert await handler.handle('/compact --focus "   "')
    assert await handler.handle('/compact --focus "' + "é" * 1_025 + '"')
    assert await handler.handle('/compact --focus "Check the result" --commit ' + "a" * 64)
    compact.assert_not_awaited()
    assert "2,048 UTF-8 bytes" in capsys.readouterr().out
