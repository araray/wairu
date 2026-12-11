import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from wairu.cli.commands.spec import app
from wairu.repl.commands import REPLCommandHandler
from wairu.spec_archive import bulk_archive
from wairu.spec_check_inputs import observe_check_inputs, valid_input_scope
from wairu.spec_scope import scope_for_admission, scoped_spec_turn, spec_call_error
from wairu.spec_workflows import WORKFLOWS, prepare, workflow_for, workflow_prompt
from wairu.specflow import SpecError, SpecSettings, initialize, inspect_item, status, task_counts


def write(root: Path, path: str, text: str) -> None:
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")


def write_custom_openspec(root):
    item = "openspec/changes/workflow-check"
    schema = "openspec/schemas/contract-led"
    write(root, "openspec/config.yaml", "schema: spec-driven\n")
    write(root, f"{item}/.openspec.yaml", "schema: contract-led\n")
    write(root, f"{item}/intent.md", "# Verify a recovered exchange\n")
    write(root, f"{schema}/schema.yaml", """name: contract-led
version: 1
artifacts:
  - id: intent
    generates: intent.md
    description: Describe the change
    template: intent.md
  - id: contract
    generates: "contracts/**/*.md"
    description: Draft the transport contract
    template: contract.md
    requires: [intent]
  - id: readiness
    generates: readiness.md
    description: Review readiness
    template: readiness.md
    requires: [contract]
""")
    for name in ("intent", "contract", "readiness"):
        write(root, f"{schema}/templates/{name}.md", f"# {name.title()} template\n")
    return item, schema


@pytest.mark.asyncio
async def test_custom_openspec_continue_selects_dependencies_and_pins_only_the_ready_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    item, schema = write_custom_openspec(tmp_path)
    settings = SpecSettings()
    workflow = workflow_for("openspec", "continue")
    admission = prepare(tmp_path, settings, workflow, "Document the recovered exchange.")
    custom = admission["custom_openspec"]
    assert custom["schema_name"] == "contract-led"
    assert custom["artifact"]["id"] == "contract" and custom["artifact"]["requires"] == ["intent"]
    assert "# Contract template" in workflow_prompt(workflow, admission)
    session = SimpleNamespace(_config={}, _chat=AsyncMock(), llmcore_session_id="owner")
    await REPLCommandHandler(session).handle("/opsx:continue --item workflow-check Document the recovered exchange.")
    assert session._chat.await_args.kwargs["spec_workflow_scope"] == admission["scope"]
    [snapshot] = inspect_item(tmp_path, settings, "openspec", None)["items"]
    assert [row["status"] for row in snapshot["artifact_graph"]["artifacts"]] == ["done", "ready", "blocked"]
    target = f"{item}/contracts/api/response.md"

    class Dispatch:
        @scoped_spec_turn
        async def check(self, path, **kwargs):
            return spec_call_error("patch_file", {"path": path, "expected_revision": "absent"}, workspace=tmp_path)

    scope = {"spec_workflow_scope": admission["scope"]}
    dispatch = Dispatch()
    assert await dispatch.check(target, **scope) is None
    assert await dispatch.check(f"{item}/contracts/response.md", **scope) is None
    assert "outside" in await dispatch.check(f"{item}/readiness.md", **scope)
    assert "outside" in await dispatch.check(f"{item}/contracts/AGENTS.md", **scope)
    write(tmp_path, f"{schema}/templates/contract.md", "# Replacement template\n")
    assert "changed" in await dispatch.check(target, **scope)
    write(tmp_path, target, "# Saved contract\n")
    fresh = prepare(tmp_path, settings, workflow, "Review readiness.")
    assert fresh["custom_openspec"]["artifact"]["id"] == "readiness"


@pytest.mark.parametrize(("old", "new", "message"), [
    ("requires: [intent]", "requires: [missing]", "unknown artifact"),
    ("requires: [intent]", "requires: [readiness]", "cycle"),
    ('"contracts/**/*.md"', '"../outside.md"', "invalid ID, output"),
])
def test_custom_openspec_reports_invalid_graph_without_admitting_it(tmp_path, old, new, message):
    _, schema = write_custom_openspec(tmp_path)
    file = tmp_path / schema / "schema.yaml"
    file.write_text(file.read_text().replace(old, new))
    with pytest.raises(SpecError, match=message):
        prepare(tmp_path, SpecSettings(), workflow_for("openspec", "continue"), "Check graph.")


def test_custom_apply_distinguishes_required_artifacts_and_verifier_only_schemas(tmp_path):
    item, schema = write_custom_openspec(tmp_path)
    file = tmp_path / schema / "schema.yaml"
    file.write_text(file.read_text() + "apply:\n  requires: [contract]\n  tracks: null\n")
    workflow = workflow_for("openspec", "apply")
    settings = SpecSettings()
    blocked = prepare(tmp_path, settings, workflow, "Apply the change")
    assert not blocked["ready"] and blocked["custom_openspec"]["apply"]["missing"] == ["contract"]
    with pytest.raises(SpecError, match="Complete the required OpenSpec artifacts"):
        workflow_prompt(workflow, blocked)
    write(tmp_path, f"{item}/contracts/exchange.md", "# Archive contract\n")
    with pytest.raises(SpecError, match="schema has no tracker"):
        prepare(tmp_path, settings, workflow, "Apply the change", require_check="verify", require_complete_tasks=True)
    ready = prepare(tmp_path, settings, workflow, "Apply the change", require_check="verify")
    assert ready["ready"] and ready["custom_openspec"]["apply"]["state"] == "ready"
    assert ready["scope"]["verification_item"]["tracking"]["paths"] == []
    assert "task_completion" not in ready["scope"]["verification_item"]


def test_custom_apply_rejects_selector_changed_during_preparation(tmp_path, monkeypatch):
    from wairu.specflow import SpecProject

    item, schema = write_custom_openspec(tmp_path)
    manifest = tmp_path / schema / "schema.yaml"
    manifest.write_text(manifest.read_text() + "apply:\n  requires: [contract]\n  tracks: null\n")
    write(tmp_path, f"{item}/contracts/exchange.md", "# Archive contract\n")
    inventory = SpecProject.inventory

    def change_selector(project, path):
        result = inventory(project, path)
        write(project.root, f"{item}/.openspec.yaml", "schema: spec-driven\n")
        return result

    monkeypatch.setattr(SpecProject, "inventory", change_selector)
    with pytest.raises(SpecError, match="selector changed during preparation"):
        prepare(tmp_path, SpecSettings(), workflow_for("openspec", "apply"), "Apply the change")


def test_spec_board_publishes_the_new_board_and_graph_atomically(tmp_path, monkeypatch):
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_tasks import read_board
    from wairu.spec_board import import_spec_board

    root = tmp_path / "project"
    write(root, ".specify/feature.json", '{"feature_directory":"specs/001-stock"}')
    write(root, "specs/001-stock/spec.md", "# Stock task fixture\n")
    write(root, "specs/001-stock/tasks.md", "- [ ] T001 Read.\n- [ ] T002 Report.\n- [x] T003 Prepare.\n")
    journal = SessionJournal(tmp_path / "journal")
    args = journal, root, SpecSettings(), "speckit", None, "owner", []
    preview = import_spec_board(*args, depends=["T002=T001"], preview=True)
    assert preview["new_tasks"] == ["T001", "T002"]
    append = journal.append_in_transaction

    def interrupted(db, **fields):
        if fields["kind"] == "task.changed" and fields["body"]["id"] == "T002":
            raise sqlite3.IntegrityError("publication interrupted")
        return append(db, **fields)

    with monkeypatch.context() as patch:
        patch.setattr(journal, "append_in_transaction", interrupted)
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            import_spec_board(*args, depends=["T002=T001"])
    assert import_spec_board(*args, depends=["T002=T001"], preview=True) == preview
    report = import_spec_board(*args, depends=["T002=T001"], expect_plan=preview["sha256"])
    board = read_board(journal, str(root), "owner", report["board"])
    assert board["at"] == 3 and board["tasks"][1]["blocked_by"] == ["T001"]
    assert not import_spec_board(*args, depends=["T002=T001"])["published"]


def test_board_swarm_pins_requirements_and_rechecks_tasks_at_admission(tmp_path):
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_tasks import read_board, update_task
    from wairu.spec_board import (
        import_spec_board, native_board_prompts, offer_spec_board_launch, read_native_board_assignments,
        require_spec_board_launch,
    )
    from wairu.spec_swarm import prepare_spec_swarm

    root = tmp_path / "project"
    artifact = "specs/001-stock/spec.md"
    write(root, ".specify/feature.json", '{"feature_directory":"specs/001-stock"}')
    write(root, artifact, "Pinned requirement.\n")
    write(root, "specs/001-stock/tasks.md", "- [ ] T001 Read.\n- [ ] T002 Report.\n")
    settings = SpecSettings()
    journal = SessionJournal(tmp_path / "journal")
    report = import_spec_board(journal, root, settings, "speckit", None, "owner", [],
                               source=[f"T001={artifact}:1-1"], depends=["T002=T001"])
    board_args = {"board": report["board"], "parent": "owner", "journal": journal}
    write(root, artifact, "New requirement.\n")
    prepare_args = (root, settings, "speckit", None)
    plan = prepare_spec_swarm(*prepare_args, ["T001"], **board_args)
    assert "Pinned requirement." in plan["manifest"]["items"][0]
    assert "New requirement." not in plan["manifest"]["items"][0]
    with pytest.raises(SpecError, match="differs from the board"):
        prepare_spec_swarm(*prepare_args, ["T001"], **board_args, worktree=["T001=assignment"])
    with pytest.raises(SpecError, match="ready and unclaimed"):
        prepare_spec_swarm(*prepare_args, ["T002"], **board_args)

    scope = (journal, str(root), "owner", report["board"])
    packets, pin = read_native_board_assignments(*scope, [{"id": "T001", "expected_revision": 1}])
    opening = {"spec_board": pin, "prompt_template": "{{item}}", "items": native_board_prompts(packets, pin, ()),
               "parent_effect": {"batch": "a" * 32, "turn": "b" * 32, "step": 0, "call_id": "swarm"}}
    initial = read_board(*scope)
    with pytest.raises(sqlite3.IntegrityError, match="opening interrupted"):
        with journal.transaction(write=True) as db:
            offer_spec_board_launch(journal, db, str(root), pin, opening, ())
            raise sqlite3.IntegrityError("opening interrupted after the offer")
    assert read_board(*scope) == initial

    def verify_admission():
        with journal.transaction(write=True) as db:
            require_spec_board_launch(db, str(root), plan["board"], plan["manifest"], ())

    verify_admission()
    update_task(journal, str(root), "owner", report["board"], "T001", 1, "dependencies", depends=[])
    with pytest.raises(SpecError, match="revision changed"):
        verify_admission()


def test_verifier_fingerprint_fails_closed_on_excess_or_linked_inputs(tmp_path):
    root = tmp_path / "project"
    task_path = "openspec/changes/example/tasks.md"
    write(root, task_path, "- [x] Verified\n")
    binary = root / "fixture.dat"
    binary.write_bytes(b"\x00\xff\x80")
    scope = {"version": 1, "paths": ["fixture.dat"], "max_paths": 2, "max_bytes": 100, "seconds": 5}
    assert valid_input_scope(scope)
    original = observe_check_inputs(root, scope, task_path)
    assert original and len(original) == 64
    assert observe_check_inputs(root, {**scope, "max_paths": 1}, task_path) is None
    assert observe_check_inputs(root, {**scope, "max_bytes": 2}, task_path) is None
    assert observe_check_inputs(root, {**scope, "paths": []}, task_path) is None  # No Git inventory.
    assert not valid_input_scope({**scope, "paths": ["../outside.dat"]})

    binary.chmod(0o755)
    assert observe_check_inputs(root, scope, task_path) != original
    binary.unlink()
    outside = tmp_path / "outside.dat"
    outside.write_bytes(b"\x00\xff\x80")
    binary.symlink_to(outside)
    assert observe_check_inputs(root, scope, task_path) is None


@pytest.mark.parametrize("unchanged_stamp", [False, True], ids=["metadata-change", "same-metadata"])
def test_verifier_fingerprint_checks_earlier_inputs_after_the_last_read(tmp_path, monkeypatch, unchanged_stamp):
    from wairu import spec_check_inputs

    source = tmp_path / "app.py"
    source.write_text("VALUE = 1\n")
    (tmp_path / "tasks.md").write_text("- [x] Verified\n")
    scope = {"version": 1, "paths": ["app.py"], "max_paths": 2, "max_bytes": 100, "seconds": 5}
    before = observe_check_inputs(tmp_path, scope, "tasks.md")
    assert before
    observe_file = spec_check_inputs._file_input
    stamp = spec_check_inputs._stamp
    pending_change = True

    def change_source_during_task_read(path, remaining, deadline):
        nonlocal pending_change
        result = observe_file(path, remaining, deadline)
        if path.name == "tasks.md" and pending_change:
            pending_change = False
            source.write_text("VALUE = 2\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(spec_check_inputs, "_file_input", change_source_during_task_read)
        if unchanged_stamp:
            patch.setattr(spec_check_inputs, "_stamp", lambda info: (*stamp(info)[:4], 0, 0))
        assert observe_check_inputs(tmp_path, scope, "tasks.md") is None

    after = observe_check_inputs(tmp_path, scope, "tasks.md")
    assert after and after != before


def test_stock_openspec_does_not_confuse_planning_and_implementation(tmp_path):
    (tmp_path / ".git").mkdir()
    write(tmp_path, "openspec/config.yaml", "schema: spec-driven\n")
    change = "openspec/changes/example"
    write(tmp_path, f"{change}/.openspec.yaml", "schema: spec-driven\n")
    write(tmp_path, f"{change}/proposal.md", "# Proposal\n")
    write(tmp_path, f"{change}/design.md", "# Design\n")
    write(tmp_path, f"{change}/specs/example/spec.md", "# Requirements\n")
    write(tmp_path, f"{change}/tasks.md", "- [ ] First\n- [X] Second\n")
    write(tmp_path, "openspec/changes/archive/older/proposal.md", "# Archived\n")
    [project] = status(tmp_path / change, SpecSettings())["projects"]
    assert project["active_item"] == change
    [item] = project["items"]
    assert item["planning_complete"]
    assert item["tasks"] == {"completed": 1, "remaining": 1, "total": 2}
    assert all(len(row["sha256"]) == 64 for row in item["artifacts"])


def test_speckit_resolves_saved_and_absolute_environment_selectors(tmp_path, monkeypatch):
    monkeypatch.delenv("SPECIFY_FEATURE_DIRECTORY", raising=False)
    write(tmp_path, ".specify/feature.json", '{"feature_directory":"specs/001-first","other":true}\n')
    for path in ("specs/001-first", "specs/002-second"):
        write(tmp_path, f"{path}/spec.md", "# Feature\n")
    assert inspect_item(tmp_path, SpecSettings(), "speckit", None)["active_item"] == "specs/001-first"
    monkeypatch.setenv("SPECIFY_FEATURE_DIRECTORY", str(tmp_path / "specs/002-second"))
    assert inspect_item(tmp_path, SpecSettings(), "speckit", None)["active_item"] == "specs/002-second"
    assert inspect_item(tmp_path, SpecSettings(), "speckit", "001")["active_item"] == "specs/001-first"
    assert json.loads((tmp_path / ".specify/feature.json").read_text())["other"] is True


def test_speckit_selector_cannot_follow_an_external_directory(tmp_path, monkeypatch):
    project = tmp_path / "project"
    write(project, ".specify/feature.json", '{"feature_directory":"linked-feature"}\n')
    write(tmp_path, "external/spec.md", "# Outside\n")
    (project / "linked-feature").symlink_to(tmp_path / "external", target_is_directory=True)
    monkeypatch.delenv("SPECIFY_FEATURE_DIRECTORY", raising=False)
    with pytest.raises(SpecError, match="regular project directory"):
        inspect_item(project, SpecSettings(), "speckit", None)
    monkeypatch.setenv("SPECIFY_FEATURE_DIRECTORY", str(tmp_path / "external"))
    with pytest.raises(SpecError, match="inside the project"):
        inspect_item(project, SpecSettings(), "speckit", None)


def test_mixed_project_and_repeatable_cli_output(tmp_path, monkeypatch):
    write(tmp_path, "openspec/config.yaml", "store: another-root\n")
    write(tmp_path, ".specify/memory/constitution.md", "# Constitution\n")
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    snapshot = runner.invoke(app, ["detect", "--json"])
    assert snapshot.exit_code == 0, snapshot.output
    assert snapshot.output == runner.invoke(app, ["detect", "--json"]).output
    projects = json.loads(snapshot.output)["projects"]
    assert [project["framework"] for project in projects] == ["openspec", "speckit"]
    assert projects[0]["unsupported"] == ["openspec/config.yaml#store"]


def test_task_counts_skip_fenced_examples():
    assert task_counts("- [x] Done\n~~~markdown\n- [ ] Example\n~~~\n- [ ] Remaining") == {
        "total": 2, "completed": 1, "remaining": 1,
    }


def test_native_initialization_preserves_an_existing_project(tmp_path):
    for framework in ("openspec", "speckit"):
        created = initialize(tmp_path, SpecSettings(), framework)["created"]
        assert len(created) == 1
        marker = tmp_path / created[0]
        original = marker.read_bytes()
        assert initialize(tmp_path, SpecSettings(), framework)["created"] == []
        assert marker.read_bytes() == original


def test_stock_workflow_resolves_and_renders_without_mutating(tmp_path):
    write(tmp_path, "openspec/config.yaml", "schema: spec-driven\n")
    workflow = workflow_for("opsx:propose")
    assert workflow is workflow_for("openspec-propose")
    context = prepare(tmp_path, SpecSettings(), workflow, "Show service health")
    assert context["item"] == "openspec/changes/show-service-health"
    assert context["sources"][0]["path"] == "openspec/config.yaml"
    assert len(context["sources"][0]["sha256"]) == 64
    assert "/opsx:propose" in workflow_prompt(workflow, context)
    assert not (tmp_path / context["item"]).exists()
    assert len(WORKFLOWS) == 21


@pytest.mark.asyncio
async def test_classic_and_avui_registry_share_spec_commands(tmp_path, monkeypatch, capsys):
    write(tmp_path, ".specify/feature.json", '{"feature_directory":"specs/001-first"}\n')
    write(tmp_path, "specs/001-first/spec.md", "# Feature\n")
    monkeypatch.delenv("SPECIFY_FEATURE_DIRECTORY", raising=False)
    monkeypatch.chdir(tmp_path)
    session = SimpleNamespace(_config={}, _chat=AsyncMock(), llmcore_session_id="owner")
    commands = REPLCommandHandler(session)
    assert any(name == "/speckit.plan" for name, _ in commands.registry.complete("/speckit.p"))
    assert any(name == "/speckit.implement --require-check"
               for name, _ in commands.registry.complete("/speckit.implement --require-"))
    await commands.handle("/speckit-plan Use local storage")
    session._chat.assert_awaited_once()
    _, handoff = session._chat.await_args
    assert '"item": "specs/001-first"' in handoff["model_prompt"]
    assert "Use local storage" in handoff["model_prompt"]

    digest = "8" * 64
    board = "a" * 32
    calls = []

    def complete(settings, **options):
        calls.append(options)
        return {"board": board, "task": {"id": "T001", "revision": 2, "state": "completed"}}

    monkeypatch.setattr("wairu.cli.commands.spec.spec_board_complete_options", complete)
    await commands.handle(f"/spec board-complete {board} {digest} --revision 1 --parent other")
    assert not calls and "Use the current conversation" in capsys.readouterr().out
    await commands.handle(f"/spec board-complete {board} {digest} --revision 1")
    assert calls == [{"board": board, "digest": digest, "parent": "owner", "revision": 1}]
    assert "T001 completed" in capsys.readouterr().out


def test_headless_spec_run_reuses_the_recorded_lite_entry(tmp_path, monkeypatch):
    write(tmp_path, "openspec/config.yaml", "schema: spec-driven\n")
    monkeypatch.chdir(tmp_path)
    calls = []

    def run_coding_turn(prompt, **options):
        calls.append((prompt, options))
        return 0

    monkeypatch.setattr("wairu.cli.commands.print_cmd.print_command", run_coding_turn)
    result = CliRunner().invoke(app, ["run", "openspec", "propose", "Add status", "--route", "local"])
    assert result.exit_code == 0, result.output
    [(prompt, options)] = calls
    assert "/opsx:propose" in prompt and "openspec/changes/add-status" in prompt
    assert options["record_turn"] and options["engine"] == "lite" and options["route"] == "local"


@pytest.mark.parametrize("action,options,reason", [
    ("propose", ("--require-check", "python -m unittest"), "available for OpenSpec apply"),
    ("apply", ("--check-timeout", "5"), "requires --require-check"),
    ("apply", ("--require-complete-tasks",), "require --require-check"),
    ("apply", ("--require-check", "python -m unittest"), "from its project root"),
])
def test_verifier_cli_refuses_unbound_execution(tmp_path, monkeypatch, action, options, reason):
    (tmp_path / ".git").mkdir()
    write(tmp_path, "openspec/config.yaml", "schema: spec-driven\n")
    change = tmp_path / "openspec/changes/check"
    write(change, "tasks.md", "- [ ] Verify\n")
    monkeypatch.chdir(change)
    result = CliRunner().invoke(app, ["run", "openspec", action, "Verify", "--item", "check", *options, "--json"])
    assert result.exit_code == 2, result.output
    assert reason in result.output
    assert json.loads(result.output)["code"] == "invalid_check"


@pytest.mark.asyncio
async def test_spec_scope_accepts_the_actual_revision_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    admission = {"framework": "speckit", "item": "specs/001-first", "purpose": "artifact", "root": str(tmp_path)}

    @scoped_spec_turn
    async def edit(_dispatcher, *, spec_workflow_scope):
        return spec_call_error(
            "patch_file", {"path": "specs/001-first/plan.md", "expected_revision": "sha256:" + "3" * 64},
            workspace=tmp_path,
        )

    assert await edit(None, spec_workflow_scope=scope_for_admission(admission)) is None


def test_bulk_archive_preflight_refuses_overlapping_targets(tmp_path, monkeypatch):
    write(tmp_path, "openspec/config.yaml", "schema: spec-driven\n")
    calls = []

    def preview(_project, change, **options):
        calls.append((change, options.get("apply")))
        return ({"state": "ready", "sha256": change,
                 "plan": {"item": change, "targets": {"openspec/specs/health/spec.md": None}}}, None, {}, {})

    monkeypatch.setattr("wairu.spec_archive._preview_merge", preview)
    first = bulk_archive(tmp_path, SpecSettings(), ["health-a", "health-b"])
    assert first["state"] == "overlap"
    with pytest.raises(SpecError, match="overlapping specifications"):
        bulk_archive(tmp_path, SpecSettings(), ["health-a", "health-b"], apply=first["sha256"])
    assert [application for _, application in calls] == [None, None, None, None]


@pytest.mark.parametrize(("operation", "settled"), [("sync", "synced"), ("archive", "archived")])
def test_custom_openspec_merge_pins_schema_tree_and_recovers_nested_output(tmp_path, monkeypatch, operation, settled):
    from wairu import spec_archive
    from wairu.plugins.patch_files import _Target
    from wairu.sessions.journal import SessionJournal

    root = tmp_path / "project"
    item, schema = write_custom_openspec(root)
    (root / schema / "empty").mkdir()
    delta = "specs/transport/exchange/spec.md"
    canonical = root / "openspec" / delta
    write(root, f"{item}/{delta}", "delta\n")
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(spec_archive, "default_journal", lambda: journal)

    def openspec(command, cwd, timeout):
        if command[1] == "--version":
            return SimpleNamespace(returncode=0, stdout=b"2.3.0\n")
        assert cwd != root
        assert (cwd / item / delta).read_text() == "delta\n"
        assert (cwd / schema / "templates/contract.md").read_text() == "# Contract template\n"
        assert (cwd / schema / "empty").is_dir()
        if command[1] == "validate":
            return SimpleNamespace(returncode=0, stdout=json.dumps({"root": {"path": str(cwd)}}).encode())
        write(cwd, f"openspec/{delta}", "canonical\n")
        return SimpleNamespace(returncode=0, stdout=b'{"archive":"workflow-check"}')

    monkeypatch.setattr(spec_archive, "_invoke", openspec)
    args = root, SpecSettings(), "workflow-check"
    options = {"executable": "/bin/true"}
    validation = spec_archive.validate_with_openspec(*args, **options)
    assert validation["valid"] and validation["upstream"]["root"]["path"] == str(root)
    merge = getattr(spec_archive, operation)
    preview = merge(*args, **options)
    assert preview["plan"]["schema_name"] == "contract-led"
    assert [row["path"] for row in preview["plan"]["specs"]] == [f"openspec/{delta}"]
    assert not canonical.exists() and (root / item).is_dir()

    native_install = _Target.install

    def interrupted(target, stage, edit):
        native_install(target, stage, edit)
        raise SystemExit("after one write")

    with monkeypatch.context() as patch:
        patch.setattr(_Target, "install", interrupted)
        with pytest.raises(SystemExit, match="after one write"):
            merge(*args, **options, apply=preview["sha256"])
    assert canonical.read_text() == "canonical\n"

    def unavailable(*args, **kwargs):
        pytest.fail("Prepared plans must resume without upstream")

    monkeypatch.setattr(spec_archive, "_invoke", unavailable)
    template = root / schema / "templates/contract.md"
    original = template.read_bytes()
    template.write_text("new template\n")
    with pytest.raises(SpecError, match="schema tree changed"):
        merge(*args, apply=preview["sha256"])
    template.write_bytes(original)
    (root / schema / "empty").rmdir()
    with pytest.raises(SpecError, match="schema tree changed"):
        merge(*args, apply=preview["sha256"])
    (root / schema / "empty").mkdir()

    resumed = merge(*args, apply=preview["sha256"])
    assert resumed["state"] == settled
    assert (root / item).is_dir() == (operation == "sync")
    if operation == "archive":
        assert (root / preview["plan"]["destination"] / delta).read_text() == "delta\n"
    template.write_text("new template after settlement\n")
    assert merge(*args, apply=preview["sha256"]) == resumed


def test_openspec_merge_rejects_unreviewed_upstream_output(tmp_path, monkeypatch):
    from wairu import spec_archive

    item, _ = write_custom_openspec(tmp_path)
    write(tmp_path, f"{item}/specs/transport/exchange/spec.md", "delta\n")

    def openspec(command, cwd, timeout):
        if command[1] == "--version":
            return SimpleNamespace(returncode=0, stdout=b"2.3.0\n")
        write(cwd, "openspec/specs/other/spec.md", "unreviewed\n")
        return SimpleNamespace(returncode=0, stdout=b'{"archive":"workflow-check"}')

    monkeypatch.setattr(spec_archive, "_invoke", openspec)
    with pytest.raises(SpecError, match="undeclared canonical file") as error:
        spec_archive.sync(tmp_path, SpecSettings(), "workflow-check", executable="/bin/true")
    assert error.value.code == "unexpected_merge_target"
    assert not (tmp_path / "openspec/specs").exists()


@pytest.mark.asyncio
async def test_open_spec_sync_recovers_exact_images_and_replays_its_settlement(tmp_path, monkeypatch, capsys):
    from wairu import spec_archive
    from wairu.plugins.patch_files import _Target
    from wairu.sessions.journal import SessionJournal

    root = tmp_path / "project"
    settings = SpecSettings()
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(spec_archive, "default_journal", lambda: journal)
    write(root, "openspec/config.yaml", "schema: spec-driven\n")
    change = "openspec/changes/update"
    for name in ("a", "b"):
        write(root, f"{change}/specs/{name}/spec.md", f"{name} delta\n")
    write(root, f"{change}/tasks.md", "- [x] Deliver\n")
    first, second = (root / f"openspec/specs/{name}/spec.md" for name in ("a", "b"))
    write(root, first.relative_to(root).as_posix(), "original\n")

    def openspec(command, cwd, timeout):
        if command[1] == "--version":
            return SimpleNamespace(returncode=0, stdout=b"2.3.0\n")
        assert cwd != root, "Upstream must write only into an isolated copy"
        for name in ("a", "b"):
            write(cwd, f"openspec/specs/{name}/spec.md", f"canonical {name}\n")
        return SimpleNamespace(returncode=0, stdout=b'{"archive":"update"}')

    monkeypatch.setattr(spec_archive, "_invoke", openspec)
    args = (root, settings, "update")
    options = {"executable": "/bin/true"}
    original = spec_archive.sync(*args, **options)
    assert original["state"] == "ready" and not (tmp_path / "journal").exists()
    approved = {**options, "apply": original["sha256"]}
    native_install = _Target.install

    def cut(target, stage, edit):
        native_install(target, stage, edit)
        raise SystemExit("interrupted after first install")

    with monkeypatch.context() as patch:
        patch.setattr(_Target, "install", cut)
        with pytest.raises(SystemExit, match="interrupted"):
            spec_archive.sync(*args, **approved)
    assert first.read_text() == "canonical a\n" and not second.exists()
    assert len(journal.streams(str(root), "spec-sync")) == 1

    with pytest.raises(SpecError, match="different change"):
        spec_archive.sync(root, settings, "unrelated", **approved)
    tasks = root / change / "tasks.md"
    initial_tasks = tasks.read_bytes()
    tasks.write_text("- [ ] Replaced task\n")
    with pytest.raises(SpecError, match="change artifacts or configuration changed"):
        spec_archive.sync(*args, **approved)
    tasks.write_bytes(initial_tasks)
    first.write_text("later independent edits\n")
    blocked = spec_archive.sync(*args, **approved)
    assert blocked["state"] == "check_patch"
    assert first.read_text() == "later independent edits\n" and not second.exists()
    first.write_text("canonical a\n")

    def unavailable(*args, **kwargs):
        pytest.fail("Resume must reuse admitted images without invoking upstream")

    monkeypatch.setattr(spec_archive, "_invoke", unavailable)
    resumed = spec_archive.sync(*args, **approved)
    assert resumed["state"] == "synced" and resumed["sha256"] == original["sha256"]
    assert [row["state"] for row in resumed["files"]] == ["after", "after"]
    assert second.read_text() == "canonical b\n"
    assert tasks.read_bytes() == initial_tasks
    first.write_text("an independent edit after settlement\n")
    assert spec_archive.sync(*args, **approved) == resumed
    assert first.read_text() == "an independent edit after settlement\n"
    archived = root / "openspec/changes/archive"
    archived.mkdir()
    (root / change).rename(archived / "update")
    monkeypatch.chdir(root)
    session = SimpleNamespace(_config={}, _chat=AsyncMock())
    await REPLCommandHandler(session).handle(f"/opsx:sync update --apply {original['sha256']}")
    assert json.loads(capsys.readouterr().out) == resumed
    session._chat.assert_not_awaited()


def test_open_spec_archive_recovers_after_the_move_and_keeps_an_existing_destination(tmp_path, monkeypatch):
    from wairu import spec_archive, spec_archive_move
    from wairu.sessions.journal import SessionJournal

    root = tmp_path / "project"
    settings = SpecSettings()
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(spec_archive, "default_journal", lambda: journal)
    write(root, "openspec/config.yaml", "schema: spec-driven\n")
    change = "openspec/changes/update"
    write(root, f"{change}/tasks.md", "- [x] Deliver\n")
    write(root, f"{change}/specs/health/spec.md", "a delta\n")
    original = root / change
    (original / "empty-folder").mkdir()
    inode = original.stat().st_ino
    canonical = root / "openspec/specs/health/spec.md"

    def openspec(command, cwd, timeout):
        if command[1] == "--version":
            return SimpleNamespace(returncode=0, stdout=b"2.3.0\n")
        assert cwd != root
        write(cwd, "openspec/specs/health/spec.md", "canonical health\n")
        return SimpleNamespace(returncode=0, stdout=b'{"archive":{"specsUpdated":true}}')

    monkeypatch.setattr(spec_archive, "_invoke", openspec)
    args = (root, settings, "update")
    options = {"executable": "/bin/true"}
    preview = spec_archive.archive(*args, **options)
    approved = {**options, "apply": preview["sha256"]}
    destination = root / preview["plan"]["destination"]
    assert len(preview["plan"]["specs"]) == 1 and not canonical.exists()
    assert not (tmp_path / "journal").exists()

    def unavailable(*args, **kwargs):
        pytest.fail("A prepared archive must never ask upstream to merge again")

    rename = spec_archive_move._rename_exclusive

    def competing_directory(source, destination, *args):
        destination.mkdir()
        rename(source, destination, *args)

    with monkeypatch.context() as patch:
        patch.setattr(spec_archive_move, "_rename_exclusive", competing_directory)
        with pytest.raises(SpecError, match="already exists"):
            spec_archive.archive(*args, **approved)
    assert destination.is_dir() and not any(destination.iterdir())
    assert original.stat().st_ino == inode
    assert canonical.read_text() == "canonical health\n"
    destination.rmdir()
    monkeypatch.setattr(spec_archive, "_invoke", unavailable)
    with pytest.raises(SpecError, match="separate --skip-specs preview"):
        spec_archive.archive(*args, **approved, skip_specs=True)

    move = spec_archive.move_directory

    def cut_after_move(*args):
        move(*args)
        raise SystemExit("interrupted after archive move")

    with monkeypatch.context() as patch:
        patch.setattr(spec_archive, "move_directory", cut_after_move)
        with pytest.raises(SystemExit, match="archive move"):
            spec_archive.archive(*args, **approved)
    assert not original.exists() and destination.stat().st_ino == inode
    assert (destination / "empty-folder").is_dir()
    canonical.write_text("independent edit before settlement\n")
    with pytest.raises(SpecError, match="outside the approved result"):
        spec_archive.archive(*args, **approved)
    canonical.write_text("canonical health\n")
    receipt = spec_archive.archive(*args, **approved)
    assert receipt["state"] == "archived" and receipt["sha256"] == preview["sha256"]
    assert receipt["upstream"]["archive"]["path"] == str(destination)
    assert spec_archive.archive(*args, **approved) == receipt


def test_bulk_archive_admits_all_member_images_before_publishing(tmp_path, monkeypatch):
    from wairu import spec_archive
    from wairu.sessions.journal import SessionJournal, contract_digest

    root = tmp_path / "project"
    settings = SpecSettings()
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(spec_archive, "default_journal", lambda: journal)
    write(root, "openspec/config.yaml", "schema: spec-driven\n")
    for name in ("a", "b"):
        write(root, f"openspec/changes/{name}/specs/{name}/spec.md", "delta\n")

    def openspec(command, cwd, timeout):
        if command[1] == "--version":
            return SimpleNamespace(returncode=0, stdout=b"2.3.0\n")
        assert cwd != root
        write(cwd, f"openspec/specs/{command[-1]}/spec.md", "canonical\n")
        return SimpleNamespace(returncode=0, stdout=b'{"archive":{"specsUpdated":true}}')

    monkeypatch.setattr(spec_archive, "_invoke", openspec)
    options = {"executable": "/bin/true"}
    with pytest.raises(SpecError, match="bulk_archive_max_bytes"):
        bulk_archive(root, SpecSettings(bulk_archive_max_bytes=15), [], **options)
    preview = bulk_archive(root, settings, [], **options)
    approved = {**options, "apply": preview["sha256"]}
    append = journal.append_in_transaction

    def interrupted(db, **fields):
        if fields["kind"] == "spec.bulk_archive_member" and fields["expected_tail"] == 2:
            raise sqlite3.IntegrityError("bulk preparation interrupted")
        return append(db, **fields)

    with monkeypatch.context() as patch:
        patch.setattr(journal, "append_in_transaction", interrupted)
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            bulk_archive(root, settings, [], **approved)
    stream = contract_digest({"spec_bulk_archive": preview["sha256"]})[:32]
    assert not spec_archive._merge_events(journal, str(root), stream, "spec-bulk-archive")
    assert not (root / "openspec/specs").exists()
    assert all((root / "openspec/changes" / name).is_dir() for name in ("a", "b"))
    assert bulk_archive(root, settings, [], **approved)["state"] == "archived"
    with pytest.raises(SpecError, match="different workspace or change selection"):
        bulk_archive(root, settings, ["b", "a"], **approved)
    assert bulk_archive(root, settings, [], **approved)["state"] == "archived"


def test_speckit_creation_counts_unfinished_sequential_features_and_skips_timestamps(tmp_path):
    write(tmp_path, ".specify/memory/constitution.md", "# Constitution\n")
    write(tmp_path, "specs/20261206-121300-timestamp/spec.md", "# Feature\n")
    (tmp_path / "specs/008-early-draft").mkdir()
    workflow = workflow_for("speckit.specify")
    result = prepare(tmp_path, SpecSettings(), workflow, "New reporting")
    assert result["item"] == "specs/009-new-reporting"
