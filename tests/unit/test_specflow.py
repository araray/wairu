import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from wairu.cli.commands.spec import app
from wairu.specflow import SpecError, SpecSettings, inspect_item, status, task_counts


def write(root: Path, path: str, text: str) -> None:
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")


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
