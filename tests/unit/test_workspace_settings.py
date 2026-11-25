"""Verify the file layer, allowlist, and diagnostics for project preferences."""

from pathlib import Path

from typer.testing import CliRunner

from wairu.config.resolver import resolve_config


def project_file(root: Path) -> Path:
    path = root / ".wairu" / "config.toml"
    path.parent.mkdir(parents=True)
    (root / ".git").mkdir()
    return path


def test_workspace_cannot_enable_its_own_layer(tmp_path):
    project = project_file(tmp_path)
    project.write_text('[wairu.project]\nworkspace_settings = true\n[wairu.interactive]\ntui = true\n')
    trusted = tmp_path / "owner.toml"
    trusted.write_text("[wairu]\n")
    snapshot = resolve_config(trusted, scope="runtime", workspace=tmp_path)
    assert snapshot.values["wairu"]["interactive"]["tui"] is False
    assert "workspace" not in [layer.source for layer in snapshot.layers]


def test_workspace_scope_validation_and_precedence(tmp_path, monkeypatch):
    project = project_file(tmp_path)
    project.write_text(
        'providers = { fake = { api_key = "never-display-this-credential" } }\n'
        '[wairu.interactive]\ntui = true\ntui_backend = "avui"\nrecord_turns = true\n'
        '[wairu.project]\nworkspace_settings = false\nmax_chars = 144\ncontext_file = "/private.txt"\n'
        '[wairu.context]\nmax_history_turns = 0\nmax_history_tokens = true\nmax_context_tokens = 9000\n'
        '[wairu.mcp.servers.demo]\ncommand = "untrusted-command"\n'
        '[wairu.editor]\ncommand = "untrusted-editor"\n'
    )
    nested = tmp_path / "src"
    nested.mkdir()
    user = tmp_path / "user.toml"
    user.write_text('[wairu.project]\nworkspace_settings = true\nmax_chars = 200\n')
    explicit = tmp_path / "chosen.toml"
    explicit.write_text('[wairu.project]\nworkspace_settings = true\nmax_chars = 300\n')
    monkeypatch.setattr("wairu.config.get_user_config_path", lambda: user)
    snapshot = resolve_config(explicit, workspace=nested, track_provenance=True)
    assert [layer.source for layer in snapshot.layers] == ["default", "workspace", "user", "cli"]
    assert snapshot.layers[1].path == project
    assert snapshot.values["wairu"]["interactive"]["tui_backend"] == "avui"
    assert snapshot.values["wairu"]["interactive"]["record_turns"] is False
    assert snapshot.values["wairu"]["context"]["max_context_tokens"] == 9000
    assert snapshot.values["wairu"]["context"]["max_history_turns"] == 40
    assert snapshot.values["wairu"]["context"]["max_history_tokens"] == 24000
    assert snapshot.values["wairu"]["project"]["context_file"] == "WAIRU.md"
    assert snapshot.lookup(("providers", "fake")) == (False, None)
    assert snapshot.lookup(("wairu", "editor", "command")) == (False, None)
    assert ("wairu", "mcp") in {entry.keys for entry in snapshot.workspace_rejections}
    assert ("wairu", "editor") in {entry.keys for entry in snapshot.workspace_rejections}
    assert ("wairu", "interactive", "record_turns") in {entry.keys for entry in snapshot.workspace_rejections}
    assert [(entry.source, entry.value) for entry in snapshot.history(("wairu", "project", "max_chars"))] == [
        ("default", 8000), ("workspace", 144), ("user", 200), ("cli", 300),
    ]
    runtime = resolve_config(explicit, workspace=nested, scope="runtime")
    assert [layer.source for layer in runtime.layers] == ["default", "workspace", "cli"]
    mcp = resolve_config(explicit, workspace=nested, scope="mcp")
    assert mcp.values["wairu"]["mcp"] == {}
    assert [layer.source for layer in mcp.layers] == ["default", "cli"]

    from wairu.cli.main import app

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(nested)
    root = ["--config", str(explicit), "config"]
    valid = CliRunner().invoke(app, [*root, "explain", "wairu.project.max_chars"])
    rejected = CliRunner().invoke(app, [*root, "explain", "providers.fake.api_key"])
    assert valid.exit_code == 0 and all(value in valid.stdout for value in ("300", "200", "144", "workspace"))
    assert rejected.exit_code == 2 and "requires a trusted configuration file" in rejected.output
    assert "never-display-this-credential" not in rejected.output

    explicit.write_text("[wairu.project]\nworkspace_settings = false\n")
    opted_out = resolve_config(explicit, workspace=nested)
    assert "workspace" not in [layer.source for layer in opted_out.layers]


def test_workspace_file_rejects_links_and_oversized_input(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    project = project_file(root)
    external = tmp_path / "secret.toml"
    external.write_text("[wairu.interactive]\ntui = true\n")
    owner = tmp_path / "owner.toml"
    owner.write_text("[wairu.project]\nworkspace_settings = true\n")
    project.symlink_to(external)
    snapshot = resolve_config(owner, workspace=root)
    assert snapshot.layers[1].state == "unreadable"
    assert snapshot.values["wairu"]["interactive"]["tui"] is False
    project.unlink()
    project.write_text("[wairu.interactive]\ntui = true\n#" + "x" * 16_384)
    snapshot = resolve_config(owner, workspace=root)
    assert snapshot.layers[1].state == "too large"
    assert snapshot.values["wairu"]["interactive"]["tui"] is False
