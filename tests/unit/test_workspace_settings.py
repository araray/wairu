"""Verify the file layer, allowlist, and diagnostics for project preferences."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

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


async def test_settings_diff_masks_changes_and_distinguishes_reload_boundaries(tmp_path, monkeypatch):
    from llmcore.api import LLMCore

    from wairu.plugins.mcp_bridge import load_mcp_server_configs
    from wairu.repl.settings import inspect_settings

    profile = tmp_path / "profile.toml"
    first = ('[wairu.mcp.servers.local]\ncommand="local-mcp"\nallow=["read", "list"]\n'
             '[providers."team.gateway"]\napi_key="old-secret-value"\n'
             'base_url="https://gateway.example/old-private-path"\n')
    profile.write_text(first)
    loaded = resolve_config(profile, scope="runtime", track_provenance=True, include_mcp=True)
    old_store = {"type": "json", "path": str(tmp_path / "history")}
    runtime = {"storage": {"session": old_store}, "wairu": loaded.values["wairu"],
               "providers": loaded.values["providers"]}
    proposed = {**runtime}
    reads = []

    def load(_cls, path, *, load_dotenv_file):
        reads.append((path, load_dotenv_file))
        return SimpleNamespace(as_dict=lambda: proposed)

    monkeypatch.setattr(LLMCore, "load_config", classmethod(load))
    session = SimpleNamespace(config_path=profile, _config_snapshot=loaded, _config_reload_lock=asyncio.Lock(),
                              get_session_info=lambda: {"provider": "team.gateway", "model": "inside-route"},
                              _llmcore=SimpleNamespace(get_runtime_config=lambda: runtime),
                              _mcp_server_configs=load_mcp_server_configs(loaded.mcp))

    changed_mcp = first.replace('["read", "list"]', '["write", "list"]')
    profile.write_text(changed_mcp)
    diff, _ = await inspect_settings(session, "--diff")
    assert "/config reload" in diff.overview() and "Use /reload" not in diff.overview()
    assert 'Loaded = ["read", "list"]' in diff.detail("wairu.mcp.servers.local.allow")
    assert 'Now = ["write", "list"]' in diff.detail("wairu.mcp.servers.local.allow")

    changed_file = changed_mcp.replace("old-secret-value", "new-secret-value").replace("old-private-path", "new-private-path")
    profile.write_text(changed_file)
    proposed["storage"] = {"session": {"type": "json", "path": str(tmp_path / "other")}}
    proposed["providers"] = resolve_config(profile, scope="runtime").values["providers"]
    diff, key = await inspect_settings(session, '--diff llmcore-runtime.providers."team.gateway"')
    detail = diff.detail(key)
    assert "The conversation store changed" in diff.overview()
    assert "Use /reload" not in diff.overview()
    assert "Values differ in details hidden" in detail
    [url_change] = [change for change in diff.changes
                    if change.path == ("llmcore-runtime", "providers", "team.gateway", "base_url")]
    assert url_change.loaded == url_change.disk == '"https://gateway.example"'
    assert not any(marker in detail for marker in ("old-secret-value", "new-secret-value", "old-private-path", "new-private-path"))
    assert session._config_snapshot is loaded and runtime["storage"]["session"] == old_store
    profile.write_text('[valid = "broken"')
    diff, _ = await inspect_settings(session, "--diff")
    assert "cli layer (unreadable)" in diff.overview() and not list(diff.entries())
    assert reads == [(str(profile), False), (str(profile), False)]
