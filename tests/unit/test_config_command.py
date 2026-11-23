# tests/unit/test_config_command.py
"""
Tests for the wairu config CLI command.

Validates:
- config show: displays effective config with source annotations
- config validate: catches TOML syntax errors, type mismatches, value warnings
- config path: displays file locations and existence
- config edit: opens $EDITOR on the config file
- Helpers: _deep_merge, _flatten, _tag_sources, _load_toml
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from confy.loader import deep_merge

from wairu.cli.commands.config import (
    _flatten,
    _load_toml,
    config_command,
)
from wairu.config.resolver import parse_key, resolve_config
from wairu.exceptions import ConfigurationError

# The functions get_user_config_path / get_default_config_path are imported
# inside function bodies via `from wairu.config import ...`, so we need to
# patch them on the wairu.config module itself.
_PATCH_USER = "wairu.config.get_user_config_path"
_PATCH_DEFAULT = "wairu.config.get_default_config_path"


# ---------------------------------------------------------------------------
# Helper unit tests
# ---------------------------------------------------------------------------


class TestDeepMerge:
    """Test recursive dictionary merge."""

    def test_flat_override(self):
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        assert deep_merge(base, override) == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        base = {"x": {"a": 1, "b": 2}, "y": 3}
        override = {"x": {"b": 99, "c": 10}}
        result = deep_merge(base, override)
        assert result == {"x": {"a": 1, "b": 99, "c": 10}, "y": 3}

    def test_override_replaces_non_dict_with_dict(self):
        base = {"x": 5}
        override = {"x": {"nested": True}}
        assert deep_merge(base, override) == {"x": {"nested": True}}

    def test_empty_override(self):
        base = {"a": 1}
        assert deep_merge(base, {}) == {"a": 1}

    def test_empty_base(self):
        override = {"a": 1}
        assert deep_merge({}, override) == {"a": 1}

    def test_does_not_mutate_base(self):
        base = {"a": {"b": 1}}
        override = {"a": {"b": 2}}
        deep_merge(base, override)
        assert base == {"a": {"b": 1}}


class TestFlatten:
    """Test dict flattening with dotted keys."""

    def test_flat_dict(self):
        data = {"a": 1, "b": "hello"}
        assert _flatten(data) == {"a": 1, "b": "hello"}

    def test_nested_dict(self):
        data = {"x": {"y": {"z": 42}}}
        assert _flatten(data) == {"x.y.z": 42}

    def test_mixed_depth(self):
        data = {"a": 1, "b": {"c": 2, "d": {"e": 3}}}
        result = _flatten(data)
        assert result == {"a": 1, "b.c": 2, "b.d.e": 3}

    def test_empty(self):
        assert _flatten({}) == {}


class TestConfigProvenance:
    def test_quoted_and_nested_keys_have_separate_histories(self, tmp_path):
        default = tmp_path / "default.toml"
        default.write_text('value = 1\n"prefix.key" = "literal"\n[prefix]\nkey = "nested"\n')
        user = tmp_path / "user.toml"
        user.write_text('value = 2\n"prefix.key" = "user literal"\n')
        explicit = tmp_path / "explicit.profile"
        explicit.write_text('[prefix]\nkey = "explicit nested"\n')
        with patch(_PATCH_DEFAULT, return_value=default), patch(_PATCH_USER, return_value=user):
            config = resolve_config(explicit, track_provenance=True)
        assert [(entry.source, entry.value) for entry in config.history(("value",))] == [("default", 1), ("user", 2)]
        assert [
            (entry.source, entry.value) for entry in config.history(parse_key('"prefix.key"'))
        ] == [("default", "literal"), ("user", "user literal")]
        assert [entry.source for entry in config.history(parse_key("prefix.key"))] == ["default", "cli"]
        assert config.lookup(("prefix", "key")) == (True, "explicit nested")

    def test_invalid_layer_diagnostics_preserve_valid_layers(self, tmp_path, caplog):
        default = tmp_path / "default.toml"
        default.write_text('token = "default-secret"\n')
        user = tmp_path / "user.toml"
        user.write_text('token = "unreadable-secret\n')
        with (
            patch(_PATCH_DEFAULT, return_value=default),
            patch(_PATCH_USER, return_value=user),
            caplog.at_level("DEBUG", logger="wairu.config.resolver"),
        ):
            config = resolve_config(track_provenance=True)
        assert [layer.state for layer in config.layers] == ["loaded", "unreadable"]
        assert config.values["token"] == "default-secret"
        assert config.history(("token",))[0].value == "<redacted>"
        assert "default-secret" not in caplog.text and "unreadable-secret" not in caplog.text


# ---------------------------------------------------------------------------
# _load_toml
# ---------------------------------------------------------------------------


class TestLoadToml:
    """Test TOML file loading."""

    def test_load_valid_toml(self, tmp_path):
        f = tmp_path / "test.toml"
        f.write_text('[wairu]\ndefault_provider = "ollama"\n')
        result = _load_toml(f)
        assert result["wairu"]["default_provider"] == "ollama"

    def test_load_nonexistent_returns_empty(self, tmp_path):
        assert _load_toml(tmp_path / "nope.toml") == {}

    def test_load_none_returns_empty(self):
        assert _load_toml(None) == {}

    def test_load_invalid_toml_raises(self, tmp_path):
        f = tmp_path / "bad.toml"
        f.write_text("this is [not valid toml {{{\n")
        with pytest.raises(ConfigurationError, match="Failed to parse"):
            _load_toml(f)


# ---------------------------------------------------------------------------
# config show
# ---------------------------------------------------------------------------


class TestConfigShow:
    """Test 'wairu config show' output."""

    def test_show_runs_without_error(self, capsys):
        """show action completes without exception."""
        config_command(action="show", config=None)
        captured = capsys.readouterr()
        assert "Effective Configuration" in captured.out or "config" in captured.out

    def test_show_with_user_config(self, tmp_path, capsys):
        """show merges user config and shows source annotations."""
        user_cfg = tmp_path / "user.toml"
        user_cfg.write_text('[wairu]\ndefault_provider = "anthropic"\n')

        with patch(_PATCH_USER, return_value=user_cfg):
            config_command(action="show", config=None)

        captured = capsys.readouterr()
        assert "anthropic" in captured.out
        assert "(user)" in captured.out

    def test_show_and_explain_redact_credentials_and_nested_values(self, tmp_path, capsys):
        user = tmp_path / "user.toml"
        user.write_text(
            '[wairu.mcp.servers.demo]\nurl = "https://user:url-secret@example.test/?token=hidden"\n'
            'env = { AUTH = "env-secret" }\nargs = ["--token", "arg-secret"]\n'
            '[providers.test]\napi_key = "old-secret"\n'
            'settings = [{ clientSecret = "array-secret", name = "public-name" }]\n'
        )
        explicit = tmp_path / "explicit.toml"
        explicit.write_text('[providers.test]\napi_key = "new-secret"\n')
        with patch(_PATCH_USER, return_value=user):
            config_command(action="show", config=explicit)
            config_command(action="explain", config=explicit, key="providers.test.api_key")
        output = capsys.readouterr().out
        assert "public-name" in output and "<redacted>" in output
        assert all(phrase not in output for phrase in (
            "url-secret", "token=hidden", "env-secret", "arg-secret", "old-secret", "array-secret", "new-secret",
        ))


# ---------------------------------------------------------------------------
# config validate
# ---------------------------------------------------------------------------


class TestConfigValidate:
    """Test 'wairu config validate' checks."""

    def test_validate_default_passes(self, capsys):
        """Default config passes validation."""
        config_command(action="validate", config=None)
        captured = capsys.readouterr()
        assert "All checks passed" in captured.out

    def test_validate_catches_type_error(self, tmp_path, capsys):
        """Type mismatch in user config is reported as ERROR."""
        bad_cfg = tmp_path / "bad.toml"
        bad_cfg.write_text('[wairu]\ntui_enabled = "yes"\n')

        with patch(_PATCH_USER, return_value=bad_cfg):
            config_command(action="validate", config=None)

        captured = capsys.readouterr()
        assert "ERROR" in captured.out
        assert "tui_enabled" in captured.out
        assert "expected bool" in captured.out

    def test_validate_catches_bad_enum(self, tmp_path, capsys):
        """Invalid enum value is reported as WARN."""
        bad_cfg = tmp_path / "warn.toml"
        bad_cfg.write_text('[wairu]\ndefault_provider = "banana"\n')

        with patch(_PATCH_USER, return_value=bad_cfg):
            config_command(action="validate", config=None)

        captured = capsys.readouterr()
        assert "WARN" in captured.out
        assert "banana" in captured.out

    def test_validate_catches_syntax_error(self, tmp_path, capsys):
        """TOML syntax error is reported."""
        bad_cfg = tmp_path / "syntax.toml"
        bad_cfg.write_text("broken [[[toml\n")

        with patch(_PATCH_USER, return_value=bad_cfg):
            config_command(action="validate", config=None)

        captured = capsys.readouterr()
        assert "Syntax error" in captured.out or "error" in captured.out.lower()

    def test_validate_multiple_errors(self, tmp_path, capsys):
        """Multiple issues are all reported."""
        bad_cfg = tmp_path / "multi.toml"
        bad_cfg.write_text(
            '[wairu]\ntui_enabled = "nope"\nlog_level = "TRACE"\ndefault_provider = "banana"\n'
        )

        with patch(_PATCH_USER, return_value=bad_cfg):
            config_command(action="validate", config=None)

        captured = capsys.readouterr()
        assert "1 error" in captured.out
        assert "2 warning" in captured.out

    def test_validate_no_files_found(self, tmp_path, capsys):
        """Reports when no config files exist."""
        with (
            patch(_PATCH_DEFAULT, return_value=tmp_path / "nope.toml"),
            patch(_PATCH_USER, return_value=tmp_path / "also_nope.toml"),
        ):
            config_command(action="validate", config=None)

        captured = capsys.readouterr()
        assert "No config files found" in captured.out


# ---------------------------------------------------------------------------
# config path
# ---------------------------------------------------------------------------


class TestConfigPath:
    """Test 'wairu config path' output."""

    def test_path_shows_locations(self, capsys):
        """path action displays default and user paths."""
        config_command(action="path", config=None)
        captured = capsys.readouterr()
        assert "Default" in captured.out
        assert "User" in captured.out

    def test_path_shows_cli_override(self, tmp_path, capsys):
        """path action shows CLI override when provided."""
        cli_cfg = tmp_path / "custom.toml"
        config_command(action="path", config=cli_cfg)
        captured = capsys.readouterr()
        # Rich may truncate long paths, so just check "CLI" row is present
        assert "CLI" in captured.out


# ---------------------------------------------------------------------------
# config edit
# ---------------------------------------------------------------------------


class TestConfigEdit:
    """Test 'wairu config edit' behavior."""

    def test_edit_missing_file_shows_message(self, capsys):
        """edit shows helpful message when config doesn't exist."""
        with patch(_PATCH_USER, return_value=Path("/nonexistent/config.toml")):
            config_command(action="edit", config=None)

        captured = capsys.readouterr()
        assert "does not exist" in captured.out
        assert "wairu init" in captured.out

    def test_edit_opens_editor(self, tmp_path):
        """edit launches $EDITOR on the config file."""
        cfg = tmp_path / "config.toml"
        cfg.write_text("[wairu]\n")

        with (
            patch(_PATCH_USER, return_value=cfg),
            patch.dict(os.environ, {"EDITOR": "true"}),
            patch("wairu.cli.commands.config.subprocess") as mock_sub,
        ):
            mock_sub.run = MagicMock()
            config_command(action="edit", config=None)
            mock_sub.run.assert_called_once()
            args = mock_sub.run.call_args[0][0]
            assert args[0] == "true"
            assert str(cfg) in args[1]

    def test_edit_no_editor_shows_help(self, tmp_path, capsys):
        """edit shows help when no editor is found."""
        cfg = tmp_path / "config.toml"
        cfg.write_text("[wairu]\n")

        with (
            patch(_PATCH_USER, return_value=cfg),
            patch.dict(os.environ, {"EDITOR": "", "VISUAL": ""}, clear=False),
            patch("wairu.cli.commands.config._find_editor", return_value=None),
        ):
            config_command(action="edit", config=None)

        captured = capsys.readouterr()
        # With EDITOR="" (non-empty env but empty string), os.environ.get
        # returns "". The function checks `or` chains, so "" is falsy →
        # falls through to _find_editor which returns None.
        assert "No editor found" in captured.out or "Opening" in captured.out


# ---------------------------------------------------------------------------
# Unknown action
# ---------------------------------------------------------------------------


class TestUnknownAction:
    """Test handling of unknown actions."""

    def test_unknown_action_shows_error(self, capsys):
        config_command(action="bogus", config=None)
        captured = capsys.readouterr()
        assert "Unknown action" in captured.out
        assert "bogus" in captured.out


# ---------------------------------------------------------------------------
# CLI integration (Typer registration)
# ---------------------------------------------------------------------------


class TestCLIRegistration:
    """Test that config command is registered in the Typer app."""

    def test_config_command_registered(self):
        """The 'config' command exists in the Typer app."""
        from wairu.cli.main import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "config" in command_names
