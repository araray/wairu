# tests/config/test_config_propagation.py
"""
Integration tests for G6: Config propagation fix.

Verifies that default_provider and default_model are properly resolved
from the full config chain (package default → user → CLI) even when
no --config flag is given.

These tests import wairu modules and are skipped when wairu is not
installed (e.g. when running from llmcore's test environment alone).
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

# Skip entire module when wairu is not installed (llmcore-only environment)
wairu = pytest.importorskip("wairu", reason="wairu not installed")


# =============================================================================
# Helpers
# =============================================================================


def _write_toml(path: Path, content: str) -> None:
    """Write TOML content to a file, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def test_cli_logging_respects_transport_levels_for_current_sdks(tmp_path):
    probe = """
import logging
from wairu.cli.main import configure_logging

configure_logging(verbose=False, debug=False, effective_config={})
logging.getLogger('httpcore2.http11').debug('synthetic wire header')
logging.getLogger('httpx2').debug('synthetic client debug')
logging.getLogger('httpx2').warning('synthetic transport warning')
configure_logging(verbose=False, debug=False, effective_config={'logging': {'components': {'httpx2': 'INFO'}}})
logging.getLogger('httpx2').info('configured transport timing')
"""
    subprocess.run(
        [sys.executable, "-B", "-c", probe], check=True, timeout=20,
        env={**os.environ, "XDG_DATA_HOME": str(tmp_path)},
    )
    log = (tmp_path / "wairu" / "logs" / "wairu.log").read_text()
    assert "synthetic wire header" not in log
    assert "synthetic client debug" not in log
    assert "synthetic transport warning" in log
    assert "configured transport timing" in log


def test_config_explain_displays_source_precedence_from_the_cli(tmp_path, monkeypatch):
    from wairu.cli.main import app

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    defaults = tmp_path / "defaults.toml"
    user = tmp_path / "user.toml"
    explicit = tmp_path / "selected.profile"
    _write_toml(defaults, '[wairu.protocol]\ntool_loop = "legacy"\n')
    _write_toml(user, '[wairu.protocol]\ntool_loop = "user-profile"\n')
    _write_toml(explicit, '[wairu.protocol]\ntool_loop = "coding"\n')
    monkeypatch.setattr("wairu.config.get_default_config_path", lambda: defaults)
    monkeypatch.setattr("wairu.config.get_user_config_path", lambda: user)
    monkeypatch.setenv("WAIRU_CONFIG", str(explicit))
    monkeypatch.setenv("WAIRU_PROTOCOL_TOOL_LOOP", "unrecognized-env-override")

    command = ["config", "explain", "wairu.protocol.tool_loop"]
    cli = CliRunner().invoke(app, command)
    runtime = CliRunner().invoke(app, [*command, "--scope", "runtime"])
    assert cli.exit_code == runtime.exit_code == 0, (cli.output, runtime.output)
    assert 'wairu.protocol.tool_loop = "coding"' in cli.stdout
    assert all(phrase in cli.stdout for phrase in ("legacy", "user-profile", "coding"))
    assert "user-profile" not in runtime.stdout
    assert "unrecognized-env-override" not in cli.stdout
    missing = CliRunner().invoke(app, ["config", "explain", "wairu.absent"])
    assert missing.exit_code == 2 and "No effective value" in missing.output


# =============================================================================
# Tests for main.py _load_toml_config
# =============================================================================


class TestMainLoadTomlConfig:
    """Tests for the config resolution chain in main.py."""

    def _import_loader(self):
        """Import _load_toml_config from main.py (needs typer)."""
        try:
            from wairu.cli.main import _load_toml_config

            return _load_toml_config
        except ImportError:
            pytest.skip("typer not available in test environment")

    def test_loads_default_config_when_no_path(self, tmp_path):
        """When config_path=None, still loads from default config."""
        loader = self._import_loader()

        default_toml = tmp_path / "default_config.toml"
        _write_toml(default_toml, '[wairu]\ndefault_provider = "anthropic"\n')

        with (
            patch("wairu.config.get_default_config_path", return_value=default_toml),
            patch("wairu.config.get_user_config_path", return_value=tmp_path / "nonexistent.toml"),
        ):
            result = loader(config_path=None)

        assert result.get("wairu", {}).get("default_provider") == "anthropic"

    def test_user_overrides_default(self, tmp_path):
        """User config overrides default config."""
        loader = self._import_loader()

        default_toml = tmp_path / "default_config.toml"
        _write_toml(default_toml, '[wairu]\ndefault_provider = "ollama"\n')

        user_toml = tmp_path / "user_config.toml"
        _write_toml(user_toml, '[wairu]\ndefault_provider = "openai"\n')

        with (
            patch("wairu.config.get_default_config_path", return_value=default_toml),
            patch("wairu.config.get_user_config_path", return_value=user_toml),
        ):
            result = loader(config_path=None)

        assert result["wairu"]["default_provider"] == "openai"

    def test_cli_overrides_user(self, tmp_path):
        """CLI config overrides user and default configs."""
        loader = self._import_loader()

        default_toml = tmp_path / "default_config.toml"
        _write_toml(default_toml, '[wairu]\ndefault_provider = "ollama"\n')

        user_toml = tmp_path / "user_config.toml"
        _write_toml(user_toml, '[wairu]\ndefault_provider = "openai"\n')

        cli_toml = tmp_path / "cli_config.toml"
        _write_toml(cli_toml, '[wairu]\ndefault_provider = "anthropic"\n')

        with (
            patch("wairu.config.get_default_config_path", return_value=default_toml),
            patch("wairu.config.get_user_config_path", return_value=user_toml),
        ):
            result = loader(config_path=cli_toml)

        assert result["wairu"]["default_provider"] == "anthropic"

    def test_deep_merge_preserves_unrelated_keys(self, tmp_path):
        """Deep merge preserves keys not present in overriding layers."""
        loader = self._import_loader()

        default_toml = tmp_path / "default_config.toml"
        _write_toml(default_toml, '[wairu]\ndefault_provider = "ollama"\ntui_enabled = true\n')

        user_toml = tmp_path / "user_config.toml"
        _write_toml(user_toml, '[wairu]\ndefault_provider = "openai"\n')

        with (
            patch("wairu.config.get_default_config_path", return_value=default_toml),
            patch("wairu.config.get_user_config_path", return_value=user_toml),
        ):
            result = loader(config_path=None)

        # Provider overridden
        assert result["wairu"]["default_provider"] == "openai"
        # tui_enabled preserved from default
        assert result["wairu"]["tui_enabled"] is True


# =============================================================================
# Tests for run.py _load_config_early
# =============================================================================


class TestRunLoadConfigEarly:
    """Tests for the config resolution chain in run.py."""

    def _import_loader(self):
        """Import _load_config_early from run.py."""
        try:
            from wairu.cli.commands.run import _load_config_early

            return _load_config_early
        except ImportError:
            pytest.skip("typer not available in test environment")

    def test_loads_default_when_no_path(self, tmp_path):
        """When config_path=None, loads from default config."""
        loader = self._import_loader()

        default_toml = tmp_path / "default_config.toml"
        _write_toml(default_toml, '[wairu]\ndefault_provider = "google"\n')

        with (
            patch("wairu.config.get_default_config_path", return_value=default_toml),
            patch("wairu.config.get_user_config_path", return_value=tmp_path / "nope.toml"),
        ):
            result = loader(config_path=None)

        assert result["wairu"]["default_provider"] == "google"

    def test_returns_empty_when_no_files_exist(self, tmp_path):
        """Returns empty dict when no config files exist at all."""
        loader = self._import_loader()

        with (
            patch("wairu.config.get_default_config_path", return_value=tmp_path / "a.toml"),
            patch("wairu.config.get_user_config_path", return_value=tmp_path / "b.toml"),
        ):
            result = loader(config_path=None)

        assert result == {}


# =============================================================================
# Tests for status.py _load_effective_config
# =============================================================================


class TestStatusEffectiveConfig:
    """Tests for status.py config loading and display."""

    def _import_loader(self):
        """Import _load_effective_config from status.py."""
        try:
            from wairu.cli.commands.status import _load_effective_config

            return _load_effective_config
        except ImportError:
            pytest.skip("wairu.cli.commands.status not importable")

    def test_load_effective_config_returns_provider(self, tmp_path):
        """_load_effective_config reads default_provider from config chain."""
        loader = self._import_loader()

        default_toml = tmp_path / "default_config.toml"
        _write_toml(
            default_toml, '[wairu]\ndefault_provider = "ollama"\ndefault_model = "llama3.2"\n'
        )

        with (
            patch("wairu.config.get_default_config_path", return_value=default_toml),
            patch("wairu.config.get_user_config_path", return_value=tmp_path / "nope.toml"),
        ):
            result = loader(config_path=None)

        assert result["wairu"]["default_provider"] == "ollama"
        assert result["wairu"]["default_model"] == "llama3.2"

    def test_load_effective_config_cli_overrides(self, tmp_path):
        """CLI config overrides default/user in _load_effective_config."""
        loader = self._import_loader()

        default_toml = tmp_path / "default_config.toml"
        _write_toml(default_toml, '[wairu]\ndefault_provider = "ollama"\n')

        cli_toml = tmp_path / "cli_config.toml"
        _write_toml(cli_toml, '[wairu]\ndefault_provider = "deepseek"\n')

        with (
            patch("wairu.config.get_default_config_path", return_value=default_toml),
            patch("wairu.config.get_user_config_path", return_value=tmp_path / "nope.toml"),
        ):
            result = loader(config_path=cli_toml)

        assert result["wairu"]["default_provider"] == "deepseek"


# =============================================================================
# Tests for effective provider resolution in run.py banner display
# =============================================================================


class TestProviderResolution:
    """Tests that verify the provider string resolves correctly for display.

    These are pure-logic tests (no module imports) exercising the resolution
    pattern used in run.py's _run_interactive.
    """

    def test_effective_provider_from_wairu_section(self):
        """Provider resolves from wairu section of early_config."""
        early_config: dict[str, Any] = {
            "wairu": {"default_provider": "anthropic", "default_model": "claude-sonnet-4-20250514"},
        }

        wairu_config = early_config.get("wairu", {})
        llmcore_config = early_config.get("llmcore", {})

        effective_provider = (
            wairu_config.get("default_provider")
            or llmcore_config.get("default_provider")
            or "default"
        )

        assert effective_provider == "anthropic"

    def test_effective_provider_fallback_to_llmcore(self):
        """Provider falls back to llmcore section if wairu section is empty."""
        early_config: dict[str, Any] = {
            "llmcore": {"default_provider": "openai"},
        }

        wairu_config = early_config.get("wairu", {})
        llmcore_config = early_config.get("llmcore", {})

        effective_provider = (
            wairu_config.get("default_provider")
            or llmcore_config.get("default_provider")
            or "default"
        )

        assert effective_provider == "openai"

    def test_effective_provider_empty_config_shows_default(self):
        """When config is empty, provider resolves to 'default'."""
        early_config: dict[str, Any] = {}

        wairu_config = early_config.get("wairu", {})
        llmcore_config = early_config.get("llmcore", {})

        effective_provider = (
            wairu_config.get("default_provider")
            or llmcore_config.get("default_provider")
            or "default"
        )

        assert effective_provider == "default"

    def test_effective_provider_empty_string_skipped(self):
        """Empty string default_model falls through to next source."""
        early_config: dict[str, Any] = {
            "wairu": {"default_provider": "anthropic", "default_model": ""},
            "llmcore": {"default_model": "gpt-4o"},
        }

        wairu_config = early_config.get("wairu", {})
        llmcore_config = early_config.get("llmcore", {})

        effective_model = (
            wairu_config.get("default_model") or llmcore_config.get("default_model") or "default"
        )

        # Empty string is falsy, so it falls through to llmcore
        assert effective_model == "gpt-4o"


__all__ = []
