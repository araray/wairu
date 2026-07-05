# tests/unit/test_config.py
"""
Unit tests for Wairu Config module.

Tests configuration loading, path resolution, and init command functionality.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from wairu.cli.main import app
from wairu.config import (
    get_default_config_path,
    get_user_config_path,
    load_default_config,
)

runner = CliRunner()


class TestConfigPaths:
    """Test configuration path resolution."""

    def test_get_user_config_path(self):
        """Test user config path is in expected location."""
        path = get_user_config_path()

        assert isinstance(path, Path)
        assert ".config" in str(path)
        assert "wairu" in str(path)
        assert path.name == "config.toml"

    def test_get_default_config_path(self):
        """Test default config path points to package resource."""
        path = get_default_config_path()

        assert isinstance(path, Path)
        assert "default_config.toml" in str(path)

    def test_default_config_exists(self):
        """Test that default config file exists in package."""
        path = get_default_config_path()

        # The file should exist in the installed package
        assert path.exists(), f"Default config not found at {path}"

    def test_user_config_path_uses_home(self):
        """Test user config path is relative to home directory."""
        path = get_user_config_path()
        home = Path.home()

        assert str(path).startswith(str(home))


class TestLoadDefaultConfig:
    """Test loading default configuration."""

    def test_load_default_config_returns_dict(self):
        """Test that load_default_config returns a dictionary."""
        config = load_default_config()

        assert isinstance(config, dict)

    def test_load_default_config_has_wairu_section(self):
        """Test default config has wairu section."""
        config = load_default_config()

        assert "wairu" in config

    def test_load_default_config_has_llmcore_section(self):
        """Test default config has llmcore section."""
        config = load_default_config()

        assert "llmcore" in config

    def test_load_default_config_has_provider_settings(self):
        """Test default config has provider configurations."""
        config = load_default_config()

        assert "llmcore" in config
        providers = config["llmcore"].get("providers", {})

        # Should have at least ollama configured
        assert "ollama" in providers

    def test_load_default_config_has_storage_settings(self):
        """Test default config has storage configurations."""
        config = load_default_config()

        storage = config.get("llmcore", {}).get("storage", {})

        # Should have session and vector storage sections
        assert "session" in storage
        assert "vector" in storage

    def test_load_default_config_has_vector_backends(self):
        """Test default config has both vector storage backends."""
        config = load_default_config()

        vector = config.get("llmcore", {}).get("storage", {}).get("vector", {})

        # Should have chromadb and pgvector sections
        assert "chromadb" in vector
        assert "pgvector" in vector


class TestInitCommand:
    """Test the wairu init command."""

    def test_init_help(self):
        """Test init command has help."""
        result = runner.invoke(app, ["init", "--help"])

        assert result.exit_code == 0
        assert "init" in result.stdout.lower()

    def test_init_creates_config(self, tmp_path, monkeypatch):
        """Test init command creates config file."""
        config_path = tmp_path / "wairu" / "config.toml"
        # Run outside any project so the F3 WAIRU.md step never writes to
        # the developer's checkout (init generates WAIRU.md in cwd).
        monkeypatch.chdir(tmp_path)

        # Patch where the function is imported/used in the init command
        with patch("wairu.config.get_user_config_path", return_value=config_path):
            result = runner.invoke(app, ["init"])

        assert result.exit_code == 0
        assert config_path.exists()
        assert "created" in result.stdout.lower() or "✓" in result.stdout

    def test_init_refuses_overwrite_without_force(self, tmp_path, monkeypatch):
        """Test init refuses to overwrite existing config without --force."""
        config_path = tmp_path / "wairu" / "config.toml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text("# existing config")
        monkeypatch.chdir(tmp_path)

        with patch("wairu.config.get_user_config_path", return_value=config_path):
            result = runner.invoke(app, ["init"])

        assert result.exit_code == 1
        assert "exists" in result.stdout.lower() or "already" in result.stdout.lower()

    def test_init_overwrites_with_force(self, tmp_path, monkeypatch):
        """Test init overwrites existing config with --force."""
        config_path = tmp_path / "wairu" / "config.toml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text("# old config")
        monkeypatch.chdir(tmp_path)

        with patch("wairu.config.get_user_config_path", return_value=config_path):
            result = runner.invoke(app, ["init", "--force"])

        assert result.exit_code == 0
        # Should have new content from default config
        content = config_path.read_text()
        assert "[wairu]" in content

    def test_init_creates_parent_directories(self, tmp_path, monkeypatch):
        """Test init creates parent directories if they don't exist."""
        config_path = tmp_path / "deep" / "nested" / "wairu" / "config.toml"
        monkeypatch.chdir(tmp_path)

        with patch("wairu.config.get_user_config_path", return_value=config_path):
            result = runner.invoke(app, ["init"])

        assert result.exit_code == 0
        assert config_path.exists()
        assert config_path.parent.exists()


class TestConfigContent:
    """Test the content of the default configuration file."""

    def test_config_has_default_provider(self):
        """Test config specifies a default provider."""
        config = load_default_config()

        wairu = config.get("wairu", {})
        assert "default_provider" in wairu

    def test_config_has_tui_setting(self):
        """Test config has TUI enabled setting."""
        config = load_default_config()

        wairu = config.get("wairu", {})
        assert "tui_enabled" in wairu

    def test_config_has_autonomous_settings(self):
        """Test config has autonomous mode settings."""
        config = load_default_config()

        autonomous = config.get("wairu", {}).get("autonomous", {})

        assert "max_iterations" in autonomous
        assert "max_cost_usd" in autonomous
        assert "max_hours" in autonomous

    def test_config_has_interactive_settings(self):
        """Test config has interactive mode settings."""
        config = load_default_config()

        interactive = config.get("wairu", {}).get("interactive", {})

        assert "auto_save" in interactive
        assert "max_history" in interactive

    def test_config_ollama_defaults_to_localhost(self):
        """Test Ollama provider defaults to localhost."""
        config = load_default_config()

        ollama = config.get("llmcore", {}).get("providers", {}).get("ollama", {})

        assert "localhost" in ollama.get("api_url", "")

    def test_config_pgvector_has_dimension_setting(self):
        """Test pgvector config has vector dimension setting."""
        config = load_default_config()

        pgvector = (
            config.get("llmcore", {}).get("storage", {}).get("vector", {}).get("pgvector", {})
        )

        assert "dimension" in pgvector
        # Common embedding dimensions
        assert pgvector["dimension"] in [384, 768, 1536, 3072]

    def test_config_has_logging_section(self):
        """Test config has logging configuration."""
        config = load_default_config()

        assert "logging" in config
        assert "level" in config["logging"]

    def test_config_exposes_llmcore_tool_inventory(self):
        """Default config exposes llmcore Darwin tool-inventory controls."""
        config = load_default_config()

        inventory = config.get("agents", {}).get("tool_inventory", {})

        assert inventory["enabled"] is True
        assert inventory["max_description_chars"] == 180
        assert inventory["include_parameters"] is False

    def test_config_exposes_grimoire_procedural_selection(self):
        """Default config keeps Grimoire procedural selection as prompt hints."""
        config = load_default_config()

        grimoire = config.get("wairu", {}).get("grimoire", {})

        assert grimoire["procedural_selection_enabled"] is True
        assert grimoire["procedural_top_k"] == 5
        assert grimoire["procedural_include_spells"] is True
        assert grimoire["procedural_include_tools"] is True
        assert grimoire["procedural_prompt_context"] is True


class TestConfigValidation:
    """Test configuration validation and parsing."""

    def test_config_is_valid_toml(self):
        """Test that default config is valid TOML."""
        path = get_default_config_path()

        try:
            import tomllib
        except ImportError:
            import tomli as tomllib

        with open(path, "rb") as f:
            config = tomllib.load(f)

        assert isinstance(config, dict)

    def test_config_no_syntax_errors(self):
        """Test config has no TOML syntax errors."""
        # This should not raise any exceptions
        config = load_default_config()

        assert config is not None

    def test_config_provider_models_are_strings(self):
        """Test provider model names are strings."""
        config = load_default_config()

        providers = config.get("llmcore", {}).get("providers", {})

        for provider, settings in providers.items():
            if "default_model" in settings:
                assert isinstance(settings["default_model"], str), (
                    f"Provider {provider} default_model should be string"
                )

    def test_config_numeric_values_are_correct_types(self):
        """Test numeric config values have correct types."""
        config = load_default_config()

        autonomous = config.get("wairu", {}).get("autonomous", {})

        if "max_iterations" in autonomous:
            assert isinstance(autonomous["max_iterations"], int)
        if "max_cost_usd" in autonomous:
            assert isinstance(autonomous["max_cost_usd"], (int, float))
        if "max_hours" in autonomous:
            assert isinstance(autonomous["max_hours"], (int, float))


class TestStatusStorageDisplay:
    """Test status command displays storage backends correctly."""

    def test_status_shows_session_storage(self):
        """Test status shows session storage section."""
        result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "session storage" in result.stdout.lower() or "sqlite" in result.stdout.lower()

    def test_status_shows_vector_storage(self):
        """Test status shows vector storage section."""
        result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "vector" in result.stdout.lower()

    def test_status_shows_chromadb(self):
        """Test status shows ChromaDB availability."""
        result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "chromadb" in result.stdout.lower()

    def test_status_shows_pgvector(self):
        """Test status shows pgvector availability."""
        result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "pgvector" in result.stdout.lower()


# Fixtures


@pytest.fixture
def temp_config_dir(tmp_path):
    """Create a temporary config directory."""
    config_dir = tmp_path / ".config" / "wairu"
    config_dir.mkdir(parents=True)
    return config_dir


@pytest.fixture
def sample_config_content():
    """Return sample config content for testing."""
    return """
[wairu]
default_provider = "anthropic"
tui_enabled = true

[llmcore]
default_provider = "anthropic"
timeout = 60
"""
