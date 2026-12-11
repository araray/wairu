# tests/unit/test_logging_configuration.py
"""
Tests for wairu logging configuration.

Verifies that:
- Default mode: logs go to file only, not to stderr/stdout.
- --verbose/--debug: adds a console handler alongside the file handler.
- Log file is created in the expected location.
"""

import logging
from unittest.mock import patch


class TestConfigureLogging:
    """Test configure_logging() handler setup."""

    def _import_configure(self):
        from wairu.cli.main import configure_logging

        return configure_logging

    def _reset_root_logger(self):
        """Reset root logger to clean state."""
        root = logging.getLogger()
        for h in root.handlers[:]:
            root.removeHandler(h)
            h.close()

    def teardown_method(self):
        self._reset_root_logger()

    def test_default_no_stream_handler(self, tmp_path):
        """Default config (no --verbose, no --debug) has no StreamHandler."""
        configure_logging = self._import_configure()

        with patch("wairu.cli.main.Path.home", return_value=tmp_path):
            configure_logging(verbose=False, debug=False, config_path=None)

        root = logging.getLogger()
        stream_handlers = [
            h
            for h in root.handlers
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        ]
        assert len(stream_handlers) == 0, (
            "Default config should have NO StreamHandler (logs to file only)"
        )

    def test_default_has_file_handler(self, tmp_path):
        """Default config creates a FileHandler."""
        configure_logging = self._import_configure()

        with patch("wairu.cli.main.Path.home", return_value=tmp_path):
            configure_logging(verbose=False, debug=False, config_path=None)

        root = logging.getLogger()
        file_handlers = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
        assert len(file_handlers) == 1

    def test_log_file_created(self, tmp_path, monkeypatch):
        """Log file is created at ~/.local/share/wairu/logs/wairu.log."""
        configure_logging = self._import_configure()
        monkeypatch.setenv("XDG_DATA_HOME", "relative/data")

        with patch("wairu.cli.main.Path.home", return_value=tmp_path):
            configure_logging(verbose=False, debug=False, config_path=None)

        log_file = tmp_path / ".local" / "share" / "wairu" / "logs" / "wairu.log"
        # File handler was created; write a test message to confirm
        logging.getLogger("wairu.test").warning("test message")
        assert log_file.exists()
        content = log_file.read_text()
        assert "test message" in content

    def test_log_file_uses_absolute_xdg_data_home(self, tmp_path, monkeypatch):
        configure_logging = self._import_configure()
        data = tmp_path / "scoped data"
        monkeypatch.setenv("XDG_DATA_HOME", str(data))
        with patch("wairu.cli.main.Path.home", return_value=tmp_path / "home"):
            configure_logging(verbose=False, debug=False, effective_config={})
        logging.getLogger("wairu.test").warning("isolated fixture")
        assert "isolated fixture" in (data / "wairu/logs/wairu.log").read_text()
        assert not (tmp_path / "home").exists()

    def test_verbose_adds_stream_handler(self, tmp_path):
        """--verbose adds a StreamHandler alongside the FileHandler."""
        configure_logging = self._import_configure()

        with patch("wairu.cli.main.Path.home", return_value=tmp_path):
            configure_logging(verbose=True, debug=False, config_path=None)

        root = logging.getLogger()
        stream_handlers = [
            h
            for h in root.handlers
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        ]
        assert len(stream_handlers) == 1
        assert stream_handlers[0].level == logging.INFO

    def test_debug_adds_stream_handler_at_debug_level(self, tmp_path):
        """--debug adds a StreamHandler at DEBUG level."""
        configure_logging = self._import_configure()

        with patch("wairu.cli.main.Path.home", return_value=tmp_path):
            configure_logging(verbose=False, debug=True, config_path=None)

        root = logging.getLogger()
        stream_handlers = [
            h
            for h in root.handlers
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        ]
        assert len(stream_handlers) == 1
        assert stream_handlers[0].level == logging.DEBUG

    def test_file_handler_captures_all_levels(self, tmp_path):
        """File handler captures DEBUG-level messages regardless of flags."""
        configure_logging = self._import_configure()

        with patch("wairu.cli.main.Path.home", return_value=tmp_path):
            configure_logging(verbose=False, debug=False, config_path=None)

        root = logging.getLogger()
        file_handlers = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
        assert file_handlers[0].level == logging.DEBUG
