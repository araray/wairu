from unittest.mock import patch

from wairu.cli.commands.daemon import daemon_command


def test_daemon_start_uses_configured_execution_engine():
    with patch("wairu.cli.commands.daemon._start_daemon") as start:
        daemon_command(
            action="start",
            goal="test goal",
            early_config={"wairu": {"autonomous": {"execution_engine": "auto"}}},
        )

    assert start.call_args.kwargs["engine"] == "auto"


def test_daemon_start_cli_engine_overrides_config():
    with patch("wairu.cli.commands.daemon._start_daemon") as start:
        daemon_command(
            action="start",
            goal="test goal",
            engine="darwin",
            early_config={"wairu": {"autonomous": {"execution_engine": "auto"}}},
        )

    assert start.call_args.kwargs["engine"] == "darwin"


def test_daemon_start_uses_configured_warm_up():
    with patch("wairu.cli.commands.daemon._start_daemon") as start:
        daemon_command(
            action="start",
            goal="test goal",
            early_config={"wairu": {"autonomous": {"warm_up": True}}},
        )

    assert start.call_args.kwargs["warm_up"] is True


def test_daemon_start_cli_warm_up_overrides_config():
    with patch("wairu.cli.commands.daemon._start_daemon") as start:
        daemon_command(
            action="start",
            goal="test goal",
            warm_up=False,
            early_config={"wairu": {"autonomous": {"warm_up": True}}},
        )

    assert start.call_args.kwargs["warm_up"] is False
