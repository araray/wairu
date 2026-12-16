from unittest.mock import patch

import pytest
from rich.text import Text
from typer.testing import CliRunner

from wairu.cli.commands.daemon import daemon_command
from wairu.cli.main import app
from wairu.sessions.trace_capture import CouncilCapture, WorkerCapture, WorkflowModelCapture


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


def test_scheduled_daemon_can_capture_workers_and_councils_independently(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    workers, councils = tmp_path / "workers", tmp_path / "councils"
    workers.mkdir()
    councils.mkdir()
    args = ["daemon", "start", "--council-trace-dir", str(councils), "--trace-context", "--trace-http"]
    with patch("wairu.cli.commands.daemon._start_daemon") as start:
        disabled = CliRunner().invoke(app, args)
        assert disabled.exit_code == 2 and "requires daemon start" in disabled.output
        start.assert_not_called()
        result = CliRunner().invoke(app, [*args, "--workflow-schedules", "--worker-trace-dir", str(workers)])
        assert result.exit_code == 0, (result.output, result.exception)
    assert start.call_args.kwargs["worker_capture"] == WorkerCapture(workers, context=True, http=True)
    assert start.call_args.kwargs["council_capture"] == CouncilCapture(councils, context=True, http=True)
    with patch("wairu.cli.commands.daemon._start_daemon") as start:
        result = CliRunner().invoke(app, [*args, "--workflow-schedules", "--worker-trace-dir", str(workers),
                                          "--trace-worker-http-bodies", "3", "--trace-council-http-bodies", "7"])
        assert result.exit_code == 0, (result.output, result.exception)
    assert start.call_args.kwargs["worker_capture"].http_bodies == 3
    assert start.call_args.kwargs["council_capture"].http_bodies == 7
    with patch("wairu.cli.commands.daemon._start_daemon") as start:
        result = CliRunner().invoke(app, [
            "daemon", "start", "--workflow-schedules", "--model-trace-dir", str(tmp_path),
            "--trace-model-http-bodies", "9",
        ])
        assert result.exit_code == 0, (result.output, result.exception)
    assert start.call_args.kwargs["model_capture"] == WorkflowModelCapture(tmp_path, http_bodies=9)


@pytest.mark.parametrize("command", [
    ["workflow", "run", "missing"], ["workflow", "schedule", "worker", "--once"],
    ["daemon", "start", "--workflow-schedules"],
])
@pytest.mark.parametrize("kind", ["council", "model"])
def test_workflow_body_retention_requires_its_trace_directory(command, kind, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    result = CliRunner().invoke(app, [*command, "--worker-trace-dir", str(tmp_path), f"--trace-{kind}-http-bodies", "5"])
    assert result.exit_code == 2 and f"requires --{kind}-trace-dir" in Text.from_ansi(result.output).plain
