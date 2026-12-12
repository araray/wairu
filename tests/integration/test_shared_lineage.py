"""Read-only stable worker lineage through the shared companion socket and AVUI."""

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.integration.test_companion_socket import local_host, ready_socket
from tests.unit import test_swarm_lineage

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")

COMMAND = (sys.executable, "-c", "from wairu.cli.main import main; main()")
lineage = test_swarm_lineage.lineage


@contextmanager
def companion_host(tmp_path, *flags):
    """Seed a separate owner HOME journal from the lineage fixture and start the host."""
    owner_home = tmp_path / "owner-home"
    journal = owner_home / ".local/share/wairu/journal"
    journal.mkdir(parents=True)
    shutil.copytree(tmp_path / "journal", journal, dirs_exist_ok=True)
    reader_home = tmp_path / "reader-home"
    reader_home.mkdir()
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(Path(tmp_path), owner_home, endpoint, *flags) as process:
            yield process, endpoint, reader_home


async def test_read_only_socket_reports_metadata_only_lineage(tmp_path, lineage):
    journal, workspace, stable, source, successor = lineage
    with companion_host(tmp_path, "--read-only") as (process, endpoint, reader_home):
        async with ready_socket(process, endpoint, Path(workspace)) as client:
            report = await client.read_swarm_lineage(stable)
            assert report["schema"] == "wairu.swarm.lineage.v1"
            assert report["worker_id"] == stable and report["captures"] == []
            assert [position["member"] for position in report["positions"]] == [2, 1]
            assert report["head"] == f"{successor.batch}/1"
            assert report["positions"][0]["batch_id"] == source.batch
            link = report["positions"][1]["continued_from"]
            assert link["batch_id"] == source.batch and link["member"] == 2
            assert link["result_sequence"] < link["through_seq"]
            assert "private" not in json.dumps(report)

            from wairu.host.client import HostConnectionError, attach_host
            from wairu.host.protocol import HostError

            with pytest.raises(ValueError, match="swarm member ID"):
                await client.read_swarm_lineage(stable.upper())
            with pytest.raises(HostError):
                await client.read_swarm_lineage(f"{successor.batch}/1")
            with pytest.raises(HostError, match="Unknown swarm in this workspace|Unknown stream in this workspace"):
                await client.call("swarm.lineage", worker_id=f"{'f' * 32}/1")
            with pytest.raises(HostError, match="snapshot_gone|Open a new"):
                await client.call("swarm.lineage.page", snapshot_id="f" * 32, offset=0)
            with pytest.raises(HostConnectionError, match="different workspace"):
                async with attach_host(endpoint, workspace=tmp_path / "elsewhere"):
                    pass

            def drive():
                env = {**os.environ, "HOME": str(reader_home), "TERM": "xterm-256color"}
                remote = subprocess.run(
                    [*COMMAND, "swarm", "lineage", stable, "--socket", str(endpoint), "--tree"],
                    cwd=workspace, env=env, capture_output=True, text=True, timeout=30,
                )
                assert remote.returncode == 0, remote.stderr
                assert "Swarm worker lineage" in remote.stdout
                assert source.batch in remote.stdout and successor.batch in remote.stdout
                assert "member 2" in remote.stdout and "member 1" in remote.stdout
                assert "Source result #" in remote.stdout and "private" not in remote.stdout
                combined = subprocess.run(
                    [*COMMAND, "swarm", "lineage", stable, "--socket", str(endpoint), "--capture", "x"],
                    cwd=workspace, env=env, capture_output=True, text=True, timeout=30,
                )
                assert combined.returncode != 0 and "local lineage" in (combined.stdout + combined.stderr)
                plain = subprocess.run(
                    [*COMMAND, "swarm", "lineage", stable, "--socket", str(endpoint)],
                    cwd=workspace, env=env, capture_output=True, text=True, timeout=30,
                )
                assert plain.returncode == 0 and json.loads(plain.stdout) == report

            await asyncio.to_thread(drive)
    assert not (reader_home / ".local/share/wairu/journal").exists()


async def test_read_only_socket_avui_reopens_the_stable_worker_lineage(tmp_path, lineage, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    journal, workspace, stable, source, successor = lineage
    with companion_host(tmp_path, "--read-only") as (_, endpoint, reader_home):
        env = {**os.environ, "HOME": str(reader_home), "TERM": "xterm-256color"}
        launcher = str(Path(sys.executable).with_name("wairu"))
        log = tmp_path / "lineage-attach.log"
        cli = [launcher, "swarm", "attach", source.batch, "--socket", str(endpoint)]

        def drive():
            with Peer(cli, env, workspace, 35, log) as peer:
                peer.terminal(b"/lineage")
                peer.send(b"\t/lineage " + stable.encode() + b"\r")
                peer.terminal(b"Swarm worker lineage", b"Original assignment")
                peer.send(b"\x1b")
                peer.terminal(b"/timeline")
                peer.send(b"\x11")
                assert peer.process.wait(timeout=10) == 0

        await asyncio.to_thread(drive)
    assert not (reader_home / ".local/share/wairu/journal").exists()
