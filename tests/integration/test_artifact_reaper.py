"""Exercise automatic retained-byte expiry with a dead owner and a live lease."""

import json
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.journal import SessionJournal
from wairu.sessions.retention_reaper import ensure_reaper
from wairu.sessions.tool_artifacts import _private_directory, artifact_directory
from wairu.sessions.trace_bodies import _lease

_PUBLISHER = """
import json
import sys
import tempfile
import time
from pathlib import Path

from wairu.sessions import produced_artifacts as produced
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.tool_artifacts import WorkspaceOutputQuota, artifact_directory

state, idle, active = sys.argv[1:]
journal = SessionJournal(Path(state))
produced.RETENTION_SECONDS = 6
catalog, (record,) = produced.publish_artifact_batch(
    journal, idle, 'fixture', kind='media',
    outputs=(produced.ProducedArtifact('Expiring media', 'application/octet-stream', b'expired payload'),),
)
produced.RETENTION_SECONDS = 16
late_catalog, (late_record,) = produced.publish_artifact_batch(
    journal, idle, 'fixture', kind='media',
    outputs=(produced.ProducedArtifact('Post-exit media', 'application/octet-stream', b'pending expiry'),),
)
writer = JournalWriter(journal, active, 'fixture', 'coding')
journal.append(stream=writer.id, workspace=active, parent='fixture', category='coding', expected_tail=0,
               command='open', kind='turn.opened', body={})
directory = artifact_directory(journal.path, writer.id)
with writer.claim():
    quota = WorkspaceOutputQuota(journal, active)
    assert quota.reserve(directory) > 0
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.part') as stage:
        stage.write(b'active writer bytes')
        stage.flush()
        print(json.dumps({'catalog': catalog, 'record': record, 'stage': stage.name, 'active': writer.id,
                          'late_catalog': late_catalog, 'late_record': late_record}), flush=True)
        while True:
            time.sleep(1)
"""


def _wait_for(check, timeout=25):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "Timed out waiting for committed artifact cleanup"
        time.sleep(0.05)


@pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"),
    reason="requires Linux process descriptors",
)
def test_fixture_cleanup_releases_only_its_retention_worker(tmp_path):
    from tests.fixtures.retention_cleanup import stop_fixture_reapers
    from wairu.sessions.produced_artifacts import ProducedArtifact, publish_artifact_batch

    def publish(scope):
        workspace = str(scope / "workspace")
        journal = SessionJournal(scope / "journal")
        catalog, (entry,) = publish_artifact_batch(
            journal, workspace, "fixture", kind="media",
            outputs=(ProducedArtifact("Fixture", "application/octet-stream", b"saved bytes"),),
        )
        return artifact_directory(journal.path, catalog) / f'{entry["artifact_id"]}.bin'

    owned = publish(tmp_path / "owned")
    sibling = publish(tmp_path / "sibling")
    unrelated = tmp_path / "owned" / "tool-output"
    unrelated.mkdir()
    (unrelated / "reaper.lease").symlink_to("reaper.lease")
    with pytest.raises(BlockingIOError), _lease(owned.parent.parent / "reaper.lease"):
        pass

    stop_fixture_reapers(tmp_path / "owned")

    with _lease(owned.parent.parent / "reaper.lease"):
        assert owned.read_bytes() == b"saved bytes"
    with pytest.raises(BlockingIOError), _lease(sibling.parent.parent / "reaper.lease"):
        pass
    assert sibling.read_bytes() == b"saved bytes"


@pytest.mark.skipif(os.name != "posix", reason="requires private POSIX leases")
def test_expired_artifacts_are_reclaimed_across_idle_workspaces(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    idle, active = (str(tmp_path / name) for name in ("idle-workspace", "active-workspace"))
    invalid_id = uuid4().hex
    journal.append(stream=invalid_id, workspace=str(tmp_path / "damaged-workspace"), parent="fixture",
                   category="media", expected_tail=0,
                   command="open", kind="media.opened", body={})
    invalid = artifact_directory(journal.path, invalid_id)
    root = invalid.parent
    _private_directory(root, create=True)
    _private_directory(invalid, create=True)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside the journal")
    invalid_file = invalid / f"{uuid4().hex}.bin"
    invalid_file.symlink_to(outside)

    with subprocess.Popen(
        [sys.executable, "-B", "-c", _PUBLISHER, str(journal.path.parent), idle, active],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    ) as publisher:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(publisher.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=10), "Artifact publisher did not start"
            line = publisher.stdout.readline()
            assert line, publisher.stderr.read().decode(errors="replace")
            info = json.loads(line)
            catalog, record = info["catalog"], info["record"]
            late_catalog, late_record = info["late_catalog"], info["late_record"]
            output = artifact_directory(journal.path, catalog) / f"{record['artifact_id']}.bin"
            late_output = artifact_directory(journal.path, late_catalog) / f"{late_record['artifact_id']}.bin"
            stage = Path(info["stage"])
            assert output.read_bytes() == b"expired payload"
            receipts = journal.events(idle, "media", catalog)
            late_receipts = journal.events(idle, "media", late_catalog)
            with monkeypatch.context() as fault:
                def spawn_again(*_args, **_kwargs):
                    pytest.fail("A live worker already owns the output reaper lease")

                fault.setattr(subprocess, "Popen", spawn_again)
                ensure_reaper(root, "output")
            _wait_for(lambda: not output.exists())
            assert time.time() >= record["expires_at"]
            assert publisher.poll() is None
            assert stage.read_bytes() == b"active writer bytes"
            assert late_output.read_bytes() == b"pending expiry"
            assert time.time() < late_record["expires_at"]
        finally:
            publisher.kill()
            publisher.wait(timeout=5)

    _wait_for(lambda: not stage.parent.exists())
    _wait_for(lambda: not late_output.exists())
    assert time.time() >= late_record["expires_at"]
    assert invalid_file.is_symlink() and outside.read_bytes() == b"outside the journal"
    assert journal.events(idle, "media", catalog) == receipts
    assert journal.events(idle, "media", late_catalog) == late_receipts
    assert journal.events(active, "coding", info["active"])[0]["kind"] == "turn.opened"
    host = HostService(journal, idle, read_only=True)
    scope = {"kind": "media", "stream_id": catalog}
    assert host.call("artifact.list", scope)["artifacts"][0]["state"] == "expired"
    with pytest.raises(HostError) as expired:
        host.call("artifact.open", {**scope, "artifact_id": record["artifact_id"]})
    assert expired.value.error["code"] == "artifact_expired"

    def reaper_finished():
        try:
            with _lease(root / "reaper.lease"):
                return True
        except BlockingIOError:
            return False

    _wait_for(reaper_finished)
    with journal.transaction() as db:
        assert not db.execute("SELECT 1 FROM tool_output_allocations WHERE turn=?", (info["active"],)).fetchone()
