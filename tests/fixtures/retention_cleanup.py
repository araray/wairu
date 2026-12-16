"""Stop private retention workers after their temporary test case ends."""

import os
import select
import signal
import sys
from pathlib import Path


def stop_fixture_reapers(tmp_path: Path) -> None:
    if sys.platform != "linux" or not (
        hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal")
    ):
        return

    fixture = tmp_path.absolute()
    if fixture.is_symlink() or fixture.resolve() != fixture:
        return
    stores = {
        lease.parent for lease in fixture.rglob("reaper.lease")
        if lease.parent.name in {"tool-output", "trace-http-bodies"}
        and not lease.is_symlink() and lease.resolve() == lease
    }
    if not stores:
        return

    from wairu.sessions.retention_reaper import _LAUNCHER

    invocation = [b"-I", b"-B", b"-c", _LAUNCHER.encode()]
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            args = (process / "cmdline").read_bytes().split(b"\0")[:-1]
            if len(args) != 11 or args[1:5] != invocation:
                continue
            store = Path(os.fsdecode(args[7]))
            if store not in stores:
                continue
            _stop_owned_reaper(process, args, store)
        except OSError:
            # The worker may finish or lose its proc entry during inspection.
            continue


def _stop_owned_reaper(process: Path, args: list[bytes], store: Path) -> None:
    # Pin the process before checking its identity a second time. The only
    # eligible process still holds this fixture's original store and lease.
    pidfd = os.pidfd_open(int(process.name))
    try:
        if (process / "cmdline").read_bytes().split(b"\0")[:-1] != args:
            return
        store_fd, lease_fd = args[8:10]
        handles = process / "fd"
        if not (
            os.path.samestat((handles / os.fsdecode(store_fd)).stat(), store.stat())
            and os.path.samestat((handles / os.fsdecode(lease_fd)).stat(), (store / "reaper.lease").stat())
        ):
            return
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        exited = select.poll()
        exited.register(pidfd, select.POLLIN)
        exited.poll(1000)
    finally:
        os.close(pidfd)
