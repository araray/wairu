"""A private forwarding-only SSH endpoint for the opt-in Docker cases."""

import os
import shutil
import signal
import socket
import subprocess
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.integration.test_process_jobs import until


def _terminate(process):
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    process.wait(timeout=5)


@pytest.fixture
def ssh_endpoint():
    sshd = shutil.which("sshd")
    socat = shutil.which("socat")
    if not (sshd and socat and shutil.which("ssh-keygen")) or not Path("/run/sshd").is_dir():
        pytest.skip("Requires OpenSSH server with /run/sshd and socat for a private loopback Docker socket")
    wrapper = []
    if os.getuid() != 0:
        if not (unshare := shutil.which("unshare")):
            pytest.skip("Requires a Linux user namespace for the forwarding-only sshd fixture")
        wrapper = [unshare, "--user", "--map-auto", "--map-root-user", "--mount", "/bin/sh", "-c",
                   'mount --bind "$1" /run/sshd && shift && exec "$@"', "sshd-fixture"]
    user = "root"
    with TemporaryDirectory(prefix="wairu-sshd-", dir="/tmp") as folder, ExitStack() as stack:
        root = Path(folder)
        for kind in ("server", "client"):
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(root / kind)], check=True, timeout=10)
        with socket.socket() as address:
            address.bind(("127.0.0.1", 0))
            port = address.getsockname()[1]
        forwarded = root / "engine.sock"
        proxy = subprocess.Popen(
            [socat, f"UNIX-LISTEN:{forwarded},mode=0600,fork", "UNIX-CONNECT:/var/run/docker.sock"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        stack.callback(_terminate, proxy)
        until(forwarded.is_socket)
        config = root / "sshd.conf"
        config.write_text(
            f"ListenAddress 127.0.0.1\nPort {port}\nHostKey {root}/server\nPidFile {root}/sshd.pid\n"
            f"AuthorizedKeysFile {root}/client.pub\nUsePAM no\nStrictModes no\nAllowUsers {user}\n"
            "PubkeyAuthentication yes\nPermitRootLogin prohibit-password\nPasswordAuthentication no\nKbdInteractiveAuthentication no\n"
            "AllowStreamLocalForwarding local\nAllowTcpForwarding local\nMaxSessions 0\n"
        )
        if wrapper:
            privsep = root / "privsep"
            privsep.mkdir(mode=0o755)
            wrapper.append(str(privsep))
        log = stack.enter_context((root / "sshd.log").open("w+"))
        server = subprocess.Popen(
            [*wrapper, sshd, "-D", "-e", "-f", str(config)], stdout=subprocess.DEVNULL, stderr=log,
            start_new_session=True,
        )
        stack.callback(_terminate, server)
        until(lambda: (root / "sshd.pid").exists() or server.poll() is not None)
        if server.poll() is not None:
            log.seek(0)
            pytest.skip(f"Could not start private sshd fixture: {log.read(512).strip()}")
        known = root / "known_hosts"
        wrong = root / "other_hosts"
        for path, key in ((known, "server.pub"), (wrong, "client.pub")):
            path.write_text(f"[127.0.0.1]:{port} " + " ".join((root / key).read_text().split()[:2]) + "\n")
        yield {"host": "127.0.0.1", "port": port, "user": user, "known_hosts": str(known),
               "identity_file": str(root / "client"), "socket_path": str(forwarded)}, str(wrong)
