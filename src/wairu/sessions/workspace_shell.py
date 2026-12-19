"""The opt-in Linux filesystem and network boundary for built-in shell calls."""

from __future__ import annotations

import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

from wairu.sessions.journal import contract_digest
from wairu.sessions.local_process import shell_command_argv

BWRAP = Path("/usr/bin/bwrap")
PROFILE = "linux-workspace-v1"
_SYSTEM_ROOTS = tuple(map(Path, ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/dev", "/proc", "/run", "/sys")))
_HOME = Path("/tmp/.wairu-home")


class WorkspaceShellError(ValueError):
    """The requested isolation cannot be constructed."""


def _overlap(left: Path, right: Path) -> bool:
    return left.is_relative_to(right) or right.is_relative_to(left)


def _mount_path(path: Path) -> None:
    if path == Path("/tmp") or any(_overlap(path, root) for root in (*_SYSTEM_ROOTS, _HOME)):
        raise WorkspaceShellError("Workspace shell mounts must be separate from the system runtime and private home")


def _require_launcher() -> None:
    if sys.platform != "linux" or os.geteuid() == 0:
        raise WorkspaceShellError("Workspace shell isolation requires unprivileged Linux with Bubblewrap")
    try:
        launcher = BWRAP.resolve(strict=True)
        for part in (launcher, *launcher.parents):
            info = part.stat()
            if info.st_uid != 0 or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise WorkspaceShellError("Workspace shell isolation requires a root-owned Bubblewrap launcher")
        if not launcher.is_file() or not os.access(launcher, os.X_OK):
            raise WorkspaceShellError("Workspace shell isolation requires an executable Bubblewrap launcher")
    except OSError as exc:
        raise WorkspaceShellError("Workspace shell isolation requires Bubblewrap at /usr/bin/bwrap") from exc


@dataclass(frozen=True)
class WorkspaceShell:
    read_only: tuple[str, ...]

    @classmethod
    def from_config(cls, config: dict) -> WorkspaceShell | None:
        isolation = config.get("isolation", "host")
        if isolation not in ("host", "workspace"):
            raise WorkspaceShellError("[wairu.plugins.shell] isolation must be host or workspace")
        mounts = config.get("runtime_read_only", [])
        if not isinstance(mounts, list) or any(
            not isinstance(path, str) or "\0" in path or not Path(path).is_absolute() for path in mounts
        ):
            raise WorkspaceShellError("[wairu.plugins.shell] runtime_read_only must list absolute paths")
        if isolation == "host":
            if mounts:
                raise WorkspaceShellError("runtime_read_only requires workspace shell isolation")
            return None
        return cls(tuple(mounts))

    def _prefix(self, workspace: Path, cwd: Path | None = None) -> list[str]:
        _require_launcher()
        workspace = workspace.resolve(strict=True)
        _mount_path(workspace)
        cwd = workspace if cwd is None else cwd.resolve(strict=True)
        if not cwd.is_relative_to(workspace):
            raise WorkspaceShellError("Choose a working directory inside the isolated workspace")
        args = [
            str(BWRAP), "--unshare-all", "--unshare-user", "--disable-userns", "--assert-userns-disabled",
            "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
            "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin", "--setenv", "LC_ALL", "C.UTF-8",
            "--setenv", "HOME", str(_HOME), "--setenv", "TMPDIR", "/tmp",
            "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--dir", str(_HOME),
        ]
        for name in ("/bin", "/sbin", "/lib", "/lib64", "/etc/alternatives", "/etc/ld.so.cache"):
            system = Path(name)
            if system.is_symlink():
                args.extend(("--symlink", os.readlink(system), name))
            elif system.exists():
                args.extend(("--ro-bind", name, name))
        seen = set()
        for value in self.read_only:
            alias = Path(os.path.normpath(value))
            try:
                source = Path(value).resolve(strict=True)
                mode = source.stat().st_mode
            except (OSError, RuntimeError) as exc:
                raise WorkspaceShellError("A configured read-only shell runtime is unavailable") from exc
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise WorkspaceShellError("Read-only shell runtimes require a file or directory")
            for target in dict.fromkeys((source, alias)):
                _mount_path(target)
                if _overlap(target, workspace):
                    raise WorkspaceShellError("The workspace and read-only shell runtimes must be separate")
                if target not in seen:
                    args.extend(("--ro-bind", str(source), str(target)))
                    seen.add(target)
        args.extend(("--bind", str(workspace), str(workspace), "--chdir", str(cwd), "--remount-ro", "/", "--"))
        return args

    def argv(self, command: str, workspace: Path, *, pipefail: bool) -> list[str]:
        return [*self._prefix(workspace), *shell_command_argv(command, pipefail=pipefail)]

    def process_argv(self, argv: list[str], workspace: Path, cwd: Path) -> list[str]:
        return [*self._prefix(workspace, cwd), *argv]

    def pin(self, workspace: Path) -> str:
        return contract_digest({"profile": PROFILE, "argv": self._prefix(workspace)})


def recorded_shell_matches(argv: list, command_argv: list) -> bool:
    """A locally recorded wrapped invocation still names the exact approved shell command."""
    if argv == command_argv:
        return True
    if not isinstance(argv, list):
        return False
    offset = len(argv) - len(command_argv)
    return (offset > 1 and argv[0] == str(BWRAP) and argv[offset - 1] == "--" and argv[offset:] == command_argv)
