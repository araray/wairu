"""Own a Windows command tree before the first command instruction runs."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path
from uuid import uuid4

_ASSIGN_PROCESS = 0x0001
_KILL_ON_JOB_CLOSE = 0x2000
_BASIC_ACCOUNTING = 1
_EXTENDED_LIMIT = 9
_ALREADY_EXISTS = 183


def windows_shell_executable() -> str:
    shell = os.environ.get("COMSPEC") or os.path.join(os.environ.get("SystemRoot", ""), "System32", "cmd.exe")
    if not os.path.isabs(shell):
        raise OSError("Windows shell commands require an absolute COMSPEC or SystemRoot")
    return shell


class _BasicLimit(ctypes.Structure):
    _fields_ = (
        ("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
        ("flags", wintypes.DWORD), ("minimum_working_set", ctypes.c_size_t),
        ("maximum_working_set", ctypes.c_size_t), ("active_process_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t), ("priority_class", wintypes.DWORD), ("scheduling_class", wintypes.DWORD),
    )


class _ExtendedLimit(ctypes.Structure):
    _fields_ = (
        ("basic", _BasicLimit), ("io_counters", ctypes.c_ulonglong * 6),
        ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
    )


class _Accounting(ctypes.Structure):
    _fields_ = (
        ("user_time", ctypes.c_longlong), ("kernel_time", ctypes.c_longlong),
        ("period_user_time", ctypes.c_longlong), ("period_kernel_time", ctypes.c_longlong),
        ("page_faults", wintypes.DWORD), ("total_processes", wintypes.DWORD),
        ("active_processes", wintypes.DWORD), ("terminated_processes", wintypes.DWORD),
    )


def _kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, dword, boolean, string = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR
    pointer = ctypes.c_void_p
    for name, result, args in (
        ("CreateJobObjectW", handle, (pointer, string)),
        ("OpenJobObjectW", handle, (dword, boolean, string)),
        ("GetCurrentProcess", handle, ()),
        ("AssignProcessToJobObject", boolean, (handle, handle)),
        ("SetInformationJobObject", boolean, (handle, ctypes.c_int, pointer, dword)),
        ("QueryInformationJobObject", boolean, (handle, ctypes.c_int, pointer, dword, ctypes.POINTER(dword))),
        ("TerminateJobObject", boolean, (handle, wintypes.UINT)),
        ("CloseHandle", boolean, (handle,)),
    ):
        function = getattr(kernel, name)
        function.restype = result
        function.argtypes = args
    return kernel


class WindowsCommandJob:
    """The host owns the job handle. The launcher joins before spawning."""

    def __init__(self) -> None:
        self.kernel = _kernel()
        self.name = "Local\\Wairu.Command." + uuid4().hex
        self.handle = self.kernel.CreateJobObjectW(None, self.name)
        error = ctypes.get_last_error()
        if not self.handle:
            raise ctypes.WinError(error)
        try:
            if error == _ALREADY_EXISTS:
                raise ctypes.WinError(error)
            self._set_limits(_KILL_ON_JOB_CLOSE)
        except BaseException:
            self.close()
            raise

    def _set_limits(self, flags: int) -> None:
        limits = _ExtendedLimit()
        limits.basic.flags = flags
        if not self.kernel.SetInformationJobObject(self.handle, _EXTENDED_LIMIT, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())

    def wrap(self, command: str | list[str], *, shell_executable: str | None = None) -> list[str]:
        # The Windows venv redirector creates its own job. This stdlib-only
        # launcher runs on the base interpreter so only the host owns its job.
        python = getattr(sys, "_base_executable", None) or sys.executable
        launcher = [python, "-I", "-S", "-B", str(Path(__file__).resolve()), self.name]
        if isinstance(command, str):
            return [*launcher, "shell", shell_executable or windows_shell_executable(), command]
        return [*launcher, "exec", *command]

    def release_completed(self) -> bool:
        """Recognize a started command and keep deliberate background launches on normal exit."""
        accounting = _Accounting()
        if not self.kernel.QueryInformationJobObject(
            self.handle, _BASIC_ACCOUNTING, ctypes.byref(accounting), ctypes.sizeof(accounting), None,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if accounting.total_processes < 2:
            return False
        self._set_limits(0)
        return True

    def terminate(self) -> None:
        if not self.kernel.TerminateJobObject(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        self.kernel.CloseHandle(self.handle)


def _launch() -> int:
    name, mode, *argv = sys.argv[1:]
    kernel = _kernel()
    handle = kernel.OpenJobObjectW(_ASSIGN_PROCESS, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        # Leaving the host as the sole owner also covers host loss during launch.
        kernel.CloseHandle(handle)
    options = {"stdin": sys.stdin, "stdout": sys.stdout, "stderr": sys.stderr}
    if mode == "shell":
        shell, command = argv
        return subprocess.call(command, executable=shell, shell=True, **options)
    return subprocess.call(argv, **options)


if __name__ == "__main__":
    try:
        code = _launch()
    except OSError as error:
        print(f"Windows command launch failed: {error}", file=sys.stderr, flush=True)
        code = 1
    # Windows exit codes are DWORDs. Python's exit API takes a signed int.
    os._exit(ctypes.c_int32(code).value)
