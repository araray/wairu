"""No-follow Windows file opens for canonical workspace and output paths."""

import ctypes
import os
import stat
import time
from contextlib import ExitStack, contextmanager
from ctypes import wintypes
from functools import lru_cache
from pathlib import Path

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
SHARE_READ = 1
SHARE_WRITE = 2
SHARE_DELETE = 4
_READ_DIRECTORY = 0x0081  # FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES
_CREATE_NEW = 1
_OPEN_EXISTING = 3
_BACKUP_SEMANTICS = 0x02000000
_OPEN_REPARSE_POINT = 0x00200000
_FILE_ATTRIBUTE_TAG_INFO = 9
_FILE_TYPE_DISK = 1
_REPLACE_EXISTING = 0x1
_MOVE_WRITE_THROUGH = 0x8
# Some filesystems report access denied when a reader pins the target name.
_RETRYABLE_REPLACE_ERRORS = frozenset({5, 32, 33})
_INVALID_HANDLE = ctypes.c_void_p(-1).value


@lru_cache(maxsize=1)
def kernel_file_api():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, dword, boolean, pointer = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, ctypes.c_void_p
    for name, result, args in (
        ("CreateFileW", handle, (wintypes.LPCWSTR, dword, dword, pointer, dword, dword, handle)),
        ("CloseHandle", boolean, (handle,)),
        ("GetFileInformationByHandleEx", boolean, (handle, ctypes.c_int, pointer, dword)),
        ("GetFileType", dword, (handle,)),
        ("MoveFileExW", boolean, (wintypes.LPCWSTR, wintypes.LPCWSTR, dword)),
    ):
        function = getattr(kernel, name)
        function.restype, function.argtypes = result, args
    return kernel


def open_path_handle(path, access, *, share, directory=False, create=None):
    kernel = kernel_file_api()
    flags = _OPEN_REPARSE_POINT | (_BACKUP_SEMANTICS if directory else 0)
    handle = kernel.CreateFileW(
        str(path), access, share, ctypes.byref(create) if create is not None else None,
        _CREATE_NEW if create is not None else _OPEN_EXISTING, flags, None,
    )
    if handle == _INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attributes = (wintypes.DWORD * 2)()
        if not kernel.GetFileInformationByHandleEx(handle, _FILE_ATTRIBUTE_TAG_INFO, attributes, ctypes.sizeof(attributes)):
            raise ctypes.WinError(ctypes.get_last_error())
        if (kernel.GetFileType(handle) != _FILE_TYPE_DISK
                or bool(attributes[0] & stat.FILE_ATTRIBUTE_DIRECTORY) != directory
                or attributes[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise OSError("Expected a regular file or directory without reparse points")
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    return handle


def handle_stream(handle, *, writable=False):
    """Transfer an open handle to a binary Python stream."""
    import msvcrt

    try:
        fd = msvcrt.open_osfhandle(handle, os.O_BINARY | (os.O_RDWR if writable else os.O_RDONLY))
    except BaseException:
        kernel_file_api().CloseHandle(handle)
        raise
    try:
        return os.fdopen(fd, "w+b" if writable else "rb")
    except BaseException:
        os.close(fd)
        raise


def replace_windows_file(source, destination, *, wait_seconds=0):
    """Publish a staged file on the destination volume with write-through."""
    kernel = kernel_file_api()
    source, destination = str(source), str(destination)
    deadline = time.monotonic() + wait_seconds
    while not kernel.MoveFileExW(source, destination, _REPLACE_EXISTING | _MOVE_WRITE_THROUGH):
        error = ctypes.get_last_error()
        remaining = deadline - time.monotonic()
        if remaining <= 0 or error not in _RETRYABLE_REPLACE_ERRORS:
            raise ctypes.WinError(error)
        time.sleep(min(remaining, 0.05))


@contextmanager
def open_canonical_windows_file(path):
    components = path.parts[1:]
    # Win32 can trim trailing periods and spaces when resolving a component.
    if not path.is_absolute() or not components or any(
        part.endswith((".", " ")) or ":" in part or "\0" in part for part in components
    ):
        raise OSError("Expected a canonical local file path")
    kernel = kernel_file_api()
    with ExitStack() as pinned:
        parent = Path(path.anchor)
        # Windows resolves the drive or share. Pin every directory below that
        # root until the read finishes, opening each without following links.
        for component in components[:-1]:
            parent = parent / component
            handle = open_path_handle(parent, _READ_DIRECTORY, share=SHARE_READ, directory=True)
            pinned.callback(kernel.CloseHandle, handle)
        handle = open_path_handle(parent / components[-1], GENERIC_READ, share=SHARE_READ)
        with handle_stream(handle) as stream:
            yield stream
