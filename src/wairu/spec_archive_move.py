"""Publish an OpenSpec directory without replacing an existing destination."""

import ctypes
import os
import stat
import sys

from wairu.plugins.workspace import open_canonical_directory
from wairu.specflow import SpecError


def directory_identity(path, handle=None):
    info = os.fstat(handle) if handle is not None else path.stat(follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode):
        raise SpecError("archive_path_changed", f"Expected an ordinary directory at {path}.")
    return [info.st_dev, info.st_ino]


def _rename_exclusive(source, destination, source_fd, destination_fd):
    if os.name == "nt":
        os.rename(source, destination)
        return
    system = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = getattr(system, "renameatx_np", None)
        flag = 0x00000004  # RENAME_EXCL
    else:
        rename = getattr(system, "renameat2", None)
        flag = 1  # RENAME_NOREPLACE
    if rename is None or source_fd is None or destination_fd is None:
        raise SpecError("archive_move_unavailable", "This system has no exclusive directory rename.")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(source_fd, os.fsencode(source.name), destination_fd, os.fsencode(destination.name), flag):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(source), None, str(destination))


def move_directory(source, destination, expected_identity, recheck):
    with (open_canonical_directory(source.parent) as source_fd,
          open_canonical_directory(destination.parent, create=True) as destination_fd):
        recheck()
        for path, handle in ((source.parent, source_fd), (destination.parent, destination_fd)):
            if handle is not None and directory_identity(path, handle) != directory_identity(path):
                raise SpecError("archive_path_changed", f"The archive parent changed at {path}.")
        info = (os.stat(source.name, dir_fd=source_fd, follow_symlinks=False) if source_fd is not None
                else source.stat(follow_symlinks=False))
        if not stat.S_ISDIR(info.st_mode) or [info.st_dev, info.st_ino] != expected_identity:
            raise SpecError("archive_path_changed", "The approved change directory was replaced.")
        try:
            _rename_exclusive(source, destination, source_fd, destination_fd)
        except FileExistsError as exc:
            raise SpecError("archive_exists", f"{destination} already exists.") from exc
