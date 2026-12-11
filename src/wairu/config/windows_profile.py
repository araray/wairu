"""Windows locking and access control for an atomic profile update."""

import ctypes
import os
from contextlib import contextmanager
from ctypes import wintypes
from hashlib import sha256

_WAIT_OBJECT_0 = 0
_WAIT_ABANDONED = 0x80
_INFINITE = 0xFFFFFFFF
_ERROR_INSUFFICIENT_BUFFER = 122
_DACL_SECURITY_INFORMATION = 0x4
_SE_DACL_PROTECTED = 0x1000
_PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000


@contextmanager
def lock_profile_directory(directory):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    create.restype = wintypes.HANDLE
    wait = kernel.WaitForSingleObject
    wait.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    wait.restype = wintypes.DWORD
    release = kernel.ReleaseMutex
    release.argtypes = (wintypes.HANDLE,)
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)

    digest = sha256(os.fsencode(os.path.normcase(directory))).hexdigest()
    handle = create(None, False, f"Global\\Wairu.Profile.{digest}")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # A failed writer leaves the old profile or a complete replacement on disk.
        if wait(handle, _INFINITE) not in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            release(handle)
    finally:
        close(handle)


def copy_profile_access(source, staged):
    """Preserve the existing file's DACL before writing profile data."""
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    file_security = security.GetFileSecurityW
    file_security.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    )
    file_security.restype = wintypes.BOOL
    descriptor_control = security.GetSecurityDescriptorControl
    descriptor_control.argtypes = (
        ctypes.c_void_p, ctypes.POINTER(wintypes.WORD), ctypes.POINTER(wintypes.DWORD),
    )
    descriptor_control.restype = wintypes.BOOL
    # This call installs the descriptor instead of merging new inherited ACEs.
    set_security = security.SetFileSecurityW
    set_security.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p)
    set_security.restype = wintypes.BOOL

    size = wintypes.DWORD()
    information = _DACL_SECURITY_INFORMATION
    file_security(str(source), information, None, 0, ctypes.byref(size))
    error = ctypes.get_last_error()
    if error != _ERROR_INSUFFICIENT_BUFFER:
        raise ctypes.WinError(error)
    descriptor = ctypes.create_string_buffer(size.value)
    if not file_security(str(source), information, descriptor, size.value, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    control, revision = wintypes.WORD(), wintypes.DWORD()
    if not descriptor_control(descriptor, ctypes.byref(control), ctypes.byref(revision)):
        raise ctypes.WinError(ctypes.get_last_error())
    if control.value & _SE_DACL_PROTECTED:
        information |= _PROTECTED_DACL_SECURITY_INFORMATION
    if not set_security(str(staged), information, descriptor):
        raise ctypes.WinError(ctypes.get_last_error())
