"""Keep retained outputs private on Windows filesystems with persistent ACLs."""

import ctypes
from contextlib import contextmanager
from ctypes import wintypes
from functools import lru_cache
from uuid import uuid4

from wairu.plugins.windows_paths import (
    GENERIC_READ,
    GENERIC_WRITE,
    SHARE_READ,
    SHARE_WRITE,
    handle_stream,
    kernel_file_api,
    open_path_handle,
)

_READ_CONTROL = 0x20000
_DELETE = 0x10000
_FILE_DISPOSITION_INFO = 4
_SE_FILE_OBJECT = 1
_OWNER_AND_DACL = 5
_TOKEN_QUERY = 8
_TOKEN_USER = 1
_INSUFFICIENT_BUFFER = 122
_WINDOWS_EPOCH_SECONDS = 11_644_473_600


class _SecurityAttributes(ctypes.Structure):
    _fields_ = (("length", wintypes.DWORD), ("descriptor", ctypes.c_void_p), ("inherit", wintypes.BOOL))


class _AclHeader(ctypes.Structure):
    _fields_ = (
        ("revision", wintypes.BYTE), ("reserved", wintypes.BYTE), ("size", wintypes.WORD),
        ("count", wintypes.WORD), ("reserved2", wintypes.WORD),
    )


class _AllowedAce(ctypes.Structure):
    _fields_ = (
        ("kind", wintypes.BYTE), ("flags", wintypes.BYTE), ("size", wintypes.WORD),
        ("mask", wintypes.DWORD), ("sid_start", wintypes.DWORD),
    )


class _SharedOutput(OSError):
    """An owned artifact or directory has an access list that is too broad."""


@lru_cache(maxsize=1)
def _api():
    kernel = kernel_file_api()
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    handle, dword, boolean, string = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR
    ptr = ctypes.c_void_p
    out = ctypes.POINTER(ptr)
    out_dword = ctypes.POINTER(dword)
    for library, name, result, args in (
        (kernel, "GetCurrentProcess", handle, ()),
        (kernel, "LocalFree", ptr, (ptr,)),
        (kernel, "CreateDirectoryW", boolean, (string, ptr)),
        (kernel, "SetFileInformationByHandle", boolean, (handle, ctypes.c_int, ptr, dword)),
        (kernel, "SetFileTime", boolean, (handle, ptr, ptr, ptr)),
        (security, "OpenProcessToken", boolean, (handle, dword, out)),
        (security, "GetTokenInformation", boolean, (handle, ctypes.c_int, ptr, dword, out_dword)),
        (security, "ConvertSidToStringSidW", boolean, (ptr, out)),
        (security, "ConvertStringSecurityDescriptorToSecurityDescriptorW", boolean, (string, dword, out, out_dword)),
        (security, "GetSecurityInfo", dword, (handle, ctypes.c_int, dword, out, out, out, out, out)),
        (security, "GetAce", boolean, (ptr, dword, out)),
        (security, "EqualSid", boolean, (ptr, ptr)),
    ):
        function = getattr(library, name)
        function.restype, function.argtypes = result, args
    return kernel, security


def _check(ok):
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


@lru_cache(maxsize=1)
def _user():
    # TOKEN_USER begins with a SID pointer into the returned token buffer.
    kernel, security = _api()
    token, size = wintypes.HANDLE(), wintypes.DWORD()
    _check(security.OpenProcessToken(kernel.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)))
    try:
        security.GetTokenInformation(token, _TOKEN_USER, None, 0, ctypes.byref(size))
        error = ctypes.get_last_error()
        if error != _INSUFFICIENT_BUFFER:
            raise ctypes.WinError(error)
        identity = ctypes.create_string_buffer(size.value)
        _check(security.GetTokenInformation(token, _TOKEN_USER, identity, size, ctypes.byref(size)))
    finally:
        kernel.CloseHandle(token)
    return identity


def _user_sid():
    return ctypes.c_void_p.from_buffer(_user())


def _sid_string(principal):
    kernel, security = _api()
    sid = ctypes.c_void_p()
    _check(security.ConvertSidToStringSidW(principal, ctypes.byref(sid)))
    try:
        return ctypes.wstring_at(sid)
    finally:
        kernel.LocalFree(sid)


@contextmanager
def _private_attributes(*, directory=False):
    kernel, security = _api()
    descriptor = ctypes.c_void_p()
    principal = _sid_string(_user_sid())
    inherit = "OICI" if directory else ""
    sddl = f"O:{principal}D:P(A;{inherit};FA;;;{principal})"
    _check(security.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(descriptor), None))
    try:
        yield _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), descriptor, False)
    finally:
        kernel.LocalFree(descriptor)


def _verify(handle):
    kernel, security = _api()
    owner, acl, descriptor = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    result = security.GetSecurityInfo(
        handle, _SE_FILE_OBJECT, _OWNER_AND_DACL, ctypes.byref(owner), None, ctypes.byref(acl), None,
        ctypes.byref(descriptor),
    )
    if result:
        raise ctypes.WinError(result)
    try:
        if not owner or not security.EqualSid(owner, _user_sid()):
            raise OSError("Tool output must be owned by the current Windows user")
        if not acl:
            raise _SharedOutput("Tool output has no private access list")
        for index in range(_AclHeader.from_address(acl.value).count):
            entry = ctypes.c_void_p()
            _check(security.GetAce(acl, index, ctypes.byref(entry)))
            ace = _AllowedAce.from_address(entry.value)
            if ace.kind != 0 or ace.size < ctypes.sizeof(_AllowedAce):
                raise _SharedOutput("Unexpected tool output access control entry")
            principal = entry.value + _AllowedAce.sid_start.offset
            if not security.EqualSid(principal, _user_sid()) and _sid_string(principal) != "S-1-5-18":
                raise _SharedOutput("Tool output permissions must be restricted to the current Windows user and SYSTEM")
    finally:
        kernel.LocalFree(descriptor)


def _open_handle(path, access, *, directory=False, create=None, replace_empty=False):
    kernel, _ = _api()
    handle = open_path_handle(path, access, share=SHARE_READ | SHARE_WRITE, directory=directory, create=create)
    try:
        _verify(handle)
    except _SharedOutput:
        try:
            if not replace_empty:
                raise
            # The kernel refuses to mark a populated directory for deletion.
            # The opened handle already proved current ownership and type.
            delete = ctypes.c_ubyte(1)
            _check(kernel.SetFileInformationByHandle(handle, _FILE_DISPOSITION_INFO, ctypes.byref(delete), 1))
            return None
        finally:
            kernel.CloseHandle(handle)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    return handle


def _create_directory(path):
    kernel, _ = _api()
    with _private_attributes(directory=True) as attributes:
        try:
            _check(kernel.CreateDirectoryW(str(path), ctypes.byref(attributes)))
        except FileExistsError:
            pass


@contextmanager
def private_directory(path, *, create=False):
    if create:
        _create_directory(path)
    try:
        handle = _open_handle(path, _READ_CONTROL, directory=True)
    except _SharedOutput:
        if not create:
            raise
        handle = _open_handle(path, _READ_CONTROL | _DELETE, directory=True, replace_empty=True)
        if handle is None:
            _create_directory(path)
            handle = _open_handle(path, _READ_CONTROL, directory=True)
    try:
        yield
    finally:
        _api()[0].CloseHandle(handle)


def stage_output(directory):
    path = directory / f"{uuid4().hex}.part"
    with private_directory(directory.parent), private_directory(directory), _private_attributes() as attributes:
        handle = _open_handle(path, GENERIC_READ | GENERIC_WRITE, create=attributes)
        return handle_stream(handle, writable=True), path


@contextmanager
def open_output(directory, path, *, writable=False):
    with private_directory(directory.parent), private_directory(directory):
        handle = _open_handle(path, GENERIC_READ | (GENERIC_WRITE if writable else 0))
        with handle_stream(handle, writable=writable) as stream:
            yield stream


def stamp_output(fd, timestamp):
    import msvcrt

    ticks = (timestamp + _WINDOWS_EPOCH_SECONDS) * 10_000_000
    time = wintypes.FILETIME(ticks & 0xFFFFFFFF, ticks >> 32)
    _check(_api()[0].SetFileTime(msvcrt.get_osfhandle(fd), None, ctypes.byref(time), ctypes.byref(time)))
