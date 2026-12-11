"""Machine-local, per-user provider keys in Windows Credential Manager."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from ctypes import wintypes
from functools import cached_property
from typing import TYPE_CHECKING

from wairu.credentials import CredentialError, _validate_key

if TYPE_CHECKING:
    from wairu.credentials import _Binding

_GENERIC = 1
_LOCAL_MACHINE = 2
_NOT_FOUND = 1168
_MAX_BLOB_BYTES = 2560
_UNAVAILABLE = (
    "Windows Credential Manager is unavailable for this logon. "
    "Use /auth session or export the provider's key."
)
_BLOB = ctypes.POINTER(ctypes.c_ubyte)


class _Credential(ctypes.Structure):
    _fields_ = (
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", _BLOB),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    )


_CREDENTIAL_POINTER = ctypes.POINTER(_Credential)


def _target(binding: _Binding) -> str:
    return f"Wairu:provider-api-key-v1:{binding.fingerprint}"


class WindowsCredentialKeyring:
    @cached_property
    def _api(self):
        try:
            api = ctypes.WinDLL("advapi32", use_last_error=True)
            api.CredGetSessionTypes.argtypes = (wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
            api.CredGetSessionTypes.restype = wintypes.BOOL
            api.CredReadW.argtypes = (
                wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_CREDENTIAL_POINTER),
            )
            api.CredReadW.restype = wintypes.BOOL
            api.CredWriteW.argtypes = (_CREDENTIAL_POINTER, wintypes.DWORD)
            api.CredWriteW.restype = wintypes.BOOL
            api.CredDeleteW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD)
            api.CredDeleteW.restype = wintypes.BOOL
            api.CredFree.argtypes = (ctypes.c_void_p,)
            api.CredFree.restype = None
            return api
        except (OSError, AttributeError):
            raise CredentialError(_UNAVAILABLE) from None

    def persistent_collection(self) -> str:
        maximum = (wintypes.DWORD * (_GENERIC + 1))()
        if not self._api.CredGetSessionTypes(len(maximum), maximum) or maximum[_GENERIC] < _LOCAL_MACHINE:
            raise CredentialError(_UNAVAILABLE)
        return "Windows Credential Manager"

    @contextmanager
    def _entry(self, binding: _Binding):
        api = self._api
        pointer = _CREDENTIAL_POINTER()
        if not api.CredReadW(_target(binding), _GENERIC, 0, ctypes.byref(pointer)):
            if ctypes.get_last_error() != _NOT_FOUND:
                raise CredentialError(_UNAVAILABLE)
            yield None
            return
        # CredRead allocates the entry and its blob together. Keep status checks
        # on the native buffer and clear it before releasing the allocation.
        entry = pointer.contents
        try:
            size = entry.CredentialBlobSize
            if (entry.Persist != _LOCAL_MACHINE or not entry.CredentialBlob or not 0 < size <= _MAX_BLOB_BYTES
                    or any(not 32 < entry.CredentialBlob[index] < 127 for index in range(size))):
                yield None
            else:
                yield entry
        finally:
            if entry.CredentialBlob and 0 < entry.CredentialBlobSize <= _MAX_BLOB_BYTES:
                ctypes.memset(entry.CredentialBlob, 0, entry.CredentialBlobSize)
            api.CredFree(pointer)

    def status(self, binding: _Binding) -> str:
        with self._entry(binding) as entry:
            return "saved" if entry is not None else "missing"

    def lookup(self, binding: _Binding) -> str | None:
        with self._entry(binding) as entry:
            if entry is None:
                return None
            return ctypes.string_at(entry.CredentialBlob, entry.CredentialBlobSize).decode("ascii")

    def put(self, binding: _Binding, key: str) -> None:
        if not _validate_key(key):
            raise CredentialError("Enter a nonempty provider API key.")
        if len(key) > _MAX_BLOB_BYTES:
            raise CredentialError(
                f"Windows Credential Manager accepts up to {_MAX_BLOB_BYTES} bytes. "
                "Use /auth session or export the provider's key."
            )
        self.persistent_collection()
        secret = bytearray(key, "ascii")
        blob = (ctypes.c_ubyte * len(secret)).from_buffer(secret)
        entry = _Credential(
            Type=_GENERIC,
            TargetName=_target(binding),
            Comment="Wairu provider API key",
            CredentialBlobSize=len(secret),
            CredentialBlob=ctypes.cast(blob, _BLOB),
            Persist=_LOCAL_MACHINE,
            UserName=binding.instance,
        )
        try:
            if not self._api.CredWriteW(ctypes.byref(entry), 0):
                raise CredentialError(_UNAVAILABLE)
        finally:
            ctypes.memset(blob, 0, len(secret))

    def remove(self, binding: _Binding) -> bool:
        if self._api.CredDeleteW(_target(binding), _GENERIC, 0):
            return True
        if ctypes.get_last_error() == _NOT_FOUND:
            return False
        raise CredentialError(_UNAVAILABLE)
