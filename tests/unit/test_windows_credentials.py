"""Exercise the Windows provider keyring with throwaway credential targets."""

import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest

from wairu import credentials
from wairu.config.windows_credentials import WindowsCredentialKeyring


def test_windows_uses_the_native_provider_keyring(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(credentials, "os", SimpleNamespace(name="nt"))
        keyring = credentials._system_keyring()
    assert isinstance(keyring, WindowsCredentialKeyring)


@pytest.mark.skipif(sys.platform != "win32", reason="Requires Windows Credential Manager")
def test_windows_credential_record_is_local_and_bound_to_the_destination():
    keyring = credentials._system_keyring()
    name = f"wairu-fixture-{uuid4().hex}"
    original = credentials._binding(name, "vllm", {
        "wairu_auth": "key", "base_url": "https://provider.example/v1",
    })
    moved = credentials._binding(name, "vllm", {
        "wairu_auth": "key", "base_url": "https://provider.example/other/v1",
    })

    assert keyring.status(original) == "missing"
    try:
        keyring.put(original, "first-fixture-key")
        fresh = credentials._system_keyring()
        assert fresh.status(original) == "saved"
        assert fresh.lookup(original) == "first-fixture-key"
        assert fresh.status(moved) == "missing"
        assert fresh.remove(moved) is False
        with pytest.raises(credentials.CredentialError, match="2560 bytes"):
            fresh.put(original, "x" * 2561)
        assert fresh.lookup(original) == "first-fixture-key"
        fresh.put(original, "replacement-fixture-key")
        assert keyring.lookup(original) == "replacement-fixture-key"
        assert keyring.remove(original) is True
        assert keyring.status(original) == "missing"
    finally:
        keyring.remove(original)
