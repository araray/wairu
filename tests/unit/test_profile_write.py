"""Exercise profile publication through the shared configuration writer."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from wairu.config.profile_write import update_profile


def test_profile_write_does_not_replace_a_concurrent_creation(tmp_path):
    profile = tmp_path / "profile.toml"

    def edit(path, original):
        assert path == profile and original == b""
        profile.write_bytes(b"external = true\n")
        return b"external = false\n"

    with pytest.raises(ValueError, match="The config profile changed"):
        update_profile(profile, edit)
    assert profile.read_bytes() == b"external = true\n"
    assert list(tmp_path.iterdir()) == [profile]


def test_profile_write_detects_external_replacement_with_identical_contents(tmp_path):
    profile = tmp_path / "profile.toml"
    profile.write_bytes(b"enabled = true\n")

    def edit(path, original):
        replacement = tmp_path / "external.toml"
        replacement.write_bytes(original)
        replacement.chmod(path.stat().st_mode)
        replacement.replace(path)
        return b"enabled = false\n"

    with pytest.raises(ValueError, match="The config profile changed"):
        update_profile(profile, edit)
    assert profile.read_bytes() == b"enabled = true\n"
    assert list(tmp_path.iterdir()) == [profile]


def test_new_and_existing_profile_writes_share_one_lock(tmp_path):
    profile = tmp_path / "Windows profile 🧪" / "wairu.toml"

    def write(key):
        entry = f"{key} = true\n".encode()

        def append(logical: Path, original: bytes):
            assert logical == profile
            return original + entry

        return update_profile(profile, append)

    with ThreadPoolExecutor(max_workers=4) as writers:
        assert all(path == profile.resolve() for path in writers.map(write, ("a", "b", "c", "d")))
    assert sorted(profile.read_text().splitlines()) == ["a = true", "b = true", "c = true", "d = true"]
    assert list(profile.parent.iterdir()) == [profile]
