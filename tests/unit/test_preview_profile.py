"""A preview profile publishes a launch path only after its environment passes."""

import hashlib
import json
from pathlib import Path

import pytest

from deploy import preview


@pytest.fixture
def releases(tmp_path, monkeypatch):
    profile = tmp_path / "local preview"
    calls = []

    def manifest(bundle):
        return {"sources": {"wairu": {"commit": bundle.name}}, "wheels": []}

    def install(bundle, path, python, expected):
        calls.append(bundle.name)
        assert python == "3.12" and manifest(bundle) == expected
        (path / "bin").mkdir(parents=True)
        (path / "bin/wairu").write_text(bundle.name)
        if bundle.name == "bad":
            raise ValueError("qualification failed")

    def qualify(path, expected, clean):
        assert not clean.is_relative_to(profile)
        if (path / "bin/wairu").read_text() != expected["sources"]["wairu"]["commit"]:
            raise ValueError("wrong environment")

    monkeypatch.setattr(preview, "verify", manifest)
    monkeypatch.setattr(preview, "_install", install)
    monkeypatch.setattr(preview, "_qualify", qualify)
    return profile, calls


def test_profile_reuses_an_earlier_release_and_keeps_the_launcher(releases):
    profile, calls = releases
    first = preview.use(Path("one"), profile, "3.12")
    launcher = Path(first["launcher"])
    assert launcher.read_text() == "one"
    second = preview.use(Path("two"), profile, "3.12")
    assert second["launcher"] == first["launcher"] and launcher.read_text() == "two"
    rollback = preview.use(Path("one"), profile, "3.12")
    assert rollback == {**first, "reused": True}
    assert launcher.read_text() == "one" and calls == ["one", "two"]
    assert (Path(second["environment"]) / "bin/wairu").read_text() == "two"


def test_failed_or_interrupted_release_leaves_the_active_profile_usable(releases):
    profile, calls = releases
    first = preview.use(Path("one"), profile, "3.12")
    candidates = profile / "releases"
    with pytest.raises(ValueError, match="qualification failed"):
        preview.use(Path("bad"), profile, "3.12")
    assert len(list(candidates.iterdir())) == 1 and Path(first["launcher"]).read_text() == "one"
    digest = hashlib.sha256(json.dumps(preview.verify(Path("two")), sort_keys=True).encode()).hexdigest()
    incomplete = candidates / f"{digest[:16]}-interrupted"
    (incomplete / "env").mkdir(parents=True)
    recovered = preview.use(Path("two"), profile, "3.12")
    assert not recovered["reused"] and Path(recovered["launcher"]).read_text() == "two"
    assert str(incomplete) not in recovered["environment"] and calls == ["one", "bad", "two"]


def test_selector_preserves_a_current_path_outside_its_profile(releases, tmp_path):
    profile, calls = releases
    profile.mkdir()
    external = tmp_path / "other launcher"
    external.write_text("keep me")
    (profile / "current").symlink_to(external)
    with pytest.raises(ValueError, match="another installation"):
        preview.use(Path("one"), profile, "3.12")
    assert not calls and (profile / "current").read_text() == "keep me"
