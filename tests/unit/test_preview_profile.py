"""A preview profile publishes a launch path only after its environment passes."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from deploy import preview


@pytest.mark.parametrize(
    ("flags", "extras"),
    [
        ([], "openai"),
        (["--llmcore-extra", "sandbox-docker"], "sandbox-docker"),
    ],
)
def test_editable_github_requirements_use_the_preview_pins(monkeypatch, capsys, flags, extras):
    monkeypatch.setattr(sys, "argv", ["preview.py", "github-requirements", *flags])

    assert preview.main() == 0
    assert capsys.readouterr().out.splitlines() == [
        f"confy @ git+https://github.com/araray/confy.git@{preview.SOURCES['confy'].ref}",
        f"grimoire @ git+https://github.com/araray/grimoire.git@{preview.SOURCES['grimoire'].ref}",
        f"llmcore[{extras}] @ git+https://github.com/araray/llmcore.git@{preview.SOURCES['llmcore'].ref}",
    ]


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


@pytest.fixture
def existing_environment(tmp_path, monkeypatch):
    environment = tmp_path / "daily"
    target = preview._python(environment)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"interpreter")
    (environment / "pyvenv.cfg").touch()
    library = environment / "lib"
    library.mkdir()
    (library / "wairu.py").write_bytes(b"previous")
    (environment / "operator-state.txt").write_bytes(b"retained")
    script = target.with_name("wairu")
    script.write_bytes(b"previous launcher")
    monkeypatch.setattr(preview, "verify", lambda _bundle: {"wheels": []})
    monkeypatch.setattr(preview, "_check_interpreter", lambda _target, _manifest: None)
    entries = ["include", "lib", target.parent.name]
    monkeypatch.setattr(preview, "_installation_entries", lambda *_: entries)
    return environment, library, script, entries


@pytest.mark.parametrize("failure", [subprocess.CalledProcessError, ValueError, KeyboardInterrupt])
def test_existing_upgrade_restores_packages_after_failure(existing_environment, monkeypatch, failure):
    environment, library, launcher, _ = existing_environment
    interpreter = preview._python(environment)
    previous = interpreter.stat()

    def install(*_args, **_kwargs):
        (library / "wairu.py").write_bytes(b"replacement")
        (library / "added.py").touch()
        (environment / "include").mkdir()
        launcher.write_bytes(b"new launcher")
        launcher.with_name("new-script").touch()
        if failure is subprocess.CalledProcessError:
            raise failure(1, ["uv"])

    def qualify(*_args):
        raise failure("fixture failure")

    monkeypatch.setattr(preview, "_uv", install)
    monkeypatch.setattr(preview, "_qualify", qualify)
    with pytest.raises(failure):
        preview.install_existing(Path("bundle"), environment)
    assert (library / "wairu.py").read_bytes() == b"previous"
    assert launcher.read_bytes() == b"previous launcher"
    assert (environment / "operator-state.txt").read_bytes() == b"retained"
    assert interpreter.stat().st_ino == previous.st_ino
    assert not (library / "added.py").exists()
    assert not (environment / "include").exists()
    assert not launcher.with_name("new-script").exists()
    assert not (environment / preview.ROLLBACK_DIRECTORY).exists()


def test_existing_upgrade_resumes_an_interrupted_restore_before_verifying(existing_environment, monkeypatch):
    environment, library, launcher, entries = existing_environment
    snapshot = environment / preview.ROLLBACK_DIRECTORY
    preview._save_installation(environment, snapshot, entries)
    (library / "wairu.py").write_bytes(b"incomplete update")
    launcher.write_bytes(b"interrupted launcher")
    good_entry = snapshot / "original/lib"
    rejected = snapshot / "rejected"
    rejected.mkdir()
    library.replace(rejected / "lib")
    assert good_entry.exists() and not library.exists()

    def reject_bundle(_bundle):
        assert (library / "wairu.py").read_bytes() == b"previous"
        assert launcher.read_bytes() == b"previous launcher"
        raise ValueError("unavailable bundle")

    monkeypatch.setattr(preview, "verify", reject_bundle)
    with pytest.raises(ValueError, match="unavailable bundle"):
        preview.install_existing(Path("missing"), environment)
    assert not snapshot.exists()
