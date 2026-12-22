"""A preview profile publishes a launch path only after its environment passes."""

import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from deploy import preview


def _fake_wheel(folder, distribution, version="1", extras=()):
    filename = distribution.replace("-", "_")
    wheel = folder / f"{filename}-{version}-py3-none-any.whl"
    metadata = f"Name: {distribution}\nVersion: {version}\n"
    metadata += "".join(f"Provides-Extra: {extra}\n" for extra in extras)
    with ZipFile(wheel, "w") as archive:
        archive.writestr(f"{filename}-{version}.dist-info/METADATA", metadata)
    return wheel


@pytest.mark.parametrize("renamed", [False, True])
def test_preview_verify_binds_each_source_to_its_distribution(tmp_path, renamed):
    folder = tmp_path / "wheels"
    folder.mkdir()
    sources = {}
    for name, source in preview.SOURCES.items():
        distribution = (source.distribution or name) if renamed else name
        wheel = _fake_wheel(folder, distribution)
        sources[name] = {"commit": "a" * 40, "wheel": wheel.name}
        if renamed:
            sources[name]["distribution"] = distribution
    wheels = preview._wheels(folder)
    lock = {"schema": preview.SCHEMA, "sources": sources, "wheels": wheels}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(lock))
    (tmp_path / "requirements.txt").write_text(preview._requirements(wheels))
    assert preview.verify(tmp_path) == lock

    sources["llmcore"]["distribution"] = "avui"
    sources["llmcore"]["wheel"] = sources["avui"]["wheel"]
    manifest.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="corresponding wheels"):
        preview.verify(tmp_path)
    duplicate = "llmcore" if renamed else "namandu_llmcore"
    with ZipFile(folder / f"{duplicate}-1-py3-none-any.whl", "w") as archive:
        archive.writestr(f"{duplicate}-1.dist-info/METADATA", f"Name: {duplicate}\nVersion: 1\n")
    with pytest.raises(ValueError, match="one wheel per distribution"):
        preview.verify(tmp_path)


@pytest.mark.parametrize(
    ("flags", "extras", "index_evidence"),
    [
        ([], "openai", False),
        (["--llmcore-extra", "sandbox-docker"], "sandbox-docker", False),
        (["--index-evidence", "--llmcore-extra", "openai", "--llmcore-extra", "openrouter"],
         "openai,openrouter", True),
    ],
)
def test_editable_github_requirements_use_the_preview_pins(monkeypatch, capsys, flags, extras, index_evidence):
    monkeypatch.setattr(sys, "argv", ["preview.py", "github-requirements", *flags])

    assert preview.main() == 0
    expected = [
        f"namandu-confy @ git+https://github.com/araray/confy.git@{preview.SOURCES['confy'].ref}",
        f"namandu-grimoire @ git+https://github.com/araray/grimoire.git@{preview.SOURCES['grimoire'].ref}",
        f"namandu-llmcore[{extras}] @ git+https://github.com/araray/llmcore.git@{preview.SOURCES['llmcore'].ref}",
    ]
    if index_evidence:
        expected.append(f"semantiscan @ git+https://github.com/araray/semantiscan.git@{preview.SOURCES['semantiscan'].ref}")
    assert capsys.readouterr().out.splitlines() == expected


def test_editable_terminal_requirement_uses_the_python_subproject(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["preview.py", "github-requirements", "--avui", "--index-evidence"])
    assert preview.main() == 0
    requirements = capsys.readouterr().out.splitlines()
    assert len(requirements) == 5
    assert requirements[-2].startswith("semantiscan @ ")
    assert requirements[-1] == (
        f"avui @ git+https://github.com/araray/avui.git@{preview.SOURCES['avui'].ref}#subdirectory=python"
    )


@pytest.mark.parametrize("source_avui", [False, True])
def test_preview_build_resolves_selected_sources_before_installing_dependencies(tmp_path, monkeypatch, capsys, source_avui):
    recorded = {}
    defaults = preview.SOURCES.copy()

    def archive(repository, source, output):
        assert repository.name == output.name
        recorded[repository.name] = source
        return "a" * 40

    def dependencies(*args, **kwargs):
        assert recorded.keys() == defaults.keys() - (set() if source_avui else {"avui"})
        raise OSError("dependency resolver unavailable")

    monkeypatch.setattr(preview, "_source_tree", archive)
    monkeypatch.setattr(preview, "_uv", dependencies)
    monkeypatch.setattr(sys, "argv", [
        "preview.py", "build", str(tmp_path / "bundle"), "--wairu-ref", "wairu-test",
        "--source-ref", "llmcore=refs/heads/main",
        *(["--source-ref", "avui=ui-test"] if source_avui else []),
    ])

    assert preview.main() == 1
    assert "dependency resolver unavailable" in capsys.readouterr().err
    assert recorded["wairu"].ref == "wairu-test"
    assert recorded["llmcore"].ref == "refs/heads/main"
    assert recorded["llmcore"].distribution == "namandu-llmcore"
    assert recorded["llmcore"].extras == defaults["llmcore"].extras
    assert ("next" in recorded["wairu"].extras.split(",")) is not source_avui
    if source_avui:
        assert recorded["avui"].ref == "ui-test" and recorded["avui"].subdir == "python"
    assert recorded["semantiscan"] == defaults["semantiscan"]
    assert preview.SOURCES == defaults
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize(("flags", "message"), [
    (["--source-ref", "llmcore"], "Use --source-ref REPOSITORY=REF"),
    (["--source-ref", "unknown=HEAD"], "Unknown preview source"),
    (["--source-ref", "llmcore="], "must be nonempty Git revisions"),
    (["--source-ref", "llmcore=HEAD", "--source-ref", "llmcore=main"], "specified twice"),
    (["--source-ref", "wairu=next", "--wairu-ref", "HEAD"], "either --wairu-ref or --source-ref"),
])
def test_preview_build_rejects_invalid_source_refs_without_archiving(tmp_path, monkeypatch, capsys, flags, message):
    monkeypatch.setattr(sys, "argv", ["preview.py", "build", str(tmp_path / "bundle"), *flags])
    monkeypatch.setattr(preview, "_source_tree", lambda *_: pytest.fail("archived an invalid source"))

    assert preview.main() == 1
    assert message in capsys.readouterr().err
    assert not tuple(tmp_path.iterdir())


@pytest.mark.parametrize(("failure", "source_avui"), [
    (None, False), (None, True), ("qualification failed", False), ("no longer provides locked extras", False),
])
def test_rebuild_keeps_unselected_wheels_and_requires_qualification(tmp_path, monkeypatch, failure, source_avui):
    base = tmp_path / "base"
    wheels = base / "wheels"
    wheels.mkdir(parents=True)
    projects = {}
    python = Path(sys.executable)
    for name, source in preview.SOURCES.items():
        distribution = source.distribution or name
        extras = {"llmcore": ["openrouter"], "wairu": ["next"]}.get(name, [])
        wheel = _fake_wheel(wheels, distribution, extras=extras)
        projects[name] = {"commit": "a" * 40, "wheel": wheel.name, "distribution": distribution, "extras": extras}
    projects["llmcore"]["patch_sha256"] = "b" * 64
    projects["avui"]["origin"] = "pypi"
    _fake_wheel(wheels, "dependency")
    manifest = {
        "schema": preview.SCHEMA, "sources": projects, "interpreter": preview._interpreter(python),
        "wheels": preview._wheels(wheels), "source_distributions": [preview.UNICODE_SOURCE],
    }
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (base / "requirements.txt").write_text(preview._requirements(manifest["wheels"]), encoding="utf-8")
    destination = tmp_path / "rebuilt"
    archived = []

    def archive(repository, source, output):
        archived.append((repository.name, source.ref))
        return "c" * 40

    def build_wheel(*args, cwd):
        assert args[:2] == ("build", "--wheel")
        assert {"--offline", "--no-build-isolation", "--no-cache"}.issubset(args)
        output = args[args.index("--out-dir") + 1]
        output.mkdir()
        if args[-1].name == "avui":
            _fake_wheel(output, "avui", "0.0.0")
            return
        extras = ["openrouter"] if failure != "no longer provides locked extras" else []
        _fake_wheel(output, "namandu-llmcore", "2", extras)

    def qualify(candidate, environment, selected_python, proposed, *, extras):
        assert not destination.exists()
        assert proposed == preview.verify(candidate)
        assert extras["namandu-llmcore"] == ["openrouter"]
        assert extras["wairu"] == ([] if source_avui else ["next"])
        assert "namandu-llmcore[openrouter]==2 --hash=sha256:" in preview._requirements(proposed["wheels"], extras)
        if failure:
            raise ValueError(failure)
        return {"ready": True}

    monkeypatch.setattr(preview, "_source_tree", archive)
    monkeypatch.setattr(preview, "_uv", build_wheel)
    monkeypatch.setattr(preview, "_install", qualify)
    refs = {"llmcore": "refs/heads/main"}
    if source_avui:
        refs["avui"] = "local-ui"
    if failure:
        with pytest.raises(ValueError, match=failure):
            preview.rebuild(base, tmp_path, destination, python, source_refs=refs)
        assert not destination.exists()
    else:
        result = preview.rebuild(base, tmp_path, destination, python, source_refs=refs)
        assert preview.verify(destination) == result
        assert result["sources"]["llmcore"] == {
            **{key: projects["llmcore"][key] for key in ("distribution", "extras")},
            "commit": "c" * 40, "wheel": "namandu_llmcore-2-py3-none-any.whl",
        }
        assert result["sources"]["wairu"]["extras"] == ([] if source_avui else ["next"])
        if source_avui:
            assert result["sources"]["avui"] == {
                "commit": "c" * 40, "distribution": "avui", "wheel": "avui-0.0.0-py3-none-any.whl", "extras": [],
            }
        else:
            assert result["sources"]["avui"] == projects["avui"]
        assert result["source_distributions"] == manifest["source_distributions"]
        replaced = {projects[name]["distribution"] for name in refs}
        reused = [wheel for wheel in manifest["wheels"] if wheel["name"] not in replaced]
        assert all(wheel in result["wheels"] for wheel in reused)
        assert not os.path.samefile(wheels / reused[0]["file"], destination / "wheels" / reused[0]["file"])
        assert json.loads((destination / "qualification.json").read_text(encoding="utf-8")) == {"ready": True}
    assert archived == list(refs.items())
    assert preview.verify(base) == manifest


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
    monkeypatch.setattr(preview, "verify", lambda _bundle: {"sources": {}, "wheels": []})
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


@pytest.mark.parametrize("change", [
    None, "new-wheel", "edited-file", "missing-nested-file", "extra-module", "missing-record", "launcher",
    "relocated-data",
])
def test_upgrade_refreshes_only_unproven_source_wheels(existing_environment, tmp_path, monkeypatch, change):
    environment, library, _, _ = existing_environment
    scripts = preview._python(environment).parent
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    sources = {}
    for name in ("wairu", "llmcore"):
        info = f"{name}-1.dist-info"
        module = f"{name}.py"
        entry = f"launch-{name}"
        launcher = scripts / (f"{entry}.exe" if os.name == "nt" else entry)
        launcher.write_bytes(b"generated launcher")
        launcher.chmod(0o755)
        launch_hash = base64.urlsafe_b64encode(hashlib.sha256(launcher.read_bytes()).digest()).decode().rstrip("=")
        entries = {
            module: b"ORIGINAL = True\n",
            f"{name}/agents/loop.py": b"CHECKPOINT = 1\n",
            f"{info}/METADATA": f"Name: {name}\nVersion: 1\n".encode(),
            f"{info}/entry_points.txt": f"[console_scripts]\n{entry} = {name}:main\n".encode(),
        }
        record = "\n".join([
            *(f"{path},,{len(data)}" for path, data in entries.items()),
            f"{info}/RECORD,,",
            f"../{scripts.name}/{launcher.name},sha256={launch_hash},18",
        ])
        for path, data in entries.items():
            destination = library / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        if name == "wairu":
            if change == "new-wheel":
                entries[module] = b"ORIGINAL = None\n"
            elif change == "edited-file":
                (library / module).write_bytes(b"ORIGINAL = None\n")
            elif change == "missing-nested-file":
                (library / name / "agents" / "loop.py").unlink()
            elif change == "extra-module":
                (library / "extra.py").write_bytes(b"")
                record += "\nextra.py,,0"
            elif change == "launcher":
                launcher.write_bytes(b"modified launcher!")
            elif change == "relocated-data":
                entries[f"{name}-1.data/data/extra.txt"] = b"requires wheel scheme mapping"
        if name != "wairu" or change != "missing-record":
            (library / info / "RECORD").write_text(record + "\n")
        filename = f"{name}-1-py3-none-any.whl"
        with ZipFile(wheelhouse / filename, "w") as archive:
            for path, data in entries.items():
                archive.writestr(path, data)
            archive.writestr(f"{info}/RECORD", "")
        sources[name] = {"wheel": filename}

    manifest = {"sources": sources, "wheels": []}
    calls = []
    monkeypatch.setattr(preview, "verify", lambda _: manifest)
    monkeypatch.setattr(preview, "_run", lambda *_, **__: json.dumps({
        "purelib": str(library), "platlib": str(library), "scripts": str(scripts),
    }))
    monkeypatch.setattr(preview, "_uv", lambda *args, **_: calls.append(args))
    monkeypatch.setattr(preview, "_qualify", lambda *_: {"ready": True})
    refreshed = ["wairu"] if change else []
    if change:
        with pytest.raises(ValueError, match="Installed source wheels differ from the bundle: wairu"):
            preview.verify_existing(tmp_path, environment)
    else:
        assert preview.verify_existing(tmp_path, environment)["sources"] == sources
    assert not calls
    assert preview.install_existing(tmp_path, environment) == {"ready": True, "source_refresh": refreshed}
    [args] = calls
    assert [args[i + 1] for i, arg in enumerate(args) if arg == "--reinstall-package"] == refreshed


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
