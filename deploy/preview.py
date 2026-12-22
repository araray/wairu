"""Build, verify, install, or select a wheel bundle for the local Wairu preview."""

from __future__ import annotations

import argparse
import base64
import filecmp
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from email.parser import BytesParser
from importlib.metadata import Distribution, distributions
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import BadZipFile, ZipFile

SCHEMA = "wairu.preview.bundle.v1"
PROFILE_SCHEMA = "wairu.preview.profile.v1"
LOCAL_ENVIRONMENT = Path("/av/venvs/wairu")
ROLLBACK_DIRECTORY = ".wairu-install-rollback"
INSTALL_LOCK = ".wairu-install.lock"
UNICODE_SOURCE = {
    "requirement": "unicodedataplus==15.1.0",
    "sha256": "df075018c0d901eac0153e54401ec4d72d44c2fec3543aae73ab203627307b04",
}
UNICODE_WINDOWS_WHEEL = {
    "requirement": UNICODE_SOURCE["requirement"],
    "sha256": "43d87b6eb830a66e300e49769039e87ce11a83ec9aea651dd00ebca009bbe553",
}
AVUI_RELEASE = {
    "version": "1.0.0rc1",
    "wheel": "avui-1.0.0rc1-py3-none-any.whl",
    "sha256": "5f910f50742c5a3e1a8ff55a84cade21de972bb8315bfea000d878fd5806abe4",
}


@dataclass(frozen=True)
class Source:
    ref: str
    subdir: str = ""
    extras: str = ""
    distribution: str = ""


SOURCES = {
    "avui": Source("d50b55e01710e7d93a1d4da4d60b5894ab606265", "python"),
    "confy": Source("7f2fd678a58a9d774ba2e5284d614471186566b0", distribution="namandu-confy"),
    "grimoire": Source("c1681a727bb61be9ea64488208372bb4eed16c01", distribution="namandu-grimoire"),
    "llmcore": Source("e9a8724306b218d8d5e7047e846559e2f5b89e8e",
                      extras="anthropic,chromadb,kimi,openai,openrouter,sandbox-docker",
                      distribution="namandu-llmcore"),
    "semantiscan": Source("6f1b646020a7965634bcf578c36b8573b21aa042"),
    "wairu": Source("HEAD", extras="acp,index-evidence,mcp"),
}


def _run(args, *, cwd: Path | None = None, capture: bool = False, env: dict | None = None,
         pass_fds: tuple[int, ...] = (), startupinfo: subprocess.STARTUPINFO | None = None) -> str:
    process_env = os.environ.copy() if env is None else env.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
        process_env.pop(name, None)
    result = subprocess.run(
        args,
        cwd=cwd,
        env=process_env,
        check=True,
        capture_output=capture,
        text=True,
        pass_fds=pass_fds,
        startupinfo=startupinfo,
    )
    return result.stdout.strip() if capture else ""


def _uv(*args, **kwargs) -> str:
    return _run(["uv", "--no-config", *args], **kwargs)


def _python(env: Path) -> Path:
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _interpreter(python: Path) -> dict:
    return json.loads(
        _run(
            [
                python,
                "-I",
                "-B",
                "-c",
                "import json, platform, sys, sysconfig; "
                "print(json.dumps(dict(implementation=platform.python_implementation(), "
                "version=platform.python_version(), minor=list(sys.version_info[:2]), "
                "platform=sysconfig.get_platform(), abi=sysconfig.get_config_var('SOABI'))))",
            ],
            capture=True,
        )
    )


def _wheel(path: Path, *, required_extras: list[str] | None = None) -> dict:
    if (
        path.is_symlink()
        or not path.is_file()
        or not re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", path.name)
    ):
        raise ValueError(f"Invalid wheel file {path.name!r}")
    try:
        with ZipFile(path) as archive:
            (metadata,) = [
                name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
            ]
            fields = BytesParser().parsebytes(archive.read(metadata))
    except (BadZipFile, ValueError) as exc:
        raise ValueError(f"Unreadable wheel metadata in {path.name}") from exc
    name = re.sub(r"[-_.]+", "-", fields.get("Name", "").lower())
    version = fields.get("Version", "")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or not re.fullmatch(
        r"[a-zA-Z0-9!+._-]+", version
    ):
        raise ValueError(f"Invalid distribution metadata for {path.name}")
    if required_extras:
        provided = {re.sub(r"[-_.]+", "-", extra.lower()) for extra in fields.get_all("Provides-Extra", [])}
        missing = [extra for extra in required_extras if re.sub(r"[-_.]+", "-", extra.lower()) not in provided]
        if missing:
            raise ValueError(f"{name} no longer provides locked extras: {', '.join(missing)}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"name": name, "version": version, "file": path.name, "sha256": digest}


def _wheels(folder: Path) -> list[dict]:
    wheels = sorted(
        (_wheel(path) for path in folder.glob("*.whl")), key=lambda wheel: wheel["name"]
    )
    names = {wheel["name"] for wheel in wheels}
    if len(wheels) != len(names) or any(
        len({name, source.distribution} & names) != 1 for name, source in SOURCES.items()
    ):
        raise ValueError(
            "The wheelhouse must contain one wheel per distribution and all six source packages"
        )
    return wheels


def _source_distributions(sources: dict) -> dict[str, str]:
    # The first manifest format used the Git repository name as the distribution.
    return {name: source.get("distribution", name) for name, source in sources.items()}


def _superseded_distributions(manifest: dict) -> list[str]:
    names = {wheel["name"] for wheel in manifest["wheels"]}
    superseded = []
    for name, source in SOURCES.items():
        if source.distribution in names:
            superseded.append(name)
        elif source.distribution and name in names:
            superseded.append(source.distribution)
    return superseded


def _requirements(wheels: list[dict], extras: dict[str, list[str]] | None = None) -> str:
    lines = []
    for wheel in wheels:
        name = wheel["name"]
        selected = (extras or {}).get(name)
        requirement = f"{name}[{','.join(selected)}]" if selected else name
        lines.append(f"{requirement}=={wheel['version']} --hash=sha256:{wheel['sha256']}\n")
    return "".join(lines)


def verify(bundle: Path) -> dict:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported preview bundle manifest")
    sources = manifest.get("sources", {})
    if set(sources) != SOURCES.keys() or any(
        not re.fullmatch(r"[0-9a-f]{40}", source.get("commit", "")) for source in sources.values()
    ):
        raise ValueError("Preview bundle source commit receipts are incomplete")
    if "patch_sha256" in sources["llmcore"]:
        digest = sources["llmcore"]["patch_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid llmcore source patch receipt")
    wheels = _wheels(bundle / "wheels")
    files = {wheel["name"]: wheel["file"] for wheel in wheels}
    distributions = _source_distributions(sources)
    if any(
        distribution not in (name, SOURCES[name].distribution)
        or not distribution
        or distribution not in files
        or sources[name].get("wheel") != files[distribution]
        for name, distribution in distributions.items()
    ):
        raise ValueError("Source commit receipts do not name the corresponding wheels")
    if wheels != manifest["wheels"] or _requirements(wheels) != (
        bundle / "requirements.txt"
    ).read_text(encoding="utf-8"):
        raise ValueError("Wheelhouse contents or lock differ from the preview manifest")
    return manifest


def _qualify(destination: Path, manifest: dict, clean: Path) -> dict:
    target = _python(destination)
    _uv("pip", "check", "--python", target, cwd=clean)
    probe_env = {
        "PATH": os.defpath,
        "HOME": str(clean),
        "USERPROFILE": str(clean),
        "TMPDIR": str(clean),
        "TEMP": str(clean),
        "XDG_CONFIG_HOME": str(clean / "config"),
        "XDG_DATA_HOME": str(clean / "data"),
        "XDG_CACHE_HOME": str(clean / "cache"),
        "XDG_STATE_HOME": str(clean / "state"),
    }
    if os.name == "nt":
        # Windows needs SystemRoot for loading system DLLs in a child
        # process with a replaced environment.
        if system_root := os.environ.get("SystemRoot"):
            probe_env["SystemRoot"] = system_root
            probe_env["PATH"] = str(Path(system_root) / "System32")
        probe_env.update(TMP=str(clean), APPDATA=str(clean / "config"), LOCALAPPDATA=str(clean / "data"))
    report = subprocess.run(
        [target, "-I", "-m", "wairu.preview_check"],
        cwd=clean,
        env=probe_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if report.returncode:
        raise ValueError(f"Installed Wairu preview contracts failed\n{report.stdout.strip()}")
    checked = json.loads(report.stdout)
    distributions = _source_distributions(manifest["sources"])
    versions = {wheel["name"]: wheel["version"] for wheel in manifest["wheels"]}
    reported_distributions = checked.get("distributions", {name: name for name in checked["packages"]})
    if (
        checked.get("ready") is not True
        or reported_distributions != distributions
        or checked["packages"] != {name: versions[dist] for name, dist in distributions.items()}
    ):
        raise ValueError("Installed packages do not match the preview report")
    return checked


def install(bundle: Path, destination: Path, python: str) -> dict:
    return _install(bundle, destination, python, verify(bundle))


def _check_interpreter(target: Path, manifest: dict) -> dict:
    selected = _interpreter(target)
    pins = ("implementation", "minor", "platform", "abi")
    if any(selected[key] != manifest["interpreter"][key] for key in pins):
        raise ValueError("Selected Python is incompatible with the wheelhouse interpreter or platform")
    return selected


@contextmanager
def _install_lock(destination: Path):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        )
        create.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        lock = destination / INSTALL_LOCK
        if lock.is_symlink():
            raise ValueError("The preview install lock must be local to the virtual environment")
        # Open for write with no sharing. An inherited handle holds the same
        # reservation through the uv invocation, including after parent exit.
        generic_write, open_always, normal_file = 0x40000000, 4, 0x80
        handle = create(str(lock), generic_write, 0, None, open_always, normal_file, None)
        if handle == ctypes.c_void_p(-1).value:
            error = ctypes.get_last_error()
            if error == 32:  # ERROR_SHARING_VIOLATION
                raise ValueError("Another preview installation is using this environment")
            raise ctypes.WinError(error)
        try:
            os.set_handle_inheritable(handle, True)
            yield {"startupinfo": subprocess.STARTUPINFO(lpAttributeList={"handle_list": [handle]})}
        finally:
            kernel.CloseHandle(handle)
        return

    from fcntl import LOCK_EX, flock

    # uv keeps the same open-file lock if its parent is interrupted during
    # installation. A second installer must wait before restoring the snapshot.
    directory = os.open(destination, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(directory, LOCK_EX)
        yield {"pass_fds": (directory,)}
    finally:
        os.close(directory)


def _installation_entries(bundle: Path, destination: Path, manifest: dict) -> list[str]:
    probe = """
import importlib.metadata
import json
import os
import re
import sys
import sysconfig

names = set(json.loads(sys.argv[1]))
sites = {sysconfig.get_path(key) for key in ('purelib', 'platlib')}
paths = [sysconfig.get_path('scripts'), *sites]
for distribution in importlib.metadata.distributions(path=sites):
    if re.sub(r'[-_.]+', '-', distribution.metadata.get('Name', '').lower()) in names:
        paths.extend(os.fspath(distribution.locate_file(file)) for file in distribution.files or ())
print(json.dumps(paths))
"""
    names = [wheel["name"] for wheel in manifest["wheels"]] + _superseded_distributions(manifest)
    paths = json.loads(_run([_python(destination), "-I", "-B", "-c", probe, json.dumps(names)], capture=True))
    entries = {"include"}
    for raw in paths:
        location = Path(os.path.abspath(raw))
        for path in (location, location.resolve()):
            if not path.is_relative_to(destination) or path == destination:
                raise ValueError("An installed package path is outside the selected virtual environment")
            entries.add(path.relative_to(destination).parts[0])
    for wheel in manifest["wheels"]:
        with ZipFile(bundle / "wheels" / wheel["file"]) as archive:
            for member in archive.namelist():
                path = PurePosixPath(member)
                parts = path.parts
                if len(parts) < 3 or not parts[0].endswith(".data") or parts[1] != "data":
                    continue
                if ".." in parts or "\\" in member or ":" in member:
                    raise ValueError("A wheel has an invalid environment data path")
                entries.add(parts[2])
    if entries & {ROLLBACK_DIRECTORY, INSTALL_LOCK}:
        raise ValueError("A wheel conflicts with the preview install state")
    return sorted(entries)


def _unchanged_source(wheel: Path, installed: Distribution, scripts: Path) -> bool:
    """Prove an ordinary installed wheel has the same payload and intact launchers."""
    records = {file.as_posix(): file for file in installed.files or ()}
    try:
        with ZipFile(wheel) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            paths = {member.filename for member in members}
            (metadata,) = (name.rsplit("/", 1)[0] for name in paths if name.endswith(".dist-info/METADATA"))
            # Wheels with relocated payloads take the normal reinstall path.
            if len(paths) != len(members) or any(
                not (path := PurePosixPath(name)).parts or path.is_absolute() or ".." in path.parts
                or "\\" in name or ":" in name or path.parts[0].endswith(".data")
                for name in paths
            ):
                return False
            if not paths <= records.keys():
                return False
            for member in members:
                if member.filename == f"{metadata}/RECORD":
                    continue
                path = installed.locate_file(records[member.filename])
                if path.resolve() != path or not path.is_file() or path.stat().st_size != member.file_size:
                    return False
                with path.open("rb") as actual, archive.open(member) as expected:
                    if hashlib.file_digest(actual, "sha256").digest() != hashlib.file_digest(expected, "sha256").digest():
                        return False

        generated = {f"{metadata}/{name}" for name in ("INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json")}
        entry_points = {scripts / (f"{entry.name}.exe" if os.name == "nt" else entry.name)
                        for entry in installed.entry_points if entry.group in {"console_scripts", "gui_scripts"}}
        launchers = set()
        for name in records.keys() - paths - generated:
            record = records[name]
            path = Path(os.path.abspath(installed.locate_file(record)))
            if path not in entry_points or path.resolve() != path or not path.is_file():
                return False
            if not record.hash or record.hash.mode != "sha256" or not os.access(path, os.X_OK):
                return False
            with path.open("rb") as stream:
                digest = base64.urlsafe_b64encode(hashlib.file_digest(stream, "sha256").digest()).decode().rstrip("=")
            if digest != record.hash.value:
                return False
            launchers.add(path)
        return launchers == entry_points
    except (OSError, BadZipFile, ValueError):
        return False


def _sources_to_reinstall(bundle: Path, destination: Path, manifest: dict) -> list[str]:
    sources = _source_distributions(manifest["sources"])
    if not sources:
        return []
    layout = json.loads(_run([
        _python(destination), "-I", "-B", "-c",
        "import json, sysconfig; print(json.dumps(sysconfig.get_paths()))",
    ], capture=True))
    scripts = Path(layout["scripts"]).resolve()
    sites = {str(Path(layout[key]).resolve()) for key in ("purelib", "platlib")}
    installed = {name: [] for name in sources.values()}
    for distribution in distributions(path=sites):
        name = re.sub(r"[-_.]+", "-", distribution.metadata.get("Name", "").lower())
        if name in installed:
            installed[name].append(distribution)
    return [
        name for repo, name in sources.items()
        if len(installed[name]) != 1
        or not _unchanged_source(bundle / "wheels" / manifest["sources"][repo]["wheel"], installed[name][0], scripts)
    ]


def verify_existing(bundle: Path, destination: Path) -> dict:
    """Compare the installed project wheels to a bundle without changing the environment."""
    if not (destination / "pyvenv.cfg").is_file():
        raise ValueError("Select an existing preview virtual environment")
    manifest = verify(bundle)
    _check_interpreter(_python(destination), manifest)
    mismatches = _sources_to_reinstall(bundle, destination, manifest)
    if mismatches:
        raise ValueError(f"Installed source wheels differ from the bundle: {', '.join(mismatches)}")
    return {
        "environment": str(destination),
        "sources": manifest["sources"],
        "source_distributions": _source_distributions(manifest["sources"]),
    }


def _save_installation(destination: Path, snapshot: Path, entries: list[str]) -> None:
    snapshot.mkdir(mode=0o700)
    original = snapshot / "original"
    original.mkdir()
    present = {}
    for name in entries:
        source = destination / name
        present[name] = os.path.lexists(source)
        if not present[name]:
            continue
        if source.is_dir() and not source.is_symlink():
            shutil.copytree(source, original / name, symlinks=True)
        else:
            shutil.copy2(source, original / name, follow_symlinks=False)
    pending = snapshot / "entries.tmp"
    pending.write_text(json.dumps(present), encoding="utf-8")
    pending.replace(snapshot / "entries.json")


def _discard_install_snapshot(snapshot: Path) -> None:
    (snapshot / "entries.json").unlink(missing_ok=True)
    shutil.rmtree(snapshot)


def _restore_launchers(previous: Path, current: Path, snapshot: Path) -> None:
    # Keep the interpreter that is running this installer at its original
    # path, including when Windows has opened its executable.
    with TemporaryDirectory(dir=snapshot, prefix="launchers-") as scratch:
        scratch = Path(scratch)
        for entry in current.iterdir():
            if not os.path.lexists(previous / entry.name):
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
        for saved in previous.iterdir():
            destination = current / saved.name
            if saved.is_symlink():
                if destination.is_symlink() and saved.readlink() == destination.readlink():
                    continue
            elif not destination.is_symlink() and saved.is_file() and destination.is_file():
                if (stat.S_IMODE(saved.stat().st_mode) == stat.S_IMODE(destination.stat().st_mode)
                        and filecmp.cmp(saved, destination, shallow=False)):
                    continue
            staged = scratch / saved.name
            if saved.is_dir() and not saved.is_symlink():
                shutil.copytree(saved, staged, symlinks=True)
            else:
                shutil.copy2(saved, staged, follow_symlinks=False)
            if destination.is_dir() and not destination.is_symlink():
                shutil.rmtree(destination)
            staged.replace(destination)


def _restore_installation(destination: Path, snapshot: Path) -> None:
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise ValueError("The preview install snapshot is not a local directory")
    record = snapshot / "entries.json"
    if record.is_file():
        entries = json.loads(record.read_text(encoding="utf-8"))
        if not isinstance(entries, dict) or any(
            Path(name).name != name or name in {"", ".", "..", ROLLBACK_DIRECTORY, INSTALL_LOCK}
            or type(present) is not bool for name, present in entries.items()
        ):
            raise ValueError("The preview install snapshot is invalid")
        rejected = snapshot / "rejected"
        rejected.mkdir(exist_ok=True)
        for name, present in entries.items():
            previous, current = snapshot / "original" / name, destination / name
            if present and not os.path.lexists(previous):
                # Moving the saved entry back is the completion marker for it.
                if not os.path.lexists(current):
                    raise ValueError(f"Missing saved environment entry: {name}")
                continue
            if (name == _python(destination).parent.name and not previous.is_symlink()
                    and not current.is_symlink() and previous.is_dir() and current.is_dir()):
                _restore_launchers(previous, current, snapshot)
                continue
            if os.path.lexists(current):
                current.replace(rejected / name)
            if present:
                previous.replace(current)
    _discard_install_snapshot(snapshot)


def install_existing(bundle: Path, destination: Path) -> dict:
    """Install a verified preview and restore the old environment on failure."""
    destination = destination.resolve()
    snapshot = destination / ROLLBACK_DIRECTORY
    if not destination.is_dir() or not ((destination / "pyvenv.cfg").is_file() or snapshot.is_dir()):
        raise ValueError(f"No existing Python virtual environment at {destination}")
    with _install_lock(destination) as lock_options:
        if os.path.lexists(snapshot):
            _restore_installation(destination, snapshot)
        target = _python(destination)
        if not (destination / "pyvenv.cfg").is_file() or not target.is_file():
            raise ValueError(f"No existing Python virtual environment at {destination}")
        manifest = verify(bundle)
        _check_interpreter(target, manifest)
        entries = _installation_entries(bundle, destination, manifest)
        refreshed = _sources_to_reinstall(bundle, destination, manifest)
        reinstall_sources = [
            flag for name in refreshed
            for flag in ("--reinstall-package", name)
        ]
        clean = snapshot / "work"
        try:
            _save_installation(destination, snapshot, entries)
            clean.mkdir()
            if superseded := _superseded_distributions(manifest):
                _uv(
                    "pip", "uninstall", "--python", target, *superseded,
                    cwd=clean, **lock_options,
                )
            _uv(
                "pip", "install", "--python", target, "--offline", "--no-index", "--no-cache",
                "--find-links", bundle / "wheels", "--require-hashes", "--only-binary", ":all:",
                *reinstall_sources, "-r", bundle / "requirements.txt", cwd=clean, **lock_options,
            )
            checked = _qualify(destination, manifest, clean)
        except BaseException:
            if snapshot.is_dir():
                _restore_installation(destination, snapshot)
            raise
        _discard_install_snapshot(snapshot)
        return {**checked, "source_refresh": refreshed}


def _install(
    bundle: Path, destination: Path, python: str, manifest: dict,
    *, extras: dict[str, list[str]] | None = None,
) -> dict:
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new environment path")
    with TemporaryDirectory(prefix="wairu-preview-check-") as directory:
        clean = Path(directory)
        _uv(
            "venv",
            "--offline",
            "--no-python-downloads",
            "--python",
            python,
            clean / "interpreter",
            cwd=clean,
        )
        _check_interpreter(_python(clean / "interpreter"), manifest)
        # Create the venv at its final path so console script shebangs stay valid.
        destination.mkdir()
        try:
            _uv(
                "venv",
                "--offline",
                "--no-python-downloads",
                "--python",
                python,
                destination,
                cwd=clean,
            )
            target = _python(destination)
            lock_args = ("sync", bundle / "requirements.txt")
            if extras is not None:
                # Resolve the wheel metadata and requested extras using only
                # candidates already pinned by hash in the rebuilt wheelhouse.
                root_lock = clean / "qualification-requirements.txt"
                root_lock.write_text(_requirements(manifest["wheels"], extras), encoding="utf-8")
                lock_args = ("install", "--requirements", root_lock)
            _uv(
                "pip",
                *lock_args,
                "--python",
                target,
                "--offline",
                "--no-index",
                "--no-cache",
                "--find-links",
                bundle / "wheels",
                "--require-hashes",
                "--only-binary",
                ":all:",
                cwd=clean,
            )
            checked = _qualify(destination, manifest, clean)
        except BaseException:
            shutil.rmtree(destination)
            raise
    return checked


def _cached_release(releases: Path, identity: str, manifest: dict, clean: Path) -> Path | None:
    for release in sorted(releases.glob(f"{identity[:16]}-*")):
        if release.is_symlink() or not release.is_dir() or (release / "env").is_symlink():
            continue
        try:
            receipt = json.loads((release / "ready.json").read_text(encoding="utf-8"))
            if receipt != {"schema": PROFILE_SCHEMA, "bundle_sha256": identity}:
                continue
            _qualify(release / "env", manifest, clean)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError):
            continue
        return release
    return None


def use(bundle: Path, profile: Path, python: str) -> dict:
    """Select a verified release at a stable path after it passes its installed checks."""
    try:
        from fcntl import LOCK_EX, flock
    except ImportError as exc:
        raise ValueError("Preview profiles require a POSIX host") from exc

    manifest = verify(bundle)
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    profile.mkdir(parents=True, exist_ok=True)
    current, releases = profile / "current", profile / "releases"
    if releases.is_symlink():
        raise ValueError("The profile's releases directory must be local to the profile")
    releases.mkdir(exist_ok=True)
    with (profile / ".lock").open("a") as lock, TemporaryDirectory(prefix="wairu-profile-check-") as clean:
        flock(lock, LOCK_EX)
        if os.path.lexists(current) and (
            not current.is_symlink()
            or not re.fullmatch(r"releases/[0-9a-f]{16}-[a-zA-Z0-9_-]+/env", current.readlink().as_posix())
        ):
            raise ValueError("The profile's current path belongs to another installation")
        release = _cached_release(releases, identity, manifest, Path(clean))
        reused = release is not None
        if release is None:
            release = Path(mkdtemp(dir=releases, prefix=f"{identity[:16]}-"))
            try:
                _install(bundle, release / "env", python, manifest)
                (release / "ready.json").write_text(
                    json.dumps({"schema": PROFILE_SCHEMA, "bundle_sha256": identity}) + "\n", encoding="utf-8",
                )
            except BaseException:
                shutil.rmtree(release)
                raise
        target = release.relative_to(profile) / "env"
        if not current.is_symlink() or current.readlink() != target:
            with TemporaryDirectory(dir=profile, prefix=".select-") as selection:
                link = Path(selection) / "current"
                link.symlink_to(target, target_is_directory=True)
                link.replace(current)
    return {
        "launcher": str(current / "bin/wairu"), "environment": str(release / "env"),
        "bundle_sha256": identity, "reused": reused,
        "sources": {name: entry["commit"] for name, entry in manifest["sources"].items()},
    }


def _source_tree(repository: Path, source: Source, output: Path) -> str:
    revision = _run(
        [
            "git",
            "-C",
            repository,
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{source.ref}^{{commit}}",
        ],
        capture=True,
    )
    tree = f"{revision}:{source.subdir}" if source.subdir else revision
    archive = output.with_suffix(".tar")
    _run(["git", "-C", repository, "archive", "--format=tar", "--output", archive, tree])
    output.mkdir()
    if os.name == "nt" and hasattr(tarfile, "data_filter"):
        with tarfile.open(archive) as sources:
            sources.extractall(output, filter="data")
    else:
        _run(["tar", "-xf", archive, "-C", output])
    archive.unlink()
    return revision


def _source_ref_options(values: list[str]) -> dict[str, str]:
    refs = {}
    for value in values:
        name, separator, ref = value.partition("=")
        if not separator or not name:
            raise ValueError("Use --source-ref REPOSITORY=REF")
        if name in refs:
            raise ValueError(f"The preview source {name} was specified twice")
        refs[name] = ref
    return refs


def _selected_sources(refs: dict[str, str]) -> dict[str, Source]:
    if unknown := refs.keys() - SOURCES.keys():
        raise ValueError(f"Unknown preview source {', '.join(sorted(unknown))}")
    if any(not isinstance(ref, str) or not ref.strip() or ref != ref.strip() for ref in refs.values()):
        raise ValueError("Preview source refs must be nonempty Git revisions")
    return {name: replace(SOURCES[name], ref=ref) for name, ref in refs.items()}


def _build_source_wheel(
    scratch: Path, name: str, python: Path, *, offline: bool = False,
) -> Path:
    output = scratch / f"build-{name}"
    options = ("--offline", "--no-build-isolation", "--no-cache", "--no-python-downloads") if offline else ()
    _uv("build", "--wheel", "--python", python, "--out-dir", output, *options, scratch / name, cwd=scratch)
    (wheel,) = output.glob("*.whl")
    return wheel


def _download_avui_release(scratch: Path, python: Path, wheels: Path) -> Path:
    lock = scratch / "avui-release.txt"
    lock.write_text(f"avui=={AVUI_RELEASE['version']} --hash=sha256:{AVUI_RELEASE['sha256']}\n", encoding="utf-8")
    _run(
        [python, "-I", "-m", "pip", "--isolated", "download", "--no-cache-dir", "--require-hashes",
         "--only-binary=:all:", "--no-deps", "--index-url", "https://pypi.org/simple", "--dest", wheels, "-r", lock],
        cwd=scratch,
    )
    wheel = wheels / AVUI_RELEASE["wheel"]
    metadata = _wheel(wheel)
    if metadata != {"name": "avui", "version": AVUI_RELEASE["version"], "file": wheel.name,
                    "sha256": AVUI_RELEASE["sha256"]}:
        raise ValueError("The published AVUI wheel does not match the preview release pin")
    return wheel


def _publish_bundle(
    bundle: Path, destination: Path, python: Path, manifest: dict,
    *, extras: dict[str, list[str]] | None = None,
) -> None:
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (bundle / "requirements.txt").write_text(_requirements(manifest["wheels"]), encoding="utf-8")
    shutil.copyfile(Path(__file__), bundle / "preview.py")
    report = _install(bundle, bundle.parent / "qualification", str(python), verify(bundle), extras=extras)
    (bundle / "qualification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if destination.exists() or destination.is_symlink():
        raise ValueError("Bundle destination was created during the build")
    bundle.rename(destination)


def build(
    repositories: Path,
    destination: Path,
    python: str,
    wairu_ref: str | None = None,
    *,
    source_refs: dict[str, str] | None = None,
) -> dict:
    refs = dict(source_refs or {})
    if wairu_ref is not None:
        if "wairu" in refs:
            raise ValueError("Specify Wairu's revision with either --wairu-ref or --source-ref")
        refs["wairu"] = wairu_ref
    sources = {**SOURCES, **_selected_sources(refs)}
    published_avui = "avui" not in refs
    if published_avui:
        sources["wairu"] = replace(sources["wairu"], extras=f"{sources['wairu'].extras},next")
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new bundle directory")
    with TemporaryDirectory(dir=destination.parent, prefix=".wairu-preview-") as directory:
        scratch = Path(directory)
        bundle = scratch / "bundle"
        wheels = bundle / "wheels"
        wheels.mkdir(parents=True)
        commits = {
            name: source.ref if name == "avui" and published_avui else
            _source_tree(repositories / name, source, scratch / name)
            for name, source in sources.items()
        }
        resolver = scratch / "resolver"
        _uv("venv", "--seed", "--no-python-downloads", "--python", python, resolver, cwd=scratch)
        interpreter = _python(resolver)
        runtime = _interpreter(interpreter)
        # Use the pinned Windows binary when available. Other runtimes can
        # build AVUI's fixed Unicode data release from the pinned source.
        windows_wheel = (
            runtime["implementation"] == "CPython" and runtime["minor"] == [3, 11]
            and runtime["platform"] == "win-amd64"
        )
        unicode_package = UNICODE_WINDOWS_WHEEL if windows_wheel else UNICODE_SOURCE
        unicode_lock = scratch / "unicode-source.txt"
        unicode_lock.write_text(
            f"{unicode_package['requirement']} --hash=sha256:{unicode_package['sha256']}\n",
            encoding="utf-8",
        )
        _run(
            [
                interpreter,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "wheel",
                "--no-deps",
                "--require-hashes",
                "--only-binary" if windows_wheel else "--no-binary",
                "unicodedataplus",
                "--wheel-dir",
                wheels,
                "-r",
                unicode_lock,
            ],
            cwd=scratch,
        )
        projects = {}
        roots = []
        for name, source in sources.items():
            uses_release = name == "avui" and published_avui
            if uses_release:
                wheel = _download_avui_release(scratch, interpreter, wheels)
            else:
                built = _build_source_wheel(scratch, name, interpreter)
                wheel = wheels / built.name
                shutil.copyfile(built, wheel)
            distribution = source.distribution or name
            selected_extras = source.extras.split(",") if source.extras else []
            if _wheel(wheel, required_extras=selected_extras)["name"] != distribution:
                raise ValueError(f"Unexpected wheel built for {name}")
            extras = f"[{source.extras}]" if source.extras else ""
            roots.append(f"{distribution}{extras} @ {wheel.as_uri()}")
            projects[name] = {
                "commit": commits[name],
                "distribution": distribution,
                "wheel": wheel.name,
                "extras": selected_extras,
                **({"origin": "pypi"} if uses_release else {}),
            }
        _run(
            [
                interpreter,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "wheel",
                "--prefer-binary",
                "--find-links",
                wheels,
                "--wheel-dir",
                wheels,
                *roots,
            ],
            cwd=scratch,
        )
        locked = _wheels(wheels)
        manifest = {
            "schema": SCHEMA,
            "interpreter": runtime,
            "sources": projects,
            "source_distributions": [] if windows_wheel else [UNICODE_SOURCE],
            "wheels": locked,
        }
        _publish_bundle(bundle, destination, interpreter, manifest,
                        extras={project["distribution"]: project["extras"] for project in projects.values()})
    return manifest


def rebuild(
    base: Path, repositories: Path, destination: Path, python: Path, *, source_refs: dict[str, str],
) -> dict:
    selected = _selected_sources(source_refs)
    if not selected:
        raise ValueError("Select at least one --source-ref REPOSITORY=REF to rebuild")
    if destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(base.resolve()):
        raise ValueError("Choose a new bundle directory outside the base bundle")
    original = verify(base)
    runtime = _check_interpreter(python, original)
    projects = original["sources"].copy()
    distributions = _source_distributions(projects)
    extras = {}
    for name, project in projects.items():
        configured = SOURCES[name].extras
        requested = project.get("extras", configured.split(",") if configured else [])
        if not isinstance(requested, list) or any(
            not isinstance(extra, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", extra)
            for extra in requested
        ):
            raise ValueError(f"Invalid locked extras for {name}")
        extras[distributions[name]] = requested
    wairu_distribution = distributions["wairu"]
    if "avui" in selected and "next" in extras[wairu_distribution]:
        # Explicit source builds can carry AVUI's development version.
        extras[wairu_distribution] = [extra for extra in extras[wairu_distribution] if extra != "next"]
        projects["wairu"] = {**projects["wairu"], "extras": extras[wairu_distribution]}
    replacing = {distributions[name] for name in selected}
    reused = {wheel["name"]: wheel for wheel in original["wheels"] if wheel["name"] not in replacing}
    with TemporaryDirectory(dir=destination.parent, prefix=".wairu-preview-") as directory:
        scratch = Path(directory)
        bundle = scratch / "bundle"
        wheels = bundle / "wheels"
        wheels.mkdir(parents=True)
        commits = {
            name: _source_tree(repositories / name, source, scratch / name)
            for name, source in selected.items()
        }
        for wheel in reused.values():
            shutil.copyfile(base / "wheels" / wheel["file"], wheels / wheel["file"])
        for name, commit in commits.items():
            distribution = distributions[name]
            built = _build_source_wheel(scratch, name, python, offline=True)
            if _wheel(built, required_extras=extras[distribution])["name"] != distribution:
                raise ValueError(f"Wheel distribution changed for {name}; use a full preview build")
            if (wheels / built.name).exists():
                raise ValueError(f"Wheel filename already exists in the bundle: {built.name}")
            shutil.copyfile(built, wheels / built.name)
            projects[name] = {
                "commit": commit, "distribution": distribution, "wheel": built.name, "extras": extras[distribution],
            }
        locked = _wheels(wheels)
        if any(wheel != reused[wheel["name"]] for wheel in locked if wheel["name"] in reused):
            raise ValueError("A reused wheel changed while the base bundle was copied")
        manifest = {**original, "interpreter": runtime, "sources": projects, "wheels": locked}
        _publish_bundle(bundle, destination, python, manifest, extras=extras)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    builder = commands.add_parser(
        "build", help="Build a pinned wheelhouse and qualify it in a new environment"
    )
    builder.add_argument("bundle", type=Path)
    builder.add_argument("--repos", type=Path, default=Path("/av/repos"))
    builder.add_argument("--wairu-ref", help="Wairu revision to package (defaults to HEAD)")
    builder.add_argument(
        "--source-ref", action="append", default=[], metavar="REPOSITORY=REF",
        help="Build a source from another local Git revision (repeatable)",
    )
    builder.add_argument("--python", default="3.12")
    rebuilder = commands.add_parser(
        "rebuild", help="Rebuild selected source wheels offline against an existing preview lock"
    )
    rebuilder.add_argument("bundle", type=Path, help="Base bundle with verified wheels")
    rebuilder.add_argument("destination", type=Path, help="New bundle directory")
    rebuilder.add_argument("--repos", type=Path, default=Path("/av/repos"))
    rebuilder.add_argument("--source-ref", action="append", required=True, metavar="REPOSITORY=REF")
    rebuilder.add_argument(
        "--python", type=Path, default=Path(sys.executable), help="Python with the build backends installed"
    )
    github = commands.add_parser(
        "github-requirements", help="Print qualified GitHub requirements for an editable Wairu install"
    )
    github.add_argument(
        "--llmcore-extra", action="append", choices=SOURCES["llmcore"].extras.split(","),
        help="llmcore extra to install (repeatable, defaults to openai)",
    )
    github.add_argument(
        "--index-evidence", action="store_true", help="Include the qualified Semantiscan source revision",
    )
    github.add_argument("--avui", action="store_true", help="Include the pinned NEXT terminal from AVUI's Python project")
    verifier = commands.add_parser("verify", help="Verify wheel hashes and the exact lock")
    verifier.add_argument("bundle", type=Path)
    installed_verifier = commands.add_parser(
        "verify-existing", help="Verify installed project files and launchers against the bundle"
    )
    installed_verifier.add_argument("bundle", type=Path)
    installed_verifier.add_argument("destination", type=Path, nargs="?", default=LOCAL_ENVIRONMENT)
    installer = commands.add_parser("install", help="Create and check a new environment offline")
    installer.add_argument("bundle", type=Path)
    installer.add_argument("destination", type=Path)
    installer.add_argument("--python", default="3.12")
    in_place = commands.add_parser("install-existing", help="Install in an existing virtual environment")
    in_place.add_argument("bundle", type=Path)
    in_place.add_argument("destination", type=Path, nargs="?", default=LOCAL_ENVIRONMENT)
    selector = commands.add_parser("use", help="Select an offline preview at a stable local launch path")
    selector.add_argument("bundle", type=Path)
    selector.add_argument("profile", type=Path)
    selector.add_argument("--python", default="3.12")
    args = parser.parse_args()
    if args.action == "github-requirements":
        extras = ",".join(dict.fromkeys(args.llmcore_extra or ["openai"]))
        names = ("confy", "grimoire", "llmcore")
        if args.index_evidence:
            names += ("semantiscan",)
        if args.avui:
            names += ("avui",)
        for name in names:
            source = SOURCES[name]
            distribution = source.distribution or name
            requirement = f"{distribution}[{extras}]" if name == "llmcore" else distribution
            subdir = f"#subdirectory={source.subdir}" if source.subdir else ""
            print(f"{requirement} @ git+https://github.com/araray/{name}.git@{source.ref}{subdir}")
        return 0

    bundle = args.bundle.resolve()
    try:
        if args.action == "build":
            source_refs = _source_ref_options(args.source_ref)
            result = build(args.repos.resolve(), bundle, args.python, args.wairu_ref, source_refs=source_refs)
        elif args.action == "rebuild":
            result = rebuild(
                bundle, args.repos.resolve(), args.destination.absolute(), args.python.absolute(),
                source_refs=_source_ref_options(args.source_ref),
            )
        elif args.action == "install":
            result = install(bundle, args.destination.absolute(), args.python)
        elif args.action == "install-existing":
            result = install_existing(bundle, args.destination.absolute())
        elif args.action == "verify-existing":
            result = verify_existing(bundle, args.destination.absolute())
        elif args.action == "use":
            result = use(bundle, args.profile.absolute(), args.python)
        else:
            result = verify(bundle)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Preview {args.action} failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
