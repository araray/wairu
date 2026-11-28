"""Build, verify, install, or select a wheel bundle for the local Wairu preview."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import BadZipFile, ZipFile

SCHEMA = "wairu.preview.bundle.v1"
PROFILE_SCHEMA = "wairu.preview.profile.v1"
LOCAL_ENVIRONMENT = Path("/av/venvs/wairu")
UNICODE_SOURCE = {
    "requirement": "unicodedataplus==15.1.0",
    "sha256": "df075018c0d901eac0153e54401ec4d72d44c2fec3543aae73ab203627307b04",
}


@dataclass(frozen=True)
class Source:
    ref: str
    subdir: str = ""
    extras: str = ""


SOURCES = {
    "avui": Source("3fa7bcfd22bc9395f2cd7edfa221a3b5587a21d0", "python"),
    "confy": Source("0a58bd81b7a019e9a152cd01fe59bdd15c7e5333"),
    "grimoire": Source("f140f596e30f568f9b7987edfdd51d7a072e7bcd"),
    "llmcore": Source("74e6340f58eb6fb74561ec335b5b8ce91cc99705",
                      extras="anthropic,chromadb,kimi,openai,openrouter,sandbox-docker"),
    "semantiscan": Source("749e694b86af02d4601b15eb3875769422edc5ad"),
    "wairu": Source("HEAD", extras="acp,index-evidence,mcp"),
}


def _run(args, *, cwd: Path | None = None, capture: bool = False, env: dict | None = None) -> str:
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
                "-c",
                "import json, platform, sys, sysconfig; "
                "print(json.dumps(dict(implementation=platform.python_implementation(), "
                "version=platform.python_version(), minor=list(sys.version_info[:2]), "
                "platform=sysconfig.get_platform(), abi=sysconfig.get_config_var('SOABI'))))",
            ],
            capture=True,
        )
    )


def _wheel(path: Path) -> dict:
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
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"name": name, "version": version, "file": path.name, "sha256": digest}


def _wheels(folder: Path) -> list[dict]:
    wheels = sorted(
        (_wheel(path) for path in folder.glob("*.whl")), key=lambda wheel: wheel["name"]
    )
    names = {wheel["name"] for wheel in wheels}
    if len(wheels) != len(names) or not SOURCES.keys() <= names:
        raise ValueError(
            "The wheelhouse must contain one wheel per distribution and all six source packages"
        )
    return wheels


def _requirements(wheels: list[dict]) -> str:
    return "".join(
        f"{wheel['name']}=={wheel['version']} --hash=sha256:{wheel['sha256']}\n" for wheel in wheels
    )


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
    if any(source.get("wheel") != files[name] for name, source in sources.items()):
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
        "XDG_CONFIG_HOME": str(clean / "config"),
        "XDG_DATA_HOME": str(clean / "data"),
    }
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
    if (checked.get("ready") is not True or checked["packages"] != {
        wheel["name"]: wheel["version"] for wheel in manifest["wheels"] if wheel["name"] in SOURCES
    }):
        raise ValueError("Installed packages do not match the preview report")
    return checked


def install(bundle: Path, destination: Path, python: str) -> dict:
    return _install(bundle, destination, python, verify(bundle))


def _check_interpreter(target: Path, manifest: dict) -> None:
    selected = _interpreter(target)
    pins = ("implementation", "minor", "platform", "abi")
    if any(selected[key] != manifest["interpreter"][key] for key in pins):
        raise ValueError("Selected Python is incompatible with the wheelhouse interpreter or platform")


def install_existing(bundle: Path, destination: Path) -> dict:
    """Install a verified preview into the selected Python environment."""
    manifest = verify(bundle)
    target = _python(destination)
    if not (destination / "pyvenv.cfg").is_file() or not target.is_file():
        raise ValueError(f"No existing Python virtual environment at {destination}")
    _check_interpreter(target, manifest)
    reinstall_sources = [flag for name in SOURCES for flag in ("--reinstall-package", name)]
    with TemporaryDirectory(prefix=".wairu-install-", dir=destination) as directory:
        clean = Path(directory)
        _uv(
            "pip", "install", "--python", target, "--offline", "--no-index", "--no-cache",
            "--find-links", bundle / "wheels", "--require-hashes", "--only-binary", ":all:",
            *reinstall_sources, "-r", bundle / "requirements.txt", cwd=clean,
        )
        return _qualify(destination, manifest, clean)


def _install(bundle: Path, destination: Path, python: str, manifest: dict) -> dict:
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
            _uv(
                "pip",
                "sync",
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
                bundle / "requirements.txt",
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
    _run(["tar", "-xf", archive, "-C", output])
    archive.unlink()
    return revision


def _patch_llmcore(source: Path, wairu_source: Path) -> str | None:
    patches = sorted((wairu_source / "deploy/patches").glob("llmcore-*.patch"))
    if not patches:
        return None
    digest = hashlib.sha256()
    for patch in patches:
        _run(["git", "apply", "--whitespace=error-all", patch], cwd=source)
        digest.update(patch.read_bytes())
    return digest.hexdigest()


def build(repositories: Path, destination: Path, python: str, wairu_ref: str) -> dict:
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new bundle directory")
    with TemporaryDirectory(dir=destination.parent, prefix=".wairu-preview-") as directory:
        scratch = Path(directory)
        bundle = scratch / "bundle"
        wheels = bundle / "wheels"
        wheels.mkdir(parents=True)
        resolver = scratch / "resolver"
        _uv("venv", "--seed", "--no-python-downloads", "--python", python, resolver, cwd=scratch)
        interpreter = _python(resolver)
        runtime = _interpreter(interpreter)
        # AVUI uses a fixed Unicode data release whose wheels do not cover this ABI.
        unicode_lock = scratch / "unicode-source.txt"
        unicode_lock.write_text(
            f"{UNICODE_SOURCE['requirement']} --hash=sha256:{UNICODE_SOURCE['sha256']}\n",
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
                "--no-binary",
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
        wairu_source = Source(wairu_ref, extras=SOURCES["wairu"].extras)
        wairu_commit = _source_tree(repositories / "wairu", wairu_source, scratch / "wairu")
        for name, source in {
            **SOURCES,
            "wairu": wairu_source,
        }.items():
            path = scratch / name
            commit = wairu_commit if name == "wairu" else _source_tree(repositories / name, source, path)
            patch_digest = _patch_llmcore(path, scratch / "wairu") if name == "llmcore" else None
            output = scratch / f"build-{name}"
            _uv("build", "--wheel", "--python", interpreter, "--out-dir", output, path, cwd=scratch)
            (built,) = output.glob("*.whl")
            wheel = wheels / built.name
            shutil.copyfile(built, wheel)
            if _wheel(wheel)["name"] != name:
                raise ValueError(f"Unexpected wheel built for {name}")
            extras = f"[{source.extras}]" if source.extras else ""
            roots.append(f"{name}{extras} @ {wheel.as_uri()}")
            projects[name] = {
                "commit": commit,
                "wheel": wheel.name,
                "extras": source.extras.split(",") if source.extras else [],
                **({"patch_sha256": patch_digest} if patch_digest else {}),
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
            "source_distributions": [UNICODE_SOURCE],
            "wheels": locked,
        }
        (bundle / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (bundle / "requirements.txt").write_text(_requirements(locked), encoding="utf-8")
        shutil.copyfile(Path(__file__), bundle / "preview.py")
        report = install(bundle, scratch / "qualification", str(interpreter))
        (bundle / "qualification.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if destination.exists() or destination.is_symlink():
            raise ValueError("Bundle destination was created during the build")
        bundle.rename(destination)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    builder = commands.add_parser(
        "build", help="Build a pinned wheelhouse and qualify it in a new environment"
    )
    builder.add_argument("bundle", type=Path)
    builder.add_argument("--repos", type=Path, default=Path("/av/repos"))
    builder.add_argument("--wairu-ref", default="HEAD")
    builder.add_argument("--python", default="3.12")
    verifier = commands.add_parser("verify", help="Verify wheel hashes and the exact lock")
    verifier.add_argument("bundle", type=Path)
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
    bundle = args.bundle.resolve()
    try:
        if args.action == "build":
            result = build(args.repos.resolve(), bundle, args.python, args.wairu_ref)
        elif args.action == "install":
            result = install(bundle, args.destination.absolute(), args.python)
        elif args.action == "install-existing":
            result = install_existing(bundle, args.destination.absolute())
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
