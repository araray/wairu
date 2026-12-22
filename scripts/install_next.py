#!/usr/bin/env python3
"""Clone Wairu NEXT and its dependencies from GitHub and install them in a venv."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tomllib
import venv
from pathlib import Path
from tempfile import TemporaryDirectory

BRANCHES = {"confy": "main", "grimoire": "main", "llmcore": "main", "wairu": "main"}
RENAMED = ("confy", "grimoire", "llmcore")


def run(args: list[str], *, capture: bool = False) -> str:
    result = subprocess.run(args, check=True, encoding="utf-8", stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else ""


def switch_merged_wairu_checkout(repo: list[str], path: Path, tracking: str) -> None:
    """Move a clean installation off the retired NEXT branch."""
    if run([*repo, "status", "--porcelain"], capture=True):
        raise ValueError(f"{path} has local changes. Save them before moving the Wairu checkout to main.")
    has_main = subprocess.run([*repo, "show-ref", "--verify", "--quiet", "refs/heads/main"], check=False).returncode == 0
    for revision in ("HEAD", "refs/heads/main") if has_main else ("HEAD",):
        if subprocess.run([*repo, "merge-base", "--is-ancestor", revision, tracking], check=False).returncode != 0:
            raise ValueError(f"{path} has commits outside the downloaded main. Review those commits before switching.")

    print(f"Moving {path} to main", flush=True)
    # Older installer clones only fetched feature/wairu-next. Include main in
    # their normal Git fetch as well as in this invocation's explicit fetch.
    run([*repo, "remote", "set-branches", "--add", "origin", "main"])
    if has_main:
        run([*repo, "switch", "main"])
    else:
        run([*repo, "switch", "--create", "main", "--track", tracking])


def check_distribution(name: str, pyproject: str, installed: set[str]) -> set[str]:
    distribution = tomllib.loads(pyproject)["project"]["name"]
    other_names = {name, f"namandu-{name}"} - {distribution}
    if conflicting := sorted(other_names & installed):
        names = ", ".join(conflicting)
        raise ValueError(
            f"The virtual environment contains {names}, which shares imports with {distribution}. "
            "Choose a new installation directory for this editable upgrade."
        )
    return other_names


def checkout(
    git: list[str], name: str, branch: str, path: Path, *,
    use_ssh: bool = False, installed: set[str] | None = None,
) -> None:
    https = f"https://github.com/araray/{name}.git"
    ssh = f"git@github.com:araray/{name}.git"
    url = ssh if use_ssh else https
    check_name = installed and name in RENAMED
    if not path.exists():
        print(f"Cloning {name} [{branch}]", flush=True)
        run([*git, "clone", "--single-branch", "--branch", branch, "--", url, str(path)])
        if check_name:
            check_distribution(name, (path / "pyproject.toml").read_text(encoding="utf-8"), installed)
        return

    if not (path / ".git").exists():
        raise ValueError(f"{path} already exists. Choose a directory for the GitHub checkout.")
    repo = [*git, "-C", str(path)]
    # Read the stored URL rather than an effective URL rewritten by Git's insteadOf rules.
    origin = run([*repo, "config", "--get", "remote.origin.url"], capture=True)
    if origin.removesuffix(".git") not in (https.removesuffix(".git"), ssh.removesuffix(".git")):
        raise ValueError(f"{path} has a different origin. Expected {https} or {ssh}.")
    current = run([*repo, "branch", "--show-current"], capture=True)
    moving_to_main = name == "wairu" and current == "feature/wairu-next" and branch == "main"
    if current != branch and not moving_to_main:
        raise ValueError(f"{path} is on {current or 'a detached HEAD'}. Switch to {branch} or use another directory.")

    print(f"Fetching {name} [{branch}]", flush=True)
    tracking = f"refs/remotes/origin/{branch}"
    run([*repo, "fetch", "--no-tags", url, f"refs/heads/{branch}:{tracking}"])
    if check_name:
        incoming = run([*repo, "show", f"{tracking}:pyproject.toml"], capture=True)
        check_distribution(name, incoming, installed)
    if moving_to_main:
        switch_merged_wairu_checkout(repo, path, tracking)
    run([*repo, "merge", "--ff-only", tracking])
    if check_name:
        check_distribution(name, (path / "pyproject.toml").read_text(encoding="utf-8"), installed)


def virtualenv_python(path: Path) -> Path:
    executable = path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not executable.is_file():
        if path.exists() and not (path / "pyvenv.cfg").is_file():
            raise ValueError(f"{path} already exists. Choose a directory for the virtual environment.")
        print(f"Creating virtual environment at {path}", flush=True)
        venv.EnvBuilder(with_pip=True).create(path)
    if not (path / "pyvenv.cfg").is_file():
        raise ValueError(f"{path} is missing pyvenv.cfg.")
    probe = run([str(executable), "-I", "-c",
                 "import importlib.util, json, sys; "
                 "print(json.dumps([sys.prefix, list(sys.version_info[:2]), "
                 "importlib.util.find_spec('pip') is not None]))"], capture=True)
    prefix, version, has_pip = json.loads(probe)
    if Path(prefix).resolve() != path.resolve():
        raise ValueError(f"{executable} does not belong to the requested virtual environment.")
    if version < [3, 11]:
        raise ValueError(f"{path} uses Python {version[0]}.{version[1]}. Choose a Python 3.11+ environment.")
    if not has_pip:
        run([str(executable), "-I", "-m", "ensurepip", "--upgrade"])
    return executable


def check_runtime(python: Path, *, avui: bool = False) -> None:
    result = subprocess.run(
        [str(python), "-I", "-m", "wairu.preview_check", "--editable", *(["--avui"] if avui else [])],
        capture_output=True, encoding="utf-8", check=False,
    )
    try:
        report = json.loads(result.stdout)
        ready = report["ready"] is True
        unavailable = [name for name, version in report["packages"].items() if version is None]
        unavailable.extend(name for name, check in report["capabilities"].items()
                           if check["status"] != "available")
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("Could not run the editable runtime check. Use a Wairu branch that includes it.") from error
    if issues := report.get("editable_metadata_issues"):
        names = ", ".join(issues)
        raise ValueError(f"The editable installation metadata differs from its source for {names}. Rerun the installer.")
    if result.returncode or not ready or unavailable:
        missing = ", ".join(unavailable) or "probe failed"
        raise ValueError(
            f"The selected branches lack required Wairu capabilities ({missing}). "
            "Choose compatible branches with the --NAME-branch options and rerun the installer."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("wairu-next"),
                        help="Where to keep the checkouts and .venv (default: ./wairu-next)")
    for name, branch in BRANCHES.items():
        parser.add_argument(f"--{name}-branch", default=branch, help=f"GitHub branch (default: {branch})")
    parser.add_argument("--with-avui", action="store_true", help="Include the illustrated NEXT terminal from AVUI main")
    parser.add_argument("--avui-branch", help="Include the terminal from this AVUI branch instead")
    parser.add_argument("--ssh", action="store_true", help="Use GitHub SSH for Wairu and AVUI")
    parser.add_argument("--llmcore-extras", default="openai",
                        help="Comma-separated llmcore extras (default: openai, use an empty value for a base install)")
    args = parser.parse_args()

    if sys.version_info < (3, 11):
        parser.error("Run this installer with Python 3.11 or newer.")
    if not (git_executable := shutil.which("git")):
        parser.error("Install Git and make sure it is on PATH.")
    git = [git_executable, "-c", "core.longpaths=true"] if os.name == "nt" else [git_executable]
    directory = args.directory.expanduser().resolve()

    try:
        branches = {name: getattr(args, f"{name}_branch") for name in BRANCHES}
        if args.with_avui or args.avui_branch is not None:
            branches["avui"] = args.avui_branch if args.avui_branch is not None else "main"
        for branch in branches.values():
            if branch.startswith("-"):
                raise ValueError(f"Invalid Git branch {branch!r}.")
            run([*git, "check-ref-format", f"refs/heads/{branch}"])
        directory.mkdir(parents=True, exist_ok=True)
        environment = directory / ".venv"
        installed = set()
        if (environment / "pyvenv.cfg").is_file():
            python = virtualenv_python(environment)
            packages = json.loads(run([str(python), "-I", "-m", "pip", "list", "--format=json"], capture=True))
            installed = {entry["name"].lower().replace("_", "-") for entry in packages}
        for name, branch in branches.items():
            checkout(
                git, name, branch, directory / name, use_ssh=args.ssh and name in {"wairu", "avui"},
                installed=installed,
            )

        python = virtualenv_python(environment)
        pip = [str(python), "-I", "-m", "pip"]
        editables = []
        excluded_distributions = set()
        for name in branches:
            if name in RENAMED:
                project = (directory / name / "pyproject.toml").read_text(encoding="utf-8")
                excluded_distributions.update(check_distribution(name, project, installed))
            extras = args.llmcore_extras if name == "llmcore" else ""
            source = directory / name / "python" if name == "avui" else directory / name
            editables.extend(["-e", f"{source}[{extras}]" if extras else str(source)])
        with TemporaryDirectory(prefix=".wairu-editable-", dir=environment) as temporary:
            constraints = Path(temporary) / "single-owner.txt"
            # Constraints do not request installation. These conflicting pins
            # make resolution fail if a selected branch needs a second owner.
            constraints.write_text(
                "".join(f"{name}==0,!=0\n" for name in sorted(excluded_distributions)),
                encoding="utf-8",
            )
            run([*pip, "install", "-c", str(constraints), *editables])
        run([*pip, "check"])

        launcher = python.with_name("wairu-next.exe" if os.name == "nt" else "wairu-next")
        if not launcher.is_file():
            raise ValueError(f"Wairu did not install its launcher at {launcher}.")
        check_runtime(python, avui="avui" in branches)
        print(f"Wairu NEXT launcher: {launcher}")
        return 0
    except subprocess.CalledProcessError as error:
        print(f"Installation stopped after a command returned exit code {error.returncode}.", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"Installation stopped. {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
