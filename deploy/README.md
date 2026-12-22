# Wairu Deployment

This directory contains the local preview installer and deployment files for
running Wairu as a system service.

## Install the pinned preview

Build from the Wairu checkout with its source dependencies available
under `/av/repos`. The builder uses the Python that will run Wairu. It needs
`uv`, Git, `tar` and a C compiler for AVUI's pinned Unicode dependency.

```sh
(
    preview_root=$(mktemp -d /media/araray/merlin/sandbox/wairu/.preview.XXXXXXXX)
    export TMPDIR="$preview_root" XDG_CACHE_HOME="$preview_root/cache"
    /av/venvs/wairu/bin/python deploy/preview.py build "$preview_root/bundle" \
        --python /av/venvs/wairu/bin/python
    /av/venvs/wairu/bin/python deploy/preview.py install-existing "$preview_root/bundle"
)
/av/venvs/wairu/bin/wairu run --record-turns
```

The bundle contains the installer, source commit manifest, SHA-256 lock,
runtime wheels and the clean-install check report. The builder archives
committed sources, including Wairu `HEAD` by default. It downloads the
published AVUI `1.0.0rc1` wheel by its pinned hash and qualifies the
`next` extra against the locked wheels. Use `--wairu-ref` to
select a specific committed Wairu revision. Copy the whole bundle to install
on a compatible host with `uv` and the matching Python version. To check the wheel
bytes before installing, run `python BUNDLE/preview.py verify BUNDLE`.

To qualify a local library revision, add `--source-ref llmcore=refs/heads/main`
to the build command. Repeat `--source-ref REPOSITORY=REF` for each checkout
you want to select. The builder resolves each selected Git ref before
dependency resolution and records the exact commits in the bundle. An
explicit `--source-ref avui=REF` uses the selected AVUI checkout and
qualifies its capabilities with the base Wairu extras. The separate
`github-requirements` command uses the published dependency pins.

For Wairu 0.5.1, the default bundle and GitHub requirements select Confy
0.4.7, Grimoire 0.4.5 and llmcore 0.57.0. To qualify a newer local
llmcore commit with the same version number, pass its exact source ref.

### Include the AVUI terminal in an editable install

For the published AVUI release with an editable Wairu checkout, install
the `next` extra with the Git-pinned Wairu dependencies.

```sh
python deploy/preview.py github-requirements > next-requirements.txt
python -m pip install -r next-requirements.txt -e '.[next]'
python -m wairu.preview_check --editable --avui
```

For a pinned AVUI source checkout, include `--avui` in the generated
requirements and install the base editable Wairu package.

```sh
python deploy/preview.py github-requirements --avui > next-requirements.txt
python -m pip install -r next-requirements.txt -e .
python -m wairu.preview_check --editable --avui
wairu-next
```

Combine `--avui` with `--index-evidence` on both the requirements and check commands when using Semantiscan. The AVUI requirement names the exact commit and the Python subdirectory. Check `avui_workflow` and `avui_next_views` in the report. The second check compiles the registered themes and arranges a picker with Farol selected, ensuring the first row is visible. For a separate editable AVUI checkout, use [the branch installer](../docs/guides/getting-started.md#install-the-four-next-views).

The preview starts both installed launchers with `--version` and checks
their reported version against the distribution metadata. It reports a
stale editable installation under
`editable_metadata_issues`. A source checkout can advance while Python
still loads older distribution metadata. Reinstall the editable checkout
with its current dependencies, then rerun the preview check.

### Rebuild selected source wheels offline

Use `rebuild` to test a committed Wairu or library change against the same
runtime dependencies as a verified preview bundle. Pass a Python executable
that matches the base bundle's minor version, ABI and platform and already
has the selected projects' build backends installed.

```sh
/av/venvs/wairu/bin/python deploy/preview.py rebuild "$base_bundle" "$new_bundle" \
    --source-ref llmcore=refs/heads/main
```

Repeat `--source-ref REPOSITORY=REF` to rebuild multiple packages together.
The new bundle copies every other wheel byte for byte and records a fresh
lock and qualification report. Qualification resolves the recorded extras
against the locked wheels before running the installed capability checks.
When rebuilding AVUI from an explicit source, the report qualifies its
terminal capabilities and the base Wairu extras.
If a change requires a distribution or version absent from the lock, use
`build` to produce a new lock. The destination is created only after
qualification passes.

### Windows pinned preview

Use Windows x64, CPython 3.11, Git and `uv` on the build machine. Place
the six repositories at the commits listed in `deploy/preview.py` under
one parent directory. The builder uses the pinned Windows wheel for
AVUI's Unicode tables. The qualified bundle can be copied to a Windows
machine with the same Python minor version and architecture.

```powershell
$PreviewPython = py -3.11 -c "import sys; print(sys.executable)"
& $PreviewPython .\deploy\preview.py build C:\Dev\WairuBundle --repos C:\Dev\src --python $PreviewPython
& $PreviewPython C:\Dev\WairuBundle\preview.py install C:\Dev\WairuBundle C:\Dev\WairuPreview --python $PreviewPython
& C:\Dev\WairuPreview\Scripts\wairu.exe --version
```

Build resolves dependencies online. Install verifies the wheel hashes
and runs the capability checks offline. On Windows, use `install` for a
new environment or `install-existing` to refresh a dedicated preview
environment. The preview includes the llmcore feedback hooks used by
recorded coding and `read_tool_output`.

### Update an installed preview

`install-existing BUNDLE` installs and checks the bundle in `/av/venvs/wairu`.
An explicit destination can select another existing virtual environment.
Use an idle environment for an in-place upgrade. The installer keeps the
previous package files, launchers and wheel data until the new build passes
its checks. A failed upgrade restores those files. After an interrupted
upgrade, the next `install-existing` call recovers the previous installation
before applying its bundle. An installation worker that is still running
holds the environment lock until it exits.

The installer compares the bundled source wheels with their installed
files and generated launchers before it requests reinstalls. Matching
packages stay in place. Changed or missing files trigger a refresh even
when the version number matches. The JSON result lists the distributions
selected for refresh in `source_refresh`. Dependency and capability
checks still run after each upgrade.

When the bundle switches between legacy and `namandu-*` distributions,
the installer removes the superseded distribution inside the same rollback
boundary. An existing environment can also contain companion tools such as
agent-lens. Make sure the selected bundle and those tools agree on the
distribution names. A failed dependency check restores the prior installation.

`install BUNDLE ENV` creates a new environment at the selected path.
`use BUNDLE PROFILE` selects an offline release under an explicit profile path.

Build long-running test environments independently from the verified
wheelhouse. A writable overlay backed by the daily environment can lose
package files when the daily environment is upgraded. On Linux, test runners
can bind the independently installed tree read-only at the virtual environment
path used by the launchers.

Run `verify-existing BUNDLE ENV` before and after a test run to compare
the installed project wheels and launchers with the bundle. The command
exits with an error naming any distribution it cannot verify and leaves the
environment untouched. Run the dependency check and capability probes
separately when qualifying an installation.

The preview checks the bundled council verifier role, guarded llmcore APIs,
saved tool stream cutoffs, OpenRouter usage trailers, request observers, the
AVUI workflow client, indexed evidence and MCP. It also negotiates an ACP v1
handshake with editor file-read support. The llmcore wheel comes from the
recorded producer commit.
Use `/av/venvs/wairu/bin/wairu acp` as the editor’s stdio command.

The pinned llmcore build enables `ContextRecovery` for saved streams on Kimi
and DeepSeek destinations. A guarded pool checks
every member's capability and destination revision. The native adapter
measures the serialized messages and tool schemas before spending admission.
It recognizes SDK HTTP 400 `context_length_exceeded` before a stream opens.
That receipt permits a smaller request on the same member. The retry uses the
member's pool parameters, normal routing eligibility and transforms, and a
fresh reservation. The original spending attempt stays unknown. A partial
stream or other error follows ordinary guarded recovery.

## Quick Start

```bash
# Install wairu in a virtualenv
python -m venv /opt/wairu
/opt/wairu/bin/pip install wairu[all]

# Run the installer
sudo ./install.sh --user $(whoami) --goal "Monitor my project"

# Configure API keys
sudo nano /etc/wairu/env

# Start the service
sudo systemctl enable --now wairu
```

## Files

| File | Description |
|------|-------------|
| `wairu.service` | systemd unit file (production-hardened) |
| `install.sh` | Automated installation script |
| `preview.py` | Local preview bundle builder, verifier, offline installer and profile selector |

## Service Management

```bash
# Status
sudo systemctl status wairu

# Logs
journalctl -u wairu -f

# Stop/restart
sudo systemctl stop wairu
sudo systemctl restart wairu

# Override settings
sudo systemctl edit wairu
```

## Raspberry Pi Notes

For Raspberry Pi deployments, consider reducing resource limits:

```ini
# sudo systemctl edit wairu
[Service]
MemoryMax=2G
MemoryHigh=1G
CPUQuota=60%
```

The ResourceMonitor in llmcore automatically tracks CPU temperature on
Raspberry Pi via `/sys/class/thermal/` and will throttle when the SoC
exceeds configured thresholds.

## Security

The systemd unit applies security hardening:
- `NoNewPrivileges=true` — no privilege escalation
- `ProtectSystem=strict` — read-only filesystem except explicit paths
- `ProtectHome=read-only` — no home directory writes except data dirs
- `PrivateTmp=true` — isolated /tmp
- Restricted kernel access and namespaces

To allow Docker sandbox access, add to your override:

```ini
[Service]
ReadWritePaths=/var/run/docker.sock
```
