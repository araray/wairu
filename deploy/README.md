# Wairu Deployment

This directory contains the local preview installer and deployment files for
running Wairu as a system service.

## Install the pinned preview

Build from a checkout of Wairu with the six source repositories available
under a common directory. Use a local Python 3.12, `uv`, Git, `tar` and a C
compiler for AVUI's pinned Unicode dependency. The builder resolves runtime
dependencies and builds missing wheels. The qualified target is Linux x86-64.

```sh
preview_root=$(mktemp -d /tmp/wairu-preview-XXXXXXXX)
python deploy/preview.py build "$preview_root/bundle" --repos /av/repos --python 3.12
python "$preview_root/bundle/preview.py" install "$preview_root/bundle" "$preview_root/env" --python 3.12
"$preview_root/env/bin/wairu-preview-check"
```

The bundle contains the installer, source commit manifest, SHA-256 lock,
runtime wheels and the clean-install check report. The builder archives
committed sources, including Wairu `HEAD` by default. Use `--wairu-ref` to
select a specific committed Wairu revision. Copy the whole bundle to install
on a compatible host with `uv` and its own Python 3.12. To check the wheel
bytes before installing, run `python BUNDLE/preview.py verify BUNDLE`.

Installation uses a new environment and a local wheelhouse. The preview check
can bind the bundled council verifier role, check guarded llmcore APIs and
construct the AVUI workflow client. It also checks the indexed evidence and
MCP dependencies. Configure a provider separately for interactive use, then
launch `ENV/bin/wairu run --tui-backend avui` in a workspace.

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
| `preview.py` | Local preview bundle builder, verifier and offline installer |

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
