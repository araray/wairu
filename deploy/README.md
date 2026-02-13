# Wairu Deployment

This directory contains deployment artifacts for running Wairu as a system service.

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
