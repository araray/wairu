#!/usr/bin/env bash
# deploy/install.sh — Install wairu as a systemd service
#
# Usage:
#   sudo ./install.sh [--user USERNAME] [--goal "Your goal"]
#
# This script:
#   1. Creates /etc/wairu/ config directory
#   2. Installs the systemd unit file
#   3. Optionally writes an environment file with API keys
#   4. Enables and starts the service
#
# Prerequisites:
#   - wairu must be installed (pip install wairu)
#   - systemd (Linux)
#   - Root or sudo access

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_FILE="${SCRIPT_DIR}/wairu.service"
SYSTEMD_DIR="/etc/systemd/system"
CONFIG_DIR="/etc/wairu"
ENV_FILE="${CONFIG_DIR}/env"

# Defaults
WAIRU_USER="${USER:-wairu}"
WAIRU_GOAL=""

# --- Argument parsing ---
while [[ $# -gt 0 ]]; do
    case $1 in
        --user)
            WAIRU_USER="$2"
            shift 2
            ;;
        --goal)
            WAIRU_GOAL="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: sudo $0 [--user USERNAME] [--goal \"Your goal\"]"
            echo ""
            echo "Options:"
            echo "  --user USERNAME   System user to run wairu as (default: \$USER)"
            echo "  --goal GOAL       Primary goal for autonomous operation"
            echo ""
            echo "After installation, configure API keys in ${ENV_FILE}"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# --- Preflight checks ---
if [[ $EUID -ne 0 ]]; then
    echo "Error: This script must be run as root (use sudo)."
    exit 1
fi

if [[ ! -f "${SERVICE_FILE}" ]]; then
    echo "Error: Service file not found: ${SERVICE_FILE}"
    exit 1
fi

if ! command -v wairu &> /dev/null; then
    echo "Warning: 'wairu' command not found in PATH."
    echo "Make sure wairu is installed: pip install wairu"
fi

if ! id "${WAIRU_USER}" &> /dev/null; then
    echo "Error: User '${WAIRU_USER}' does not exist."
    echo "Create it with: sudo useradd -r -s /bin/bash -m ${WAIRU_USER}"
    exit 1
fi

# --- Install ---
echo "=== Installing Wairu Daemon ==="

# 1. Create config directory
echo "Creating ${CONFIG_DIR}..."
mkdir -p "${CONFIG_DIR}"
chmod 755 "${CONFIG_DIR}"

# 2. Write environment file (only if it doesn't exist)
if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Creating ${ENV_FILE}..."
    cat > "${ENV_FILE}" << ENVEOF
# Wairu Daemon Environment Configuration
#
# API keys — uncomment and fill in the providers you use:
# OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...
# GOOGLE_API_KEY=AI...
# DEEPSEEK_API_KEY=sk-...

# Goal for autonomous operation
WAIRU_GOAL="${WAIRU_GOAL:-Monitor and assist with development tasks}"

# Resource limits
WAIRU_MAX_ITERATIONS=1000
WAIRU_MAX_COST=50.0

# Daemon IPC
WAIRU_DAEMON_SOCKET=/tmp/wairu.sock
WAIRU_DAEMON_PID_FILE=/tmp/wairu.pid
ENVEOF
    chmod 600 "${ENV_FILE}"
    chown "${WAIRU_USER}:${WAIRU_USER}" "${ENV_FILE}" 2>/dev/null || true
    echo "  → Edit ${ENV_FILE} to add your API keys"
else
    echo "  → ${ENV_FILE} already exists, skipping"
fi

# 3. Install systemd unit
echo "Installing systemd service..."
cp "${SERVICE_FILE}" "${SYSTEMD_DIR}/wairu@.service"

# Also install a non-templated version with the specified user
sed "s/%i/${WAIRU_USER}/g" "${SERVICE_FILE}" > "${SYSTEMD_DIR}/wairu.service"

# 4. Create data directories
WAIRU_HOME="$(eval echo "~${WAIRU_USER}")"
mkdir -p "${WAIRU_HOME}/.local/share/wairu"
mkdir -p "${WAIRU_HOME}/.local/share/llmcore"
chown -R "${WAIRU_USER}:${WAIRU_USER}" "${WAIRU_HOME}/.local/share/wairu" 2>/dev/null || true
chown -R "${WAIRU_USER}:${WAIRU_USER}" "${WAIRU_HOME}/.local/share/llmcore" 2>/dev/null || true

# 5. Reload and enable
echo "Reloading systemd..."
systemctl daemon-reload

echo ""
echo "=== Installation Complete ==="
echo ""
echo "Next steps:"
echo "  1. Edit API keys:     sudo nano ${ENV_FILE}"
echo "  2. Enable and start:  sudo systemctl enable --now wairu"
echo "  3. Check status:      sudo systemctl status wairu"
echo "  4. View logs:         journalctl -u wairu -f"
echo ""
echo "Or use the template variant for a specific user:"
echo "  sudo systemctl enable --now wairu@${WAIRU_USER}"
