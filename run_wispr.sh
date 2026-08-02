#!/bin/bash
# Wisprflow launcher — bind this to a global keyboard shortcut.
#
# WAYLAND_DISPLAY and XDG_RUNTIME_DIR are inherited from the compositor.
# The fallback values here handle edge cases where they aren't set.

# Auto-detect Wayland display socket if not already in the environment
if [ -z "$WAYLAND_DISPLAY" ]; then
    WAYLAND_DISPLAY=$(ls "$XDG_RUNTIME_DIR" 2>/dev/null | grep '^wayland-' | head -1)
fi
export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"

export DISPLAY="${DISPLAY:-:0}"
export QT_QPA_PLATFORM="wayland;xcb"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export HF_HOME="${SCRIPT_DIR}/models"
export TMPDIR="${SCRIPT_DIR}/tmp"

cd "$SCRIPT_DIR"
exec ./venv/bin/python wisprflow_gui.py "$@"
