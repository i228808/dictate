#!/bin/bash
export DISPLAY="${DISPLAY:-:1}"
export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-1}"
export QT_QPA_PLATFORM="wayland;xcb"
export HF_HOME="/home/abdullah/Storage/Work/Dictate/models"
export TMPDIR="/home/abdullah/Storage/Work/Dictate/tmp"

cd /home/abdullah/Storage/Work/Dictate
./venv/bin/python wisprflow_gui.py "$@"
