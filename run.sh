#!/bin/bash
# Drone Monitoring AI - launch on Linux/macOS
cd "$(dirname "$0")"
exec python3 run.py "$@"
