#!/bin/bash
# Tabular ML Lab — macOS starter.
#
# First time, macOS asks once because the file was downloaded from the
# internet. On macOS 15 or later: double-click, click Done, then System
# Settings → Privacy & Security → Open Anyway. On macOS 14 or earlier:
# right-click this file → Open → Open. Setup runs once (~5 minutes),
# then the app opens in your browser and a "Tabular ML Lab" app icon
# appears in this folder for all future launches.
exec bash "$(dirname "$0")/launcher/posix_launch.sh"
