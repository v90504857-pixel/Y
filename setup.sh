#!/bin/bash
# One-time setup. Needs only PyPI + GitHub access (both reachable from the sandbox).
set -e
cd "$(dirname "$0")"
pip install -q --break-system-packages basemap-data opencv-python-headless numpy pillow 2>&1 | tail -1 || true
mkdir -p fonts tex parts
[ -f fonts/Montserrat.ttf ] || curl -sSL -m 60 -o fonts/Montserrat.ttf "https://raw.githubusercontent.com/google/fonts/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf"
[ -f tex/L0.npy ] || python3 prep_textures.py
echo "setup done"
