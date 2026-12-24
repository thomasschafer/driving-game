#!/bin/sh
# Screenshot some views and tile them: views.sh OUT.jpg VIEW,VIEW [WIDTHxHEIGHT] [COLUMNS]
set -e
cd "$(dirname "$0")/.."
node tools/shot.mjs shots "$2" "${3:-1280x720}"
uv run python tools/contact.py "$1" "${4:-2}" 960 $(echo "$2" | tr ',:' '\n-' | sed 's#.*#shots/&.png#')
