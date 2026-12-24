#!/bin/sh
# Rebuild the car and render the given views into one sheet: look.sh OUT.jpg VIEWS CELL
set -e
cd "$(dirname "$0")/../.."
uv run python tools/car/build_car.py "$3" | tail -c 120
rm -f out/view_*.png
.venv-bpy/bin/python tools/car/preview.py out/view "$2" 800 40 2>&1 | rg -i 'error|traceback|file ' || true
set -- "$1" $(echo "$2" | tr ',' '\n' | sed 's#.*#out/view_&.png#')
sheet=$1; shift
uv run python tools/contact.py "$sheet" 2 804 "$@"
