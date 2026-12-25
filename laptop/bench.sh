#!/usr/bin/env bash
# Measures this computer and the engine. Writes bench-summary.txt: numbers only, nothing from your projects.
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
exec "$PY" "$KIT/kit.py" --home "$HOME_DIR" bench "$@"
