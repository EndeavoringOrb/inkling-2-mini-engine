#!/usr/bin/env bash
# Starts the model server on 127.0.0.1 only. Ctrl-C stops it.
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
exec "$PY" "$KIT/kit.py" --home "$HOME_DIR" launch "$@"
