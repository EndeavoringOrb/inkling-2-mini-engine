# shared by launch.sh and bench.sh
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOME_DIR="${INKLING_HOME:-$HOME/.local/share/inkling}"
[ -f "$HOME_DIR/engine.json" ] || { echo "run $KIT/../setup.sh <model-folder> first (or set INKLING_HOME)" >&2; exit 1; }
PY=python3
umask 077
