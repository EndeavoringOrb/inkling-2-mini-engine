#!/usr/bin/env bash
# The coding agent for the project in the current folder; needs launch.sh running. Options: agent.sh --help
exec python3 -B "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/agent.py" --url "http://127.0.0.1:${INKLING_PORT:-8095}/v1" "$@"
