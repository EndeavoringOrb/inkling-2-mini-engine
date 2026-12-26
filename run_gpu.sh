#!/usr/bin/env bash
# Runs ./inkling with hard limits, so it cannot starve this machine (and an SSH session on it):
#   RAM   the kernel stops only the engine if it exceeds MEM; the mapped model counts but is dropped from RAM first
#   swap  none
#   CPU   at most CPUS cores' worth of time, at low priority
# Without arguments it starts the server on 127.0.0.1:9931. Otherwise the arguments go to the engine, e.g. ./run_gpu.sh --prompt "Hi"
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [[ $# == 0 ]]; then set -- --serve --host 127.0.0.1 --port 9931 --model "$here/model"; fi
exec systemd-run --user --scope --quiet --collect \
    -p MemoryMax="${MEM:-22G}" -p MemorySwapMax=0 -p CPUQuota="$(( ${CPUS:-8} * 100 ))%" -p CPUWeight=20 -p IOWeight=20 \
    nice -n 10 "$here/inkling" "$@"
