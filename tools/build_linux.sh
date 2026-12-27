#!/usr/bin/env bash
# Builds ./inkling for x86-64 Linux: the CUDA backend plus the CPU engine. CUDA 11.8 is the last line of tools for Maxwell cards.
# ARCH=sm_52 (default, Quadro M4000), CUDA=0 for a CPU-only build. Also: NVCC, NVCC_HOST, CUDA_LIB (folder of libcudart), BUILD, OUT.
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD="${BUILD:-build}" OUT="${OUT:-inkling}"
mkdir -p "$BUILD"
flags=(-std=c++20 -O3 -march=native -ffp-contract=off -isystem src/native/compat -Ithird_party -Isrc/native)
pids=()
if [[ ${CUDA:-1} == 1 ]]; then
    flags+=(-DINKLING_CUDA)
    nice -n 10 "${NVCC:-nvcc}" -ccbin "${NVCC_HOST:-g++-11}" -std=c++17 -O3 -arch="${ARCH:-sm_52}" -Xcudafe --diag_suppress=1444 \
        -Isrc/gpu -c src/gpu/backend.cu -o "$BUILD/backend.o" & pids+=($!)
fi
nice -n 10 "${CXX:-g++}" "${flags[@]}" -c src/native/main.cpp -o "$BUILD/main.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
if [[ ${CUDA:-1} == 1 ]]; then
    "${CXX:-g++}" "$BUILD/main.o" "$BUILD/backend.o" -o "$OUT" ${CUDA_LIB:+-L"$CUDA_LIB" "-Wl,-rpath,$CUDA_LIB"} -lcublas -lcudart -lpthread -ldl
else
    "${CXX:-g++}" "$BUILD/main.o" -o "$OUT" -lpthread
fi
echo "Built $OUT"
