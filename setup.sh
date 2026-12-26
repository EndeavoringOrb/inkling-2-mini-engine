#!/usr/bin/env bash
# Single idempotent entry point for setup: installs the default `srt` sandbox for
# the terminal agent, and on x86-64 Linux builds/updates the inference engines
# (this repository's engine and patched Strata) when given a model folder or
# when an existing ~/.local/share/inkling/engine.json is present.
#
# Usage:
#   ./setup.sh [model-folder]
# Options:
#   --home DIR       engine state directory (default ~/.local/share/inkling)
#   --sandbox-only   only install/check the terminal agent's `srt` sandbox
#   --no-gpu         build and check without a usable NVIDIA card
#   --no-strata      build only this repository's engine
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT="$ROOT/laptop"
STRATA_URL="${STRATA_URL:-https://github.com/Niko1221/Strata}"
STRATA_COMMIT=4f07a6b1821ddb9f367ed113d68341d7761b1ceb
CUDA_URL=https://developer.download.nvidia.com/compute/cuda/redist
HOME_DIR="${INKLING_HOME:-$HOME/.local/share/inkling}"
MODEL="" GPU=1 STRATA=1 SANDBOX_ONLY=0

say() { printf '\n== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --home) [ $# -ge 2 ] || die "--home needs a folder"; HOME_DIR="$2"; shift 2 ;;
    --sandbox-only) SANDBOX_ONLY=1; shift ;;
    --no-gpu) GPU=0; shift ;;
    --no-strata) STRATA=0; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) [ -z "$MODEL" ] || die "give at most one model folder"; MODEL="$1"; shift ;;
  esac
done

OS="$(uname -s)"

install_linux_pkgs() {
  local missing=("$@")
  [ ${#missing[@]} -gt 0 ] || return 0
  if command -v apt-get >/dev/null; then
    if [ "$(id -u)" -eq 0 ]; then
      apt-get update && apt-get install -y "${missing[@]}"
    elif command -v sudo >/dev/null; then
      sudo apt-get update && sudo apt-get install -y "${missing[@]}"
    else
      die "install these packages, then run ./setup.sh again: ${missing[*]}"
    fi
  elif command -v dnf >/dev/null; then
    if [ "$(id -u)" -eq 0 ]; then
      dnf install -y "${missing[@]}"
    elif command -v sudo >/dev/null; then
      sudo dnf install -y "${missing[@]}"
    else
      die "install these packages, then run ./setup.sh again: ${missing[*]}"
    fi
  elif command -v pacman >/dev/null; then
    if [ "$(id -u)" -eq 0 ]; then
      pacman -S --needed --noconfirm "${missing[@]}"
    elif command -v sudo >/dev/null; then
      sudo pacman -S --needed --noconfirm "${missing[@]}"
    else
      die "install these packages, then run ./setup.sh again: ${missing[*]}"
    fi
  else
    die "install these packages with your package manager, then run ./setup.sh again: ${missing[*]}"
  fi
}

say "Checking Python"
command -v python3 >/dev/null || die "python3 is required (3.11 or newer)"
python3 --version

if [ "$OS" = Linux ]; then
  say "Checking Linux sandbox dependencies (bubblewrap, socat, ripgrep)"
  missing=()
  command -v bwrap >/dev/null || missing+=(bubblewrap)
  command -v socat >/dev/null || missing+=(socat)
  command -v rg >/dev/null || missing+=(ripgrep)
  if [ ${#missing[@]} -eq 0 ]; then
    echo "Already installed: bwrap, socat, rg"
  else
    echo "Missing: ${missing[*]}"
    install_linux_pkgs "${missing[@]}"
  fi

  if [ -f /proc/sys/kernel/apparmor_restrict_unprivileged_userns ] && \
     [ "$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns)" = 1 ]; then
    warn "kernel.apparmor_restrict_unprivileged_userns is 1; bubblewrap may fail unless allowed via AppArmor or sysctl."
  fi
fi

say "Checking Node.js and npm"
command -v node >/dev/null || die "node (>= 20.11) and npm are required to install @anthropic-ai/sandbox-runtime"
command -v npm >/dev/null || die "npm is required to install @anthropic-ai/sandbox-runtime"
if ! node -e 'const [M,m]=process.versions.node.split(".").map(Number); process.exit(M>20||(M===20&&m>=11)?0:1)'; then
  die "node $(node -v) is too old; @anthropic-ai/sandbox-runtime requires node >= 20.11"
fi
echo "node $(node -v), npm $(npm -v)"

say "Checking srt (Anthropic Sandbox Runtime)"
if command -v srt >/dev/null; then
  echo "Already installed: $(command -v srt) ($(srt --version))"
else
  npm install -g @anthropic-ai/sandbox-runtime
  hash -r
  command -v srt >/dev/null || die "srt was installed but is not on PATH; check your npm global bin directory"
  echo "Installed: $(command -v srt) ($(srt --version))"
fi

case "$OS" in
  MINGW*|MSYS*|CYGWIN*)
    warn "On Windows, complete the one-time elevated setup with: srt windows-install"
    ;;
esac

# Reuse the previously configured model folder when re-running `./setup.sh` without args.
if [ "$SANDBOX_ONLY" = 0 ] && [ -z "$MODEL" ] && [ -f "$HOME_DIR/engine.json" ]; then
  MODEL="$(python3 -c 'import json, sys; a = json.load(open(sys.argv[1])).get("args", []); print(a[a.index("--model")+1] if "--model" in a and a.index("--model")+1 < len(a) else "")' "$HOME_DIR/engine.json" 2>/dev/null || true)"
  if [ -n "$MODEL" ]; then
    echo "Using existing model folder from $HOME_DIR/engine.json: $MODEL"
  fi
fi

if [ "$SANDBOX_ONLY" = 1 ] || [ -z "$MODEL" ]; then
  cat <<EOF

Sandbox setup complete.
Run the terminal agent with the default sandbox (no internet, read-only .git):
  python3 -m harness.term -C /path/to/project
EOF
  if [ "$SANDBOX_ONLY" = 0 ] && [ "$OS" = Linux ] && [ "$(uname -m)" = x86_64 ]; then
    cat <<EOF

To also build/update the inference engines (this repo's engine and patched Strata):
  ./setup.sh /path/to/Inkling-2-Mini
EOF
  fi
  exit 0
fi

# ---- Engine build and configuration (x86-64 Linux) ----
[ -d "$MODEL" ] || die "no such folder: $MODEL"
MODEL="$(cd "$MODEL" && pwd)"
[ "$OS" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "engine setup requires x86-64 Linux (use --sandbox-only for just the agent sandbox)"
[ "$(id -u)" != 0 ] || die "run engine setup as your own user, not as root"
umask 077
mkdir -p "$HOME_DIR"/{cache,logs}
HOME_DIR="$(cd "$HOME_DIR" && pwd)"

say "Model folder"
for f in config.json tokenizer.json chat_template.jinja; do
  [ -f "$MODEL/$f" ] || die "$MODEL/$f is missing (download the small files of the model too)"
done
shopt -s nullglob
shards=("$MODEL"/model*.safetensors)
[ ${#shards[@]} -gt 0 ] || die "no model*.safetensors in $MODEL"
size=$(stat -Lc %s "${shards[@]}" | awk '{s+=$1} END {printf "%.0f", s}')
echo "${#shards[@]} weight file(s), $((size / 1000000000)) GB"
[ "$size" -gt 19000000000 ] || [ "$GPU" = 0 ] || die "the weights should be about 19.5 GB: the download is not complete"

say "Computer"
grep -m1 'model name' /proc/cpuinfo || true
grep -qw avx2 /proc/cpuinfo || die "this CPU (or the VM's CPU model) has no AVX2; set the VM's CPU mode to host-passthrough"
grep -qw fma /proc/cpuinfo && grep -qw f16c /proc/cpuinfo || die "FMA or F16C is hidden from the VM; set its CPU mode to host-passthrough"
ram=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)
echo "RAM visible here: $ram GiB"
if [ "$ram" -lt 22 ]; then
  echo "WARNING: give the VM 24 to 26 GiB of RAM before starting the model (see laptop/README.md). Building works with less."
fi
free=$(df -Pk "$HOME_DIR" | awk 'NR==2 {printf "%d", $4 / 1048576}')
echo "Free disk at $HOME_DIR: $free GiB"
[ -x "$HOME_DIR/bin/strata-inkling" ] || [ "$free" -ge 8 ] || die "about 8 GiB of free disk is needed"
if [ "$GPU" = 1 ]; then
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found: the NVIDIA driver is not installed in this VM"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || die "nvidia-smi fails: fix the driver first"
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  [ "$driver" -ge 580 ] || die "CUDA 13 needs driver 580 or newer"
fi

say "Build tools"
missing=()
command -v g++ >/dev/null || missing+=(g++)
command -v cmake >/dev/null || missing+=(cmake)
command -v ninja >/dev/null || missing+=(ninja-build)
command -v git >/dev/null || missing+=(git)
command -v curl >/dev/null || missing+=(curl)
command -v xz >/dev/null || missing+=(xz-utils)
python3 -c 'import ensurepip, venv' 2>/dev/null || missing+=(python3-venv)
if [ ${#missing[@]} -gt 0 ]; then
  echo "Missing: ${missing[*]}"
  install_linux_pkgs "${missing[@]}"
fi
g++ --version | head -1; cmake --version | head -1; python3 --version

say "CUDA compiler 13.2 (from NVIDIA, about 0.9 GB, kept inside $HOME_DIR)"
TK="$HOME_DIR/cuda"
if [ "$(cat "$TK/.kit-done" 2>/dev/null || true)" != "$(sha256sum < "$KIT/cuda-packages.txt")" ]; then
  rm -rf "$TK"; mkdir -p "$TK"
  while read -r sum path; do
    file="$HOME_DIR/cache/${path##*/}"
    if ! echo "$sum  $file" | sha256sum -c --status 2>/dev/null; then
      echo "downloading ${path##*/}"
      curl -fL --retry 3 --progress-bar -o "$file.part" "$CUDA_URL/$path"
      echo "$sum  $file.part" | sha256sum -c --status || die "wrong checksum: ${path##*/}"
      mv "$file.part" "$file"
    fi
    tar -xJf "$file" --strip-components=1 -C "$TK"
  done < "$KIT/cuda-packages.txt"
  sha256sum < "$KIT/cuda-packages.txt" > "$TK/.kit-done"
fi
[ -e "$TK/lib64" ] || [ ! -d "$TK/lib" ] || ln -s lib "$TK/lib64"
"$TK/bin/nvcc" --version | tail -2 | head -1

export PATH="$TK/bin:$PATH"
mkdir -p "$HOME_DIR/bin"

say "This repository's engine (about a minute)"
OUT="$HOME_DIR/bin/inkling" BUILD="$HOME_DIR/build" ARCH=sm_86 NVCC="$TK/bin/nvcc" NVCC_HOST=g++ CUDA_LIB="$TK/lib" "$ROOT/tools/build_linux.sh"
"$HOME_DIR/bin/inkling" --self-test
if [ ! -x "$HOME_DIR/bin/hwtest" ] || [ "$KIT/hwtest.cpp" -nt "$HOME_DIR/bin/hwtest" ]; then
  g++ -O2 -std=c++20 -mavx2 -I"$TK/include" -o "$HOME_DIR/bin/hwtest" "$KIT/hwtest.cpp" -L"$TK/lib" -lcudart_static -ldl -lrt -lpthread
fi

if [ "$STRATA" = 1 ]; then
  say "Strata source at $STRATA_COMMIT, with strata.patch"
  SRC="$HOME_DIR/strata"
  want="$STRATA_COMMIT $(sha256sum < "$KIT/strata.patch" | cut -d' ' -f1)"
  if [ "$(cat "$SRC/.kit-source" 2>/dev/null || true)" != "$want" ]; then
    rm -rf "$SRC.new"
    git init -q "$SRC.new"
    git -C "$SRC.new" -c core.autocrlf=false fetch -q --depth 1 "$STRATA_URL" "$STRATA_COMMIT"
    git -C "$SRC.new" -c core.autocrlf=false -c advice.detachedHead=false checkout -q FETCH_HEAD
    [ "$(git -C "$SRC.new" rev-parse HEAD)" = "$STRATA_COMMIT" ] || die "got a different commit"
    git -C "$SRC.new" apply --whitespace=nowarn "$KIT/strata.patch"
    echo "$want" > "$SRC.new/.kit-source"
    rm -rf "$SRC"
    mv "$SRC.new" "$SRC"
  fi
  echo "$SRC"

  say "Strata (several minutes the first time)"
  export LD_LIBRARY_PATH="$TK/lib"
  jobs=$(( ram / 3 )); cores=$(nproc)
  [ "$jobs" -ge 1 ] || jobs=1
  [ "$jobs" -le "$cores" ] || jobs=$cores
  BUILD="$SRC/build-kit"
  flags=()
  if [ "$(printf '%s\n3.26\n' "$(cmake --version | awk 'NR==1 {print $3}')" | sort -V | head -1)" != 3.26 ]; then
    flags=(-DCMAKE_CUDA20_STANDARD_COMPILE_OPTION=-std=c++20 -DCMAKE_CUDA20_EXTENSION_COMPILE_OPTION=-std=c++20)
  fi
  cmake -S "$SRC/engine/src/inkling2" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$TK/bin/nvcc" \
    -DCUDAToolkit_ROOT="$TK" -DSTRATA_INK_CUDA_ARCHS=86 -DSTRATA_ENABLE_CUDA=ON "${flags[@]}" > "$HOME_DIR/logs/configure.log" 2>&1 \
    || { tail -30 "$HOME_DIR/logs/configure.log"; die "configure failed (log: $HOME_DIR/logs/configure.log)"; }
  nice cmake --build "$BUILD" -j "$jobs" 2>&1 | tee "$HOME_DIR/logs/build.log" | { grep --line-buffered -E '^\[|error|FAILED' || true; } \
    || { tail -30 "$HOME_DIR/logs/build.log"; die "build failed (log: $HOME_DIR/logs/build.log)"; }
  install -m 755 "$BUILD/strata-inkling" "$HOME_DIR/bin/strata-inkling"

  say "Engine checks"
  "$BUILD/ink_host_rows_test"
  "$BUILD/ink_host_simd_test" | tail -1
  "$HOME_DIR/bin/strata-inkling" --info "$MODEL" | tail -3
  if [ "$GPU" = 1 ]; then "$HOME_DIR/bin/strata-inkling" --selfcheck; fi

  say "Python packages (in their own folder)"
  VENV="$HOME_DIR/venv"
  [ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install --disable-pip-version-check -q -r "$SRC/terminal/requirements.txt"

  say "Tokenizer and settings"
  (cd "$HOME_DIR" && "$VENV/bin/python" "$SRC/terminal/tools/inkling_tokenizer.py" --hf-json "$MODEL/tokenizer.json" --template "$MODEL/chat_template.jinja" --out "$HOME_DIR/tokenizer")
fi

say "Settings"
PY=python3
[ -x "$HOME_DIR/venv/bin/python" ] && PY="$HOME_DIR/venv/bin/python"
"$PY" "$KIT/kit.py" --home "$HOME_DIR" configure --model "$MODEL"

cat <<EOF

Done. Next:
  $KIT/bench.sh      measure this computer and choose the fastest settings (close other programs first)
  $KIT/launch.sh     start the model server
  $KIT/agent.sh      in a second terminal, inside your project: the sandboxed coding agent
EOF
