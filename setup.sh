#!/usr/bin/env bash
# Idempotent setup for the terminal coding agent and its default `srt` sandbox.
# Safe to run multiple times: already-installed tools are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
say() { printf '\n== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

OS="$(uname -s)"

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

cat <<EOF

Setup complete.
Run the terminal agent with the default sandbox (no internet, read-only .git):
  python3 -m harness.term -C /path/to/project

Optional flags:
  --ask          ask before edits and commands even inside the sandbox
  --no-sandbox   run commands without srt (asks before edits and commands)
  --help         show all options

Repo: $ROOT
EOF
