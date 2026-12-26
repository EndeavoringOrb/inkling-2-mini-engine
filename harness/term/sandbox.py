"""OS-level command sandboxing via Anthropic Sandbox Runtime (`srt`)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

# Environment variables removed before running sandboxed commands.
_SCRUB_ENV = (
    "INKLING_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "SSH_AUTH_SOCK",
)

_DENY_READ_HOME = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".config/gh",
    ".config/gcloud",
    ".config/op",
    ".netrc",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    ".inkling-term",
)

_DENY_WRITE_HOME = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".gitconfig",
    ".git-credentials",
    ".config/gh",
    ".netrc",
    ".bashrc",
    ".bash_profile",
    ".zshrc",
    ".zprofile",
    ".profile",
)


class SandboxError(RuntimeError):
    """Raised when the required `srt` sandbox cannot be initialized."""


def find_git_dirs(root: Path) -> list[Path]:
    """Return `.git` entries at `root` and any enclosing repository."""
    found: list[Path] = []
    for folder in (root, *root.parents):
        candidate = folder / ".git"
        if candidate.exists() or candidate.is_symlink():
            found.append(candidate)
    return found


def build_settings(root: Path, home: Path | None = None, *, allow_all_unix_sockets: bool = False) -> dict[str, Any]:
    """Build an `srt` config: no internet, read-only `.git`, writes limited to workspace and temp dir."""
    ws = root.resolve()
    user_home = (home or Path.home()).resolve()
    allow_write = [str(ws)]
    tmp_dir = str(Path(tempfile.gettempdir()).resolve())
    if tmp_dir not in allow_write:
        allow_write.append(tmp_dir)
    if os.name == "posix" and "/tmp" not in allow_write:
        allow_write.append("/tmp")

    deny_read = [str(user_home / p) for p in _DENY_READ_HOME]
    deny_write = [str(p) for p in find_git_dirs(ws)]
    ws_git = str(ws / ".git")
    if ws_git not in deny_write:
        deny_write.insert(0, ws_git)
    deny_write.extend(str(user_home / p) for p in _DENY_WRITE_HOME)

    network: dict[str, Any] = {
        "allowedDomains": [],
        "deniedDomains": [],
        "allowLocalBinding": False,
    }
    if allow_all_unix_sockets:
        network["allowAllUnixSockets"] = True

    return {
        "network": network,
        "filesystem": {
            "denyRead": deny_read,
            "allowRead": [],
            "allowWrite": allow_write,
            "denyWrite": deny_write,
        },
    }


def command_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Return a clean environment for sandboxed commands."""
    env = dict(os.environ if base is None else base)
    for key in _SCRUB_ENV:
        env.pop(key, None)
    # Keep `git status` and `git diff` from attempting to refresh `.git/index.lock`.
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return env


def _nested_userns_seccomp_error(output: str) -> bool:
    low = output.lower()
    return "apply-seccomp" in low and ("setgroups" in low or "nested userns" in low)


def _write_settings(path: Path, cfg: dict[str, Any]) -> None:
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.chmod(path, 0o600)


class SrtSandbox:
    """Manages an `srt` settings file for one terminal-agent session."""

    def __init__(self, root: Path, exe: str, settings_path: Path, *, warning: str | None = None) -> None:
        self.root = root.resolve()
        self.exe = exe
        self.settings_path = settings_path
        self.warning = warning

    @staticmethod
    def _probe(exe: str, settings_path: Path, root: Path) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                [exe, "--settings", str(settings_path), "-c", "true"],
                cwd=root,
                env=command_env(),
                capture_output=True,
                text=True,
                timeout=15,
            )
            return proc.returncode, (proc.stderr or proc.stdout or "").strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            return 1, str(exc)

    @classmethod
    def create(cls, root: Path, *, exe: str | None = None, home: Path | None = None, probe: bool = True) -> "SrtSandbox":
        resolved = exe or shutil.which("srt")
        if not resolved:
            raise SandboxError(
                "`srt` (Anthropic Sandbox Runtime) is not installed.\n"
                "Run `./setup.sh` (or `npm install -g @anthropic-ai/sandbox-runtime`), "
                "or pass `--no-sandbox` to run without a sandbox."
            )
        is_linux = os.name == "posix" and os.uname().sysname == "Linux"
        if is_linux:
            missing = [tool for tool in ("bwrap", "socat") if not shutil.which(tool)]
            if missing:
                raise SandboxError(
                    f"Missing sandbox prerequisite(s): {', '.join(missing)}.\n"
                    "Run `./setup.sh` to install them, or pass `--no-sandbox` to run without a sandbox."
                )
        fd, name = tempfile.mkstemp(prefix="inkling-srt-", suffix=".json")
        os.close(fd)
        path = Path(name)
        warning: str | None = None
        try:
            _write_settings(path, build_settings(root, home=home))
            if probe and is_linux:
                rc, out = cls._probe(resolved, path, root.resolve())
                if rc != 0:
                    if _nested_userns_seccomp_error(out):
                        _write_settings(path, build_settings(root, home=home, allow_all_unix_sockets=True))
                        rc2, out2 = cls._probe(resolved, path, root.resolve())
                        if rc2 != 0:
                            raise SandboxError(
                                f"`srt` sandbox failed even with allowAllUnixSockets=true: {out2}\n"
                                "Pass `--no-sandbox` to run without a sandbox."
                            )
                        warning = (
                            "srt: nested userns blocked apply-seccomp; using allowAllUnixSockets=true "
                            "(no internet and read-only .git remain active, Unix sockets are not seccomp-filtered)."
                        )
                    else:
                        raise SandboxError(
                            f"`srt` sandbox probe failed: {out}\n"
                            "Pass `--no-sandbox` to run without a sandbox."
                        )
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return cls(root, resolved, path, warning=warning)

    def argv(self, command: str) -> list[str]:
        return [self.exe, "--settings", str(self.settings_path), "-c", command]

    def env(self) -> dict[str, str]:
        return command_env()

    def close(self) -> None:
        try:
            self.settings_path.unlink(missing_ok=True)
        except OSError:
            pass
