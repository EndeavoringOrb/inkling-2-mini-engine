"""OS-level command sandboxing via Anthropic Sandbox Runtime (`srt`)."""
from __future__ import annotations

import json
import os
import shutil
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


def build_settings(root: Path, home: Path | None = None) -> dict[str, Any]:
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
    # Ensure `<ws>/.git` stays read-only even if created later? Only include existing or explicit root/.git.
    ws_git = str(ws / ".git")
    if ws_git not in deny_write:
        deny_write.insert(0, ws_git)
    deny_write.extend(str(user_home / p) for p in _DENY_WRITE_HOME)

    return {
        "network": {
            "allowedDomains": [],
            "deniedDomains": [],
            "allowLocalBinding": False,
        },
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


class SrtSandbox:
    """Manages an `srt` settings file for one terminal-agent session."""

    def __init__(self, root: Path, exe: str, settings_path: Path) -> None:
        self.root = root.resolve()
        self.exe = exe
        self.settings_path = settings_path

    @classmethod
    def create(cls, root: Path, *, exe: str | None = None, home: Path | None = None) -> "SrtSandbox":
        resolved = exe or shutil.which("srt")
        if not resolved:
            raise SandboxError(
                "`srt` (Anthropic Sandbox Runtime) is not installed.\n"
                "Run `./setup.sh` (or `npm install -g @anthropic-ai/sandbox-runtime`), "
                "or pass `--no-sandbox` to run without a sandbox."
            )
        if os.name == "posix" and os.uname().sysname == "Linux":
            missing = [tool for tool in ("bwrap", "socat") if not shutil.which(tool)]
            if missing:
                raise SandboxError(
                    f"Missing sandbox prerequisite(s): {', '.join(missing)}.\n"
                    "Run `./setup.sh` to install them, or pass `--no-sandbox` to run without a sandbox."
                )
        cfg = build_settings(root, home=home)
        fd, name = tempfile.mkstemp(prefix="inkling-srt-", suffix=".json")
        path = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh, indent=2)
            os.chmod(path, 0o600)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return cls(root, resolved, path)

    def argv(self, command: str) -> list[str]:
        return [self.exe, "--settings", str(self.settings_path), "-c", command]

    def env(self) -> dict[str, str]:
        return command_env()

    def close(self) -> None:
        try:
            self.settings_path.unlink(missing_ok=True)
        except OSError:
            pass
