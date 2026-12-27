"""Workspace tools. Reading is free; every edit and every command goes through `approve` first."""
from __future__ import annotations

import base64
import codecs
import difflib
import fnmatch
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .sandbox import SrtSandbox

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox"}
# Reading is the slow part on a small computer, so results are short; the full text of a command stays available through read_history.
MAX_READ_LINES = 250
MAX_READ_CHARS = 14_000
MAX_OUTPUT_CHARS = 8_000
IMAGES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}
MAX_IMAGE_BYTES = 12_000_000


def _tool(name: str, description: str, required: list[str], **props: tuple[str, str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
                "required": required,
            },
        },
    }


# The list is part of the cached prompt prefix: keep it short, and never change it during a session.
SCHEMAS = [
    _tool("list_files", "List files in the workspace (ignored files are left out).", [],
          path=("string", "Directory, default the workspace root."), glob=("string", "Only paths that match, for example *.py")),
    _tool("search", "Search file contents with a regular expression. Returns path:line: text.", ["pattern"],
          pattern=("string", "Regular expression."), path=("string", "File or directory, default the workspace root."), glob=("string", "Only files that match, for example *.py")),
    _tool("read_file", f"Read a text file, at most {MAX_READ_LINES} lines per call. The line numbers are not part of the file.", ["path"],
          path=("string", "File path."), start_line=("integer", "First line, default 1."), end_line=("integer", "Last line.")),
    _tool("edit_file", "Replace old_text with new_text in a file. old_text must match the file exactly and occur once.", ["path", "old_text", "new_text"],
          path=("string", "File path."), old_text=("string", "Exact text to replace."), new_text=("string", "Replacement.")),
    _tool("write_file", "Create a file or replace all of its contents.", ["path", "content"], path=("string", "File path."), content=("string", "The whole file.")),
    _tool("run_command", "Run a shell command in the workspace root and return its output.", ["command"],
          command=("string", "The command."), timeout_s=("integer", "Seconds before it is stopped, default 120.")),
    _tool("view_image", "Look at an image file (png, jpg, webp, gif, bmp).", ["path"], path=("string", "File path.")),
    _tool("search_history", "Search this whole conversation word for word, including what a summary replaced and output that was shortened.", ["pattern"],
          pattern=("string", "Regular expression, case is ignored.")),
    _tool("read_history", "Read one earlier message or tool result word for word.", ["number"], number=("integer", "The #number from search_history."),
          start_line=("integer", "First line, default 1.")),
]


@dataclass
class Request:
    """What the person is asked to approve."""
    kind: str  # "edit" | "command"
    title: str
    body: str  # the diff or the command


@dataclass
class Decision:
    ok: bool
    note: str = ""


@dataclass
class Result:
    ok: bool
    text: str
    rejected: bool = False
    full: str | None = None  # the whole text, if `text` was shortened
    image: dict[str, Any] | None = None  # a content part that goes to the model together with `text`


class ToolError(Exception):
    pass


def clip(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 4
    return f"{text[:head]}\n... ({len(text) - limit} characters left out) ...\n{text[-(limit - head):]}"


# What makes one command into several, or lets it write or run something else. Such a command never matches an allowed prefix.
_SHELL = re.compile(r"[;&|<>`\n\r(){}]|\$")


def matches_prefix(command: str, prefix: str) -> bool:
    if _SHELL.search(command):
        return False
    try:
        have, want = shlex.split(command), shlex.split(prefix)
    except ValueError:
        return False
    return bool(want) and have[:len(want)] == want


def suggest_prefix(command: str) -> str | None:
    """The program, plus its subcommand when it has one: "git diff", "npm test", "pytest"."""
    if _SHELL.search(command):
        return None
    try:
        words = shlex.split(command)
    except ValueError:
        return None
    if not words or "=" in words[0]:
        return None
    take = 1
    if words[0] in ("python", "python3", "uv", "npx", "bash", "sh", "node", "sudo", "env"):  # on its own, any of these can run anything
        take = 3 if len(words) > 2 and words[1] in ("-m", "run") else 2
    elif len(words) > 1 and re.fullmatch(r"[a-z][a-z-]*", words[1]):
        take = 2
    return shlex.join(words[:take]) if len(words) >= take else None


def image_part(path: Path) -> dict[str, Any]:
    kind = IMAGES.get(path.suffix.lower())
    if kind is None:
        raise ToolError(f"{path.name} is not a supported image ({', '.join(IMAGES)})")
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ToolError(f"{path.name} is larger than {MAX_IMAGE_BYTES // 1_000_000} MB; make a smaller copy first")
    return {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"}}


@dataclass
class Past:
    """One entry of the conversation as it happened. Compaction does not touch these."""
    role: str
    name: str
    text: str


class Tools:
    def __init__(self, root: Path, approve: Callable[[Request], Decision], sandbox: SrtSandbox | None = None) -> None:
        self.root = root.resolve()
        self.approve = approve
        self.sandbox = sandbox
        self.live: Callable[[str], None] = lambda text: None  # gets the output of a command while it runs
        self.history: list[Past] = []
        self._background: list[int] = []  # process groups that outlived their command
        self._outputs: list[str] = []
        self.undo_log: list[tuple[Path, bytes | None, bytes]] = []  # path, bytes before (None: new file), bytes after
        self.stop_event: threading.Event | None = None

    # ---- paths ----
    def _path(self, raw: Any, *, write: bool = False) -> Path:
        path = (self.root / str(raw or ".")).resolve()  # resolve() follows links, so a link out of the workspace is refused too
        if path != self.root and self.root not in path.parents:
            raise ToolError(f"{raw} is outside the workspace {self.root}")
        if write and ".git" in path.relative_to(self.root).parts:
            raise ToolError("files under .git are not edited by this tool")
        return path

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix() or "."

    def _files(self, base: Path, glob: str | None) -> list[Path]:
        if base.is_file():
            return [base]
        if not base.is_dir():
            raise ToolError(f"{self._rel(base)} does not exist")
        files: list[Path] | None = None
        try:
            env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
            out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=base, env=env, capture_output=True, timeout=30)
            if out.returncode == 0:
                files = [base / os.fsdecode(n) for n in out.stdout.split(b"\0") if n]
        except (OSError, subprocess.TimeoutExpired):
            pass
        if files is None:
            files = []
            for folder, dirs, names in os.walk(base):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                files += [Path(folder) / n for n in names]
        if glob:
            files = [f for f in files if fnmatch.fnmatch(f.name, glob) or fnmatch.fnmatch(self._rel(f), glob)]
        # a tracked link may point outside the workspace: never follow one here
        return sorted({f for f in files if f.is_file() and not f.is_symlink()})

    @staticmethod
    def _text(path: Path) -> str:
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            raise ToolError(f"{path.name} is a binary file")
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"{path.name} is not UTF-8 text") from exc

    # ---- dispatch ----
    def run(self, call: dict[str, Any]) -> Result:
        fn = call.get("function") or {}
        name = str(fn.get("name") or "")
        method = getattr(self, f"do_{name}", None)
        if method is None:
            return Result(False, f"Error: there is no tool named {name!r}.")
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("the arguments are not an object")
        except ValueError as exc:
            return Result(False, f"Error: the arguments are not valid JSON ({exc}). Send the call again.")
        schema = next(s for s in SCHEMAS if s["function"]["name"] == name)["function"]["parameters"]
        missing = [k for k in schema["required"] if k not in args]
        if missing:
            return Result(False, f"Error: missing argument {', '.join(missing)}.")
        try:
            return method({k: v for k, v in args.items() if k in schema["properties"] and v is not None})
        except ToolError as exc:
            return Result(False, f"Error: {exc}")
        except (OSError, ValueError, TypeError) as exc:
            return Result(False, f"Error: {type(exc).__name__}: {exc}")

    # ---- reading ----
    def do_list_files(self, a: dict[str, Any]) -> Result:
        names = [self._rel(f) for f in self._files(self._path(a.get("path")), a.get("glob"))]
        more = f"\n... and {len(names) - 300} more; narrow it with path or glob" if len(names) > 300 else ""
        return Result(True, "\n".join(names[:300]) + more if names else "(no files)")

    def do_search(self, a: dict[str, Any]) -> Result:
        try:
            rx = re.compile(str(a["pattern"]))
        except re.error as exc:
            raise ToolError(f"bad regular expression: {exc}") from exc
        base = self._path(a.get("path"))
        if not base.exists():
            raise ToolError(f"{self._rel(base)} does not exist")
        found = self._ripgrep(str(a["pattern"]), base, a.get("glob"))
        note = ""
        if found is None:
            found, note = self._scan(rx, base, a.get("glob"))
        found.sort(key=lambda h: (h[0], h[1]))
        lines = [f"{name}:{n}: {text.strip()[:240]}" for name, n, text in found[:100]]
        if len(found) > 100:
            note = "\n... only the first 100 matches; narrow the search" + note
        return Result(True, ("\n".join(lines) or "(no matches)") + note)

    def _ripgrep(self, pattern: str, base: Path, glob: str | None) -> list[tuple[str, int, str]] | None:
        """Matches found by ripgrep, or None if it is not installed or does not know this kind of expression."""
        exe = shutil.which("rg")
        if not exe:
            return None
        cmd = [exe, "--json", "--no-config", "--hidden", "--max-count", "101", "--max-filesize", "2M"]
        for d in sorted(SKIP_DIRS):
            cmd += ["--glob", f"!**/{d}/**"]
        try:
            out = subprocess.run([*cmd, "-e", pattern, "--", str(base)], cwd=self.root, capture_output=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if out.returncode not in (0, 1):
            return None
        hits = []
        for raw in out.stdout.splitlines():
            if not raw.startswith(b'{"type":"match"'):
                continue
            data = json.loads(raw)["data"]
            if "text" not in data["path"] or "text" not in data["lines"]:
                continue  # not UTF-8
            name = self._rel(Path(data["path"]["text"]))
            if not glob or fnmatch.fnmatch(name.rsplit("/", 1)[-1], glob) or fnmatch.fnmatch(name, glob):
                hits.append((name, data["line_number"], data["lines"]["text"]))
        return hits

    def _scan(self, rx: re.Pattern[str], base: Path, glob: str | None, seconds: float = 15.0) -> tuple[list[tuple[str, int, str]], str]:
        """The same without ripgrep. A file is searched as one text first; only one with a match is taken apart into lines."""
        whole = re.compile(rx.pattern, rx.flags | re.MULTILINE)
        end = time.monotonic() + seconds
        hits: list[tuple[str, int, str]] = []
        for f in self._files(base, glob):
            if time.monotonic() > end:
                return hits, f"\n... stopped after {seconds:.0f} s; narrow the search with path or glob"
            try:
                if f.stat().st_size > 2_000_000:
                    continue
                text = self._text(f)
            except (ToolError, OSError):
                continue
            if not whole.search(text):
                continue
            name = self._rel(f)
            hits += [(name, n, line) for n, line in enumerate(text.splitlines(), 1) if rx.search(line)]
            if len(hits) > 100:
                break
        return hits, ""

    def do_read_file(self, a: dict[str, Any]) -> Result:
        path = self._path(a["path"])
        if not path.is_file():
            raise ToolError(f"{a['path']} does not exist or is not a file")
        lines = self._text(path).splitlines()
        start = max(1, int(a.get("start_line", 1)))
        end = min(len(lines), int(a.get("end_line", start + MAX_READ_LINES - 1)), start + MAX_READ_LINES - 1)
        body = "\n".join(f"{n}\t{lines[n - 1]}" for n in range(start, end + 1))
        return Result(True, clip(f"{self._rel(path)}, lines {start}-{end} of {len(lines)}\n{body}", MAX_READ_CHARS))

    def do_view_image(self, a: dict[str, Any]) -> Result:
        path = self._path(a["path"])
        if not path.is_file():
            raise ToolError(f"{a['path']} does not exist or is not a file")
        return Result(True, f"The image {self._rel(path)}:", image=image_part(path))

    # ---- the conversation itself ----
    def do_search_history(self, a: dict[str, Any]) -> Result:
        try:
            rx = re.compile(str(a["pattern"]), re.IGNORECASE)
        except re.error as exc:
            raise ToolError(f"bad regular expression: {exc}") from exc
        hits: list[str] = []
        for n, past in enumerate(self.history, 1):
            if past.name in ("search_history", "read_history"):
                continue
            for k, line in enumerate(past.text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"#{n} {past.role}{' ' + past.name if past.name else ''}, line {k}: {line.strip()[:240]}")
        more = f"\n... and {len(hits) - 60} earlier matches; narrow the search" if len(hits) > 60 else ""
        return Result(True, "\n".join(hits[-60:]) + more if hits else "(no matches)")

    def do_read_history(self, a: dict[str, Any]) -> Result:
        n = int(a["number"])
        if not 1 <= n <= len(self.history):
            raise ToolError(f"there is no #{n}; the conversation has #1 to #{len(self.history)}")
        past = self.history[n - 1]
        lines = past.text.splitlines()
        start = max(1, int(a.get("start_line", 1)))
        taken, size = [], 0
        for line in lines[start - 1:]:
            line = line[:MAX_READ_CHARS]
            if size + len(line) > MAX_READ_CHARS:
                break
            taken.append(line)
            size += len(line) + 1
        head = f"#{n} {past.role} {past.name}".rstrip() + f", lines {start}-{start + len(taken) - 1} of {len(lines)}"
        return Result(True, head + "\n" + "\n".join(taken))

    # ---- writing ----
    def do_edit_file(self, a: dict[str, Any]) -> Result:
        path = self._path(a["path"], write=True)
        if not path.is_file():
            raise ToolError(f"{a['path']} does not exist; use write_file to create it")
        before = self._text(path)
        old, new = str(a["old_text"]), str(a["new_text"])
        if "\r\n" in before:  # the model writes \n; keep the file's line ends
            old, new = (re.sub(r"\r?\n", "\r\n", s) for s in (old, new))
        count = before.count(old) if old else 0
        if count != 1:
            raise ToolError("old_text is empty" if not old else f"old_text occurs {count} times in {a['path']}; it must occur exactly once. Read the file and copy the text exactly, with enough lines around it.")
        return self._write(path, before, before.replace(old, new))

    def do_write_file(self, a: dict[str, Any]) -> Result:
        path = self._path(a["path"], write=True)
        if path.is_dir():
            raise ToolError(f"{a['path']} is a directory")
        return self._write(path, self._text(path) if path.exists() else None, str(a["content"]))

    def _write(self, path: Path, before: str | None, after: str) -> Result:
        rel = self._rel(path)
        if before == after:
            return Result(True, f"{rel} already has that content; nothing changed.")
        diff = "\n".join(difflib.unified_diff((before or "").splitlines(), after.splitlines(), "/dev/null" if before is None else f"a/{rel}", f"b/{rel}", lineterm=""))
        choice = self.approve(Request("edit", ("Create " if before is None else "Edit ") + rel, diff or "(only line ends or an empty file)"))
        if not choice.ok:
            return _rejected("edit", choice.note)
        old = None if before is None else before.encode("utf-8")
        if (path.read_bytes() if path.exists() else None) != old:
            raise ToolError(f"{rel} changed on disk while the edit waited for approval; read it again")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = after.encode("utf-8")
        path.write_bytes(data)
        self.undo_log.append((path, old, data))
        return Result(True, f"{'Created' if before is None else 'Edited'} {rel}." + (f" The person added: {choice.note}" if choice.note else ""))

    def undo(self) -> str:
        if not self.undo_log:
            return "nothing to undo"
        path, before, after = self.undo_log[-1]
        if not path.exists() or path.read_bytes() != after:
            return f"{self._rel(path)} changed after that edit; it was left alone"
        self.undo_log.pop()
        if before is None:
            path.unlink()
            return f"removed {self._rel(path)}"
        path.write_bytes(before)
        return f"restored {self._rel(path)}"

    # ---- commands ----
    def do_run_command(self, a: dict[str, Any]) -> Result:
        command = str(a["command"])
        timeout = min(3600, max(1, int(a.get("timeout_s", 120))))
        choice = self.approve(Request("command", f"Run (stops after {timeout} s)", command))
        if not choice.ok:
            return _rejected("command", choice.note)
        posix = os.name == "posix"
        shell = not (posix and os.path.exists("/bin/bash"))
        # The output goes to a file, not a pipe: a server left running with & would keep a pipe open, and the command would seem to hang.
        fd, name = tempfile.mkstemp(prefix="inkling-term-", suffix=".out")
        self._outputs.append(name)
        with os.fdopen(fd, "wb") as sink:
            if self.sandbox is not None:
                proc = subprocess.Popen(self.sandbox.argv(command), shell=False, cwd=self.root, env=self.sandbox.env(),
                                        stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT, start_new_session=posix)
            else:
                proc = subprocess.Popen(command if shell else ["/bin/bash", "-c", command], shell=shell, cwd=self.root,
                                        stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT, start_new_session=posix)
        note, end = "", time.monotonic() + timeout
        with open(name, "rb") as out:
            decoder = codecs.getincrementaldecoder("utf-8")("replace")

            def pump() -> None:
                while chunk := out.read(65536):
                    self.live(decoder.decode(chunk))

            try:
                while True:
                    if self.stop_event is not None and self.stop_event.is_set():
                        raise KeyboardInterrupt
                    try:
                        proc.wait(0.05)
                        break
                    except subprocess.TimeoutExpired:
                        pump()
                    if time.monotonic() > end:
                        note = f"\n(stopped after {timeout} s)"
                        break
            except KeyboardInterrupt:
                note = "\n(stopped by the person)"
            if note:
                _stop(proc)
            elif posix and _group_alive(proc.pid):
                self._background.append(proc.pid)
                note = "\n(it left a process running in the background, which is stopped when this session ends)"
                time.sleep(0.3)  # its first lines are often what matters
            pump()
            text = _read_output(out)
        body = clip(text) or "(no output)"
        head = f"exit code {proc.returncode}{note}\n"
        ok = proc.returncode == 0 and "stopped" not in note.split("background")[0]
        return Result(ok, head + body, full=head + text if len(text) > MAX_OUTPUT_CHARS else None)

    def close(self) -> None:
        """Stops what commands left running and removes their output files."""
        if self.sandbox is not None:
            self.sandbox.close()
        for group in self._background:
            try:
                os.killpg(group, signal.SIGTERM)
            except OSError:
                pass
        for name in self._outputs:
            try:
                os.unlink(name)
            except OSError:
                pass
        self._background, self._outputs = [], []


def _read_output(out: Any, limit: int = 4_000_000) -> str:
    size = out.seek(0, os.SEEK_END)
    out.seek(0)
    data = out.read(limit if size > limit else size)
    if size > limit:
        out.seek(size - limit // 2)
        data = data[:limit // 2] + f"\n... ({size - limit} bytes left out) ...\n".encode() + out.read()
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n").rstrip()


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
        return True
    except OSError:
        return False


def _stop(proc: subprocess.Popen) -> None:
    """Stops the command and everything it started."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        pass


def _rejected(what: str, note: str) -> Result:
    return Result(False, f"The person rejected this {what}; it was not carried out." + (f" They said: {note}" if note else " Ask them what they want instead, or take another approach."), rejected=True)
