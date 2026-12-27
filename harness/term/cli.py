"""Terminal front end: python -m harness.term [-C project] [task]"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent import Agent, Settings, instructions_cut, past_of, text_of
from .ahead import Ahead, settled
from .client import Client, Reply, ServerError
from .sandbox import SandboxError, SrtSandbox
from .tools import IMAGES, SCHEMAS, Decision, Past, Request, Result, ToolError, Tools, image_part, matches_prefix, suggest_prefix
from .tui import Screen, can_use_tui

try:
    import readline  # line editing and history for input() in plain mode
except ImportError:  # Windows: the console has its own
    readline = None  # type: ignore[assignment]
try:
    import select
    import termios
except ImportError:
    termios = None  # type: ignore[assignment]

SLASH_COMMANDS = ("/help", "/new", "/continue", "/history", "/resume", "/compact", "/undo", "/stats", "/allow", "/effort", "/quit")

HELP = """Enter sends your message. Shift+Enter (or Alt+Enter, or trailing \\) inserts a new line; pasted lines stay together.
Press Esc (or Ctrl-C) to interrupt a response or running command.
  @path           adds a file or an image to the message; @path:10-60 only these lines (Tab completes paths and /commands)
  /continue       continue an interrupted or cut-off response seamlessly from where it stopped
  /history [all]  list saved chats for this project (or all projects)
  /resume [N|ID]  resume the latest chat, or chat #N / ID prefix from /history
  /new            start a new conversation (previous chat stays saved in /history)
  /compact        replace the conversation by a summary (frees context; the model can still search the exact words)
  /compact WHEN   when to do that by itself: a number of tokens (32000 or 32k), "5 turns", "full" (only when it has to) or "manual"
  /undo           take back the last edit of this session
  /stats          tokens, cache use and speed of this session
  /allow          show the commands that run without asking; /allow PREFIX adds one
  /effort LEVEL   none, low, medium, high: how long the model thinks
  /quit           leave
At an approval: y = yes, n = no, a = also the rest of this kind in this session (edits) or this exact command,
p = every command with this beginning (p git diff: with that one), or type a sentence: it rejects the change and tells the model why."""

# everything that can move the cursor, colour or hide text; a file or a model must not be able to disguise what is approved
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")


def safe(text: str) -> str:
    return _CONTROL.sub(lambda m: "\\x%02x" % ord(m[0]) if ord(m[0]) < 256 else "\\u%04x" % ord(m[0]), text.replace("\r\n", "\n"))


LIVE_LINES = 40
MAX_INPUT_HISTORY = 500


class Terminal:
    def __init__(
        self,
        color: bool,
        show_thinking: bool,
        auto_edits: bool = False,
        auto_commands: bool = False,
        screen: Screen | None = None,
    ) -> None:
        self.color, self.show_thinking = color, show_thinking
        self.auto_edits = auto_edits
        self.auto_commands = auto_commands
        self.screen = screen
        self.commands: set[str] = set()
        self.prefixes: list[str] = []
        self._live = [0, ""]  # lines shown of the running command, unfinished line
        self._kind = ""
        self._thought = 0

    def paint(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.color and text else text

    def out(self, text: str = "", end: str = "\n") -> None:
        chunk = text + end
        if self.screen is not None:
            self.screen.write(chunk)
        else:
            sys.stdout.write(chunk)
            sys.stdout.flush()

    def echo_user(self, text: str) -> None:
        """Show the exact sent message in the message display area, separate from the composer."""
        if self.screen is not None:
            self.screen.echo_user(text)

    def show_replay(self, messages: list[dict[str, Any]], pending_interrupted: dict[str, Any] | None = None) -> None:
        """Display a compact transcript of a resumed conversation."""
        visible = [m for m in messages if m.get("role") != "system"]
        if not visible and not pending_interrupted:
            return
        self.out(self.paint("2", "─── resumed conversation ───"))
        # Show the last 20 entries to keep resume snappy for very long chats
        shown = visible[-20:]
        if len(visible) > len(shown):
            self.out(self.paint("2", f"... ({len(visible) - len(shown)} earlier entries omitted; still in context)"))
        for m in shown:
            role = m.get("role")
            if role == "user":
                text = safe(text_of(m.get("content")))
                if self.screen is not None:
                    self.screen.echo_user(text)
                else:
                    bar = self.paint("1;34", "┃ ") if self.color else "> "
                    for line in text.split("\n"):
                        self.out(bar + line)
            elif role == "assistant":
                content = m.get("content")
                if self.show_thinking and m.get("reasoning_content"):
                    self.out(self.paint("2", safe(str(m["reasoning_content"]))[:600]))
                if content:
                    self.out(safe(str(content)))
                for c in m.get("tool_calls") or []:
                    fn = c.get("function") or {}
                    self.tool_start(str(fn.get("name") or ""), str(fn.get("arguments") or ""))
            elif role == "tool":
                name = str(m.get("name") or "tool")
                first = safe(text_of(m.get("content"))).splitlines()
                summary = first[0][:120] if first else ""
                self.out(self.paint("2", f"  ({name}: {summary})"))
        if pending_interrupted:
            if self.show_thinking and pending_interrupted.get("reasoning_content"):
                self.out(self.paint("2", safe(str(pending_interrupted["reasoning_content"]))[:600]))
            if pending_interrupted.get("content"):
                self.out(safe(str(pending_interrupted["content"])))
            self.out(self.paint("33", "[last response was interrupted — type /continue to resume seamlessly]"))
        self.out(self.paint("2", "────────────────────────────"))

    # ---- agent.View ----
    def delta(self, kind: str, text: str) -> None:
        if kind != self._kind:
            if self._kind:
                self.out()
            self._kind, self._thought = kind, 0
            if kind == "reasoning" and not self.show_thinking:
                self.out(self.paint("2", "thinking "), end="")
        if kind == "content":
            self.out(safe(text), end="")
        elif kind == "reasoning" and self.show_thinking:
            self.out(self.paint("2", safe(text)), end="")
        elif kind == "reasoning":
            self._thought += 1
            if self._thought % 16 == 0:
                self.out(self.paint("2", "."), end="")

    def reply(self, reply: Reply) -> None:
        if self._kind:
            self.out()
        self._kind = ""
        if reply.interrupted:
            self.out(self.paint("33", "stopped — /continue resumes from here"))
            return
        if reply.write_s:
            speed = f"first token {reply.first_token_s:.1f} s, {(reply.completion_tokens - 1) / reply.write_s:.1f} tok/s"
        else:
            speed = f"wrote {reply.completion_tokens}, {reply.total_s:.1f} s in all"
        self.out(self.paint("2", f"[read {reply.prompt_tokens - reply.cached_tokens} new + {reply.cached_tokens} cached tokens, {speed}]"))

    def tool_start(self, name: str, args: str) -> None:
        try:
            a = json.loads(args or "{}")
            brief = " ".join(str(a[k]) for k in ("pattern", "path", "glob", "command") if a.get(k)) if isinstance(a, dict) else ""
        except ValueError:
            brief = "(unreadable arguments)"
        self.out(self.paint("36", f"> {safe(name)} {safe(brief)[:160]}".replace("\n", " ")))

    def tool_end(self, name: str, result: Result) -> None:
        lines = safe(result.text).splitlines()
        if name == "run_command" and not result.rejected:
            shown, rest = self._live
            self._live = [0, ""]
            if shown > LIVE_LINES:  # what scrolled by unseen: its end
                self.out(self.paint("2", f"  ... ({shown - LIVE_LINES} more lines, the last ones:)"))
                for line in lines[-8:]:
                    self.out(self.paint("2", "  " + line[:200]))
            elif rest:
                self.out(self.paint("2", "  " + safe(rest)[:200]))
            for line in lines[:2] if len(lines) > 1 and lines[1].startswith("(") else lines[:1]:
                self.out(self.paint("2", "  " + line[:200]))
        elif not result.ok:
            self.out(self.paint("31", "  " + (lines[0] if lines else "failed")[:300]))
        else:
            self.out(self.paint("2", f"  {lines[0][:120] if lines else ''}" + (f"  ({len(lines)} lines)" if len(lines) > 1 else "")))

    def live(self, text: str) -> None:
        """Output of a running command, as it comes."""
        *done, rest = (self._live[1] + text.replace("\r\n", "\n")).split("\n")
        for line in done:
            self._live[0] += 1
            if self._live[0] <= LIVE_LINES:
                self.out(self.paint("2", "  " + safe(line)[:200]))
        self._live[1] = rest[-4000:]
        if self._live[0] > LIVE_LINES and done and self.color:
            self.out("\r\x1b[K" + self.paint("2", f"  ... {self._live[0]} lines: {safe(done[-1])[:80]}") + "\r\x1b[K", end="")

    def notice(self, text: str) -> None:
        self.out(self.paint("33", text))

    # ---- approval ----
    def approve(self, req: Request) -> Decision:
        if req.kind == "edit" and self.auto_edits:
            self.out(self.paint("2", safe(req.title)))
            for line in safe(req.body).split("\n"):
                code = {"+": "32", "-": "31", "@": "36"}.get(line[:1], "0")
                self.out("  " + self.paint(code, line))
            return Decision(True)
        if req.kind == "command" and self.auto_commands:
            return Decision(True)
        self.out(self.paint("1", safe(req.title)))
        for line in safe(req.body).split("\n"):
            code = {"+": "32", "-": "31", "@": "36"}.get(line[:1], "0") if req.kind == "edit" else "1;33"
            self.out("  " + self.paint(code, line))
        known = req.body in self.commands or any(matches_prefix(req.body, p) for p in self.prefixes)
        if known:
            self.out(self.paint("2", "  (allowed earlier in this session)"))
            return Decision(True)
        prefix = suggest_prefix(req.body) if req.kind == "command" else None
        keys = f"y/n/a, p = always \"{safe(prefix)}\"" if prefix else "y/n/a"
        discard_typed()  # what was typed before the question was visible is not an answer to it
        prompt = f"Allow? [{keys}, or say what to do instead] "
        pause = self.screen.pause_watch() if self.screen is not None else nullcontext()
        with pause:
            while True:
                try:
                    if self.screen is not None:
                        self.out(self.paint("1", prompt))
                        answer = self.screen.read_input("allow> ", remember=False).strip()
                    else:
                        answer = read_line(prompt, remember=False).strip()
                except EOFError:
                    self.out("no answer: rejected")
                    return Decision(False, "nobody is there to approve this")
                low = answer.lower()
                if "\n" in answer:  # pasted text never approves anything
                    return Decision(False, answer)
                if low in ("y", "yes"):
                    return Decision(True)
                if low in ("n", "no"):
                    return Decision(False)
                if low in ("a", "always"):
                    if req.kind == "edit":
                        self.auto_edits = True
                    else:
                        self.commands.add(req.body)
                    return Decision(True)
                if req.kind == "command" and (low == "p" or low.startswith("p ")):
                    wanted = answer[2:].strip() or prefix
                    if wanted and matches_prefix(req.body, wanted):
                        self.prefixes.append(wanted)
                        return Decision(True)
                    self.out("that is not the beginning of this command" if wanted else "this command has no usable beginning (it is several commands, or uses the shell)")
                    continue
                if len(answer) > 2:
                    return Decision(False, answer)


def discard_typed() -> None:
    if termios and sys.stdin.isatty():
        with suppress(termios.error):
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    elif os.name == "nt" and sys.stdin.isatty():
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getwch()


def _more_waiting() -> bool:
    if not sys.stdin.isatty():
        return False
    if termios:
        return bool(select.select([sys.stdin], [], [], 0.03)[0])
    if os.name == "nt":
        import msvcrt
        time.sleep(0.03)
        return bool(msvcrt.kbhit())
    return False


def read_line(prompt: str, remember: bool = True) -> str:
    """One answer of the person. Lines that arrive in one go (a paste) are one answer, with the line breaks in it."""
    before = readline.get_current_history_length() if readline else 0
    text = input(prompt)
    while _more_waiting():
        try:
            text += "\n" + input()
        except EOFError:
            break
    if readline and (not remember or "\n" in text):  # an answer to a question is no history; a paste is one entry
        while readline.get_current_history_length() > before:
            readline.remove_history_item(readline.get_current_history_length() - 1)
        if remember:
            readline.add_history(text)
    return text


# ---- @path ----
_MENTION = re.compile(r"(?<!\S)@(\"[^\"\n]+\"|[^\s\"]+)")
MENTION_CHARS = 60_000


def attach(text: str, tools: Tools, complain: Any = None) -> list[dict[str, Any]]:
    """Content parts for the files a message mentions, in the order of their names, so that they come before the text and stay the same while it grows."""
    parts: dict[str, dict[str, Any]] = {}
    for m in _MENTION.finditer(text):
        raw = m[1].strip('"').rstrip(".,;:!?)")
        ranged = re.fullmatch(r"(.+?):(\d+)(?:-(\d+))?", raw)
        name, first, last = (ranged[1], int(ranged[2]), int(ranged[3] or ranged[2])) if ranged else (raw, 1, 0)
        try:
            path = tools._path(name)
            if not path.is_file():
                continue  # an @ that is not a path
            if path.suffix.lower() in IMAGES:
                parts[raw] = image_part(path)
                continue
            lines = tools._text(path).splitlines()
            part = "\n".join(lines[first - 1:last or None])
            if len(part) > MENTION_CHARS:
                part = part[:MENTION_CHARS] + "\n... (cut here; use read_file for the rest)"
                if complain:
                    complain(f"@{raw} is long: only its first {MENTION_CHARS} characters were added")
            where = f", lines {first}-{min(last, len(lines))}" if last else ""
            parts[raw] = {"type": "text", "text": f"File {tools._rel(path)}{where}:\n{part}"}
        except (ToolError, OSError) as exc:
            if complain:
                complain(f"@{raw} was not added: {exc}")
    return [parts[k] for k in sorted(parts)]


def content_of(text: str, tools: Tools, complain: Any = None) -> str | list[dict[str, Any]]:
    files = attach(text, tools, complain)
    return files + [{"type": "text", "text": text}] if files else text


def make_completer(root: Path):
    def matches(word: str) -> list[str]:
        if word.startswith("/"):
            return [c for c in SLASH_COMMANDS if c.startswith(word)]
        if not word.startswith("@"):
            return []
        folder, _, start = word[1:].rpartition("/")
        try:
            names = sorted(e.name + ("/" if e.is_dir() else "") for e in os.scandir(root / folder) if e.name.startswith(start) and e.name != ".git")
        except OSError:
            return []
        return [f"@{folder + '/' if folder else ''}{n}" for n in names]

    return matches


class Typing:
    """While input() waits, looks at the unfinished line a few times a second and lets the server read what is settled."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.before = ""  # lines already entered of this message
        self.on = readline is not None and hasattr(__import__("signal"), "setitimer") and sys.stdin.isatty() and agent.ahead.enabled

    def __enter__(self) -> "Typing":
        if self.on:
            import signal
            # The handler runs between two key strokes in this thread, so the line cannot change while it is read.
            self._old = signal.signal(signal.SIGALRM, lambda *a: self.look())
            signal.setitimer(signal.ITIMER_REAL, 0.05, 0.35)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.on:
            import signal
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self._old)

    def look_text(self, text: str) -> None:
        with suppress(Exception):  # never disturb typing
            if text.startswith("/"):
                return
            stable = settled(text)
            self.agent.read_ahead(attach(stable, self.agent.tools), stable or None)

    def look(self) -> None:
        with suppress(Exception):  # never disturb typing
            self.look_text(self.before + readline.get_line_buffer())


def setup_readline(root: Path) -> None:
    if not readline:
        return
    readline.parse_and_bind("set enable-bracketed-paste on")  # a pasted text is one input, whatever lines it has
    readline.parse_and_bind("tab: complete")
    readline.set_completer_delims(" \t\n")
    matcher = make_completer(root)

    def complete(word: str, state: int) -> str | None:
        hits = matcher(word)
        return hits[state] if state < len(hits) else None

    readline.set_completer(complete)


def parse_compact(text: str) -> tuple[int, int, bool]:
    """(tokens, turns, automatic) from "32000", "32k", "5 turns", "full" or "manual"."""
    low = text.strip().lower()
    if low in ("manual", "off", "never"):
        return 0, 0, False
    if low in ("full", "auto"):
        return 0, 0, True
    m = re.fullmatch(r"(\d+)\s*(k|tokens?|turns?)?", low)
    if not m or int(m[1]) == 0:
        raise ValueError('use a number of tokens (32000 or 32k), "5 turns", "full" or "manual"')
    n = int(m[1])
    if (m[2] or "").startswith("turn"):
        return 0, n, True
    n *= 1000 if m[2] == "k" else 1
    if n < 4000:
        raise ValueError("fewer than 4000 tokens would summarize all the time")
    return n, 0, True


def stats(agent: Agent) -> str:
    done = [r for r in agent.replies if r.usage and not r.interrupted]
    if not done:
        return "no answers yet"
    prompt, cached, made = sum(r.prompt_tokens for r in done), sum(r.cached_tokens for r in done), sum(r.completion_tokens for r in done)
    text = (f"{len(done)} answers in {sum(r.total_s for r in done):.0f} s; prompt tokens {prompt}, {100 * cached / max(1, prompt):.0f}% from the cache;"
            f" wrote {made} tokens")
    timed = [r for r in done if r.write_s]  # only these show reading and writing time apart
    if timed:
        read, wait = sum(r.prompt_tokens - r.cached_tokens for r in timed), sum(r.first_token_s for r in timed)
        wrote, gen = sum(r.completion_tokens - 1 for r in timed), sum(r.write_s or 0.0 for r in timed)
        text += f"; read {read / max(wait, 1e-6):.0f} tok/s, wrote {wrote / gen:.1f} tok/s (from {len(timed)} streamed answers)"
    return f"{text}; context {agent.used_tokens} of {agent.settings.context}"


def read_task(prompt: str, typing: Any = None) -> str:
    lines: list[str] = []
    while True:
        if typing:
            typing.before = "".join(x + "\n" for x in lines)
        line = read_line(prompt if not lines else "... ")
        if not line.endswith("\\"):
            return "\n".join(lines + [line]).strip()
        lines.append(line[:-1])


# ---- session logs & chat history ----
@dataclass
class SessionInfo:
    path: Path
    session_id: str
    workspace: str
    mtime: float
    message_count: int
    preview: str
    interrupted: bool = False


class SessionLog:
    """Manages one active JSONL session file at a time, created lazily on first message."""

    def __init__(self, folder: Path, root: Path, enabled: bool = True) -> None:
        self.folder = folder
        self.root = root
        self.enabled = enabled
        self.path: Path | None = None
        self._fh: Any = None
        self._has_user_msg = False
        self._buffered: list[dict[str, Any]] = []

    def _ensure_open(self) -> None:
        if not self.enabled or self._fh is not None:
            return
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**9:09d}.jsonl"
        self._fh = os.fdopen(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8")
        self._fh.write(json.dumps({"workspace": str(self.root)}, ensure_ascii=False) + "\n")
        for old_entry in self._buffered:
            self._fh.write(json.dumps(old_entry, ensure_ascii=False) + "\n")
        self._buffered.clear()
        self._fh.flush()

    def write(self, entry: dict[str, Any]) -> None:
        if not self.enabled:
            return
        msg = entry.get("message")
        if msg and msg.get("role") == "user":
            self._has_user_msg = True
        if not self._has_user_msg and self._fh is None:
            # Delay creating the file until a real message is logged (prevents empty session files)
            if not (entry.get("compacted") or entry.get("interrupted")):
                if entry.get("new"):
                    self._buffered.clear()
                self._buffered.append(entry)
                return
        self._ensure_open()
        assert self._fh is not None
        self._fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._fh.flush()

    def switch_to_file(self, path: Path) -> None:
        """Append future entries to an existing session file."""
        self.close()
        self._buffered.clear()
        if not self.enabled:
            return
        self.path = path
        self._has_user_msg = True
        self._fh = os.fdopen(os.open(path, os.O_WRONLY | os.O_APPEND), "a", encoding="utf-8")

    def switch_to_new(self) -> None:
        """Close the current session (preserving it on disk) and start a fresh one lazily."""
        self.close()
        self.path = None
        self._has_user_msg = False
        self._buffered.clear()

    def close(self) -> None:
        if self._fh is not None:
            with suppress(OSError):
                self._fh.close()
            self._fh = None


def open_log(folder: Path, root: Path):
    """One JSON-lines file per session, readable by this user only. Returns (write, path)."""
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**9:09d}.jsonl"
    fh = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8")

    def write(entry: dict[str, Any]) -> None:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()

    write({"workspace": str(root)})
    return write, path


def _parse_session_file(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return entries
    for line in raw.splitlines():
        try:
            entries.append(json.loads(line))
        except ValueError:
            break
    return entries


def list_sessions(folder: Path, root: Path | None = None, limit: int = 30) -> list[SessionInfo]:
    """List saved chats sorted newest first. If root is given, only chats for that workspace."""
    if not folder.is_dir():
        return []
    found: list[SessionInfo] = []
    for path in sorted(folder.glob("*.jsonl"), reverse=True):
        entries = _parse_session_file(path)
        if not entries or not isinstance(entries[0], dict) or "workspace" not in entries[0]:
            continue
        ws = str(entries[0].get("workspace") or "")
        if root is not None and ws != str(root):
            continue
        count = 0
        preview = ""
        interrupted = False
        for e in entries[1:]:
            if e.get("new"):
                count = 0
                preview = ""
                interrupted = False
                continue
            if e.get("interrupted"):
                interrupted = True
                continue
            msg = e.get("message")
            if not msg:
                continue
            interrupted = False
            role = msg.get("role")
            if role != "system":
                count += 1
            if role == "user" and not preview and e.get("keep", True):
                preview = " ".join(safe(text_of(msg.get("content"))).split())[:72]
        if count == 0 and not interrupted:
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        found.append(SessionInfo(path, path.stem, ws, mtime, count, preview or "(summary)", interrupted))
        if len(found) >= limit:
            break
    return found


def format_sessions(sessions: list[SessionInfo], show_workspace: bool = False) -> str:
    if not sessions:
        return "no saved chats yet"
    lines = []
    for idx, s in enumerate(sessions, 1):
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(s.mtime)) if s.mtime else s.session_id[:15]
        flag = " [interrupted]" if s.interrupted else ""
        ws = f"  [{Path(s.workspace).name or s.workspace}]" if show_workspace else ""
        lines.append(f"  {idx:>2}. {when}  {s.session_id}  ({s.message_count} msgs){ws}{flag}  {s.preview}")
    lines.append("Use /resume N (or --resume-id N / --resume-id ID) to continue one.")
    return "\n".join(lines)


def resolve_session(folder: Path, root: Path, target: str, include_all: bool = False) -> Path | None:
    """Resolve 'latest', a 1-based number from list_sessions, or a session ID prefix."""
    sessions = list_sessions(folder, None if include_all else root, limit=200)
    t = target.strip()
    if not t or t == "latest":
        return sessions[0].path if sessions else None
    if t.isdigit():
        idx = int(t)
        if 1 <= idx <= len(sessions):
            return sessions[idx - 1].path
    # Match ID prefix across current project first, then all projects
    for pool in (sessions, list_sessions(folder, None, limit=200) if not include_all else ()):
        for s in pool:
            if s.session_id == t or s.session_id.startswith(t):
                return s.path
    return None


def load_session(path: Path) -> tuple[list[dict[str, Any]], list[Past], list[dict[str, Any]], int, dict[str, Any] | None]:
    """Load one session file: (messages, past, kept_entries, turns, pending_interrupted)."""
    entries = _parse_session_file(path)
    messages: list[dict[str, Any]] = []
    past: list[Past] = []
    kept: list[dict[str, Any]] = []
    turns = 0
    pending: dict[str, Any] | None = None
    for e in entries[1:]:
        if e.get("new"):
            messages, past, kept, turns, pending = [], [], [], 0, None
        if e.get("compacted"):
            messages, turns, pending = [], 0, None
        if e.get("pop_last") and messages:
            messages.pop()
            if kept and kept[-1].get("message"):
                kept.pop()
        if e.get("interrupted"):
            pending = e["interrupted"]
        if e.get("message"):
            pending = None
            msg = e["message"]
            messages.append(msg)
            if e.get("keep", msg["role"] != "system"):
                past.append(past_of(msg, e.get("full")))
                if msg["role"] == "user":
                    turns += 1
        if e.get("message") or e.get("compacted") or e.get("interrupted") or e.get("pop_last"):
            kept.append(e)
    # a call whose results were not all written makes the history invalid
    n = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "assistant"), None)
    if n is not None and all(m["role"] == "tool" for m in messages[n + 1:]) and len(messages) - 1 - n < len(messages[n].get("tool_calls") or []):
        drop = len(messages) - n
        messages, kept = messages[:n], kept[:max(0, len(kept) - drop)]
    return messages, past, kept, turns, pending


def load_log(folder: Path, root: Path) -> tuple[list[dict[str, Any]], list[Past], list[dict[str, Any]]]:
    """The newest session of this workspace: its messages since the last summary, all that was said, and the log entries to carry over."""
    for s in list_sessions(folder, root, limit=50):
        messages, past, kept, _, pending = load_session(s.path)
        if len(messages) > 1 or pending:
            return messages, past, kept
    return [], [], []


def load_input_history(path: Path) -> list[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [str(x) for x in data if isinstance(x, str)][-MAX_INPUT_HISTORY:]
    except (OSError, ValueError):
        return []


def save_input_history(path: Path, items: list[str]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        trimmed = items[-MAX_INPUT_HISTORY:]
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(trimmed, fh, ensure_ascii=False)
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m harness.term", description="Coding agent in the terminal for a model server on this machine.")
    p.add_argument("task", nargs="*", help="run this task and exit; without it an interactive session starts")
    p.add_argument("-C", "--workspace", type=Path, default=Path.cwd(), help="project folder (default: here)")
    p.add_argument("--url", default=os.environ.get("INKLING_URL", "http://127.0.0.1:9931/v1"), help="server address (default %(default)s, or INKLING_URL)")
    p.add_argument("--model", default="inkling")
    p.add_argument("--context", type=int, help="context size of the server (default: what the server says, else 32768)")
    p.add_argument("--compact", default="32k", metavar="WHEN", help='when to replace the conversation by a summary: tokens (32k), "5 turns", "full" or "manual" (default %(default)s)')
    p.add_argument("--allow", action="append", default=[], metavar="PREFIX", help='run commands with this beginning without asking, for example "git diff"; may be repeated')
    p.add_argument("--no-read-ahead", action="store_true", help="do not let the server read while you type")
    p.add_argument("--max-tokens", type=int, default=4096, help="longest single answer (default %(default)s)")
    p.add_argument("--effort", default="low", choices=["none", "low", "medium", "high"], help="thinking level (default %(default)s)")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-steps", type=int, default=40, help="model calls per task before it stops (default %(default)s)")
    p.add_argument("--auto-edits", action="store_true", help="apply edits without asking (commands still ask when unsandboxed)")
    p.add_argument("--no-sandbox", action="store_true", help="disable the default srt sandbox and ask before edits and commands")
    p.add_argument("--ask", action="store_true", help="ask before edits and commands even inside the sandbox")
    p.add_argument("--show-thinking", action="store_true")
    p.add_argument("--resume", action="store_true", help="go on with the latest saved chat of this project")
    p.add_argument("--resume-id", metavar="CHAT", help="resume chat #N or ID prefix from --history")
    p.add_argument("--history", "--chats", action="store_true", help="list saved chats for this project and exit")
    p.add_argument("--no-log", action="store_true", help="do not keep the session on disk")
    p.add_argument("--log-dir", type=Path, default=Path.home() / ".inkling-term" / "sessions")
    p.add_argument("--allow-remote-server", action="store_true", help="accept a --url that is not this machine")
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    root = a.workspace.resolve()
    if not root.is_dir():
        p.error(f"{root} is not a folder")
    if a.history:
        sessions = list_sessions(a.log_dir, root)
        print(format_sessions(sessions))
        return 0
    try:
        compact = parse_compact(a.compact)
    except ValueError as exc:
        p.error(f"--compact: {exc}")
    try:
        client = Client(a.url, a.model, api_key=os.environ.get("INKLING_API_KEY", "local"), allow_remote=a.allow_remote_server)
    except ValueError as exc:
        p.error(str(exc))
    if os.name == "nt":
        os.system("")  # turns on colour codes in the Windows console
    sandbox: SrtSandbox | None = None
    if not a.no_sandbox:
        try:
            sandbox = SrtSandbox.create(root)
        except SandboxError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    auto = sandbox is not None and not a.ask
    interactive = not a.task
    screen = Screen(color=color, complete=make_completer(root)) if (interactive and can_use_tui()) else None
    term = Terminal(color, a.show_thinking, a.auto_edits or auto, auto, screen=screen)
    try:
        client.models()
    except ServerError as exc:
        if sandbox is not None:
            sandbox.close()
        print(exc, file=sys.stderr)
        return 2
    context = a.context or client.info.context or 32768
    if context < a.max_tokens + 4096:
        if sandbox is not None:
            sandbox.close()
        p.error(f"the context ({context}) must be at least --max-tokens + 4096")

    old: list[dict[str, Any]] = []
    past: list[Past] = []
    turns = 0
    pending: dict[str, Any] | None = None
    resumed_path: Path | None = None
    resume_target = a.resume_id if a.resume_id else ("latest" if a.resume else None)
    if resume_target is not None:
        resumed_path = resolve_session(a.log_dir, root, resume_target)
        if resumed_path is not None:
            old, past, _, turns, pending = load_session(resumed_path)

    session_log = SessionLog(a.log_dir, root, enabled=not a.no_log)
    if resumed_path is not None:
        session_log.switch_to_file(resumed_path)

    term.prefixes += a.allow
    tools = Tools(root, term.approve, sandbox=sandbox)
    tools.live = term.live
    settings = Settings(context, *compact, a.max_tokens, a.temperature, a.effort, a.max_steps)
    agent = Agent(client, tools, term, settings, session_log.write, old, past, ahead=Ahead(client, SCHEMAS, not a.no_read_ahead), turns=turns)
    if pending:
        agent.pending_interrupted = pending
        agent.last_end = "interrupted"

    history_file = a.log_dir.parent / "input_history"
    if screen is not None:
        if not a.no_log:
            screen.history = load_input_history(history_file)
        screen.start()

    try:
        if resume_target is not None:
            if resumed_path is not None and (old or pending):
                term.notice(f"resumed {len(old)} messages from {resumed_path.stem}")
                if interactive:
                    term.show_replay(old, pending)
            else:
                term.notice(f"no saved chat matching {resume_target!r} for this project; starting a new one")
        if cut := instructions_cut(root):
            term.notice(f"{cut} is long: the model gets only its first 6000 characters")
        if sandbox is not None and sandbox.warning:
            term.notice(sandbox.warning)
        return converse(a, agent, term, session_log, history_file)
    finally:
        agent.ahead.stop()
        if screen is not None:
            if not a.no_log:
                save_input_history(history_file, screen.history)
            screen.close()
        session_log.close()
        tools.close()


def _status_line(agent: Agent) -> str:
    s = agent.settings
    used = f"{agent.used_tokens / 1000:.1f}k" if agent.used_tokens >= 1000 else str(agent.used_tokens)
    ctx = f"{s.context // 1000}k" if s.context % 1000 == 0 else str(s.context)
    extra = " · /continue to resume" if agent.can_continue() else ""
    return f"effort {s.effort} · ctx {used}/{ctx}{extra} · Enter send · Shift+Enter newline · Esc stop · /help"


def converse(
    a: argparse.Namespace,
    agent: Agent,
    term: Terminal,
    session_log: SessionLog,
    history_file: Path,
) -> int:
    def _finish_notice(end: str) -> None:
        if end == "length":
            term.notice("the answer hit --max-tokens; type /continue to keep going")
        elif end == "steps":
            term.notice(f"stopped after {a.max_steps} model calls; type /continue to keep going")
        elif end == "full":
            term.notice("the context is full and summaries are set to manual: use /compact, then /continue")

    def run_send(text: str) -> str:
        watch = term.screen.interrupt_watch(agent.interrupt) if term.screen is not None else nullcontext()
        try:
            with watch:
                end = agent.send(content_of(text, agent.tools, term.notice))
        except ServerError as exc:
            term.notice(f"{exc}\nThe conversation is kept; send a message to try again.")
            return "error"
        except KeyboardInterrupt:
            return "interrupted"
        _finish_notice(end)
        return end

    def run_continue() -> str:
        if not agent.can_continue():
            term.notice("nothing to continue")
            return "nothing"
        watch = term.screen.interrupt_watch(agent.interrupt) if term.screen is not None else nullcontext()
        try:
            with watch:
                end = agent.continue_turn()
        except ServerError as exc:
            term.notice(f"{exc}\nThe conversation is kept; type /continue to try again.")
            return "error"
        except KeyboardInterrupt:
            return "interrupted"
        _finish_notice(end)
        return end

    if a.task:
        end = run_send(" ".join(a.task))
        term.out(term.paint("2", stats(agent)))
        return 0 if end == "done" else 1

    settings = agent.settings
    typing = Typing(agent)
    if term.screen is None:
        setup_readline(agent.tools.root)
    mode = "sandbox on (no internet, read-only .git)" if agent.tools.sandbox is not None else "SANDBOX OFF"
    log_note = f" Sessions saved in {a.log_dir}" if not a.no_log else ""
    term.out(f"{agent.tools.root} with {agent.client.base_url}, context {settings.context} tokens, {mode}. /help shows the commands.{log_note}")
    undone = ""
    while True:
        if term.screen is not None:
            term.screen.set_status(_status_line(agent))
        try:
            if term.screen is not None:
                text = term.screen.read_input("> ", on_idle=typing.look_text if agent.ahead.enabled else None).strip()
            else:
                with typing:
                    text = read_task("\n> ", typing)
        except EOFError:
            return 0
        except KeyboardInterrupt:
            term.out("\n/quit leaves")
            continue
        word, _, rest = text.partition(" ")
        rest = rest.strip()
        if not text:
            continue
        if word in ("/quit", "/exit"):
            return 0
        if word == "/help":
            term.out(HELP)
        elif word == "/new":
            session_log.switch_to_new()
            agent.reset()
            term.notice("new conversation")
        elif word == "/continue":
            if undone:
                term.echo_user(undone.strip())
                run_send(undone)
                undone = ""
            else:
                run_continue()
        elif word in ("/history", "/chats", "/sessions"):
            show_all = rest.lower() == "all"
            sessions = list_sessions(a.log_dir, None if show_all else agent.tools.root)
            term.out(format_sessions(sessions, show_workspace=show_all))
        elif word == "/resume":
            target = rest or "latest"
            found = resolve_session(a.log_dir, agent.tools.root, target)
            if found is None:
                term.notice(f"no saved chat matching {target!r}; use /history to list them")
                continue
            messages, past, _, turns, pending = load_session(found)
            if not messages and not pending:
                term.notice(f"chat {found.stem} is empty")
                continue
            session_log.switch_to_file(found)
            agent.messages = messages
            agent.past.clear()
            agent.past.extend(past)
            agent.tools.history = agent.past
            agent.turns = turns
            agent._counted = []
            agent.pending_interrupted = pending
            agent.last_end = "interrupted" if pending else "done"
            undone = ""
            term.notice(f"resumed {len(messages)} messages from {found.stem}")
            term.show_replay(messages, pending)
        elif word == "/compact" and rest:
            try:
                settings.compact_tokens, settings.compact_turns, settings.compact_auto = parse_compact(rest)
                term.notice("set for this session")
            except ValueError as exc:
                term.notice(str(exc))
        elif word == "/allow":
            if rest:
                term.prefixes.append(rest)
            term.out("\n".join(sorted(term.commands) + [f"{p} ..." for p in term.prefixes]) or "every command asks")
        elif word == "/compact":
            agent.stop_event.clear()
            watch = term.screen.interrupt_watch(agent.interrupt) if term.screen is not None else nullcontext()
            try:
                with watch:
                    agent.compact(working=False)
            except (ServerError, KeyboardInterrupt) as exc:
                term.notice(str(exc) or "stopped")
        elif word == "/undo":
            what = agent.tools.undo()
            term.notice(what)
            if what.startswith(("restored", "removed")):
                undone += f"(I took back your edit: {what}.)\n"
        elif word == "/stats":
            term.out(stats(agent))
        elif word == "/effort" and rest in ("none", "low", "medium", "high"):
            agent.settings.effort = rest
            term.notice("set; the next prompt is read from the start, because the level is part of it")
        elif word.startswith("/") and "/" not in word[1:]:
            term.notice("unknown command; /help lists them")
        else:
            full_text = undone + text
            term.echo_user(full_text)
            run_send(full_text)
            undone = ""
