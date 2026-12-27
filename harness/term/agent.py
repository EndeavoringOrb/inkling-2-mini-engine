"""The conversation loop.

Local servers re-read only what is new when a prompt starts with exactly the text of an earlier one. So the message list is
append-only: nothing earlier is rewritten, dates and file contents never go into the system prompt, and the model's own
reasoning and tool calls are sent back unchanged. The one exception is compaction. What it removes stays in `past`, word for word, and the
model can search it.
"""
from __future__ import annotations

import json
import os
import platform
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .ahead import Ahead
from .client import Client, Reply
from .tools import SCHEMAS, Past, Result, Tools

SYSTEM = """You are a coding agent working in a terminal on a person's project. The workspace root is the current directory; give paths relative to it.
- Look before you edit: search, then read only the parts you need.
- Make small edits with edit_file. The person sees each diff and each command and may reject it; if so, do what they say instead of trying it again.
- After a change, run the project's tests or another check, and fix what fails. Say so plainly if something was not checked.
- Long output is shortened and old parts of the conversation may be replaced by a summary. search_history and read_history give you the exact words.
- When the task is done, stop calling tools and answer in a few sentences."""

SUMMARY_REQUEST = """The conversation is nearly too long for your context. Write a handover note for yourself; it will replace everything above. Include: the person's request and every instruction they gave, what is done (files and functions), what was found, the state of the tests, and the next steps. Do not call tools."""

AGENTS_CHARS = 6000
IMAGE_TOKENS = 1200  # a guess, used only until the server has counted


class View(Protocol):
    def delta(self, kind: str, text: str) -> None: ...
    def reply(self, reply: Reply) -> None: ...
    def tool_start(self, name: str, args: str) -> None: ...
    def tool_end(self, name: str, result: Result) -> None: ...
    def notice(self, text: str) -> None: ...


@dataclass
class Settings:
    context: int = 32768
    compact_tokens: int = 0  # summarize when the conversation is longer than this; 0: only when the context is full
    compact_turns: int = 0  # summarize after this many requests of the person; 0: never because of their number
    compact_auto: bool = True  # False: only /compact
    max_tokens: int = 4096
    temperature: float = 0.2
    effort: str = "low"
    max_steps: int = 40


def system_prompt(root: Path, sandbox: bool = False) -> str:
    text = f"{SYSTEM}\nSystem: {platform.system()}, commands run in {'bash' if os.name == 'posix' else 'cmd.exe'}."
    if sandbox:
        text += "\nCommands run in a sandbox with no internet access and a read-only .git directory (git status and git diff work; git commit, git push, and writes to .git are blocked)."
    for name in ("AGENTS.md", "CLAUDE.md"):
        path = root / name
        if path.is_file() and not path.is_symlink():
            text += f"\n\nThe project's {name}:\n{path.read_text(encoding='utf-8', errors='replace')[:AGENTS_CHARS]}"
            break
    return text


def instructions_cut(root: Path) -> str | None:
    """The name of the instruction file if it is too long to be sent whole."""
    for name in ("AGENTS.md", "CLAUDE.md"):
        path = root / name
        if path.is_file() and not path.is_symlink():
            return name if len(path.read_text(encoding="utf-8", errors="replace")) > AGENTS_CHARS else None
    return None


def text_of(content: Any) -> str:
    """The text of a message whose content may be a list of parts."""
    if isinstance(content, list):
        return "\n".join(p["text"] if p.get("type") == "text" else "[image]" for p in content)
    return content or ""


def _size(message: dict[str, Any]) -> int:
    """About how many tokens a message has, at 3 characters each."""
    content = message.get("content")
    images = sum(p.get("type") != "text" for p in content) if isinstance(content, list) else 0
    return len(json.dumps({**message, "content": text_of(content)}, ensure_ascii=False)) // 3 + images * IMAGE_TOKENS


@dataclass
class Agent:
    client: Client
    tools: Tools
    view: View
    settings: Settings = field(default_factory=Settings)
    log: Callable[[dict[str, Any]], None] = lambda entry: None
    messages: list[dict[str, Any]] = field(default_factory=list)
    past: list[Past] = field(default_factory=list)
    replies: list[Reply] = field(default_factory=list)
    ahead: Ahead | None = None
    turns: int = 0  # requests since the last summary
    pending_interrupted: dict[str, Any] | None = None  # partial assistant turn kept for seamless /continue
    last_end: str = ""
    stop_event: threading.Event = field(default_factory=threading.Event)
    _counted: list[tuple[int, int]] = field(default_factory=list)  # (number of messages, their tokens as the server counted them)

    def __post_init__(self) -> None:
        self.tools.history = self.past
        if self.ahead is None:
            self.ahead = Ahead(self.client, SCHEMAS, enabled=False)
        if not self.messages:
            self.reset()

    @property
    def used_tokens(self) -> int:
        return self._counted[-1][1] if self._counted else 0

    def reset(self) -> None:
        self.messages, self._counted, self.turns = [], [], 0
        self.pending_interrupted = None
        self.last_end = ""
        self.stop_event.clear()
        self.past.clear()
        self.log({"t": time.time(), "new": True})
        self._add({"role": "system", "content": system_prompt(self.tools.root, sandbox=self.tools.sandbox is not None)}, keep=False)

    def interrupt(self) -> None:
        """Signal the active model request or running tool to stop."""
        self.stop_event.set()
        self.client.cancel()

    def _commit_pending_interrupted(self) -> None:
        """Finalize an interrupted partial assistant turn when the user sends a new message instead of /continue."""
        pending = self.pending_interrupted
        if not pending:
            return
        self.pending_interrupted = None
        msg: dict[str, Any] = {"role": "assistant"}
        if pending.get("reasoning_content"):
            msg["reasoning_content"] = pending["reasoning_content"]
        if pending.get("content"):
            msg["content"] = pending["content"] + "\n[interrupted by the person]"
        else:
            msg["content"] = "[interrupted by the person]"
        self._add(msg)

    def can_continue(self) -> bool:
        if self.pending_interrupted:
            return True
        if self.last_end == "length" and len(self.messages) > 1 and self.messages[-1]["role"] == "assistant" and not self.messages[-1].get("tool_calls"):
            return True
        if self.last_end in ("interrupted", "steps", "full", "error") and len(self.messages) > 1 and self.messages[-1]["role"] in ("user", "tool"):
            return True
        return False

    def _add(self, message: dict[str, Any], full: str | None = None, keep: bool = True) -> None:
        """full: the whole text, if the message has a shortened one. keep: whether it belongs to what was really said."""
        self.messages.append(message)
        entry: dict[str, Any] = {"t": time.time(), "message": message}
        if full is not None:
            entry["full"] = full
        if not keep:
            entry["keep"] = False
        self.log(entry)
        if keep:
            self.past.append(past_of(message, full))

    def read_ahead(self, parts: list[dict[str, Any]] | None = None, partial: str | None = None) -> None:
        """Lets the server read the conversation so far, plus a request that is still being typed."""
        if self.pending_interrupted:
            return  # keep the server's cached KV state for the interrupted turn intact for /continue
        messages = self.messages + ([{"role": "user", "content": parts}] if parts else [])
        self.ahead.want(list(messages), self.settings.effort, partial)

    def _ask(self, messages: list[dict[str, Any]], max_tokens: int | None = None, continue_final: bool = False) -> Reply:
        s = self.settings
        if not continue_final:
            self.ahead.settle(messages)
        # the tool list stays in the request even when no call is wanted: it is part of the cached prefix
        reply = self.client.chat(messages, SCHEMAS, max_tokens=max_tokens or s.max_tokens, temperature=s.temperature,
                                 effort=s.effort, on_delta=self.view.delta,
                                 continue_final_message=continue_final, stop_event=self.stop_event)
        self.replies.append(reply)
        self.view.reply(reply)
        self.log({"t": time.time(), "usage": reply.usage, "first_token_s": round(reply.first_token_s, 3), "total_s": round(reply.total_s, 3), "finish": reply.finish_reason})
        return reply

    @staticmethod
    def _merge_assistant(base: dict[str, Any] | None, extra: dict[str, Any]) -> dict[str, Any]:
        if not base:
            return dict(extra)
        merged: dict[str, Any] = {"role": "assistant"}
        reasoning = (base.get("reasoning_content") or "") + (extra.get("reasoning_content") or "")
        content = (base.get("content") or "") + (extra.get("content") or "")
        if reasoning:
            merged["reasoning_content"] = reasoning
        merged["content"] = content or None
        if extra.get("tool_calls"):
            merged["tool_calls"] = extra["tool_calls"]
        return merged

    def send(self, content: str | list[dict[str, Any]]) -> str:
        """Run one request of the person to its end. Returns: done, interrupted, length, steps or full."""
        s = self.settings
        self.stop_event.clear()
        self._commit_pending_interrupted()
        if s.compact_auto and s.compact_turns and self.turns >= s.compact_turns:
            self.compact(working=False)
        self.turns += 1
        self._add({"role": "user", "content": content})
        return self._run_loop()

    def continue_turn(self) -> str:
        """Continue an interrupted, length-limited, or step-limited turn without injecting a fake user message."""
        self.stop_event.clear()
        if self.pending_interrupted:
            base = self.pending_interrupted
            if self.client.info.continue_final:
                return self._run_loop(continue_from=base, from_length=False)
            self.view.notice("the running server does not advertise continue_final_message; rebuild/restart it for seamless /continue. Falling back to a continuation prompt.")
            self.pending_interrupted = None
            clean: dict[str, Any] = {"role": "assistant"}
            if base.get("reasoning_content"):
                clean["reasoning_content"] = base["reasoning_content"]
            clean["content"] = base.get("content") or None
            self._add(clean)
            self._add({"role": "user", "content": "continue"})
            return self._run_loop()
        if self.last_end == "length" and len(self.messages) > 1 and self.messages[-1]["role"] == "assistant" and not self.messages[-1].get("tool_calls"):
            base = self.messages[-1]
            if self.client.info.continue_final:
                return self._run_loop(continue_from=base, from_length=True)
            self._add({"role": "user", "content": "continue"})
            return self._run_loop()
        if self.last_end in ("interrupted", "steps", "full", "error") and len(self.messages) > 1 and self.messages[-1]["role"] in ("user", "tool"):
            return self._run_loop()
        return "nothing"

    def _run_loop(self, continue_from: dict[str, Any] | None = None, from_length: bool = False) -> str:
        s = self.settings
        self.tools.stop_event = self.stop_event
        popped_for_length = False
        try:
            for _ in range(s.max_steps):
                if continue_from is not None:
                    req_messages = (self.messages[:-1] if from_length and not popped_for_length else self.messages) + [continue_from]
                    if not self._make_room():
                        self.last_end = "full"
                        return "full"
                    try:
                        reply = self._ask(req_messages, continue_final=True)
                    except Exception:
                        self.last_end = "error"
                        raise
                    if from_length and not popped_for_length:
                        self.messages.pop()
                        if self._counted and self._counted[-1][0] > len(self.messages):
                            self._counted.pop()
                        self.log({"t": time.time(), "pop_last": True})
                        popped_for_length = True
                else:
                    if not self._make_room():
                        self.last_end = "full"
                        return "full"
                    try:
                        reply = self._ask(self.messages)
                    except Exception:
                        self.last_end = "error"
                        raise
                msg = reply.message
                calls = msg.get("tool_calls") or []
                for call in calls:  # the server's template refuses arguments that are not a JSON object
                    try:
                        valid = isinstance(json.loads(call["function"]["arguments"] or "{}"), dict)
                    except ValueError:
                        valid = False
                    call["_bad"] = not valid
                if reply.interrupted:
                    merged = self._merge_assistant(continue_from, {k: v for k, v in msg.items() if k != "tool_calls"})
                    if merged.get("content") or merged.get("reasoning_content"):
                        merged.pop("tool_calls", None)
                        self.pending_interrupted = merged
                        self.log({"t": time.time(), "interrupted": merged})
                    else:
                        self.pending_interrupted = None
                    self.last_end = "interrupted"
                    return "interrupted"
                bad = [call.pop("_bad") for call in calls]
                broken = [call["function"]["arguments"] for call in calls]
                for call, is_bad in zip(calls, bad):
                    if is_bad:
                        call["function"]["arguments"] = "{}"
                merged = self._merge_assistant(continue_from, msg)
                if continue_from is not None:
                    self.pending_interrupted = None
                    continue_from = None
                if merged.get("content") or calls or merged.get("reasoning_content"):
                    self._add(merged)
                    if reply.usage:
                        self._counted.append((len(self.messages), reply.prompt_tokens + reply.completion_tokens))
                if not calls:
                    self.last_end = "length" if reply.finish_reason == "length" else "done"
                    return self.last_end
                stop = False
                for call, is_bad, raw in zip(calls, bad, broken):
                    name = call["function"]["name"]
                    self.view.tool_start(name, raw)
                    if stop or self.stop_event.is_set():
                        stop = True
                        result = Result(False, "Not run: the person interrupted.")
                    elif is_bad:
                        cut = " The answer hit the length limit; write less at a time." if reply.finish_reason == "length" else ""
                        result = Result(False, f"Error: the arguments were not valid JSON.{cut} Send the call again.")
                    else:
                        self.read_ahead()  # while the person decides or the command runs
                        try:
                            result = self.tools.run(call)
                            if self.stop_event.is_set():
                                stop = True
                        except KeyboardInterrupt:
                            result, stop = Result(False, "Not run: the person interrupted."), True
                    self.view.tool_end(name, result)
                    self._add({"role": "tool", "tool_call_id": call["id"], "name": name,
                               "content": [{"type": "text", "text": result.text}, result.image] if result.image else result.text}, result.full)
                if stop:
                    self.last_end = "interrupted"
                    return "interrupted"
            self.last_end = "steps"
            return "steps"
        finally:
            self.tools.stop_event = None

    # ---- context ----
    def _estimate(self, count: int | None = None) -> int:
        """Tokens of the first `count` messages: what the server counted, plus a guess for those that came after."""
        count = len(self.messages) if count is None else count
        at, known = max((c for c in self._counted if c[0] <= count), default=(0, 0))
        return known + sum(_size(m) for m in self.messages[at:count])

    def _make_room(self) -> bool:
        s = self.settings
        size, most = self._estimate(), s.context - s.max_tokens
        if s.compact_auto and len(self.messages) > 3 and (size > most or (s.compact_tokens and size > s.compact_tokens and len(self.messages) > 6)):
            self.compact()
            size = self._estimate()
        return s.compact_auto or size <= most

    def compact(self, working: bool = True) -> bool:
        """Replaces the history by the model's own summary; the next prompt is read from the start. Until there is a summary nothing changes,
        so an error or Ctrl-C leaves the conversation as it was. working: in the middle of a request, not between two."""
        s = self.settings
        if len(self.messages) < 4:
            self.view.notice("nothing to compact yet")
            return False
        self.view.notice("writing a summary; the exact words stay searchable")
        # The newest messages may be what does not fit: leave them out of the summary's prompt and carry them over, shortened.
        cut = len(self.messages)
        while self._estimate(cut) > s.context - 2048 and cut > 3:
            cut -= 1
        while cut > 1 and self.messages[cut - 1].get("tool_calls"):  # a call goes with its result
            cut -= 1
        tail = self.messages[cut:]
        reply = self._ask(self.messages[:cut] + [{"role": "user", "content": SUMMARY_REQUEST}], max_tokens=1500)
        if reply.interrupted:
            raise KeyboardInterrupt
        note = (reply.message.get("content") or "").strip()
        if not note:
            if self._estimate() <= s.context - s.max_tokens:
                self.view.notice("the model wrote no summary; the conversation stays as it is")
                return False
            note = "(No summary could be written. Use search_history and read_history to see what was said and done.)"
        carried = "\n\n".join(f"Result of {m.get('name', 'a tool')}:\n{text_of(m['content'])[:3000]}" for m in tail if m["role"] == "tool")
        text = f"Summary of our work so far (#1 to #{len(self.past)} of the history hold the exact words):\n{note}"
        if carried:
            text += f"\n\n{carried}"
        if working:
            last = next((text_of(m["content"]) for m in reversed(self.messages) if m["role"] == "user"), "")
            text += f"\n\nMy last message was:\n{last[:s.context]}\n\nContinue from there."
        self.messages, self._counted, self.turns = [], [], 0
        self.pending_interrupted = None
        self.log({"t": time.time(), "compacted": True})
        self._add({"role": "system", "content": system_prompt(self.tools.root)}, keep=False)
        self._add({"role": "user", "content": text}, keep=False)
        return True


def past_of(message: dict[str, Any], full: str | None = None) -> Past:
    text = full if full is not None else text_of(message.get("content"))
    for call in message.get("tool_calls") or []:
        text += f"\n[call {call['function']['name']}] {_readable(call['function']['arguments'])}"
    return Past({"user": "person", "assistant": "you"}.get(message["role"], message["role"]), message.get("name") or "", text.strip("\n"))


def _readable(arguments: str) -> str:
    """Arguments with real line breaks, so that a search finds lines of an edit."""
    try:
        args = json.loads(arguments or "{}")
        return "\n".join(f"{k}: {v}" for k, v in args.items())
    except (ValueError, AttributeError):
        return arguments
