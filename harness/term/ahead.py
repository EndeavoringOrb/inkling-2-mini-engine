"""Work done while the person types, reads a diff or waits for a command: the server reads what is already certain to be in the next prompt.

Nothing here changes an answer. It only fills the server's prompt cache, and every failure is ignored.
"""
from __future__ import annotations

import json
import threading
from typing import Any

from .client import Client, Warm


def segments(messages: list[dict[str, Any]], partial: str | None = None) -> list[tuple[str, str]]:
    """The prompt as the server's template lays it out: every content part is a unit of its own. partial: the unfinished last user text."""
    out: list[tuple[str, str]] = []
    for m in messages:
        content = m.get("content")
        if m["role"] == "user" and isinstance(content, list):
            out += [("user", json.dumps(p, sort_keys=True) if p.get("type") != "text" else p["text"]) for p in content]
        elif m["role"] == "user":
            out.append(("user", content or ""))
        else:
            out.append((m["role"], json.dumps(m, sort_keys=True)))
    if partial is not None:
        out.append(("partial", partial))
    return out


def extends(small: list[tuple[str, str]], big: list[tuple[str, str]]) -> bool:
    """Whether a prompt laid out as `small` is a beginning of `big`."""
    if small and small[-1][0] == "partial":
        n = len(small) - 1
        return len(big) > n and small[:n] == big[:n] and big[n][0] in ("user", "partial") and big[n][1].startswith(small[n][1])
    return small == big[:len(small)]


def settled(text: str) -> str:
    """The part of a line being typed that will hardly change: without its last two words."""
    words = text.rstrip().rsplit(None, 2)
    return text[:text.rfind(words[-2])].rstrip() if len(words) == 3 else ""


class Ahead:
    def __init__(self, client: Client, tools: list[dict[str, Any]], enabled: bool = True) -> None:
        self.client, self.tools, self.enabled = client, tools, enabled
        self._lock = threading.Lock()
        self._running: tuple[Warm, list[tuple[str, str]]] | None = None
        self._done: list[tuple[str, str]] = []  # what the server has read last
        self._failures = 0

    def want(self, messages: list[dict[str, Any]], effort: str, partial: str | None = None) -> None:
        """Asks for this prompt to be read. Returns at once; at most one request runs."""
        if not self.enabled or self._failures >= 2:
            return
        if not (partial and self.client.info.prefill):
            partial = None  # other servers can only read complete messages
        goal = segments(messages, partial)
        with self._lock:
            if self._running:
                if not extends(self._running[1], goal):
                    self._running[0].cancel()
                return  # called again soon, or the real request comes
            if extends(goal, self._done):
                return
            if partial and self._done and self._done[-1][0] == "partial" and extends(self._done, goal) and len(partial) - len(self._done[-1][1]) < 80:
                return  # not worth a request yet
            warm = self.client.warm(messages, self.tools, effort, partial)
            self._running = (warm, goal)
        threading.Thread(target=self._wait, args=(warm, goal), daemon=True).start()

    def _wait(self, warm: Warm, goal: list[tuple[str, str]]) -> None:
        ok = warm.run()
        with self._lock:
            self._running = None
            if ok:
                self._done, self._failures = goal, 0
            elif not warm.cancelled:
                self._failures += 1

    def settle(self, messages: list[dict[str, Any]]) -> None:
        """Before the real request: work that is part of it goes on (the server takes the request right after), other work is stopped."""
        goal = segments(messages)
        with self._lock:
            if self._running and not extends(self._running[1], goal):
                self._running[0].cancel()
            self._done = goal

    def stop(self) -> None:
        with self._lock:
            if self._running:
                self._running[0].cancel()
