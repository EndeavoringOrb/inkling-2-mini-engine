"""Streaming chat client for a model server on this machine.

It never leaves the machine: proxies from the environment are ignored, redirects are refused, and only loopback
addresses are accepted unless the caller says otherwise.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

OnDelta = Callable[[str, str], None]  # ("reasoning" | "content" | "tool", text)


class ServerError(RuntimeError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def check_local_url(url: str, allow_remote: bool = False) -> str:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"not an http(s) URL: {url}")
    if not allow_remote:
        host = parts.hostname
        try:
            local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = host == "localhost"
        if not local:
            raise ValueError(f"{host} is not this machine. The harness sends your code to this address; pass --allow-remote-server if that is what you want.")
    return url.rstrip("/")


@dataclass
class Reply:
    message: dict[str, Any]
    finish_reason: str = "stop"
    usage: dict[str, Any] = field(default_factory=dict)
    first_token_s: float = 0.0
    total_s: float = 0.0
    interrupted: bool = False

    @property
    def prompt_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens") or 0)

    @property
    def cached_tokens(self) -> int:
        return int((self.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

    @property
    def completion_tokens(self) -> int:
        return int(self.usage.get("completion_tokens") or 0)

    @property
    def write_s(self) -> float | None:
        """Seconds spent writing, or None when the answer arrived in one piece (some servers send a tool call only when it is complete),
        so reading and writing time cannot be told apart."""
        seconds = self.total_s - self.first_token_s
        return seconds if self.first_token_s and self.completion_tokens > 1 and seconds * 1000 > self.completion_tokens else None


@dataclass
class Info:
    """What the server says about itself in /models. Unknown fields stay at their defaults."""
    models: list[str] = field(default_factory=list)
    context: int | None = None
    prefill: bool = False  # it has POST /prefill, which reads an unfinished prompt (this repository's engine)
    continue_final: bool = False  # it supports continue_final_message on /chat/completions


def _context_of(model: dict[str, Any]) -> int | None:
    meta = model.get("meta") if isinstance(model.get("meta"), dict) else {}
    for source in (model, meta):
        for key in ("context_length", "max_model_len", "context_window", "max_context_length", "n_ctx"):
            if isinstance(source.get(key), int) and source[key] > 0:
                return source[key]
    return None


class Warm:
    """A request that only makes the server read a prompt. run() blocks; cancel() may come from another thread."""

    def __init__(self, base_url: str, path: str, headers: dict[str, str], body: bytes, timeout: float) -> None:
        parts = urllib.parse.urlsplit(base_url)
        kind = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self._conn = kind(parts.hostname or "", parts.port, timeout=timeout)
        self._path, self._headers, self._body = parts.path + path, headers, body
        self.cancelled = False

    def run(self) -> bool:
        try:
            self._conn.request("POST", self._path, self._body, self._headers)
            if self.cancelled:
                return False
            resp = self._conn.getresponse()
            resp.read()
            return resp.status == 200 and not self.cancelled
        except (OSError, http.client.HTTPException, AttributeError, ValueError):
            return False
        finally:
            self._conn.close()

    def cancel(self) -> None:
        self.cancelled = True
        sock = self._conn.sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Client:
    def __init__(self, base_url: str, model: str = "inkling", api_key: str = "local", timeout_s: float = 1800.0, allow_remote: bool = False) -> None:
        self.base_url = check_local_url(base_url, allow_remote)
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.info = Info()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self._conn_lock = threading.Lock()
        self._active_conn: http.client.HTTPConnection | None = None
        self._cancelled = False

    def cancel(self) -> None:
        """Abort the in-flight chat() request, closing its socket so the server stops generating."""
        with self._conn_lock:
            self._cancelled = True
            conn = self._active_conn
        if conn is not None and conn.sock is not None:
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

    def _open(self, path: str, body: dict[str, Any] | None, timeout: float):
        req = urllib.request.Request(
            self.base_url + path,
            data=None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
        )
        try:
            return self._opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read(4000).decode("utf-8", errors="replace")
            raise ServerError(f"the server answered HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, socket.timeout, ConnectionError) as exc:
            raise ServerError(f"no model server at {self.base_url} ({getattr(exc, 'reason', exc)})") from exc

    def models(self) -> list[str]:
        """Asks the server what it is; self.info keeps the answer."""
        with self._open("/models", None, 10.0) as resp:
            answer = json.load(resp)
        data = [m for m in answer.get("data") or [] if isinstance(m, dict)]
        mine = next((m for m in data if m.get("id") == self.model), data[0] if data else {})
        self.info = Info([str(m.get("id")) for m in data], _context_of(mine), bool(mine.get("prefill")), bool(mine.get("continue_final_message")))
        return self.info.models

    def warm(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], effort: str, partial: str | None = None) -> Warm:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "tools": tools, "reasoning_effort": effort}
        if self.info.prefill:
            if partial:
                body["partial_user"] = partial
        else:
            body |= {"max_tokens": 1, "temperature": 0, "stream": False}
        return Warm(self.base_url, "/prefill" if self.info.prefill else "/chat/completions", self._headers(),
                    json.dumps(body, ensure_ascii=False).encode("utf-8"), self.timeout_s)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        effort: str,
        on_delta: OnDelta | None = None,
        continue_final_message: bool = False,
        stop_event: threading.Event | None = None,
    ) -> Reply:
        """One streamed completion. Ctrl-C or cancel() closes the connection (which stops the server) and returns what arrived."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": effort,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body["tools"] = tools
        if continue_final_message:
            body["continue_final_message"] = True
        emit = on_delta or (lambda kind, text: None)
        text: list[str] = []
        thought: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        reply = Reply(message={"role": "assistant"}, finish_reason="")
        start = time.monotonic()
        done = False
        parts = urllib.parse.urlsplit(self.base_url + "/chat/completions")
        kind = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        conn = kind(parts.hostname or "", parts.port, timeout=self.timeout_s)
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        with self._conn_lock:
            self._cancelled = False
            self._active_conn = conn

        def is_stopped() -> bool:
            return self._cancelled or (stop_event is not None and stop_event.is_set())

        try:
            if is_stopped():
                reply.interrupted = True
            else:
                conn.request("POST", path, payload, self._headers())
                resp = conn.getresponse()
                if resp.status >= 400:
                    detail = resp.read(4000).decode("utf-8", errors="replace")
                    if is_stopped():
                        reply.interrupted = True
                    else:
                        raise ServerError(f"the server answered HTTP {resp.status}: {detail}")
                else:
                    while True:
                        if is_stopped():
                            reply.interrupted = True
                            break
                        raw = resp.readline()
                        if not raw:
                            if is_stopped():
                                reply.interrupted = True
                            break
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            done = True
                            break
                        chunk = json.loads(data)
                        if chunk.get("error"):
                            raise ServerError(f"the server reported: {chunk['error']}")
                        if chunk.get("usage"):
                            reply.usage = chunk["usage"]
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}
                            if not reply.first_token_s and any(delta.get(k) for k in ("reasoning_content", "content", "tool_calls")):
                                reply.first_token_s = time.monotonic() - start
                            if delta.get("reasoning_content"):
                                thought.append(delta["reasoning_content"])
                                emit("reasoning", delta["reasoning_content"])
                            if delta.get("content"):
                                text.append(delta["content"])
                                emit("content", delta["content"])
                            for part in delta.get("tool_calls") or []:
                                _merge_call(calls, part, emit)
                            if choice.get("finish_reason"):
                                reply.finish_reason = choice["finish_reason"]
        except KeyboardInterrupt:
            reply.interrupted = True
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            if is_stopped():
                reply.interrupted = True
            else:
                if isinstance(exc, (OSError, http.client.HTTPException)) and not text and not thought and not calls and not done and not reply.finish_reason:
                    raise ServerError(f"no model server at {self.base_url} ({exc})") from exc
                raise ServerError(f"the connection to the model server broke: {exc}") from exc
        finally:
            with self._conn_lock:
                self._active_conn = None
            try:
                conn.close()
            except OSError:
                pass
        if not reply.interrupted and is_stopped():
            reply.interrupted = True
        if not reply.interrupted and not done and not reply.finish_reason:
            raise ServerError("the server closed the connection before the answer was complete (its log says why)")
        reply.total_s = time.monotonic() - start
        msg = reply.message
        msg["content"] = "".join(text) or None
        if thought:
            msg["reasoning_content"] = "".join(thought)
        if calls and not reply.interrupted:
            msg["tool_calls"] = [calls[i] for i in sorted(calls)]
        return reply


def _merge_call(calls: dict[int, dict[str, Any]], part: dict[str, Any], emit: OnDelta) -> None:
    """OpenAI streams a call in pieces that share an index; inkling.exe sends each call whole, sometimes without an index."""
    index = part.get("index")
    if index is None:
        known = [i for i, c in calls.items() if part.get("id") and c["id"] == part["id"]]
        index = known[0] if known else len(calls)
    fn = part.get("function") or {}
    call = calls.get(index)
    if call is None:
        call = calls[index] = {"id": part.get("id") or f"call_{index}", "type": "function", "function": {"name": "", "arguments": ""}}
    if part.get("id"):
        call["id"] = part["id"]
    if fn.get("name"):
        call["function"]["name"] = fn["name"]
        emit("tool", fn["name"])
    args = fn.get("arguments")
    if args:
        call["function"]["arguments"] += args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
