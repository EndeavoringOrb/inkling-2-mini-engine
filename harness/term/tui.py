"""Split-pane terminal UI (stdlib only): scrolling transcript above, pinned input composer below.

Uses DECSTBM scroll regions so output scrolls naturally into the terminal's own scrollback buffer while the
text entry box stays cleanly separated at the bottom. Handles Kitty CSI-u / xterm modifyOtherKeys Shift+Enter,
bracketed and unbracketed paste, readline-like multiline editing, and SSH-friendly Escape interruption.
"""
from __future__ import annotations

import atexit
import codecs
import os
import re
import select
import shutil
import signal
import sys
import threading
import time
import unicodedata
from contextlib import suppress
from typing import Any, Callable

try:
    import termios
except ImportError:  # Windows: falls back to plain terminal mode
    termios = None  # type: ignore[assignment]

ESC_DELAY = 0.12  # seconds to wait after a bare ESC so split SSH escape sequences are not mistaken for Escape
PASTE_BURST_WAIT = 0.03  # seconds to check for more pasted bytes after CR/LF outside bracketed paste

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


def can_use_tui() -> bool:
    if termios is None or not sys.stdin.isatty() or not sys.stdout.isatty():
        return False
    if os.environ.get("TERM", "") == "dumb":
        return False
    size = shutil.get_terminal_size((80, 24))
    return size.lines >= 6 and size.columns >= 20


def _char_width(ch: str) -> int:
    if not ch:
        return 0
    if ch == "\r" or ch == "\n":
        return 0
    if unicodedata.combining(ch):
        return 0
    cat = unicodedata.category(ch)
    if cat in ("Cc", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _display_width(text: str) -> int:
    plain = _ANSI_RE.sub("", text)
    return sum(_char_width(ch) for ch in plain)


class _KeyReader:
    """Decodes raw bytes from a TTY fd into high-level key events, handling split SSH packets and UTF-8."""

    def __init__(self, fd: int) -> None:
        self.fd = fd
        self._buf = bytearray()
        self._utf8 = codecs.getincrementaldecoder("utf-8")("replace")

    def _fill(self, timeout: float | None, wake_fd: int | None = None) -> bool:
        """Wait for bytes on self.fd. Returns False on timeout, wake_fd readable, or EOF."""
        fds = [self.fd] if wake_fd is None else [self.fd, wake_fd]
        while True:
            try:
                ready, _, _ = select.select(fds, [], [], timeout)
            except InterruptedError:
                return False
            if not ready:
                return False
            if wake_fd is not None and wake_fd in ready:
                return False
            try:
                chunk = os.read(self.fd, 4096)
            except BlockingIOError:
                return False
            except OSError:
                return False
            if not chunk:
                return False
            self._buf.extend(chunk)
            return True

    def _need_byte(self, timeout: float, wake_fd: int | None = None) -> int | None:
        if self._buf:
            return self._buf.pop(0)
        if not self._fill(timeout, wake_fd):
            return None
        return self._buf.pop(0) if self._buf else None

    def _more_waiting(self, timeout: float) -> bool:
        return bool(self._buf) or self._fill(timeout)

    def read_event(self, timeout: float | None = None, wake_fd: int | None = None, esc_only: bool = False) -> tuple[str, str] | None:
        """Return (kind, value) or None on timeout/wake.

        Kinds: char, enter, newline, esc, paste, backspace, delete, tab,
               left, right, up, down, home, end, word_left, word_right, word_backspace,
               ctrl_c, ctrl_d, ctrl_k, ctrl_u, ctrl_w, ctrl_l, eof, ignore.
        """
        if not self._buf:
            if not self._fill(timeout, wake_fd):
                return None
        b = self._buf.pop(0)

        if b == 0x1B:
            return self._read_escape(wake_fd=wake_fd, esc_only=esc_only)

        if esc_only:
            if b == 0x03:
                return ("ctrl_c", "")
            return ("ignore", "")

        if b == 0x03:
            return ("ctrl_c", "")
        if b == 0x04:
            return ("ctrl_d", "")
        if b == 0x01:
            return ("home", "")
        if b == 0x05:
            return ("end", "")
        if b == 0x02:
            return ("left", "")
        if b == 0x06:
            return ("right", "")
        if b == 0x0B:
            return ("ctrl_k", "")
        if b == 0x15:
            return ("ctrl_u", "")
        if b == 0x17:
            return ("ctrl_w", "")
        if b == 0x0C:
            return ("ctrl_l", "")
        if b in (0x7F, 0x08):
            return ("backspace", "")
        if b == 0x09:
            return ("tab", "")
        if b in (0x0D, 0x0A):
            # Collapse CRLF arriving together
            if b == 0x0D and self._more_waiting(0.005) and self._buf and self._buf[0] == 0x0A:
                self._buf.pop(0)
            # Non-bracketed paste: more lines waiting immediately after CR/LF
            if self._more_waiting(PASTE_BURST_WAIT):
                return ("newline", "")
            return ("enter", "")
        if b < 0x20:
            return ("ignore", "")

        raw = bytearray([b])
        while True:
            ch = self._utf8.decode(bytes(raw), final=False)
            if ch:
                return ("char", ch)
            nxt = self._need_byte(0.05)
            if nxt is None:
                return ("char", self._utf8.decode(b"", final=True) or "")
            raw.append(nxt)

    def _read_escape(self, wake_fd: int | None = None, esc_only: bool = False) -> tuple[str, str]:
        if not self._buf and not self._fill(ESC_DELAY, wake_fd):
            # If wake_fd became readable while waiting, do NOT trigger a false Escape
            if wake_fd is not None:
                with suppress(OSError, ValueError):
                    if select.select([wake_fd], [], [], 0)[0]:
                        return ("ignore", "")
            return ("esc", "")
        if not self._buf:
            return ("ignore", "")
        b1 = self._buf.pop(0)

        if b1 == ord("["):
            return self._read_csi(wake_fd=wake_fd, esc_only=esc_only)
        if b1 == ord("O"):
            b2 = self._need_byte(ESC_DELAY, wake_fd)
            if b2 is None or esc_only:
                return ("ignore", "")
            return {
                ord("A"): ("up", ""),
                ord("B"): ("down", ""),
                ord("C"): ("right", ""),
                ord("D"): ("left", ""),
                ord("H"): ("home", ""),
                ord("F"): ("end", ""),
                ord("M"): ("enter", ""),
            }.get(b2, ("ignore", ""))
        if b1 in (ord("]"), ord("P"), ord("_"), ord("^")):
            # Consume OSC/DCS/APC/PM string until BEL or ST (ESC \)
            while True:
                c = self._need_byte(0.1, wake_fd)
                if c is None or c == 0x07:
                    break
                if c == 0x1B:
                    nxt = self._need_byte(0.05, wake_fd)
                    if nxt == ord("\\") or nxt is None:
                        break
            return ("ignore", "")
        if b1 == 0x1B:
            return ("esc", "")
        if esc_only:
            return ("ignore", "")
        if b1 in (0x0D, 0x0A):
            return ("newline", "")
        if b1 == ord("b"):
            return ("word_left", "")
        if b1 == ord("f"):
            return ("word_right", "")
        if b1 in (0x7F, 0x08):
            return ("word_backspace", "")
        return ("ignore", "")

    def _read_csi(self, wake_fd: int | None = None, esc_only: bool = False) -> tuple[str, str]:
        params = bytearray()
        while len(params) < 64:
            c = self._need_byte(0.1, wake_fd)
            if c is None:
                return ("ignore", "")
            if 0x40 <= c <= 0x7E:
                return self._decode_csi(params.decode("ascii", errors="ignore"), chr(c), esc_only=esc_only)
            params.append(c)
        return ("ignore", "")

    def _decode_csi(self, params: str, final: str, esc_only: bool = False) -> tuple[str, str]:
        # Kitty keyboard protocol disambiguated Escape: CSI 27 u or CSI 27 ; 1 u
        if final == "u":
            return self._decode_csi_u(params, esc_only=esc_only)

        # xterm modifyOtherKeys: CSI 27 ; mod ; codepoint ~
        if final == "~" and params.startswith("27;"):
            parts = params.split(";")
            if len(parts) == 3:
                try:
                    mod = int(parts[1].split(":")[0] or "1")
                    code = int(parts[2].split(":")[0] or "0")
                except ValueError:
                    return ("ignore", "")
                if code == 27 and mod in (1, 0):
                    return ("esc", "")
                if esc_only:
                    return ("ignore", "")
                return self._decode_key_code(code, mod)

        if esc_only:
            return ("ignore", "")

        # Bracketed paste
        if final == "~" and params == "200":
            return ("paste", self._read_bracketed_paste())

        # CSI 13 ; mod ~ (variant Shift+Enter)
        if final == "~" and params.startswith("13;"):
            parts = params.split(";")
            try:
                mod = int(parts[1].split(":")[0] or "1")
            except ValueError:
                mod = 1
            return self._decode_key_code(13, mod)

        # Arrows and navigation with optional modifiers
        mod = 1
        if ";" in params:
            try:
                mod = int(params.split(";")[1].split(":")[0] or "1")
            except ValueError:
                mod = 1
        if final == "A":
            return ("up", "")
        if final == "B":
            return ("down", "")
        if final == "C":
            return ("word_right", "") if mod in (3, 5) else ("right", "")
        if final == "D":
            return ("word_left", "") if mod in (3, 5) else ("left", "")
        if final == "H":
            return ("home", "")
        if final == "F":
            return ("end", "")
        if final == "~":
            base = params.split(";")[0]
            if base in ("1", "7"):
                return ("home", "")
            if base in ("4", "8"):
                return ("end", "")
            if base == "3":
                return ("delete", "")
        return ("ignore", "")

    def _decode_csi_u(self, params: str, esc_only: bool = False) -> tuple[str, str]:
        parts = params.split(";")
        if not parts:
            return ("ignore", "")
        try:
            code = int(parts[0].split(":")[0] or "0")
            mod_field = parts[1] if len(parts) > 1 else "1"
            mod_parts = mod_field.split(":")
            mod = int(mod_parts[0] or "1")
            event_type = int(mod_parts[1]) if len(mod_parts) > 1 and mod_parts[1] else 1
        except ValueError:
            return ("ignore", "")
        if event_type == 3:  # key release event
            return ("ignore", "")
        if code == 27 and mod in (1, 0):
            return ("esc", "")
        if esc_only:
            return ("ignore", "")
        # Strip lock bits (caps=64, num=128)
        eff_mod = ((mod - 1) & ~0xC0) + 1 if mod >= 1 else 1
        return self._decode_key_code(code, eff_mod)

    @staticmethod
    def _decode_key_code(code: int, mod: int) -> tuple[str, str]:
        shift = bool((mod - 1) & 1) if mod >= 1 else False
        alt = bool((mod - 1) & 2) if mod >= 1 else False
        ctrl = bool((mod - 1) & 4) if mod >= 1 else False

        if code == 13:  # Enter
            if shift or alt:
                return ("newline", "")
            return ("enter", "")
        if code == 9:  # Tab
            return ("tab", "")
        if code in (127, 8):  # Backspace
            return ("word_backspace", "") if (ctrl or alt) else ("backspace", "")
        if ctrl and not alt:
            if code == ord("c"):
                return ("ctrl_c", "")
            if code == ord("d"):
                return ("ctrl_d", "")
            if code == ord("a"):
                return ("home", "")
            if code == ord("e"):
                return ("end", "")
            if code == ord("b"):
                return ("left", "")
            if code == ord("f"):
                return ("right", "")
            if code == ord("k"):
                return ("ctrl_k", "")
            if code == ord("u"):
                return ("ctrl_u", "")
            if code == ord("w"):
                return ("ctrl_w", "")
            if code == ord("l"):
                return ("ctrl_l", "")
            if code == ord("j"):
                return ("newline", "")
            return ("ignore", "")
        if alt and not ctrl:
            if code == ord("b"):
                return ("word_left", "")
            if code == ord("f"):
                return ("word_right", "")
            return ("ignore", "")
        if 32 <= code <= 0x10FFFF:
            return ("char", chr(code))
        return ("ignore", "")

    def _read_bracketed_paste(self) -> str:
        end_seq = b"\x1b[201~"
        data = bytearray()
        while True:
            if not self._buf and not self._fill(1.0):
                break
            data.extend(self._buf)
            self._buf.clear()
            idx = data.find(end_seq)
            if idx != -1:
                rest = data[idx + len(end_seq):]
                self._buf.extend(rest)
                del data[idx:]
                break
        return bytes(data).decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


class _InterruptWatch:
    """Watches stdin in cbreak mode while streaming or running a tool, firing on_interrupt on standalone Escape."""

    def __init__(self, screen: "Screen", on_interrupt: Callable[[], None]) -> None:
        self.screen = screen
        self.on_interrupt = on_interrupt
        self._wake_r = -1
        self._wake_w = -1
        self._thread: threading.Thread | None = None
        self._stop = False

    def __enter__(self) -> "_InterruptWatch":
        self.screen._watch_stack.append(self)
        self._start_thread()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop_thread()
        with suppress(ValueError):
            self.screen._watch_stack.remove(self)

    def _start_thread(self) -> None:
        self._stop = False
        self._wake_r, self._wake_w = os.pipe()
        self.screen._set_busy(True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _stop_thread(self) -> None:
        self._stop = True
        if self._wake_w >= 0:
            with suppress(OSError):
                os.write(self._wake_w, b"x")
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        for fd in (self._wake_r, self._wake_w):
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)
        self._wake_r = self._wake_w = -1
        self.screen._set_busy(False)

    def _pause(self) -> None:
        self._stop_thread()

    def _resume(self) -> None:
        self._start_thread()

    def _run(self) -> None:
        reader = _KeyReader(self.screen.fd)
        while not self._stop:
            ev = reader.read_event(timeout=0.5, wake_fd=self._wake_r, esc_only=True)
            if ev is None:
                continue
            kind, _ = ev
            if kind == "esc":
                self.on_interrupt()
                return
            if kind == "ctrl_c":
                self.on_interrupt()
                return


class Screen:
    """Pinned bottom composer with a scrolling DECSTBM transcript region above it."""

    def __init__(self, color: bool = True, complete: Callable[[str], list[str]] | None = None) -> None:
        self.color = color
        self.complete = complete
        self.fd = sys.stdin.fileno()
        self.cols, self.rows = shutil.get_terminal_size((80, 24))
        self._orig_termios: list[Any] | None = None
        self._old_winch: Any = None
        self._active = False
        self._box_lines = 1
        self._scroll_bottom = max(2, self.rows - 3)
        self._t_row = self._scroll_bottom
        self._t_col = 0
        self._lock = threading.RLock()
        self._busy = False
        self._in_input = False
        self._status_text = ""
        self._busy_text = "generating... Esc or Ctrl-C to stop"
        self._watch_stack: list[_InterruptWatch] = []
        self._cur_prompt = "> "
        self._cur_buf = ""
        self._cur_pos = 0
        self._cur_scroll = 0
        self._cursor_row = self.rows
        self._cursor_col = 3
        self._resized = False
        self.history: list[str] = []
        self._term_has_ext_keys = os.environ.get("TERM", "") not in ("linux", "dumb")

    def _paint(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.color and text else text

    def _raw_write(self, data: str) -> None:
        sys.stdout.write(data)
        sys.stdout.flush()

    def _max_box_lines(self) -> int:
        return max(1, min(10, self.rows // 3))

    def _composer_height(self) -> int:
        return 1 + self._box_lines + 1  # divider + input rows + status row

    def start(self) -> None:
        if self._active:
            return
        self._active = True
        self.cols, self.rows = shutil.get_terminal_size((80, 24))
        self._box_lines = 1
        self._scroll_bottom = max(2, self.rows - self._composer_height())
        self._t_row = self._scroll_bottom
        self._t_col = 0

        # Save termios and switch to raw-ish input (ISIG stays ON for Ctrl-C)
        self._orig_termios = termios.tcgetattr(self.fd)
        raw = termios.tcgetattr(self.fd)
        raw[0] &= ~(termios.ICRNL | termios.IXON | termios.ISTRIP)
        raw[3] &= ~(termios.ECHO | termios.ICANON | termios.IEXTEN)
        raw[6][termios.VMIN] = 1
        raw[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSADRAIN, raw)

        # Make room at the bottom without overwriting earlier shell output
        init = "\n" * self._composer_height()
        init += f"\x1b[1;{self._scroll_bottom}r"
        init += "\x1b[?2004h"  # bracketed paste
        if self._term_has_ext_keys:
            init += "\x1b[>4;1m"  # xterm modifyOtherKeys level 1
            init += "\x1b[>1u"    # kitty keyboard protocol (disambiguate escape codes)
        self._raw_write(init)

        self._old_winch = signal.signal(signal.SIGWINCH, self._on_winch)
        atexit.register(self.close)
        self._draw_chrome()

    def close(self) -> None:
        if not self._active:
            return
        self._active = False
        with suppress(Exception):
            if self._old_winch is not None:
                signal.signal(signal.SIGWINCH, self._old_winch)
                self._old_winch = None
        with suppress(Exception):
            out = ""
            if self._term_has_ext_keys:
                out += "\x1b[<u\x1b[>4;0m"
            out += "\x1b[?2004l"
            out += "\x1b[r"
            # Leave cursor below the transcript, clearing the composer rows
            for r in range(self._scroll_bottom + 1, self.rows + 1):
                out += f"\x1b[{r};1H\x1b[K"
            out += f"\x1b[{min(self.rows, self._scroll_bottom + 1)};1H"
            self._raw_write(out)
        with suppress(Exception):
            if self._orig_termios is not None:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self._orig_termios)
                self._orig_termios = None

    def _on_winch(self, *args: Any) -> None:
        self._resized = True

    def _handle_resize(self) -> None:
        self._resized = False
        cols, rows = shutil.get_terminal_size((80, 24))
        self.cols, self.rows = max(20, cols), max(6, rows)
        self._box_lines = min(self._box_lines, self._max_box_lines())
        new_bottom = max(2, self.rows - self._composer_height())
        if self._t_row > new_bottom:
            self._t_row = new_bottom
        self._scroll_bottom = new_bottom
        self._raw_write(f"\x1b[1;{self._scroll_bottom}r")
        if self._in_input:
            self._render_input()
        else:
            self._draw_chrome()

    def set_status(self, text: str) -> None:
        with self._lock:
            self._status_text = text
            if self._active and not self._busy:
                self._draw_status_row()
                if self._in_input:
                    self._raw_write(f"\x1b[{self._cursor_row};{self._cursor_col}H")

    def set_busy_text(self, text: str) -> None:
        with self._lock:
            self._busy_text = text
            if self._active and self._busy:
                self._draw_status_row()

    def _set_busy(self, busy: bool) -> None:
        with self._lock:
            self._busy = busy
            if self._active:
                self._draw_chrome()

    def interrupt_watch(self, on_interrupt: Callable[[], None]) -> _InterruptWatch:
        return _InterruptWatch(self, on_interrupt)

    def pause_watch(self) -> Any:
        """Temporarily pause any active Escape watcher while reading an interactive approval prompt."""
        screen = self

        class _Pause:
            def __enter__(self_p) -> None:
                self_p.saved = list(screen._watch_stack)
                for w in reversed(self_p.saved):
                    w._pause()

            def __exit__(self_p, *exc: Any) -> None:
                for w in self_p.saved:
                    w._resume()

        return _Pause()

    def _draw_status_row(self) -> None:
        row = self._scroll_bottom + 2 + self._box_lines
        if row > self.rows:
            return
        text = self._busy_text if self._busy else self._status_text
        # Trim to terminal width
        clipped = self._clip_width(text, max(1, self.cols - 1))
        self._raw_write(f"\x1b[{row};1H\x1b[K{self._paint('2', clipped)}")

    def _draw_chrome(self) -> None:
        div_row = self._scroll_bottom + 1
        rule_char = "─" if self.color else "-"
        rule = rule_char * self.cols
        out = f"\x1b[{div_row};1H\x1b[K{self._paint('2', rule)}"
        for i in range(self._box_lines):
            r = div_row + 1 + i
            if r <= self.rows:
                hint = self._paint("2", "  (working — press Esc or Ctrl-C to stop)") if (self._busy and i == 0) else ""
                out += f"\x1b[{r};1H\x1b[K{hint}"
        self._raw_write(out)
        self._draw_status_row()
        if self._in_input and not self._busy:
            self._raw_write(f"\x1b[{self._cursor_row};{self._cursor_col}H")

    def _set_box_lines(self, new_lines: int) -> None:
        new_lines = max(1, min(self._max_box_lines(), new_lines))
        if new_lines == self._box_lines:
            return
        old_bottom = self._scroll_bottom
        self._box_lines = new_lines
        new_bottom = max(2, self.rows - self._composer_height())
        if new_bottom < old_bottom and self._t_row > new_bottom:
            scroll_n = self._t_row - new_bottom
            self._raw_write(f"\x1b[{old_bottom};1H" + ("\n" * scroll_n))
            self._t_row = max(1, self._t_row - scroll_n)
        self._scroll_bottom = new_bottom
        self._raw_write(f"\x1b[1;{self._scroll_bottom}r")

    def write(self, text: str) -> None:
        """Write output strictly inside the transcript scroll region, leaving the composer intact."""
        if not self._active:
            sys.stdout.write(text)
            sys.stdout.flush()
            return
        with self._lock:
            if self._resized:
                self._handle_resize()
            chunks: list[str] = [f"\x1b[{self._t_row};{self._t_col + 1}H"]
            i = 0
            n = len(text)
            while i < n:
                ch = text[i]
                if ch == "\x1b":
                    m = _ANSI_RE.match(text, i)
                    if m:
                        seq = m.group(0)
                        chunks.append(seq)
                        i = m.end()
                        continue
                    # Support \x1b[K directly
                    if text.startswith("\x1b[K", i):
                        chunks.append("\x1b[K")
                        i += 3
                        continue
                if ch == "\r":
                    chunks.append("\r")
                    self._t_col = 0
                    i += 1
                    continue
                if ch == "\n":
                    chunks.append("\r\n")
                    self._t_col = 0
                    if self._t_row < self._scroll_bottom:
                        self._t_row += 1
                    i += 1
                    continue
                if ch == "\t":
                    adv = 8 - (self._t_col % 8)
                    if self._t_col + adv > self.cols:
                        chunks.append("\r\n")
                        self._t_col = 0
                        if self._t_row < self._scroll_bottom:
                            self._t_row += 1
                    chunks.append(" " * adv)
                    self._t_col += adv
                    i += 1
                    continue
                w = _char_width(ch)
                if w > 0 and self._t_col + w > self.cols:
                    chunks.append("\r\n")
                    self._t_col = 0
                    if self._t_row < self._scroll_bottom:
                        self._t_row += 1
                chunks.append(ch)
                self._t_col += w
                i += 1
            if self._in_input and not self._busy:
                chunks.append(f"\x1b[{self._cursor_row};{self._cursor_col}H")
            self._raw_write("".join(chunks))

    def ensure_newline(self) -> None:
        with self._lock:
            if self._t_col != 0:
                self.write("\n")

    def echo_user(self, text: str) -> None:
        """Render the exact sent message into the transcript area, clearly separated from the input box."""
        with self._lock:
            self.ensure_newline()
            bar = self._paint("1;34", "┃ ") if self.color else "> "
            lines = text.split("\n")
            block = "\n".join(bar + line for line in lines)
            self.write(f"\n{block}\n\n")

    @staticmethod
    def _clip_width(text: str, width: int) -> str:
        out: list[str] = []
        used = 0
        for ch in text:
            w = _char_width(ch)
            if used + w > width:
                break
            out.append(ch)
            used += w
        return "".join(out)

    def _layout(self, prompt: str, buf: str, pos: int) -> tuple[list[tuple[str, int, int]], int, int]:
        """Wrap buffer into visual lines: [(rendered_text, start_idx, end_idx), ...], returning (lines, cur_vrow, cur_vcol)."""
        prompt_w = max(0, _display_width(prompt))
        cont_prefix = " " * prompt_w
        max_w = max(4, self.cols - prompt_w - 1)
        vlines: list[tuple[str, int, int]] = []
        cur_vrow = 0
        cur_vcol = prompt_w

        idx = 0
        logical_lines = buf.split("\n")
        for li, line in enumerate(logical_lines):
            prefix = prompt if li == 0 else cont_prefix
            line_start = idx
            if not line:
                vlines.append((prefix, line_start, line_start))
                if pos == line_start:
                    cur_vrow = len(vlines) - 1
                    cur_vcol = prompt_w
            else:
                seg_start = 0
                seg_w = 0
                chars: list[str] = []
                first_seg = True
                for ci, ch in enumerate(line):
                    cw = _char_width(ch)
                    if chars and seg_w + cw > max_w:
                        p = prefix if first_seg else cont_prefix
                        vlines.append((p + "".join(chars), line_start + seg_start, line_start + ci))
                        if line_start + seg_start <= pos < line_start + ci:
                            cur_vrow = len(vlines) - 1
                            cur_vcol = prompt_w + _display_width("".join(chars[:pos - (line_start + seg_start)]))
                        first_seg = False
                        seg_start = ci
                        seg_w = 0
                        chars = []
                    chars.append(ch)
                    seg_w += cw
                p = prefix if first_seg else cont_prefix
                seg_end = line_start + len(line)
                vlines.append((p + "".join(chars), line_start + seg_start, seg_end))
                if line_start + seg_start <= pos <= seg_end:
                    cur_vrow = len(vlines) - 1
                    cur_vcol = prompt_w + _display_width("".join(chars[:pos - (line_start + seg_start)]))
            idx = line_start + len(line) + 1
        return vlines, cur_vrow, cur_vcol

    def _render_input(self) -> None:
        vlines, cur_vrow, cur_vcol = self._layout(self._cur_prompt, self._cur_buf, self._cur_pos)
        desired = max(1, min(self._max_box_lines(), len(vlines)))
        self._set_box_lines(desired)
        if cur_vrow < self._cur_scroll:
            self._cur_scroll = cur_vrow
        elif cur_vrow >= self._cur_scroll + desired:
            self._cur_scroll = cur_vrow - desired + 1
        max_scroll = max(0, len(vlines) - desired)
        if self._cur_scroll > max_scroll:
            self._cur_scroll = max_scroll

        div_row = self._scroll_bottom + 1
        rule_char = "─" if self.color else "-"
        out = [f"\x1b[{div_row};1H\x1b[K{self._paint('2', rule_char * self.cols)}"]
        for i in range(desired):
            r = div_row + 1 + i
            vi = self._cur_scroll + i
            line_text = vlines[vi][0] if vi < len(vlines) else ""
            if vi == 0 and self._cur_prompt and self.color and line_text.startswith(self._cur_prompt):
                line_text = self._paint("1;36", self._cur_prompt) + line_text[len(self._cur_prompt):]
            out.append(f"\x1b[{r};1H\x1b[K{line_text}")
        self._cursor_row = div_row + 1 + (cur_vrow - self._cur_scroll)
        self._cursor_col = min(self.cols, cur_vcol + 1)
        self._raw_write("".join(out))
        self._draw_status_row()
        self._raw_write(f"\x1b[{self._cursor_row};{self._cursor_col}H")

    def read_input(
        self,
        prompt: str = "> ",
        *,
        remember: bool = True,
        on_idle: Callable[[str], None] | None = None,
    ) -> str:
        """Read a possibly multi-line message inside the pinned composer.

        Enter sends; Shift+Enter (or Alt+Enter, or trailing \\ + Enter) inserts a newline.
        Ctrl-D on an empty buffer raises EOFError. Ctrl-C clears or raises KeyboardInterrupt.
        """
        reader = _KeyReader(self.fd)
        buf = ""
        pos = 0
        hist_idx: int | None = None
        saved_draft = ""
        last_idle = 0.0

        with self._lock:
            self._in_input = True
            self._busy = False
            self._cur_prompt = prompt
            self._cur_buf = buf
            self._cur_pos = pos
            self._cur_scroll = 0
            self._render_input()

        try:
            while True:
                if self._resized:
                    with self._lock:
                        self._handle_resize()
                ev = reader.read_event(timeout=0.05 if last_idle == 0.0 else 0.25)
                if ev is None:
                    now = time.monotonic()
                    if on_idle and (last_idle == 0.0 or now - last_idle >= 0.35):
                        last_idle = now
                        on_idle(buf)
                    continue
                kind, val = ev
                if kind == "ctrl_c":
                    if buf:
                        buf, pos, hist_idx = "", 0, None
                        with self._lock:
                            self._cur_buf, self._cur_pos = buf, pos
                            self._render_input()
                        continue
                    raise KeyboardInterrupt
                if kind == "ctrl_d":
                    if not buf:
                        raise EOFError
                    if pos < len(buf):
                        buf = buf[:pos] + buf[pos + 1:]
                elif kind == "enter":
                    # Trailing backslash + Enter also continues onto a new line
                    if buf[:pos].endswith("\\") and pos == len(buf):
                        buf = buf[:-1] + "\n"
                        pos = len(buf)
                    else:
                        if remember and buf.strip():
                            if not self.history or self.history[-1] != buf:
                                self.history.append(buf)
                        return buf
                elif kind == "newline":
                    buf = buf[:pos] + "\n" + buf[pos:]
                    pos += 1
                elif kind == "paste":
                    if val:
                        buf = buf[:pos] + val + buf[pos:]
                        pos += len(val)
                elif kind == "char":
                    buf = buf[:pos] + val + buf[pos:]
                    pos += len(val)
                elif kind == "backspace":
                    if pos > 0:
                        buf = buf[:pos - 1] + buf[pos:]
                        pos -= 1
                elif kind == "delete":
                    if pos < len(buf):
                        buf = buf[:pos] + buf[pos + 1:]
                elif kind == "left":
                    pos = max(0, pos - 1)
                elif kind == "right":
                    pos = min(len(buf), pos + 1)
                elif kind == "home":
                    line_start = buf.rfind("\n", 0, pos) + 1
                    pos = line_start
                elif kind == "end":
                    line_end = buf.find("\n", pos)
                    pos = len(buf) if line_end == -1 else line_end
                elif kind == "word_left":
                    i = pos
                    while i > 0 and buf[i - 1].isspace():
                        i -= 1
                    while i > 0 and not buf[i - 1].isspace():
                        i -= 1
                    pos = i
                elif kind == "word_right":
                    i = pos
                    while i < len(buf) and not buf[i].isspace():
                        i += 1
                    while i < len(buf) and buf[i].isspace():
                        i += 1
                    pos = i
                elif kind == "word_backspace":
                    i = pos
                    while i > 0 and buf[i - 1].isspace():
                        i -= 1
                    while i > 0 and not buf[i - 1].isspace():
                        i -= 1
                    buf = buf[:i] + buf[pos:]
                    pos = i
                elif kind == "ctrl_u":
                    line_start = buf.rfind("\n", 0, pos) + 1
                    buf = buf[:line_start] + buf[pos:]
                    pos = line_start
                elif kind == "ctrl_k":
                    line_end = buf.find("\n", pos)
                    buf = buf[:pos] if line_end == -1 else buf[:pos] + buf[line_end:]
                elif kind == "ctrl_l":
                    with self._lock:
                        self._raw_write("\x1b[2J\x1b[H")
                        self._t_row = 1
                        self._t_col = 0
                        self._render_input()
                    continue
                elif kind == "up":
                    browsing_hist = hist_idx is not None and buf == self.history[hist_idx]
                    line_start = buf.rfind("\n", 0, pos)
                    if line_start != -1 and not browsing_hist:
                        col = pos - (line_start + 1)
                        prev_start = buf.rfind("\n", 0, line_start) + 1
                        pos = min(line_start, prev_start + col)
                    elif self.history and remember:
                        if hist_idx is None:
                            saved_draft = buf
                            hist_idx = len(self.history) - 1
                        elif hist_idx > 0:
                            hist_idx -= 1
                        buf = self.history[hist_idx]
                        pos = len(buf)
                elif kind == "down":
                    browsing_hist = hist_idx is not None and buf == self.history[hist_idx]
                    line_end = buf.find("\n", pos)
                    if line_end != -1 and not browsing_hist:
                        line_start = buf.rfind("\n", 0, pos) + 1
                        col = pos - line_start
                        next_end = buf.find("\n", line_end + 1)
                        next_end = len(buf) if next_end == -1 else next_end
                        pos = min(next_end, line_end + 1 + col)
                    elif hist_idx is not None and remember:
                        if hist_idx + 1 < len(self.history):
                            hist_idx += 1
                            buf = self.history[hist_idx]
                        else:
                            hist_idx = None
                            buf = saved_draft
                        pos = len(buf)
                elif kind == "tab" and self.complete:
                    buf, pos = self._apply_tab(buf, pos)
                else:
                    continue

                if reader._buf and kind in ("char", "backspace", "delete"):
                    continue
                if on_idle and time.monotonic() - last_idle >= 0.35:
                    last_idle = time.monotonic()
                    on_idle(buf)
                with self._lock:
                    self._cur_buf, self._cur_pos = buf, pos
                    self._render_input()
        finally:
            with self._lock:
                self._in_input = False
                self._cur_buf = ""
                self._cur_pos = 0
                self._cur_scroll = 0
                self._set_box_lines(1)
                self._draw_chrome()

    def _apply_tab(self, buf: str, pos: int) -> tuple[str, int]:
        assert self.complete is not None
        start = pos
        while start > 0 and buf[start - 1] not in (" ", "\t", "\n"):
            start -= 1
        word = buf[start:pos]
        matches = self.complete(word)
        if not matches:
            return buf, pos
        if len(matches) == 1:
            rep = matches[0]
        else:
            rep = os.path.commonprefix(matches)
            if len(rep) <= len(word):
                self.write("\n" + self._paint("2", "  ".join(matches[:20])) + "\n")
                return buf, pos
        return buf[:start] + rep + buf[pos:], start + len(rep)
