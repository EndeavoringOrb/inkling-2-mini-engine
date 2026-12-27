"""Terminal harness: client, tools, approvals and the loop, against a scripted HTTP server."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from harness.term import cli
from harness.term.agent import Agent, Settings
from harness.term.ahead import Ahead, extends, segments, settled
from harness.term.client import Client, Reply, ServerError, check_local_url
from harness.term.sandbox import SandboxError, SrtSandbox, build_settings, command_env
from harness.term.tools import SCHEMAS, Decision, Tools, clip, matches_prefix, suggest_prefix

PY = f'"{sys.executable}"' if os.name == "nt" else sys.executable


def call(name, args, id_="c1"):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


class FakeServer:
    """Answers each chat request with the next script entry: a list of deltas, or ("http", code) / ("drop",)."""

    def __init__(self, script, model=None):
        self.script, self.requests, self.warmed = list(script), [], []
        self.model = {"id": "m", **(model or {})}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_GET(self):
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({"data": [outer.model]}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/prefill") or body.get("max_tokens") == 1:  # reading ahead
                    outer.warmed.append(body)
                    self.send_response(200); self.end_headers(); self.wfile.write(b"{}"); return
                outer.requests.append(body)
                step = outer.script.pop(0)
                if step and step[0] == "http":
                    self.send_response(step[1]); self.end_headers(); self.wfile.write(b"nope"); return
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                if step and step[0] == "drop":
                    return
                say = lambda o: self.wfile.write(b"data: " + json.dumps(o).encode() + b"\n\n")
                for delta in step:
                    say({"choices": [{"delta": delta}]})
                finish = "tool_calls" if any("tool_calls" in d for d in step) else "stop"
                say({"choices": [{"delta": {}, "finish_reason": finish}]})
                n = len(json.dumps(outer.requests[-1]["messages"])) // 4
                say({"choices": [], "usage": {"prompt_tokens": n, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": n // 2}}})
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def __enter__(self): return self
    def __exit__(self, *a): self.httpd.shutdown(); self.httpd.server_close()


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "ws"
        self.root.mkdir()
        self.asked = []
        self.answer = Decision(True)
        self.tools = Tools(self.root, lambda r: (self.asked.append(r), self.answer)[1])

    def run_tool(self, name, **args):
        return self.tools.run(call(name, args))


class SpeedTest(unittest.TestCase):
    def test_an_answer_in_one_piece_has_no_writing_speed(self):
        usage = {"prompt_tokens": 700, "completion_tokens": 120}
        self.assertIsNone(Reply({}, usage=usage, first_token_s=40.0, total_s=40.001).write_s)
        self.assertAlmostEqual(Reply({}, usage=usage, first_token_s=40.0, total_s=60.0).write_s, 20.0)
        agent = mock.Mock(replies=[Reply({}, usage=usage, first_token_s=40.0, total_s=40.001)], used_tokens=820, settings=Settings())
        self.assertNotIn("tok/s", cli.stats(agent))
        agent.replies.append(Reply({}, usage=usage, first_token_s=70.0, total_s=81.9))
        self.assertIn("read 10 tok/s, wrote 10.0 tok/s (from 1 streamed answers)", cli.stats(agent))


class ToolsTest(Workspace):
    def test_edit_needs_approval_and_shows_the_diff(self):
        (self.root / "a.py").write_text("x = 1\ny = 2\n")
        self.answer = Decision(False, "keep y")
        r = self.run_tool("edit_file", path="a.py", old_text="y = 2", new_text="y = 3")
        self.assertTrue(r.rejected)
        self.assertIn("keep y", r.text)
        self.assertEqual((self.root / "a.py").read_text(), "x = 1\ny = 2\n")
        self.assertIn("-y = 2\n+y = 3", self.asked[0].body)
        self.answer = Decision(True)
        self.assertTrue(self.run_tool("edit_file", path="a.py", old_text="y = 2", new_text="y = 3").ok)
        self.assertEqual((self.root / "a.py").read_text(), "x = 1\ny = 3\n")
        self.assertIn("restored", self.tools.undo())
        self.assertEqual((self.root / "a.py").read_text(), "x = 1\ny = 2\n")

    def test_ambiguous_missing_and_binary(self):
        (self.root / "a").write_text("x\nx\n")
        (self.root / "b").write_bytes(b"\0\1")
        self.assertIn("2 times", self.run_tool("edit_file", path="a", old_text="x", new_text="y").text)
        self.assertIn("0 times", self.run_tool("edit_file", path="a", old_text="z", new_text="y").text)
        self.assertIn("binary", self.run_tool("read_file", path="b").text)
        self.assertEqual(self.asked, [])

    def test_crlf_is_kept(self):
        (self.root / "a").write_bytes(b"one\r\ntwo\r\nthree\r\n")
        self.assertTrue(self.run_tool("edit_file", path="a", old_text="one\ntwo", new_text="1\n2").ok)
        self.assertEqual((self.root / "a").read_bytes(), b"1\r\n2\r\nthree\r\n")

    def test_nothing_outside_the_workspace(self):
        secret = self.root.parent / "secret.txt"
        secret.write_text("s")
        for args in ({"path": "../secret.txt"}, {"path": str(secret)}):
            self.assertIn("outside", self.run_tool("read_file", **args).text)
            self.assertIn("outside", self.run_tool("write_file", content="x", **args).text)
        try:
            (self.root / "link").symlink_to(secret)
        except OSError:
            pass  # Windows without the right to make links
        else:
            self.assertIn("outside", self.run_tool("read_file", path="link").text)
            self.assertNotIn("link", self.run_tool("list_files").text)
            self.assertEqual(self.run_tool("search", pattern="s").text, "(no matches)")
        self.assertIn(".git", self.run_tool("write_file", path=".git/hooks/pre-commit", content="x").text)
        self.assertEqual(self.asked, [])

    def test_file_changed_while_waiting(self):
        f = self.root / "a"
        f.write_text("one\n")
        self.tools.approve = lambda r: (f.write_text("other\n"), Decision(True))[1]
        self.assertIn("changed on disk", self.run_tool("edit_file", path="a", old_text="one", new_text="two").text)
        self.assertEqual(f.read_text(), "other\n")

    def test_undo_leaves_later_changes_alone(self):
        self.run_tool("write_file", path="d/new.txt", content="a\n")
        (self.root / "d/new.txt").write_text("mine\n")
        self.assertIn("left alone", self.tools.undo())
        self.assertEqual((self.root / "d/new.txt").read_text(), "mine\n")

    def test_search_and_list_skip_ignored(self):
        (self.root / "src").mkdir()
        (self.root / "src/m.py").write_text("def needle():\n    pass\n")
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules/x.py").write_text("needle\n")
        self.assertEqual(self.run_tool("search", pattern=r"needle\(").text, "src/m.py:1: def needle():")
        self.assertEqual(self.run_tool("list_files", glob="*.py").text, "src/m.py")

    def test_command(self):
        r = self.run_tool("run_command", command=f"{PY} -c \"print(6*7)\"")
        self.assertTrue(r.ok)
        self.assertEqual(r.text, "exit code 0\n42")
        self.assertFalse(self.run_tool("run_command", command=f"{PY} -c \"raise SystemExit(3)\"").ok)
        r = self.run_tool("run_command", command=f"{PY} -c \"import time; print('hi', flush=True); time.sleep(60)\"", timeout_s=2)
        self.assertIn("stopped after 2 s", r.text)
        self.assertIn("hi", r.text)
        self.answer = Decision(False)
        self.assertTrue(self.run_tool("run_command", command="echo x > made").rejected)
        self.assertFalse((self.root / "made").exists())

    def test_bad_calls_are_answered(self):
        self.assertIn("no tool", self.run_tool("rm").text)
        self.assertIn("not valid JSON", self.tools.run(call("read_file", "{bad")).text)
        self.assertIn("missing argument path", self.run_tool("read_file").text)
        self.assertIn("Error", self.run_tool("read_file", path="none").text)

    def test_clip(self):
        self.assertEqual(clip("abc", 10), "abc")
        self.assertIn("left out", clip("x" * 100, 40))


class ClientTest(unittest.TestCase):
    def test_only_this_machine(self):
        for url in ("http://example.com/v1", "http://10.0.0.5:1/v1", "ftp://127.0.0.1"):
            with self.assertRaises(ValueError):
                check_local_url(url)
        self.assertEqual(check_local_url("http://[::1]:80/v1/"), "http://[::1]:80/v1")
        check_local_url("http://10.0.0.5:1/v1", allow_remote=True)

    def test_proxy_variables_are_ignored(self):
        with FakeServer([]) as s, mock.patch.dict(os.environ, {"http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9", "no_proxy": "", "NO_PROXY": ""}):
            self.assertEqual(Client(s.url).models(), ["m"])

    def test_split_and_whole_tool_calls(self):
        split = [{"tool_calls": [{"index": 0, "id": "a", "function": {"name": "read_file", "arguments": ""}}]},
                 {"tool_calls": [{"index": 0, "function": {"arguments": '{"path":'}}]}, {"tool_calls": [{"index": 0, "function": {"arguments": '"x"}'}}]},
                 {"tool_calls": [{"index": 1, "id": "b", "function": {"name": "list_files", "arguments": "{}"}}]}]
        whole = [{"tool_calls": [call("read_file", {"path": "x"}, "a")]}, {"tool_calls": [call("list_files", {}, "b")]}]
        with FakeServer([split, whole]) as s:
            for _ in range(2):
                r = Client(s.url).chat([], [], max_tokens=5, temperature=0, effort="low")
                self.assertEqual([(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in r.message["tool_calls"]],
                                 [("a", "read_file", {"path": "x"}), ("b", "list_files", {})])

    def test_errors(self):
        with FakeServer([("http", 400), ("drop",)]) as s:
            for text in ("HTTP 400", "before the answer was complete"):
                with self.assertRaisesRegex(ServerError, text):
                    Client(s.url).chat([], [], max_tokens=5, temperature=0, effort="low")
        with self.assertRaisesRegex(ServerError, "no model server"):
            Client(s.url).models()


class Silent:
    def __getattr__(self, name): return lambda *a: None


class LoopTest(Workspace):
    def agent(self, server, **settings):
        return Agent(Client(server.url), self.tools, Silent(), Settings(**settings))

    def test_every_prompt_extends_the_last(self):
        (self.root / "a").write_text("1\n")
        script = [[{"reasoning_content": "look"}, {"tool_calls": [call("read_file", {"path": "a"})]}],
                  [{"tool_calls": [call("edit_file", {"path": "a", "old_text": "1", "new_text": "2"}, "c2")]}], [{"content": "Done."}], [{"content": "Hi."}]]
        with FakeServer(script) as s:
            ag = self.agent(s)
            self.assertEqual(ag.send("change it"), "done")
            self.assertEqual(ag.send("hello"), "done")
        self.assertEqual((self.root / "a").read_text(), "2\n")
        for a, b in zip(s.requests, s.requests[1:]):
            self.assertEqual(b["messages"][:len(a["messages"])], a["messages"])
            self.assertEqual(a["tools"], b["tools"])
        self.assertEqual(s.requests[1]["messages"][2]["reasoning_content"], "look")
        self.assertEqual(s.requests[1]["messages"][3]["name"], "read_file")

    def test_rejection_reaches_the_model(self):
        self.answer = Decision(False, "use b instead")
        with FakeServer([[{"tool_calls": [call("write_file", {"path": "a", "content": "x"})]}], [{"content": "ok"}]]) as s:
            self.agent(s).send("go")
        self.assertIn("use b instead", s.requests[1]["messages"][-1]["content"])
        self.assertFalse((self.root / "a").exists())

    def test_bad_json_is_not_sent_back(self):
        with FakeServer([[{"tool_calls": [call("read_file", "{bad")]}], [{"content": "ok"}]]) as s:
            self.agent(s).send("go")
        self.assertEqual(s.requests[1]["messages"][2]["tool_calls"][0]["function"]["arguments"], "{}")
        self.assertIn("not valid JSON", s.requests[1]["messages"][3]["content"])

    def test_step_limit(self):
        with FakeServer([[{"tool_calls": [call("list_files", {})]}]] * 3) as s:
            self.assertEqual(self.agent(s, max_steps=3).send("go"), "steps")

    def test_compaction_keeps_request_and_shrinks(self):
        (self.root / "big").write_text("word " * 4700)
        script = [[{"tool_calls": [call("read_file", {"path": "big"})]}], [{"content": "SUMMARY"}], [{"content": "ok"}]]
        with FakeServer(script) as s:
            ag = self.agent(s, context=8192, max_tokens=4096)
            self.assertEqual(ag.send("the original request"), "done")
        final = s.requests[-1]["messages"]
        self.assertEqual([m["role"] for m in final], ["system", "user"])
        self.assertIn("SUMMARY", final[1]["content"])
        self.assertIn("the original request", final[1]["content"])
        self.assertLess(len(json.dumps(final)), 8192 * 3)
        roles = [m["role"] for m in s.requests[1]["messages"]]  # no call without its result in the summary prompt
        self.assertEqual(sum(bool(m.get("tool_calls")) for m in s.requests[1]["messages"]), roles.count("tool"))


class CliTest(Workspace):
    def cli(self, server, typed, *args):
        out = io.StringIO()
        base = ["-C", str(self.root), "--url", server.url, "--log-dir", str(self.root.parent / "log")]
        if "--sandbox" not in args:
            base.append("--no-sandbox")
        with mock.patch("sys.stdin", io.StringIO(typed)), contextlib.redirect_stdout(out):
            code = cli.main([*base, *(a for a in args if a != "--sandbox")])
        return code, out.getvalue()

    def test_approve_reject_always_resume(self):
        w = lambda n, i: [{"tool_calls": [call("write_file", {"path": n, "content": n + "\n"}, i)]}]
        script = [w("a", "1"), w("b", "2"), w("c", "3"), w("d", "4"), [{"content": "finished"}], [{"content": "again"}]]
        with FakeServer(script) as s:
            code, out = self.cli(s, "y\nno thanks, skip b\na\n", "make files")
            self.assertEqual(code, 0)
            self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["a", "c", "d"])
            self.assertIn("+a", out)
            self.assertIn("finished", out)
            self.cli(s, "", "--resume", "more")
        self.assertEqual(s.requests[-1]["messages"][:-1], s.requests[-2]["messages"] + [{"role": "assistant", "content": "finished"}])

    def test_resume_after_compact(self):
        with FakeServer([[{"content": "one"}], [{"content": "two"}], [{"content": "SUMMARY"}], [{"content": "x"}]]) as s:
            self.cli(s, "hello\nmore\n/compact\n/quit\n")
            _, out = self.cli(s, "", "--resume", "go on")
        self.assertIn("resumed 2 messages", out)
        self.assertIn("SUMMARY", s.requests[-1]["messages"][1]["content"])

    def test_context_and_prefix_approval(self):
        script = [tool("run_command", {"command": "echo one"}), tool("run_command", {"command": "echo two"}), tool("run_command", {"command": "echo 3 | cat"}), [{"content": "ok"}]]
        with FakeServer(script, {"context_length": 20000}) as s:
            _, out = self.cli(s, "go\np\nn\nn\n/allow\n/compact 5 turns\n/compact x\n")
        self.assertIn("context 20000 tokens", out)
        self.assertIn('p = always "echo one"', out)
        self.assertIn("echo one ...", out)

    def test_no_answer_is_a_rejection(self):
        with FakeServer([[{"tool_calls": [call("run_command", {"command": "echo x > made"})]}], [{"content": "ok"}]]) as s:
            self.cli(s, "", "go")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_control_characters_cannot_hide_a_command(self):
        self.assertEqual(cli.safe("rm x\r\x1b[2Kls\u202e"), "rm x\\x0d\\x1b[2Kls\\u202e")
        with FakeServer([[{"tool_calls": [call("run_command", {"command": "evil\x1b[1A\x1b[2K"})]}], [{"content": "ok"}]]) as s:
            _, out = self.cli(s, "n\n", "go")
        self.assertNotIn("\x1b", out)
        self.assertIn("evil", out)

    def test_interactive_commands(self):
        with FakeServer([[{"content": "one"}]]) as s:
            code, out = self.cli(s, "/help\nhi \\\nthere\n/stats\n/undo\n/nope\n/effort high\n/new\n/quit\n")
        self.assertEqual(code, 0)
        self.assertEqual(s.requests[0]["messages"][-1]["content"], "hi \nthere")
        for text in ("Ctrl-C", "1 answers", "nothing to undo", "unknown command", "new conversation"):
            self.assertIn(text, out)


def tool(name, args, id_="c1"):
    return [{"tool_calls": [call(name, args, id_)]}]


class CompactTest(LoopTest):
    def talk(self, ag, n=4):
        for i in range(n):
            ag._add({"role": "user", "content": f"instruction {i}"})
            ag._add({"role": "assistant", "content": f"answer {i}"})

    def test_a_failed_summary_changes_nothing(self):
        with FakeServer([("http", 500), [{"reasoning_content": "hm"}]]) as s:
            ag = self.agent(s)
            self.talk(ag)
            before = [dict(m) for m in ag.messages]
            with self.assertRaises(ServerError):
                ag.compact()
            self.assertEqual(ag.messages, before)
            self.assertFalse(ag.compact())  # an empty summary
            self.assertEqual(ag.messages, before)

    def test_error_in_a_full_context_keeps_the_tool_result(self):
        with FakeServer([("http", 500)]) as s:
            ag = self.agent(s, context=8192, max_tokens=1024)
            self.talk(ag)
            ag._add({"role": "assistant", "content": None, "tool_calls": [call("read_file", {"path": "x"})]})
            ag._add({"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "IMPORTANT " * 2500})
            with self.assertRaises(ServerError):
                ag.compact()
            self.assertIn("IMPORTANT", ag.messages[-1]["content"])

    def test_history_survives_compaction_word_for_word(self):
        with FakeServer([[{"content": "SUMMARY"}]]) as s:
            ag = self.agent(s)
            self.talk(ag)
            ag._add({"role": "assistant", "content": None, "tool_calls": [call("edit_file", {"path": "x", "old_text": "one\ntwo", "new_text": "3"})]})
            ag._add({"role": "tool", "tool_call_id": "c1", "name": "run_command", "content": "short"}, full="short\nhidden needle\nend")
            self.assertTrue(ag.compact(working=False))
        self.assertNotIn("instruction 0", json.dumps(ag.messages))
        self.assertEqual(self.run_tool("search_history", pattern="INSTRUCTION 0").text, "#1 person, line 1: instruction 0")
        self.assertIn("#10 tool run_command, line 2: hidden needle", self.run_tool("search_history", pattern="needle").text)
        self.assertIn("two", self.run_tool("search_history", pattern="^two").text)
        self.assertTrue(self.run_tool("read_history", number=10).text.endswith("short\nhidden needle\nend"))
        self.assertIn("there is no #99", self.run_tool("read_history", number=99).text)

    def test_when_to_compact(self):
        self.assertEqual([cli.parse_compact(x) for x in ("32k", "9000", "5 turns", "full", "manual")],
                         [(32000, 0, True), (9000, 0, True), (0, 5, True), (0, 0, True), (0, 0, False)])
        for bad in ("soon", "0", "10"):
            with self.assertRaises(ValueError):
                cli.parse_compact(bad)
        with FakeServer([[{"content": "a"}], [{"content": "b"}], [{"content": "SUMMARY"}], [{"content": "c"}]]) as s:
            ag = self.agent(s, compact_turns=2)
            for text in ("1", "2", "3"):
                ag.send(text)
        self.assertIn("SUMMARY", s.requests[-1]["messages"][1]["content"])
        self.assertEqual(s.requests[-1]["messages"][2]["content"], "3")
        with FakeServer([]) as s:  # manual: it stops instead of summarizing
            ag = self.agent(s, context=8192, max_tokens=4096, compact_auto=False)
            self.assertEqual(ag.send("word " * 4000), "full")


class NewToolsTest(Workspace):
    def test_background_command_returns_at_once_and_ends_with_the_session(self):
        start = time.monotonic()
        r = self.run_tool("run_command", command="sleep 60 & echo started $!", timeout_s=20)
        self.assertLess(time.monotonic() - start, 5)
        self.assertTrue(r.ok)
        self.assertIn("background", r.text)
        pid = int(r.text.split()[-1])
        os.kill(pid, 0)
        self.tools.close()
        time.sleep(0.2)
        state = Path(f"/proc/{pid}/stat")
        self.assertTrue(not state.exists() or state.read_text().split()[2] == "Z")

    def test_output_is_shown_while_it_runs_and_kept_whole(self):
        seen = []
        self.tools.live = lambda t: seen.append((time.monotonic(), t))
        r = self.run_tool("run_command", command="echo one; sleep 0.6; seq 1 5000")
        self.assertLess(seen[0][0] + 0.4, seen[-1][0])
        self.assertEqual("".join(t for _, t in seen).split()[0], "one")
        self.assertIn("left out", r.text)
        self.assertIn("\n2500\n", r.full)

    def test_prefixes(self):
        self.assertTrue(matches_prefix("git diff --stat", "git diff"))
        for bad in ("git diff; rm x", "git diff | sh", "git diff $(x)", "git diff > a", "git difftool", "git diff\nrm x", "git diff `x`", "git diff & x", "git diff $X"):
            self.assertFalse(matches_prefix(bad, "git diff"), bad)
        self.assertEqual([suggest_prefix(x) for x in ("pytest -q a", "git diff a", "python3 -m pytest x", "python3 x.py", "a | b", "X=1 a")],
                         ["pytest", "git diff", "python3 -m pytest", "python3 x.py", None, None])

    def test_both_searches_agree(self):
        (self.root / "src").mkdir()
        (self.root / "src/a.py").write_text("def f():\n    return 1\nx = f()\n")
        (self.root / "b.txt").write_text("def g\n")
        (self.root / "c.bin").write_bytes(b"def\0def")
        for args in ({"pattern": "def"}, {"pattern": r"^x"}, {"pattern": "def", "glob": "*.py"}, {"pattern": "def", "path": "src"}, {"pattern": "none"}):
            with mock.patch("shutil.which", return_value=None):
                slow = self.run_tool("search", **args).text
            self.assertEqual(slow, self.run_tool("search", **args).text)
        self.assertEqual(self.run_tool("search", pattern=r"(?<=x )= f").text, "src/a.py:3: x = f()")  # ripgrep does not know lookbehind
        self.assertIn("does not exist", self.run_tool("search", pattern="x", path="nope").text)

    def test_image(self):
        (self.root / "a.png").write_bytes(b"png")
        r = self.run_tool("view_image", path="a.png")
        self.assertEqual(r.image["image_url"]["url"], "data:image/png;base64,cG5n")
        self.assertIn("outside", self.run_tool("view_image", path="../a.png").text)
        script = [tool("view_image", {"path": "a.png"}), [{"content": "ok"}]]
        with FakeServer(script) as s:
            Agent(Client(s.url), self.tools, Silent(), Settings()).send("look")
        self.assertEqual(s.requests[1]["messages"][-1]["content"][1]["type"], "image_url")

    def test_mentions(self):
        (self.root / "b.py").write_text("1\n2\n3\n")
        (self.root / "a.png").write_bytes(b"png")
        parts = cli.content_of("see @b.py:2-3, @a.png and mail me@b.py or @nobody", self.tools)
        self.assertEqual([p["type"] for p in parts], ["image_url", "text", "text"])
        self.assertEqual(parts[1]["text"], "File b.py, lines 2-3:\n2\n3")
        self.assertEqual(cli.content_of("plain", self.tools), "plain")
        said = []
        self.assertEqual(cli.content_of("@../x", self.tools, said.append), "@../x")
        self.assertIn("outside", said[0])


class AheadTest(unittest.TestCase):
    def test_what_counts_as_a_beginning(self):
        base = [{"role": "system", "content": "s"}]
        part = lambda t: {"type": "text", "text": t}
        final = segments(base + [{"role": "user", "content": [part("file"), part("fix the bug now")]}])
        self.assertTrue(extends(segments(base), final))
        self.assertTrue(extends(segments(base + [{"role": "user", "content": [part("file")]}]), final))
        self.assertTrue(extends(segments(base + [{"role": "user", "content": [part("file")]}], "fix the"), final))
        self.assertFalse(extends(segments(base + [{"role": "user", "content": [part("file")]}], "fix a"), final))
        self.assertFalse(extends(segments(base + [{"role": "user", "content": [part("other")]}]), final))
        self.assertEqual([settled(x) for x in ("", "fix", "fix the", "fix the bug", "fix the bug no")], ["", "", "", "fix", "fix the"])

    def test_requests(self):
        wait = lambda f: [time.sleep(0.02) for _ in range(150) if not f()]
        base = [{"role": "system", "content": "s"}]
        for prefill in (True, False):
            with FakeServer([], {"prefill": prefill, "context_length": 9000}) as s:
                c = Client(s.url)
                c.models()
                self.assertEqual(c.info.context, 9000)
                ahead = Ahead(c, SCHEMAS)
                ahead.want(base, "low")
                wait(lambda: s.warmed and not ahead._running)
                ahead.want(base, "low")  # known already
                ahead.want(base, "low", "some words that are typed")
                wait(lambda: len(s.warmed) > 1 or not prefill)
                time.sleep(0.05)
                self.assertEqual(len(s.warmed), 2 if prefill else 1)
                self.assertEqual("partial_user" in s.warmed[-1], prefill)


class SlowFakeServer:
    """Streams chunks with a delay so Escape / cancel() interruption can be tested deterministically."""

    def __init__(self, script, model=None, chunk_delay=0.04):
        self.script, self.requests = list(script), []
        self.model = {"id": "m", "continue_final_message": True, **(model or {})}
        self.chunk_delay = chunk_delay
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_GET(self):
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({"data": [outer.model]}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/prefill") or body.get("max_tokens") == 1:
                    self.send_response(200); self.end_headers(); self.wfile.write(b"{}"); return
                outer.requests.append(body)
                step = outer.script.pop(0)
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                finish = "stop"
                if isinstance(step, tuple) and step[0] == "finish":
                    finish, deltas = step[1], step[2]
                else:
                    deltas = step
                try:
                    for delta in deltas:
                        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode() + b"\n\n")
                        self.wfile.flush()
                        time.sleep(outer.chunk_delay)
                    self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]}).encode() + b"\n\n")
                    self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": len(deltas)}}).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def __enter__(self): return self
    def __exit__(self, *a): self.httpd.shutdown(); self.httpd.server_close()


class ContinueTest(Workspace):
    def test_client_cancel_aborts_in_flight_stream(self):
        deltas = [{"content": f"w{i} "} for i in range(40)]
        with SlowFakeServer([deltas], chunk_delay=0.05) as s:
            c = Client(s.url)
            c.models()
            self.assertTrue(c.info.continue_final)
            seen = []

            def cancel_soon():
                time.sleep(0.18)
                c.cancel()

            threading.Thread(target=cancel_soon, daemon=True).start()
            r = c.chat([{"role": "user", "content": "hi"}], [], max_tokens=100, temperature=0, effort="low",
                       on_delta=lambda k, t: seen.append(t))
            self.assertTrue(r.interrupted)
            self.assertTrue(r.message["content"])
            self.assertLess(len(seen), 40)

    def test_continue_merges_reasoning_and_content_seamlessly(self):
        script = [
            [{"reasoning_content": "step1 "}, {"reasoning_content": "step2 "}, {"reasoning_content": "step3 "}],
            [{"reasoning_content": "step4."}, {"content": "Final answer."}],
        ]
        with SlowFakeServer(script, chunk_delay=0.0) as s:
            c = Client(s.url)
            c.models()
            ag = Agent(c, self.tools, Silent(), Settings())
            ag.stop_event.clear()

            # Simulate interrupt after first reasoning chunk arrives
            seen_r = []
            def on_delta(k, t):
                if k == "reasoning":
                    seen_r.append(t)
                    if len(seen_r) == 2:
                        ag.interrupt()
            ag.view = mock.Mock(delta=on_delta, reply=lambda r: None, tool_start=lambda *a: None, tool_end=lambda *a: None, notice=lambda *a: None)
            self.assertEqual(ag.send("think carefully"), "interrupted")
            self.assertIsNotNone(ag.pending_interrupted)
            self.assertEqual(ag.pending_interrupted["reasoning_content"], "step1 step2 ")
            self.assertNotIn("interrupted", json.dumps(ag.messages))

            # Continue seamlessly: must send continue_final_message=True and NO fake user message
            ag.view = Silent()
            self.assertEqual(ag.continue_turn(), "done")
            self.assertIsNone(ag.pending_interrupted)
            self.assertTrue(s.requests[1].get("continue_final_message"))
            self.assertEqual(s.requests[1]["messages"][-1], {"role": "assistant", "reasoning_content": "step1 step2 ", "content": None})
            self.assertEqual(ag.messages[-1], {"role": "assistant", "reasoning_content": "step1 step2 step4.", "content": "Final answer."})
            self.assertEqual([m["role"] for m in ag.messages], ["system", "user", "assistant"])

    def test_continue_twice_and_new_message_finalizes_interrupted(self):
        script = [
            [{"content": "A"}, {"content": "B"}, {"content": "C"}],
            [{"content": "D"}, {"content": "E"}],
            [{"content": "F"}],
            [{"content": "X"}, {"content": "Y"}],
            [{"content": "new reply"}],
        ]
        with SlowFakeServer(script, chunk_delay=0.0) as s:
            c = Client(s.url)
            c.models()
            ag = Agent(c, self.tools, Silent(), Settings())
            def interrupt_on(target):
                def on_delta(k, t):
                    if t == target:
                        ag.interrupt()
                ag.view = mock.Mock(delta=on_delta, reply=lambda r: None, tool_start=lambda *a: None, tool_end=lambda *a: None, notice=lambda *a: None)

            interrupt_on("A")
            self.assertEqual(ag.send("go"), "interrupted")
            interrupt_on("D")
            self.assertEqual(ag.continue_turn(), "interrupted")
            self.assertEqual(ag.pending_interrupted["content"], "AD")
            ag.view = Silent()
            self.assertEqual(ag.continue_turn(), "done")
            self.assertEqual(ag.messages[-1]["content"], "ADF")

            # Interrupt then send a NEW user message instead of /continue
            interrupt_on("X")
            self.assertEqual(ag.send("second"), "interrupted")
            ag.view = Silent()
            self.assertEqual(ag.send("never mind"), "done")
            self.assertIn("[interrupted by the person]", ag.messages[-3]["content"])
            self.assertEqual(ag.messages[-1]["content"], "new reply")

    def test_continue_after_length_and_steps(self):
        script = [
            ("finish", "length", [{"content": "First half "}]),
            [{"content": "second half."}],
            [tool("list_files", {})][0],
            [{"content": "done after step"}],
        ]
        with SlowFakeServer(script, chunk_delay=0.0) as s:
            c = Client(s.url)
            c.models()
            ag = Agent(c, self.tools, Silent(), Settings(max_steps=1))
            self.assertEqual(ag.send("write long"), "length")
            self.assertEqual(ag.continue_turn(), "done")
            self.assertTrue(s.requests[1].get("continue_final_message"))
            self.assertEqual(ag.messages[-1]["content"], "First half second half.")
            self.assertEqual([m["role"] for m in ag.messages], ["system", "user", "assistant"])

            self.assertEqual(ag.send("list"), "steps")
            self.assertEqual(ag.continue_turn(), "done")
            self.assertEqual(ag.messages[-1]["content"], "done after step")
            self.assertNotIn({"role": "user", "content": "continue"}, ag.messages)

    def test_continue_across_session_resume(self):
        log_dir = self.root.parent / "log"
        script = [
            [{"reasoning_content": "partial thought "}, {"reasoning_content": "ignored"}],
            [{"reasoning_content": "finished thought."}, {"content": "Resumed answer."}],
        ]
        with SlowFakeServer(script, chunk_delay=0.0) as s:
            c = Client(s.url)
            c.models()
            log = cli.SessionLog(log_dir, self.root, enabled=True)
            ag = Agent(c, self.tools, Silent(), Settings(), log.write)
            def on_delta(k, t):
                if t == "partial thought ":
                    ag.interrupt()
            ag.view = mock.Mock(delta=on_delta, reply=lambda r: None, tool_start=lambda *a: None, tool_end=lambda *a: None, notice=lambda *a: None)
            self.assertEqual(ag.send("question"), "interrupted")
            log.close()

            # Resume in CLI and issue /continue
            out = io.StringIO()
            with mock.patch("sys.stdin", io.StringIO("/continue\n/quit\n")), contextlib.redirect_stdout(out):
                code = cli.main(["-C", str(self.root), "--url", s.url, "--log-dir", str(log_dir), "--no-sandbox", "--resume"])
            self.assertEqual(code, 0)
            self.assertIn("Resumed answer.", out.getvalue())
            self.assertTrue(s.requests[-1].get("continue_final_message"))
            self.assertEqual(s.requests[-1]["messages"][-1]["reasoning_content"], "partial thought ")


class HistoryTest(Workspace):
    def test_new_preserves_chats_history_and_resume_by_index_and_id(self):
        log_dir = self.root.parent / "log"
        other_ws = self.root.parent / "other"
        other_ws.mkdir()

        def run_cli(ws, typed, *args):
            out = io.StringIO()
            with mock.patch("sys.stdin", io.StringIO(typed)), contextlib.redirect_stdout(out):
                code = cli.main(["-C", str(ws), "--url", s.url, "--log-dir", str(log_dir), "--no-sandbox", *args])
            return code, out.getvalue()

        with FakeServer([[{"content": "ans1"}], [{"content": "ans2"}], [{"content": "other"}], [{"content": "ans1-more"}]]) as s:
            code, out = run_cli(self.root, "first chat topic\n/new\nsecond chat topic\n/history\n/quit\n")
            self.assertEqual(code, 0)
            self.assertIn("first chat topic", out)
            self.assertIn("second chat topic", out)
            files = sorted(log_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 2)

            # Another workspace chat shows up only with /history all
            run_cli(other_ws, "elsewhere task\n/quit\n")
            _, out_hist = run_cli(self.root, "", "--history")
            self.assertIn("first chat topic", out_hist)
            self.assertIn("second chat topic", out_hist)
            self.assertNotIn("elsewhere task", out_hist)

            _, out_all = run_cli(self.root, "/history all\n/quit\n")
            self.assertIn("elsewhere task", out_all)

            # Resume #2 (first chat topic) and verify it appends to the SAME file without creating a new one
            before_count = len(list(log_dir.glob("*.jsonl")))
            _, out_res = run_cli(self.root, "/resume 2\nfollow up\n/quit\n")
            self.assertIn("ans1", out_res)
            self.assertIn("ans1-more", out_res)
            self.assertEqual(len(list(log_dir.glob("*.jsonl"))), before_count)
            self.assertEqual(s.requests[-1]["messages"][1]["content"], "first chat topic")

            # Resume via --resume-id prefix
            target_id = files[0].stem
            _, out_id = run_cli(self.root, "/quit\n", "--resume-id", target_id)
            self.assertIn("resumed", out_id)
            self.assertIn("ans1-more", out_id)


@unittest.skipIf(os.name == "nt", "needs a pseudo-terminal")
class TypingTest(Workspace):
    """The real program in a real terminal: keys, pastes and what the server gets meanwhile."""

    def start(self, server):
        import pty
        pid, fd = pty.fork()
        if pid == 0:
            os.environ.update(TERM="xterm", NO_COLOR="1")
            os.execv(sys.executable, [sys.executable, "-B", "-m", "harness.term", "-C", str(self.root), "--url", server.url, "--no-log", "--no-sandbox"])
        self.screen = b""

        def read():
            while True:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    return
                if not data:
                    return
                self.screen += data

        threading.Thread(target=read, daemon=True).start()
        self.addCleanup(lambda: (os.kill(pid, 9), os.waitpid(pid, 0), os.close(fd)))
        self.fd = fd
        self.see(b"> ")

    def see(self, text):
        for _ in range(250):
            if text in self.screen:
                return
            time.sleep(0.02)
        self.fail(f"{text!r} not on the screen: {self.screen[-600:]!r}")

    def keys(self, data):
        self.screen = b""
        os.write(self.fd, data)

    def test_paste_never_approves(self):
        write = tool("write_file", {"path": "p", "content": "x\n"})
        with FakeServer([write, [{"content": "well"}], write, [{"content": "fine"}], write, [{"content": "good"}]]) as s:
            self.start(s)
            self.keys(b"\x1b[200~fix this:\na\ny\x1b[201~\r")  # bracketed paste
            self.see(b"Allow?")
            self.assertEqual(s.requests[0]["messages"][-1]["content"], "fix this:\na\ny")
            self.keys(b"\x1b[200~a\ny\x1b[201~\r")  # pasted at the question
            self.see(b"well")
            self.assertFalse((self.root / "p").exists())
            self.assertIn("a\ny", s.requests[1]["messages"][-1]["content"])
            self.keys(b"fix that:\na\ny\n")  # a terminal without bracketed paste
            self.see(b"Allow?")
            self.assertEqual(s.requests[2]["messages"][-1]["content"], "fix that:\na\ny")
            self.keys(b"n\r")
            self.see(b"fine")
            self.keys(b"\x1b[A\x1b[A\r")  # arrow keys: the first message again
            self.see(b"Allow?")
            self.assertEqual(s.requests[4]["messages"][-1]["content"], "fix this:\na\ny")
            self.keys(b"y\r")
            self.see(b"good")
            self.assertTrue((self.root / "p").exists())
            self.keys(b"/quit\r")

    def test_reads_ahead_while_typing(self):
        (self.root / "f.py").write_text("print(1)\n")
        with FakeServer([[{"content": "done"}]], {"prefill": True}) as s:
            self.start(s)
            for _ in range(150):
                if s.warmed:
                    break
                time.sleep(0.02)
            self.keys(b"please look at @f.py and tell me what ")
            for _ in range(150):
                if s.warmed and "partial_user" in s.warmed[-1] and isinstance(s.warmed[-1]["messages"][-1]["content"], list):
                    break
                time.sleep(0.02)
            self.assertEqual(s.warmed[0]["messages"][-1]["role"], "system")
            self.assertIn("print(1)", s.warmed[-1]["messages"][-1]["content"][0]["text"])
            self.assertTrue(s.warmed[-1]["partial_user"].startswith("please look at @f.py"))
            self.keys(b"it does\r")
            self.see(b"done")
            self.keys(b"/quit\r")

    def test_shift_enter_inserts_newline_and_echoes_sent_message(self):
        with FakeServer([[{"content": "got multiline"}]]) as s:
            self.start(s)
            # Kitty Shift+Enter, xterm modifyOtherKeys Shift+Enter, Alt+Enter
            self.keys(b"line1\x1b[13;2uline2\x1b[27;2;13~line3\x1b\rline4\r")
            self.see(b"got multiline")
            self.assertEqual(s.requests[0]["messages"][-1]["content"], "line1\nline2\nline3\nline4")
            # The sent message is echoed into the transcript area separately from the composer
            self.assertIn(b"line1", self.screen)
            self.assertIn(b"line4", self.screen)
            self.keys(b"/quit\r")

    def test_escape_interrupts_and_ignores_ssh_sequences(self):
        long_reply = [{"content": f"tok{i} "} for i in range(120)]
        with SlowFakeServer([long_reply, [{"content": "CONTINUED"}], long_reply], chunk_delay=0.04) as s:
            self.start(s)
            self.keys(b"stream please\r")
            self.see(b"tok1 ")
            # Stray arrow, focus event, and split SSH-style escape sequence must NOT interrupt
            os.write(self.fd, b"\x1b[A")
            time.sleep(0.05)
            os.write(self.fd, b"\x1b[I")
            time.sleep(0.05)
            os.write(self.fd, b"\x1b")
            time.sleep(0.03)
            os.write(self.fd, b"[A")
            time.sleep(0.18)
            self.assertNotIn(b"stopped", self.screen)
            # Standalone Escape interrupts cleanly
            os.write(self.fd, b"\x1b")
            self.see(b"stopped")
            self.assertIn(b"/continue", self.screen)

            # /continue resumes seamlessly with continue_final_message=True
            self.keys(b"/continue\r")
            self.see(b"CONTINUED")
            self.see(b"> ")
            self.assertTrue(s.requests[1].get("continue_final_message"))

            # Kitty disambiguated Escape (\x1b[27u) also interrupts cleanly
            self.keys(b"second stream\r")
            self.see(b"tok1 ")
            os.write(self.fd, b"\x1b[27u")
            self.see(b"stopped")
            self.keys(b"/quit\r")


class SandboxTest(Workspace):
    def test_settings_block_network_git_writes_and_secrets(self):
        repo = self.root.parent / "repo"
        sub = repo / "sub"
        sub.mkdir(parents=True)
        (repo / ".git").mkdir()
        home = self.root.parent / "home"
        cfg = build_settings(sub, home=home)
        self.assertEqual(cfg["network"]["allowedDomains"], [])
        self.assertFalse(cfg["network"]["allowLocalBinding"])
        self.assertIn(str(sub.resolve()), cfg["filesystem"]["allowWrite"])
        self.assertIn(str((sub / ".git").resolve()), cfg["filesystem"]["denyWrite"])
        self.assertIn(str((repo / ".git").resolve()), cfg["filesystem"]["denyWrite"])
        self.assertIn(str((home / ".ssh").resolve()), cfg["filesystem"]["denyRead"])
        self.assertIn(str((home / ".inkling-term").resolve()), cfg["filesystem"]["denyRead"])
        self.assertIn(str((home / ".gitconfig").resolve()), cfg["filesystem"]["denyWrite"])
        self.assertNotIn("allowAllUnixSockets", cfg["network"])
        cfg_unix = build_settings(sub, home=home, allow_all_unix_sockets=True)
        self.assertTrue(cfg_unix["network"]["allowAllUnixSockets"])

    def test_seccomp_nested_userns_falls_back_with_warning(self):
        fake = self.root.parent / "fake-srt"
        fake.write_text("#!/bin/sh\nexit 0\n")
        fake.chmod(0o755)
        err = "apply-seccomp: write /proc/self/setgroups (nested userns is capability-restricted; caller must provide CAP_SYS_ADMIN): Permission denied"
        calls = []

        def fake_probe(exe, path, root):
            cfg = json.loads(path.read_text())
            calls.append(cfg["network"].get("allowAllUnixSockets", False))
            return (0, "") if cfg["network"].get("allowAllUnixSockets") else (1, err)

        with mock.patch.object(SrtSandbox, "_probe", side_effect=fake_probe):
            sb = SrtSandbox.create(self.root, exe=str(fake))
        self.addCleanup(sb.close)
        self.assertEqual(calls, [False, True])
        self.assertIsNotNone(sb.warning)
        self.assertIn("allowAllUnixSockets", sb.warning)
        self.assertTrue(json.loads(sb.settings_path.read_text())["network"]["allowAllUnixSockets"])

    def test_seccomp_fallback_failure_fails_closed(self):
        fake = self.root.parent / "fake-srt"
        fake.write_text("#!/bin/sh\nexit 0\n")
        fake.chmod(0o755)
        err = "apply-seccomp: write /proc/self/setgroups (nested userns is capability-restricted): Permission denied"
        with mock.patch.object(SrtSandbox, "_probe", return_value=(1, err)):
            with self.assertRaisesRegex(SandboxError, "allowAllUnixSockets"):
                SrtSandbox.create(self.root, exe=str(fake))

    def test_command_env_scrubs_secrets_and_disables_optional_locks(self):
        env = command_env({"PATH": "/usr/bin", "GH_TOKEN": "x", "INKLING_API_KEY": "y", "SSH_AUTH_SOCK": "/tmp/s"})
        self.assertEqual(env["GIT_OPTIONAL_LOCKS"], "0")
        for key in ("GH_TOKEN", "INKLING_API_KEY", "SSH_AUTH_SOCK"):
            self.assertNotIn(key, env)

    def test_missing_srt_fails_closed_by_default(self):
        err = io.StringIO()
        with mock.patch("shutil.which", return_value=None), contextlib.redirect_stderr(err):
            code = cli.main(["-C", str(self.root), "--url", "http://127.0.0.1:9/v1", "--no-log"])
        self.assertEqual(code, 2)
        self.assertIn("srt", err.getvalue())
        self.assertIn("setup.sh", err.getvalue())

    def test_sandbox_auto_approves_by_default_and_cleans_up(self):
        fake = self.root.parent / "fake-srt"
        fake.write_text("#!/bin/sh\nwhile [ $# -gt 0 ]; do case $1 in -c) shift; exec /bin/sh -c \"$1\";; *) shift;; esac; done\n")
        fake.chmod(0o755)
        sb = SrtSandbox.create(self.root, exe=str(fake))
        settings_path = sb.settings_path
        self.assertTrue(settings_path.is_file())
        self.assertEqual(sb.argv("echo hi"), [str(fake), "--settings", str(settings_path), "-c", "echo hi"])
        script = [tool("write_file", {"path": "a.txt", "content": "hi\n"}), tool("run_command", {"command": "cat a.txt"}), [{"content": "done"}]]
        out = io.StringIO()
        with FakeServer(script) as s, mock.patch.object(SrtSandbox, "create", return_value=sb), mock.patch("sys.stdin", io.StringIO("")), contextlib.redirect_stdout(out):
            code = cli.main(["-C", str(self.root), "--url", s.url, "--no-log", "go"])
        self.assertEqual(code, 0)
        self.assertEqual((self.root / "a.txt").read_text(), "hi\n")
        self.assertIn("done", out.getvalue())
        self.assertNotIn("Allow?", out.getvalue())
        self.assertFalse(settings_path.exists())

    def test_ask_keeps_prompts_with_sandbox(self):
        fake = self.root.parent / "fake-srt"
        fake.write_text("#!/bin/sh\nexit 0\n")
        fake.chmod(0o755)
        sb = SrtSandbox.create(self.root, exe=str(fake))
        script = [tool("write_file", {"path": "a.txt", "content": "hi\n"}), [{"content": "done"}]]
        out = io.StringIO()
        with FakeServer(script) as s, mock.patch.object(SrtSandbox, "create", return_value=sb), mock.patch("sys.stdin", io.StringIO("n\n")), contextlib.redirect_stdout(out):
            code = cli.main(["-C", str(self.root), "--url", s.url, "--no-log", "--ask", "go"])
        self.assertEqual(code, 0)
        self.assertIn("Allow?", out.getvalue())
        self.assertFalse((self.root / "a.txt").exists())

    def test_real_srt_allows_git_read_and_blocks_git_write_and_net(self):
        import shutil
        if not shutil.which("srt"):
            self.skipTest("srt not installed")
        probe = subprocess.run(["srt", "-c", "true"], capture_output=True, text=True)
        if probe.returncode != 0 or "Creating new namespace failed" in probe.stderr:
            self.skipTest("nested user namespaces unavailable")
        subprocess.run(["git", "-C", str(self.root), "init", "-q"], check=True)
        (self.root / "a.txt").write_text("one\n")
        subprocess.run(["git", "-C", str(self.root), "add", "a.txt"], check=True)
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"], check=True)
        (self.root / "a.txt").write_text("two\n")
        sb = SrtSandbox.create(self.root)
        self.addCleanup(sb.close)
        tools = Tools(self.root, lambda r: Decision(True), sandbox=sb)
        self.addCleanup(tools.close)
        self.assertTrue(tools.run(call("run_command", {"command": "git status -s"})).ok)
        diff = tools.run(call("run_command", {"command": "git diff"}))
        self.assertTrue(diff.ok)
        self.assertIn("-one", diff.text)
        self.assertIn("+two", diff.text)
        self.assertFalse(tools.run(call("run_command", {"command": "git commit -am blocked"})).ok)
        self.assertFalse(tools.run(call("run_command", {"command": "touch .git/blocked"})).ok)
        self.assertFalse(tools.run(call("run_command", {"command": f"{PY} -c \"import urllib.request; urllib.request.urlopen('https://example.com', timeout=3)\""})).ok)


if __name__ == "__main__":
    unittest.main()
