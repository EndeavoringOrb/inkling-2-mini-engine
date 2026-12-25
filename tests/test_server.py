"""The server end to end, on the stand-in model of make_test_model.py. Needs an engine built with -DINKLING_TEST_MODEL:

    TEST_MODEL=/tmp/test-model TEST_ENGINE=./inkling-test python -m unittest tests.test_server
"""
import http.client
import json
import os
import shlex
import signal
import socket
import subprocess
import tempfile
import time
import unittest

ENGINE, MODEL = os.environ.get("TEST_ENGINE"), os.environ.get("TEST_MODEL")
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau".split()


def text(n, seed):
    return " ".join(WORDS[(i * i + seed * 7 + i) % len(WORDS)] + str((i * seed) % 97) for i in range(n))


@unittest.skipUnless(ENGINE and MODEL, "set TEST_ENGINE and TEST_MODEL")
class ServerTest(unittest.TestCase):
    def start(self, *options):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = tempfile.TemporaryFile("w+")
        command = [ENGINE, "--serve", "--host", "127.0.0.1", "--port", str(self.port), "--model", MODEL, "--ctx", "8192", "--chunk", "128", *shlex.split(os.environ.get("TEST_OPTIONS", "")), *options]
        self.server = subprocess.Popen(command, stdout=self.log, stderr=self.log)
        self.addCleanup(self.stop)
        for _ in range(300):
            self.assertIsNone(self.server.poll(), "the server ended: " + self.output())
            try:
                socket.create_connection(("127.0.0.1", self.port), 1).close()
                return
            except OSError:
                time.sleep(0.1)
        self.fail("the server did not start")

    def output(self):
        self.log.seek(0)
        return self.log.read()

    def stop(self):
        if self.server.poll() is None:
            self.server.send_signal(signal.SIGTERM)
            try:
                self.server.wait(20)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait()
                self.fail("the server did not stop")

    def call(self, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        data = json.loads(r.read())
        self.assertEqual(r.status, 200, data)
        return data

    def ask(self, messages, n=10, cache=True):
        r = self.call("/v1/chat/completions", {"messages": messages, "max_tokens": n, "temperature": 0, "cache_prompt": cache})
        return r["usage"]["tokens"].split(), r["usage"]["prompt_tokens_details"]["cached_tokens"], r["usage"]["prompt_tokens"]

    def test_all(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        disk = ("--kv-cache", folder.name)
        self.start(*disk)
        info = self.call("/v1/models")["data"][0]
        self.assertEqual((info["context_length"], info["prefill"]), (8192, True))
        system = {"role": "system", "content": text(40, 1)}
        user = {"role": "user", "content": text(70, 2)}

        with self.subTest("read ahead, then the same prompt"):
            want, cached, total = self.ask([system, user], cache=False)
            self.assertEqual(cached, 0)
            read = self.call("/v1/prefill", {"messages": [system]})
            self.assertGreater(read["prompt_tokens"], 60)
            typed = user["content"][:-40]
            partial = self.call("/v1/prefill", {"messages": [system], "partial_user": typed})
            self.assertGreaterEqual(partial["cached_tokens"], read["prompt_tokens"] - 1)
            got, cached, _ = self.ask([system, user])
            self.assertEqual(got, want)
            self.assertGreaterEqual(cached, partial["prompt_tokens"])
            again, cached, _ = self.ask([system, user])
            self.assertEqual(again, want)
            self.assertGreaterEqual(cached, read["prompt_tokens"] - 1)
            whole = [system, {"role": "user", "content": text(20, 5)}]
            self.call("/v1/prefill", {"messages": whole})
            _, cached, total = self.ask(whole, n=1)
            self.assertEqual(cached, total - 1)

        with self.subTest("a client that leaves"):
            long = [system, {"role": "user", "content": text(200, 3)}]
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            c.request("POST", "/v1/prefill", json.dumps({"messages": long}), {"Content-Type": "application/json"})
            time.sleep(0.3)
            c.sock.close()
            c.close()
            self.call("/v1/models")
            print([l for l in self.output().splitlines() if "/v1/prefill" in l][-1])
            want, _, total = self.ask(long, cache=False)
            got, cached, _ = self.ask(long)
            self.assertEqual(got, want)
            self.assertGreater(cached, read["prompt_tokens"])
            self.assertIn("the client is gone", self.output())

        with self.subTest("guessed tokens"):
            repeated = [{"role": "user", "content": "one two three four five six seven eight nine ten. " * 6}]
            self.ask(repeated, n=40, cache=False)
            guessed = self.ask(repeated, n=40, cache=False)[0]
            line = [l for l in self.output().splitlines() if "guessed" in l][-1]
            print(line)
            self.assertGreater(int(line.split()[2]), 15)

        with self.subTest("from disk after a restart"):
            want, _, total = self.ask(long)
            self.stop()
            self.start(*disk, "--no-draft")
            got, cached, _ = self.ask(long)
            self.assertEqual(got, want)
            self.assertGreaterEqual(cached, total - 2)
            self.assertIn("tokens from disk", self.output())
            print([l for l in self.output().splitlines() if "from disk" in l][0])
            plain = self.ask(repeated, n=40, cache=False)[0]
            same = len(os.path.commonprefix([plain, guessed]))
            print(f"guessed and plain answers agree for {same} of {len(plain)} tokens")
            self.assertGreater(same, len(plain) // 4)  # rounding can change a close choice


if __name__ == "__main__":
    unittest.main()
