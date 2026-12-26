"""Settings, launcher and benchmark of the laptop kit. Standard library only; started by ../setup.sh, launch.sh and bench.sh."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT.parent))
from harness.term.client import Client, Reply, ServerError  # noqa: E402

PORT = int(os.environ.get("INKLING_PORT", "8095"))
CONTEXT = 32768
# Strata page-locks the experts (14.6 GiB) only below 45% of the free RAM on Linux, which would need more than 32 GiB. Without it every expert that
# goes to the card is copied twice. 16 raises that limit; setup.sh and the README say how much RAM the VM needs for it.
ENV = {"STRATA_INK_PIN_GB": "16"}


def config(home: Path, model: Path) -> dict[str, Any]:
    return {
        "exe": str(home / "bin" / "strata-inkling"),
        "args": ["--native", str(model), "--max-context", str(CONTEXT), "--kv", "fp8", "--draft", "off", "--chunk", "512"],
        "cwd": str(home),
        "tokenizer": str(home / "tokenizer"),
        "model_name": "inkling",
        "arch": "inkling2_loop",
        "log": str(home / "logs" / "engine.log"),
        "lib_dirs": [str(home / "cuda" / "lib")],
        "parallel": 1,
        "drafting": "off",
        "open_browser": False,
        "conversation_cache_gb": 0,  # Strata would otherwise keep conversations (so, your code) in files under ~/.local/state/strata
        "env": dict(ENV),
    }


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def set_arg(args: list[str], flag: str, value: str | None) -> list[str]:
    out = list(args)
    if flag in out:
        at = out.index(flag)
        del out[at:at + 2]
    return out if value is None else out + [flag, value]


def total_gib() -> float | None:
    try:
        line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemTotal"))
        return int(line.split()[1]) / 1048576
    except (OSError, StopIteration):
        return None


def own_args(model: Path, home: Path) -> list[str]:
    cores = os.cpu_count() or 8
    # Leave --chunk 0 and --host-head unset so the engine chooses them from free VRAM.
    args = ["--model", str(model), "--ctx", str(CONTEXT), "--chunk", "0", "--host-experts", "1", "--half-window", "1",
            "--threads", str(min(12, max(4, cores // 2))), "--kv-cache", str(home / "kv-cache"), "--kv-cache-gb", "10"]
    ram = total_gib()
    if ram is not None and ram >= 22:
        args.append("--pin-experts")
    return args


def configure(home: Path, model: Path) -> None:
    strata = (home / "bin" / "strata-inkling").is_file() and (home / "tokenizer").is_dir()
    path = home / "engine.json"
    if path.is_file():  # keep what bench.sh or the person chose
        choice = json.loads(path.read_text(encoding="utf-8"))
        choice["args"] = set_arg(choice["args"], "--model", str(model))
    else:
        choice = {"engine": "own", "args": own_args(model, home)}
    write_private(path, json.dumps(choice, indent=2) + "\n")
    print(f"settings: {path}")
    if strata:
        configure_strata(home, model)


def configure_strata(home: Path, model: Path) -> None:
    path = home / "config.json"
    cfg = config(home, model)
    if path.is_file():  # keep what bench.sh or the person chose
        old = json.loads(path.read_text(encoding="utf-8"))
        cfg["args"] = set_arg(old["args"], "--native", str(model))
        cfg["env"] = {**ENV, **old.get("env", {})}
    write_private(path, json.dumps(cfg, indent=2) + "\n")
    # real source code (this engine's own) as token numbers, for the engine's benchmark mode
    sys.path.insert(0, str(home / "strata" / "terminal" / "tools"))
    import strata_tokenizer as st
    tok_dir = home / "tokenizer"
    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [""] * len(vocab)
    for text, i in vocab.items():
        tokens[i] = text
    meta = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tok = st.Tokenizer(tokens, (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tok_dir / "token_type.json").read_text()),
                       meta.get("pre") or "gpt-4o", meta.get("special_ids") or None, normalizer=meta.get("normalizer"))
    ids = tok.encode(sample_code(home, 60000))
    if len(ids) < 8000:
        raise SystemExit("the tokenizer check failed: too few tokens")
    (home / "corpus.txt").write_text(" ".join(map(str, ids[:12000])) + "\n")
    print(f"settings: {path}")


def sample_code(home: Path, chars: int, skip: int = 0) -> str:
    text = (KIT.parent / "src" / "native" / "model.hpp").read_text(encoding="utf-8", errors="replace")
    return (text * (1 + (skip + chars) // len(text)))[skip:skip + chars]


def load(home: Path) -> dict[str, Any]:
    return json.loads((home / "config.json").read_text(encoding="utf-8"))


def choice(home: Path) -> dict[str, Any]:
    return json.loads((home / "engine.json").read_text(encoding="utf-8"))


def server_command(home: Path, engine: str) -> list[str]:
    if engine == "own":
        return [str(home / "bin" / "inkling"), "--serve", "--host", "127.0.0.1", "--port", str(PORT), *choice(home)["args"]]
    return [str(home / "venv" / "bin" / "python"), str(home / "strata" / "terminal" / "serve" / "server.py"), "--engine", "strata", "--config", str(home / "config.json"),
            "--host", "127.0.0.1", "--port", str(PORT), "--offline", "--no-api-key"]


def launch(home: Path, engine: str | None) -> None:
    ram = available_gib()
    if ram is not None and ram < 18:
        print(f"WARNING: only {ram:.0f} GiB of RAM is free; the model needs about 18. Close programs or give the VM more (laptop/README.md).")
    engine = engine or choice(home)["engine"]
    cmd = server_command(home, engine)
    print(f"Starting the engine '{engine}' on http://127.0.0.1:{PORT}/v1", flush=True)
    os.chdir(home)
    os.execv(cmd[0], cmd)


def available_gib() -> float | None:
    try:
        line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable"))
        return int(line.split()[1]) / 1048576
    except (OSError, StopIteration):
        return None


# ---- benchmark ----
def run(cmd: list[str], timeout: float, env: dict[str, str] | None = None, cwd: Path | None = None) -> tuple[int, str]:
    """Output and exit code; a program that hangs or cannot start is a result too, not the end of the benchmark."""
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, env=env, cwd=cwd)
        return p.returncode, p.stdout.decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        return -1, (exc.stdout or b"").decode("utf-8", errors="replace") + f"\nstopped after {timeout:.0f} s"
    except OSError as exc:
        return -1, str(exc)


def machine() -> list[str]:
    out = []
    code, text = run(["lscpu"], 10)
    for key in ("Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket", "Socket(s)", "L3 cache"):
        m = re.search(rf"^\s*{re.escape(key)}:\s*(.+)$", text, re.M)
        if m:
            out.append(f"{key}: {m.group(1).strip()}")
    try:
        info = Path("/proc/meminfo").read_text()
        for key in ("MemTotal", "MemAvailable", "HugePages_Total"):
            m = re.search(rf"^{key}:\s*(\d+)", info, re.M)
            if m:
                out.append(f"{key}: {int(m.group(1)) / 1048576:.1f} GiB" if key != "HugePages_Total" else f"{key}: {m.group(1)}")
        out.append("Transparent huge pages: " + Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text().strip())
    except OSError:
        pass
    code, text = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader"], 20)
    out.append("GPU: " + (text.strip() if code == 0 else "nvidia-smi failed"))
    return out


BENCH_LINE = re.compile(r"\[bench\].*prefill=([\d.]+) ppts.*decode=([\d.]+) tps")


def engine_run(home: Path, cfg: dict[str, Any], change: dict[str, str], prompt: int, gen: int, log: Path) -> tuple[float, float] | None:
    args = list(cfg["args"])
    env = {**os.environ, **cfg.get("env", {}), "LD_LIBRARY_PATH": ":".join(cfg["lib_dirs"]), "STRATA_INK_BENCH_CORPUS": str(home / "corpus.txt")}
    for key, value in change.items():
        if key.startswith("--"):
            args = set_arg(args, key, value)
        else:
            env[key] = value
    code, text = run([cfg["exe"], "--bench", *args, "--prompt-len", str(prompt), "--gen", str(gen)], 1200, env, home)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n##### {change} exit {code}\n{text}\n")
    m = BENCH_LINE.search(text)
    return (float(m.group(1)), float(m.group(2))) if code == 0 and m else None


def turn_seconds(speed: tuple[float, float]) -> float:
    """A typical agent turn: 1500 new tokens read, 250 written."""
    return 1500 / max(speed[0], 1e-6) + 250 / max(speed[1], 1e-6)


def sweep(home: Path, cfg: dict[str, Any], say, log: Path, prompt: int, gen: int) -> dict[str, str]:
    cores = os.cpu_count() or 8
    best: dict[str, str] = {}
    best_speed: tuple[float, float] | None = None

    def attempt(change: dict[str, str]) -> tuple[float, float] | None:
        speed = engine_run(home, cfg, change, prompt, gen, log)
        label = " ".join(f"{k}={v}" for k, v in change.items()) or "as configured"
        say(f"  {label}: " + (f"read {speed[0]:.0f} tok/s, write {speed[1]:.2f} tok/s, typical turn {turn_seconds(speed):.0f} s" if speed else f"did not run (see {log.name})"))
        return speed

    stages = [
        [{"--chunk": "256"}, {"--chunk": "512"}, {"--chunk": "768"}, {"--chunk": "1024"}, {"--chunk": "1024", "--kv-offload": "on"}],
        [{"STRATA_INK_THREADS": str(n)} for n in (4, 6, 8, 12, 16) if n <= cores],
    ]
    for stage in stages:
        base = dict(best)
        for change in stage:
            speed = attempt({**base, **change})
            # a small lead can be noise: switch only for more than 3%
            if speed and (best_speed is None or turn_seconds(speed) < 0.97 * turn_seconds(best_speed)):
                best, best_speed = {**base, **change}, speed
        if best_speed is None:
            say("  no setting worked, so the rest of the sweep is skipped")
            return {}
    say("  new CPU code on (A) against off (B), alternating:")
    for _ in range(2):
        attempt({**best, "STRATA_INK_AVX2_ROWS": "1"})
        attempt({**best, "STRATA_INK_AVX2_ROWS": "0"})
    return best


def own_sweep(home: Path, say, log: Path, prompt: int, gen: int) -> None:
    """The same for this repository's engine. Saves the best settings."""
    cores = os.cpu_count() or 8
    saved = choice(home)
    base = [a for a in saved["args"] if a != "--pin-experts"]
    best: tuple[float, list[str]] | None = None

    def attempt(args: list[str], label: str) -> None:
        nonlocal best
        args_now = [a for i, a in enumerate(args) if not a.startswith("--kv-cache") and not (i and args[i - 1].startswith("--kv-cache"))]
        code, text = run([str(home / "bin" / "inkling"), "--bench", *args_now, "--prefill", str(prompt), "--gen", str(gen), "--warmup", "1", "--json"], 1200, None, home)  # the first round also reads the weights from disk
        with log.open("a", encoding="utf-8") as f:
            f.write(f"\n##### own {label} exit {code}\n{text}\n")
        read, write = (re.search(rf'"{k}":\s*([\d.]+)', text) for k in ("prefill_tok_s", "gen_tok_s"))
        if code != 0 or not read or not write:
            say(f"  {label}: did not run (see {log.name})")
            return
        speed = (float(read.group(1)), float(write.group(1)))
        seconds = turn_seconds(speed)
        say(f"  {label}: read {speed[0]:.0f} tok/s, write {speed[1]:.2f} tok/s, typical turn {seconds:.0f} s")
        if best is None or seconds < 0.97 * best[0]:
            best = (seconds, args)

    stages = [("--threads", [str(n) for n in (4, 6, 8, 12) if n <= cores]), ("--host-tokens", ["1", "3", "6"]), ("--host-head", ["0", "1"]), ("--chunk", ["0", "1024", "2048"])]
    for flag, values in stages:
        start = best[1] if best else base
        for value in values:
            attempt(set_arg(start, flag, value), f"{flag} {value}")
        if best is None:
            say("  no setting worked, so the rest of the sweep is skipped")
            return
    ram = available_gib()
    if ram is not None and ram > 19:
        attempt([*best[1], "--pin-experts"], "--pin-experts")
    write_private(home / "engine.json", json.dumps({**saved, "args": best[1]}, indent=2) + "\n")


SWEPT = ("--chunk", "--kv-offload", "STRATA_INK_THREADS", "STRATA_INK_AVX2_ROWS")


def without_swept(cfg: dict[str, Any]) -> dict[str, Any]:
    """The settings without what an earlier benchmark chose, so that a second one starts from the same point."""
    args = cfg["args"]
    for key in SWEPT:
        if key.startswith("--"):
            args = set_arg(args, key, None)
    return {**cfg, "args": args, "env": {k: v for k, v in cfg["env"].items() if k not in SWEPT}}


def apply(home: Path, best: dict[str, str]) -> None:
    cfg = without_swept(load(home))
    for key, value in best.items():
        if key.startswith("--"):
            cfg["args"] = set_arg(cfg["args"], key, value)
        else:
            cfg["env"][key] = value
    write_private(home / "config.json", json.dumps(cfg, indent=2) + "\n")


def ask(client: Client, messages: list[dict[str, Any]], max_tokens: int) -> Reply:
    return client.chat(messages, [], max_tokens=max_tokens, temperature=0.0, effort="none")


def quality(client: Client, say) -> bool:
    """Fixed questions with checkable answers. The reference answers come from the CPU engine of this repository.
    Small rounding differences can change the wording, so only the facts decide."""
    cases = json.loads((KIT / "reference.json").read_text(encoding="utf-8"))
    passed = 0
    for case in cases:
        answer = ask(client, [{"role": "user", "content": case["ask"]}], case["max_tokens"])
        text = answer.message.get("content") or ""
        ok = all(re.search(x, text) for x in case["must"])
        whole = (answer.message.get("reasoning_content") or "") + text
        want = case["thinking"] + case["answer"]
        same = len(os.path.commonprefix([whole, want]))
        say(f"  {case['name']}: {'ok' if ok else 'WRONG'} (first {same} of {len(want)} characters equal to the reference)")
        passed += ok
    say(f"  {passed} of {len(cases)} correct")
    return passed == len(cases)


def turns(home: Path, client: Client, say, chars: int) -> float:
    """One long first prompt, then a short follow-up that must come mostly from the cache."""
    stamp = str(time.time_ns())  # nothing may be cached from an earlier run
    messages = [{"role": "user", "content": f"Run {stamp}. Here is part of a C++ file:\n\n{sample_code(home, chars, 3000)}\n\nIn three sentences, what does this code do?"}]
    total = 0.0
    for name in ("first long prompt", "follow-up", "second follow-up"):
        r = ask(client, messages, 200)
        new = r.prompt_tokens - r.cached_tokens
        read = new / r.first_token_s if r.first_token_s else 0.0
        write = f"{(r.completion_tokens - 1) / r.write_s:.1f} tok/s" if r.write_s else "not measurable"
        total += r.first_token_s + r.write_s * 200 / max(1, r.completion_tokens - 1)
        say(f"  {name}: {new} new + {r.cached_tokens} cached tokens, first token after {r.first_token_s:.1f} s ({read:.0f} tok/s), writing {write}")
        messages += [{"role": "assistant", "content": r.message.get("content") or ""},
                     {"role": "user", "content": "Name one function in it that is worth testing, and say why in two sentences."}]
    say(f"  together, with 200 tokens written each time: {total:.0f} s")
    return total


def wait_ready(client: Client, proc: subprocess.Popen[bytes] | None, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if proc is not None and proc.poll() is not None:
            raise ServerError(f"the server stopped while starting (exit code {proc.returncode})")
        try:
            client.models()
            return
        except ServerError:
            time.sleep(2)
    raise ServerError(f"the server was not ready after {seconds:.0f} s")


def measure_server(home: Path, args: argparse.Namespace, engine: str | None, say) -> float | None:
    """Seconds for the agent-like turns, or None if something went wrong. engine: None for a server that runs already."""
    logs = home / "logs"
    proc = None
    client = Client(args.url or f"http://127.0.0.1:{PORT}/v1", timeout_s=1800)
    log = logs / f"bench-server-{engine}.log"
    try:
        if engine:
            try:
                client.models()
            except ServerError:
                pass
            else:
                raise ServerError(f"something already answers on port {PORT}: stop launch.sh first, or use --url to measure it")
            say(f"Server with the engine '{engine}'")
            started = time.monotonic()
            with log.open("wb") as out:
                proc = subprocess.Popen(server_command(home, engine), stdout=out, stderr=subprocess.STDOUT, cwd=home)
            wait_ready(client, proc, 900)
            say(f"  ready after {time.monotonic() - started:.0f} s")
        say("Correctness")
        ok = quality(client, say)
        say("Agent-like turns")
        seconds = turns(home, client, say, args.chars)
        return seconds if ok else None
    except Exception as exc:  # whatever it is, the summary of what was measured must still be written
        say(f"  STOPPED: {type(exc).__name__}: {exc}".replace(str(Path.home()), "~"))
        say(f"  look at {log} and {logs / 'engine.log'}".replace(str(Path.home()), "~"))
        return None
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()


def bench(home: Path, args: argparse.Namespace) -> int:
    lines: list[str] = []
    logs = home / "logs"
    log = logs / "bench-engine.log"
    write_private(log, "")

    def say(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    ok = True
    say(f"Laptop kit benchmark, {time.strftime('%Y-%m-%d %H:%M')}")
    for line in machine():
        say("  " + line)
    if not args.url:
        say("RAM and PCIe bandwidth")
        code, text = run([str(home / "bin" / "hwtest"), *(["--no-gpu"] if args.no_gpu else [])], 300)
        for line in text.strip().splitlines():
            say("  " + line)
    engines = ["own"] + (["strata"] if (home / "config.json").is_file() else [])
    if args.engine:
        engines = [args.engine]
    if not args.url and not args.no_gpu and not args.no_sweep:
        for engine in engines:
            say(f"Settings of the engine '{engine}' ({args.prompt} tokens of code read, {args.gen} written; each line starts the engine again)")
            if engine == "own":
                own_sweep(home, say, log, args.prompt, args.gen)
                continue
            best = sweep(home, without_swept(load(home)), say, log, args.prompt, args.gen)
            if best:
                apply(home, best)
                say("  saved as the new settings: " + " ".join(f"{k}={v}" for k, v in best.items()))
    results: dict[str, float] = {}
    for engine in [None] if args.url else engines:
        seconds = measure_server(home, args, engine, say)
        ok = ok and seconds is not None
        if engine and seconds is not None:
            results[engine] = seconds
    if len(results) > 1:
        fastest = min(results, key=lambda e: results[e])
        say(f"Fastest: '{fastest}' (" + ", ".join(f"{e} {t:.0f} s" for e, t in results.items()) + "); launch.sh will start it")
        write_private(home / "engine.json", json.dumps({**choice(home), "engine": fastest}, indent=2) + "\n")
    say("Result: " + ("all checks passed" if ok else "something failed, see above"))
    summary = home / "bench-summary.txt"
    write_private(summary, "\n".join(lines) + "\n")
    print(f"\nSaved to {summary}")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, required=True)
    sub = p.add_subparsers(dest="what", required=True)
    c = sub.add_parser("configure")
    c.add_argument("--model", type=Path, required=True)
    run_it = sub.add_parser("launch")
    run_it.add_argument("--engine", choices=("own", "strata"), help="instead of the one that bench.sh found to be faster")
    b = sub.add_parser("bench")
    b.add_argument("--engine", choices=("own", "strata"), help="measure only this one")
    b.add_argument("--no-sweep", action="store_true", help="keep the current settings (much faster)")
    b.add_argument("--url", help="measure a server that is already running; skips the hardware and settings parts")
    b.add_argument("--no-gpu", action="store_true", help="skip everything that needs the card, except the server part")
    b.add_argument("--prompt", type=int, default=4096)
    b.add_argument("--gen", type=int, default=64)
    b.add_argument("--chars", type=int, default=24000, help="length of the long prompt in characters")
    a = p.parse_args()
    home = a.home.resolve()
    if a.what == "configure":
        configure(home, a.model.resolve())
        return 0
    if a.what == "launch":
        launch(home, a.engine)
    return bench(home, a)


if __name__ == "__main__":
    sys.exit(main())
