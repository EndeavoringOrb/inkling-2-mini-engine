# inkling-2-mini-engine

A C++/CUDA inference engine for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and a coding agent for the terminal that
runs on it. Everything stays on your computer.

- `src/native`, `src/gpu`: the engine and its OpenAI-compatible server
- `harness/term`: the coding agent (Python standard library only)
- `laptop`: setup, benchmark and launcher for a laptop with a 4 GB RTX card

## Laptop with an RTX A1000 (Linux)

Needs about 18 GiB of free RAM, the NVIDIA driver 580 or newer, 8 GiB of disk and the model folder.

```bash
./setup.sh /path/to/Inkling-2-Mini         # once (or again with no args to update)
laptop/bench.sh                            # once: finds the fastest settings
laptop/launch.sh                           # the server
cd ~/project && /path/to/laptop/agent.sh   # in a second terminal
```

More in [laptop/README.md](laptop/README.md).

## Any Linux computer with an NVIDIA card

```bash
./setup.sh --sandbox-only                  # once: installs the default srt sandbox
ARCH=sm_86 tools/build_linux.sh            # sm_52, sm_75, sm_89, ...; CUDA=0 for the CPU only
./inkling --serve --model /path/to/Inkling-2-Mini --kv-cache ~/.cache/inkling
python3 -m harness.term -C ~/project
```

| Option | |
|---|---|
| `--ctx N`, `--chunk N` | longest context; prompt tokens per pass (default 0 chooses up to 2048 based on free VRAM) |
| `--host-experts 0\|1`, `--host-tokens N` | by default the CPU computes experts that are not in VRAM and that at most N tokens need |
| `--host-share PERCENT` | share of a prompt's experts for the CPU: 100 plans equal times for CPU and GPU (default on Maxwell), 0 turns it off (default elsewhere) |
| `--host-head 0\|1`, `--half-window 0\|1` | save about 0.9 GB and 0.25 GB of VRAM (these two are on by default below 6 GB) |
| `--pin-experts` | faster copies to the card, for 15 GB of page-locked RAM |
| `--kv-cache DIR`, `--kv-cache-gb N` | keep prompts that were read on disk. The files hold what you sent |
| `--no-draft` | do not guess tokens from the text so far |

`POST /v1/prefill` takes the body of a chat request, plus `partial_user` for a message that is still being typed, and reads it ahead.

## Agent

By default, `harness.term` runs commands inside the `srt` sandbox (`@anthropic-ai/sandbox-runtime`): no internet access, writes limited to the
workspace and temp dir, sensitive credential paths denied, and a read-only `.git` directory (`git status` and `git diff` work; `git commit`,
`git push`, and other `.git` writes are blocked). Edits and sandboxed commands run without approval prompts; pass `--ask` to keep prompts or
`--no-sandbox` to run directly on the host (where edits and commands ask first: `y`, `n`, `a`, `p`, or say what to do instead).

Run `./setup.sh` (safe to re-run) to install `srt` and its Linux prerequisites (`bubblewrap`, `socat`, `ripgrep`); pass a model folder to also
build/update the laptop engines, or re-run with no arguments later to rebuild using the saved model folder.
`@path` or `@path:10-60` attaches a file or an image. `Enter` sends, `Shift+Enter` (or `Alt+Enter`, or trailing `\`) inserts a newline,
`Esc` (or `Ctrl-C`) interrupts, `/continue` resumes an interrupted or cut-off answer seamlessly from where it stopped, and
`/history` / `/resume` (or `--history` / `--resume` / `--resume-id N|ID`) manage saved chats. `/help` lists all commands and `--help` the options.

## Tests

```bash
./inkling --self-test
python3 -m unittest tests.test_term
```

`tests/test_server.py`, `tests/gpu_synthetic.cpp` and `tests/cache_test.cpp` check the server, the GPU code and the prompt cache without the real weights.
