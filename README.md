# inkling-2-mini-engine

A C++/CUDA inference engine for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and a coding agent for the terminal that
runs on it. Everything stays on your computer.

- `src/native`, `src/gpu`: the engine and its OpenAI-compatible server
- `harness/term`: the coding agent (Python standard library only)
- `laptop`: setup, benchmark and launcher for a laptop with a 4 GB RTX card

## Laptop with an RTX A1000 (Linux)

Needs about 18 GiB of free RAM, the NVIDIA driver 580 or newer, 8 GiB of disk and the model folder.

```bash
laptop/setup.sh /path/to/Inkling-2-Mini    # once
laptop/bench.sh                            # once: finds the fastest settings
laptop/launch.sh                           # the server
cd ~/project && /path/to/laptop/agent.sh   # in a second terminal
```

More in [laptop/README.md](laptop/README.md).

## Any Linux computer with an NVIDIA card

```bash
ARCH=sm_86 tools/build_linux.sh            # sm_52, sm_75, sm_89, ...; CUDA=0 for the CPU only
./inkling --serve --model /path/to/Inkling-2-Mini --kv-cache ~/.cache/inkling
python3 -m harness.term -C ~/project
```

| Option | |
|---|---|
| `--ctx N`, `--chunk N` | longest context; prompt tokens per pass |
| `--host-experts 0\|1`, `--host-tokens N` | the CPU computes experts that are not in VRAM and that at most N tokens need |
| `--host-head 0\|1`, `--half-window 0\|1` | save about 0.9 GB and 0.25 GB of VRAM (these three are on by default below 6 GB) |
| `--pin-experts` | faster copies to the card, for 15 GB of page-locked RAM |
| `--kv-cache DIR`, `--kv-cache-gb N` | keep prompts that were read on disk. The files hold what you sent |
| `--no-draft` | do not guess tokens from the text so far |

`POST /v1/prefill` takes the body of a chat request, plus `partial_user` for a message that is still being typed, and reads it ahead.

## Agent

Edits and commands are shown before they run: `y`, `n`, `a` (always), `p` (always for this beginning of a command), or say what to do instead.
`@path` or `@path:10-60` attaches a file or an image. `/help` lists the commands and `--help` the options.

## Tests

```bash
./inkling --self-test
python3 -m unittest tests.test_term
```

`tests/test_server.py`, `tests/gpu_synthetic.cpp` and `tests/cache_test.cpp` check the server, the GPU code and the prompt cache without the real weights.
