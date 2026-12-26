# Setup for a laptop with an RTX A1000 (4 GB)

For x86-64 Ubuntu, also in a virtual machine. The server listens on 127.0.0.1 only, and after setup nothing goes over the network.

`../setup.sh /path/to/Inkling-2-Mini` installs the terminal agent's `srt` sandbox and builds two engines: the one of this repository and
[Strata](https://github.com/Niko1221/Strata) with `strata.patch`, which makes it fit in 4 GB (`--no-strata` leaves it out). Re-running `../setup.sh`
without arguments updates the sandbox and rebuilds using the model folder saved in `engine.json`. `bench.sh` measures both and `launch.sh` starts the
faster one, or the one given with `--engine own` or
`--engine strata`. Read-ahead while typing and the prompt cache on disk need this repository's engine.

Settings, compiler, logs and the prompt cache are in `~/.local/share/inkling`. `bench.sh` can take more than an hour, `bench.sh --no-sweep` takes some
minutes. Its result, `bench-summary.txt`, holds hardware facts and speeds, no prompts or answers. The prompt cache (`kv-cache`, at most 10 GB) and the
agent's sessions (`~/.inkling-term/sessions`) hold your code; only your user can read them. To keep none, remove `--kv-cache DIR` from `engine.json` and
start the agent with `--no-log`.

## Virtual machine

- Memory: 24 to 26 GiB. `virsh setmaxmem NAME 25G --config; virsh setmem NAME 25G --config`
- CPU mode `host-passthrough`, otherwise AVX2, FMA and F16C are missing.
- Pin the virtual CPUs to the fast cores: with slow cores in between, the fast ones wait. `lscpu -e=CPU,CORE,MAXMHZ` on the host shows which they are.
- Two RAM sticks give twice the bandwidth of one, and writing speed depends on it. `ram_read_gb_s` in `bench-summary.txt` well below 40 suggests one.
- `pcie_ram_to_card_gb_s` limits how fast long prompts are read. About 12 is PCIe 4 x8.

## Problems

| | |
|---|---|
| Killed while loading | more RAM for the VM, or close programs |
| CUDA out of memory | another program uses the card (`nvidia-smi`), or a smaller `--chunk` in `engine.json` |
| `nvidia-smi` fails | install the driver first |

Remove everything with `rm -rf ~/.local/share/inkling ~/.inkling-term`.

`strata.patch` changes files of Strata, which is under the MIT license in `LICENSE-strata.txt`.
