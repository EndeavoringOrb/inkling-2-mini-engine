"""Writes a small stand-in for the model: its real tensor list, but all tensors share 2 GB of random numbers. The engine runs on it as on the
real model and answers nonsense, always the same. Only for engines built with -DINKLING_TEST_MODEL.

    python tests/make_test_model.py model /tmp/test-model
"""
import json
import os
from pathlib import Path
import random
import struct
import sys
import zlib
from array import array

source, target = Path(sys.argv[1]), Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
with open(source / "model-00001-of-00001.safetensors", "rb") as f:
    header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
header.pop("__metadata__", None)
rng = random.Random(1)
SPARE = 1 << 20  # tensors of one kind start at different places


def kind(name, info):
    if info["dtype"] == "BF16":
        return "one" if "norm" in name or "clip" in name else "dense"
    if info["dtype"] == "F32":
        return "bias" if name.endswith("gate.bias") else "amax" if name.endswith("_amax") else "divisor" if name.endswith("denominator") else "float"
    if name.endswith("_scale"):
        return "power" if info["dtype"] == "U8" else "scale"
    return "nvfp4" if info["dtype"] == "U8" else "fp8"


def size(info):
    return info["data_offsets"][1] - info["data_offsets"][0]


largest = {}
for name, info in header.items():
    largest[kind(name, info)] = max(largest.get(kind(name, info), 0), size(info))


def mapped(n, f):  # random bytes, each changed by f
    return rng.randbytes(n).translate(bytes(f(b) for b in range(256)))


def numbers(which, n):
    if which == "dense":  # BF16, +-0.0078 to 0.0156
        data = bytearray(n)
        data[0::2] = rng.randbytes(n // 2)
        data[1::2] = mapped(n // 2, lambda b: 0x3C | (b & 0x80))
        return data
    if which == "one":
        return b"\x80\x3f" * (n // 2)
    if which == "bias":  # far apart, so that rounding does not change which experts are used
        return array("f", [4.0 * v for _ in range(n // 512) for v in rng.sample(range(128), 128)]).tobytes()
    if which in ("amax", "divisor"):
        return array("f", [0.01 if which == "amax" else 1.0]).tobytes() * (n // 4)
    if which == "float":
        return array("f", [rng.uniform(-0.05, 0.05) for _ in range(n // 4)]).tobytes()
    if which == "power":
        return mapped(n, lambda b: 120 + b % 2)
    if which == "scale":
        return mapped(n, lambda b: 0x34 + b % 8)
    return rng.randbytes(n) if which == "nvfp4" else mapped(n, lambda b: (b & 0x9F) | 0x20)


starts, at = {}, 0
for which, n in largest.items():
    starts[which] = at
    at += n + SPARE
for name, info in header.items():
    which, n = kind(name, info), size(info)
    shift = 0 if which in ("one", "amax", "divisor") else zlib.crc32(name.encode()) % (SPARE // 4608) * 4608
    if which == "bias":
        shift = zlib.crc32(name.encode()) % 1000 * 512
    info["data_offsets"] = [starts[which] + shift, starts[which] + shift + n]
text = json.dumps(header).encode()
text += b" " * (-len(text) % 8)
with open(target / "model-00001-of-00001.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(text)) + text)
    for which, n in largest.items():
        n += SPARE
        while n:
            step = min(n, 64 << 20)
            f.write(numbers(which, step))
            n -= step
for item in source.iterdir():
    if item.name[0] != "." and item.suffix != ".safetensors" and not (target / item.name).exists():
        os.symlink(item.resolve(), target / item.name)
print(f"{at / 1e9:.1f} GB in {target}")
