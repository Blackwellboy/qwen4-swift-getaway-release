#!/usr/bin/env python3
"""apply_edit.py MODEL_DIR EDIT_FILE [--verify]

Writes the 130 edited attention tensors into the downloaded NVFP4 checkpoint, in place, then reads every one back.
Only the bytes of those tensors change. An interrupted run can simply be started again.
--verify changes nothing. Standard library only."""
import argparse
import json
import os
import struct
import sys
from pathlib import Path

STEP = 4 << 20


def header(f):
    (n,) = struct.unpack("<Q", f.read(8))
    if not 0 < n <= 128 << 20:
        raise ValueError(f"{f.name}: not a safetensors file")
    h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, n + 8


def plan(model, edit, count):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    with edit.open("rb") as f:
        tensors, start = header(f)
    if len(tensors) != count:
        raise ValueError(f"{edit.name}: expected {count} tensors, found {len(tensors)}")
    files, seen = {}, set()
    for key, spec in tensors.items():
        names = {key, "model.language_model." + key.removeprefix("model."),
                 key.replace("model.language_model.", "model.")} & set(index)
        if len(names) != 1:
            raise ValueError(f"{key}: {len(names)} matches in the checkpoint")
        name = names.pop()
        if name in seen:
            raise ValueError(f"{name}: named twice")
        seen.add(name)
        files.setdefault(index[name], []).append((name, spec))
    jobs = []
    for shard, items in sorted(files.items()):
        path = model / shard
        if Path(shard).name != shard or path.is_symlink() or path.stat().st_nlink != 1:
            raise ValueError(f"{shard}: must be a plain file of its own, not a link into a shared cache")
        with path.open("rb") as f:
            have, base = header(f)
        for name, spec in items:
            t = have[name]
            a, b = spec["data_offsets"]
            c, d = t["data_offsets"]
            if t["shape"] != spec["shape"] or t["dtype"] != "BF16" or spec["dtype"] != "BF16" or b - a != d - c or b <= a:
                raise ValueError(f"{name}: shape or type differs")
            jobs.append((path, name, start + a, base + c, b - a))
    return jobs


def differs(src, dst, a, c, size):
    src.seek(a)
    dst.seek(c)
    while size:
        n = min(size, STEP)
        x, y = src.read(n), dst.read(n)
        if len(x) != n or len(y) != n:
            raise ValueError("file is cut short")
        if x != y:
            return True
        size -= n
    return False


def run(model, edit, verify=False, count=130):
    jobs = plan(model, edit, count)   # every name, shape and size is checked before the first byte is written
    changed = 0
    with edit.open("rb") as src:
        for path, name, a, c, size in jobs:
            with path.open("rb" if verify else "r+b") as dst:
                if not differs(src, dst, a, c, size):
                    continue
                if verify:
                    raise ValueError(f"{name}: the checkpoint does not hold the edit")
                src.seek(a)
                dst.seek(c)
                left = size
                while left:
                    n = min(left, STEP)
                    dst.write(src.read(n))
                    left -= n
                dst.flush()
                os.fsync(dst.fileno())
                if differs(src, dst, a, c, size):
                    raise ValueError(f"{name}: read back differently")
                changed += 1
    return len(jobs), changed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("edit", type=Path)
    p.add_argument("--verify", action="store_true")
    o = p.parse_args()
    try:
        n, changed = run(o.model, o.edit, o.verify)
    except (ValueError, KeyError, OSError) as e:
        sys.exit(f"apply_edit: {e}")
    print(f"{n} edited tensors in place" + ("" if o.verify else f", {changed} written now"))
