#!/usr/bin/env python3
"""Build an ALDRISE weight bundle with the Spellbreaker attention edit swapped in.

The combined Swift + Spellbreaker release uses 130 edited BF16 tensors.
The optional NVFP4 prefill pack must receive the same edits. Files without
edits may be hard-linked to the source and must remain read-only.

--edit is a folder of *.safetensors holding only the edited tensors, named as in Qwen4-35B-A3B.
Every edited tensor must already exist in base_dense_bf16 with the same shape; dtype is cast to
the target dtype only if --allow-cast is given. The stock bundle is never modified.
"""

import argparse, json, os, shutil, sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def load_edit(edit_dir: Path):
    tensors = {}
    for f in (
        [edit_dir] if edit_dir.is_file() else sorted(edit_dir.glob("*.safetensors"))
    ):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                if k in tensors:
                    sys.exit(f"duplicate edited tensor {k} in {f}")
                tensors[k] = h.get_tensor(k)
    if not tensors:
        sys.exit(f"no tensors found in {edit_dir}")
    return tensors


def link_tree(src: Path, dst: Path, skips):
    for root, dirs, files in os.walk(src):
        r = Path(root)
        if any(r == s or s in r.parents for s in skips):
            continue
        (dst / r.relative_to(src)).mkdir(parents=True, exist_ok=True)
        for name in files:
            if r == src and skips and name == "SPELLBREAKER_EDIT.json":
                continue  # output gets its own manifest, never a hard link to stock
            s, d = r / name, dst / r.relative_to(src) / name
            if not d.exists():
                try:
                    os.link(s, d)
                except OSError:
                    shutil.copy2(s, d)


def swap_pack(src_dense: Path, dst_dense: Path, edit, allow_cast):
    dst_dense.mkdir(parents=True, exist_ok=True)
    remaining = set(edit)
    changed = []
    for f in sorted(src_dense.iterdir()):
        d = dst_dense / f.name
        if f.is_dir():
            link_tree(f, d, [])  # e.g. tokenizer-compat/
            continue
        if f.suffix != ".safetensors":
            shutil.copy2(f, d)
            continue
        with safe_open(str(f), "pt") as h:
            keys = list(h.keys())
            hits = [k for k in keys if k in edit]
            if not hits:
                try:
                    os.link(f, d)
                except OSError:
                    shutil.copy2(f, d)
                continue
            meta = h.metadata() or {}
            out = {}
            for k in keys:
                t = h.get_tensor(k)
                if k in edit:
                    if k not in remaining:
                        sys.exit(f"duplicate destination tensor {k}")
                    e = edit[k]
                    if tuple(e.shape) != tuple(t.shape):
                        sys.exit(
                            f"shape mismatch {k}: edit {tuple(e.shape)} vs bundle {tuple(t.shape)}"
                        )
                    if e.dtype != t.dtype:
                        if not allow_cast:
                            sys.exit(
                                f"dtype mismatch {k}: edit {e.dtype} vs bundle {t.dtype} (use --allow-cast)"
                            )
                        e = e.to(t.dtype)
                    t = e.contiguous()
                    remaining.discard(k)
                out[k] = t
        save_file(out, str(d), metadata=meta)
        changed.append((f.name, len(hits)))
    if remaining:
        sys.exit(
            f"{src_dense.name}: {len(remaining)} edited tensors not found, e.g. {sorted(remaining)[:3]}"
        )
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", required=True, type=Path)
    ap.add_argument("--edit", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--allow-cast", action="store_true")
    ap.add_argument(
        "--dense-only",
        action="store_true",
        help="omit nvfp4_prefill/ from the output entirely",
    )
    a = ap.parse_args()

    src_dense = a.stock / "base_dense_bf16"
    if not src_dense.is_dir():
        sys.exit(f"{src_dense} not found: is --stock an ALDRISE bundle?")
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} exists and is not empty")

    if (
        a.stock.resolve() in a.out.resolve().parents
        or a.stock.resolve() == a.out.resolve()
    ):
        sys.exit("output must be outside the stock bundle")
    edit = load_edit(a.edit)
    print(f"edited tensors: {len(edit)}")

    packs = ["base_dense_bf16"] + (
        ["nvfp4_prefill"]
        if (a.stock / "nvfp4_prefill" / "config.json").is_file() and not a.dense_only
        else []
    )
    a.out.mkdir(parents=True, exist_ok=True)
    link_tree(a.stock, a.out, [src_dense, a.stock / "nvfp4_prefill"])
    changed = []
    for pack in packs:
        changed += [
            (f"{pack}/{n}", c)
            for n, c in swap_pack(a.stock / pack, a.out / pack, edit, a.allow_cast)
        ]

    manifest = {
        "stock_bundle": a.stock.name,
        "edit_source": a.edit.name,
        "edited_tensors": sorted(edit),
        "changed_shards": changed,
    }
    with (a.out / "SPELLBREAKER_EDIT.json").open("x", encoding="utf-8") as dst:
        json.dump(manifest, dst, indent=1)
    for name, n in changed:
        print(f"  {name}: {n} tensors replaced")
    print(f"done: {a.out}")


if __name__ == "__main__":
    main()
