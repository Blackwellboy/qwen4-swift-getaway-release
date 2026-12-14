"""Read-only check of edited tensors against an independently pinned reference file."""

import argparse, hashlib, json, os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from safetensors import safe_open

PIN = "ed1c8d57d4cc9230b189694843006c375f92e899f9b09e80b3a60d2e5cafecd7"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def reference(edit, expected=PIN):
    if digest(edit) != expected:
        raise ValueError(
            "Reference edit SHA256 mismatch. Verify provenance and serialization before using."
        )


def check(edit, bundle, prefill, expected=PIN, count=130):
    reference(edit, expected)
    manifest = json.loads((bundle / "SPELLBREAKER_EDIT.json").read_text())
    with safe_open(str(edit), framework="pt", device="cpu") as source:
        names = set(source.keys())
        if len(names) != count or sorted(manifest["edited_tensors"]) != sorted(names):
            raise ValueError("Edit key count or manifest mismatch")
        packs = [bundle / "base_dense_bf16"]
        if prefill:
            if prefill.resolve() == packs[0].resolve():
                raise ValueError("Expected a separate prefill pack")
            packs.append(prefill)
        for pack in packs:
            if not (pack / "config.json").is_file():
                raise ValueError("Missing config for " + pack.name)
            index = pack / "model.safetensors.index.json"
            weight_map = (
                json.loads(index.read_text())["weight_map"] if index.exists() else None
            )
            seen = set()
            for file in sorted(pack.glob("*.safetensors")):
                with safe_open(str(file), framework="pt", device="cpu") as actual:
                    for k in set(actual.keys()) & names:
                        if weight_map is not None and weight_map.get(k) != file.name:
                            raise ValueError("Wrong shard in index for " + k)
                        if k in seen:
                            raise ValueError("Duplicate edit key " + k)
                        x = actual.get_tensor(k)
                        y = source.get_tensor(k)
                        if (
                            x.dtype != torch.bfloat16
                            or y.dtype != x.dtype
                            or x.shape != y.shape
                            or not torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                        ):
                            raise ValueError(
                                "Tensor mismatch in " + pack.name + " " + k
                            )
                        seen.add(k)
            if seen != names:
                raise ValueError("Missing edited tensors in " + pack.name)
            print(pack.name, len(seen), "edited tensors match byte-for-byte")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--edit", required=True, type=Path)
    p.add_argument("--bundle", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--nvfp4-dir", type=Path)
    g.add_argument("--dense-only", action="store_true")
    g.add_argument("--reference-only", action="store_true")
    a = p.parse_args()
    try:
        if a.reference_only:
            reference(a.edit)
        elif a.bundle is None:
            p.error("--bundle is required for pack verification")
        else:
            check(a.edit, a.bundle, a.nvfp4_dir)
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error))
