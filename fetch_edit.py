"""Download only the combined attention overlay and verify its pinned identity."""
import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "BlackwellBoy/Qwen4-35B-A3B-Swift-Getaway"
REVISION = "fd9f252c0fe13d21e770dceb9958f60cc2ff02f2"
NAME = "swiftsb-attn.safetensors"
SHA256 = "ed1c8d57d4cc9230b189694843006c375f92e899f9b09e80b3a60d2e5cafecd7"


def fetch(folder):
    folder = folder.expanduser().resolve()
    target = folder / NAME
    if target.is_symlink():
        raise ValueError("Choose a directory without a symlink at the target path")
    if not target.exists():
        hf_hub_download(REPO, NAME, revision=REVISION, local_dir=folder)
    digest = hashlib.sha256()
    with target.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("Edit digest mismatch. Preserve this file and retry in a fresh directory.")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(fetch(parser.parse_args().folder))
