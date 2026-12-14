"""CPU-only integration tests using throwaway weights and no Docker daemon."""

import json, os, subprocess as sp, sys, tempfile
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import torch
from safetensors.torch import save_file, load_file

repo = Path(__file__).resolve().parents[1]
import shutil

sys.path.insert(0, str(repo))
from verify_bundle import check, digest


def pack(root, groups):
    root.mkdir(parents=True, exist_ok=True)
    idx = {}
    for fn, keys in groups.items():
        save_file(
            {k: torch.full((2, 2), v, dtype=torch.bfloat16) for k, v in keys.items()},
            str(root / fn),
        )
        idx.update({k: fn for k in keys})
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=idx)))
    (root / "config.json").write_text("{}")


def test(root):
    for name in (
        "swiftsb_extract.py",
        "build_sb_bundle.py",
        "serve.sh",
        "swift.sh",
        "verify_bundle.py",
    ):
        shutil.copy2(repo / name, root / name)
    sp.run(["bash", "-n", "swift.sh"], cwd=root, check=True)
    sp.run(["bash", "-n", "serve.sh"], cwd=root, check=True)

    def run(*args):
        return sp.run(
            [sys.executable, *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=55,
        )

    def record(name, condition):
        print(
            name,
            "PASS" if condition else "FAIL",
            flush=True,
        )
        if not condition:
            raise AssertionError(name)

    stock = root / "stock"
    dense = stock / "base_dense_bf16"
    nv = stock / "nvfp4_prefill"
    edit = root / "edit"
    edit.mkdir()
    manifest = stock / "SPELLBREAKER_EDIT.json"
    original = '{"original": true}'
    pack(dense, {"x.safetensors": {"a": 1, "b": 2}})
    pack(nv, {"x.safetensors": {"a": 1, "b": 2}})
    manifest.write_text(original)
    pack(root / "swift", {"x.safetensors": {"a": 3, "b": 2}})
    pack(root / "overlay", {"x.safetensors": {"a": 4, "b": 5}})
    (root / "empty").mkdir()
    args = ["swiftsb_extract.py", dense, "swift"]
    r = run(*args, "overlay", "clean/out.safetensors", "clean/out.json")
    record("absent output folder", r.returncode == 0)
    r = run(*args, "empty", "wrong.safetensors", "wrong.json")
    record(
        "reject empty overlay",
        r.returncode != 0 and not (root / "wrong.safetensors").exists(),
    )
    r = run(*args, "overlay", "edit/a.safetensors", "edit/a.json")
    assert r.returncode == 0, r.stderr
    build = ["build_sb_bundle.py", "--stock", "stock", "--edit", "edit", "--out"]
    r = run(*build, "new")
    assert r.returncode == 0, r.stderr
    record("source manifest unchanged", manifest.read_text() == original)
    for d in [dense, nv]:
        new = load_file(root / "new" / d.name / "x.safetensors")
        src = load_file(d / "x.safetensors")
        record(
            d.name + " edited, source intact",
            all((new[k] == v).all() for k, v in [("a", 4), ("b", 5)])
            and (src["a"] == 1).all(),
        )
    r = run(*build, "new")
    record("reject nonempty output", r.returncode != 0)
    pack(dense, {"x.safetensors": {"a": 1}, "y.safetensors": {"b": 2}})
    r = run(*args, "overlay", "split.safetensors", "split.json")
    record(
        "different shard layout",
        r.returncode == 0 and len(load_file(root / "split.safetensors")) == 2,
    )
    record("reject recursive output", run(*build, "stock/nested").returncode != 0)
    pack(root / "swift", {"x.safetensors": {"a": 3}})
    record(
        "reject missing tensor",
        run(*args, "overlay", "incomplete.safetensors", "incomplete.json").returncode
        != 0,
    )

    cli(root)


def cli(root):
    # Pin a generated fixture in the temporary verifier only.
    stock = root / "fresh"
    keys = {"layer." + str(i): 1 for i in range(130)}
    for sub in ("base_dense_bf16", "nvfp4_prefill"):
        pack(stock / sub, {"model.safetensors": keys})
    reference = root / "fake.safetensors"
    save_file(
        {k: torch.full((2, 2), 3, dtype=torch.bfloat16) for k in keys}, str(reference)
    )
    v = root / "verify_bundle.py"
    from verify_bundle import PIN

    v.write_text(v.read_text().replace(PIN, digest(reference)))
    fake = root / "docker"
    fake.write_text("#!/bin/sh\necho called >> docker-called\nexit 92\n")
    fake.chmod(0o700)
    env = dict(
        os.environ,
        PATH=str(root) + ":" + os.environ["PATH"],
        EDIT_FILE=str(reference),
        STOCK_DIR=str(stock),
        MODEL_DIR=str(root / "bundle"),
        PREFILL="nvfp4",
        NAME="test_fixture",
        PORT="56789",
        IMAGE="sha256:" + "1" * 64,
        REPLACE="0",
        HOST="127.0.0.1",
        NVFP4_DIR="",
    )

    def invoke(action, should_pass=True, **options):
        r = sp.run(
            ["bash", "swift.sh", action],
            cwd=root,
            env=dict(env, **options),
            text=True,
            capture_output=True,
            timeout=60,
        )
        if (r.returncode == 0) != should_pass:
            raise AssertionError((action, r.stderr, r.stdout))
        if (root / "docker-called").exists():
            raise AssertionError("Unexpected Docker call")

    invoke("build")
    invoke("verify")
    invoke("build", PREFILL="dense", MODEL_DIR=str(root / "dense"))
    assert not (root / "dense" / "nvfp4_prefill").exists()
    invoke("serve", False, NVFP4_DIR=str(stock / "nvfp4_prefill"))
    invoke("serve", False, REPLACE="1")
    invoke("serve", False, IMAGE="aldrise:latest")
    invoke("verify", False, EDIT_FILE=str(root / "edit" / "a.safetensors"))
    idx = root / "bundle" / "nvfp4_prefill" / "model.safetensors.index.json"
    idx.write_text('{"weight_map":{}}')
    invoke("verify", False)
    print(
        "PASS verified launcher, dense and NVFP4 builds, mismatch and isolation guards"
    )


with tempfile.TemporaryDirectory() as t:
    test(Path(t))

with tempfile.TemporaryDirectory() as t:
    root = Path(t)
    dense = root / "base_dense_bf16"
    nv = root / "nvfp4_prefill"

    def save(f, v):
        save_file(dict(x=torch.full((2, 2), v, dtype=torch.bfloat16)), str(f))

    edit = root / "edit.safetensors"
    save(edit, 5)
    (root / "SPELLBREAKER_EDIT.json").write_text(json.dumps(dict(edited_tensors=["x"])))
    for pack in [dense, nv]:
        pack.mkdir()
        (pack / "config.json").write_text("{}")
        save(pack / "test.safetensors", 5)

    def verify():
        check(edit, root, nv, digest(edit), 1)

    verify()

    def fail(fn, reason):
        try:
            fn()
        except ValueError as e:
            assert reason in str(e)
            print("Rejected", reason)
            return
        raise AssertionError(reason)

    fail(lambda: check(edit, root, nv, "0" * 64, 1), "SHA256 mismatch")
    save(nv / "test.safetensors", 1)
    fail(verify, "Tensor mismatch")
    save(nv / "test.safetensors", 5)
    save(nv / "dupe.safetensors", 5)
    fail(verify, "Duplicate")
    fail(lambda: check(edit, root, dense, digest(edit), 1), "separate prefill")
