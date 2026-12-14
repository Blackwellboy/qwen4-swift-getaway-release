"""Build the ALDRISE edit file for Swift + Spellbreaker: every tensor of ALDRISE's base_dense_bf16 whose value in the
Swift+SB checkpoint differs from the stock ALDRISE bundle.
usage: swiftsb_extract.py ALDRISE_STOCK_DENSE SWIFT_BF16_DIR SWIFT_SB_SHARDS_DIR OUT.safetensors OUT.json
Swift+SB = Swift BF16 with the shards in SWIFT_SB_SHARDS_DIR replacing the same-named Swift shards."""

import json, os, re, sys, time, collections, torch
from safetensors import safe_open
from safetensors.torch import save_file

if len(sys.argv) != 6:
    sys.exit(__doc__)
D, W, SB, OUT, OJ = sys.argv[1:]
if os.path.realpath(OUT) == os.path.realpath(OJ) or any(
    os.path.lexists(p) for p in (OUT, OJ)
):
    sys.exit("choose two distinct, unused output files")


def opened(p):
    for i in range(8):
        try:
            return safe_open(p, "pt")
        except OSError as e:
            print("retry", p, e, flush=True)
            time.sleep(15)
    raise SystemExit("read failed " + p)


di = json.load(open(os.path.join(D, "model.safetensors.index.json")))["weight_map"]
wi = json.load(open(os.path.join(W, "model.safetensors.index.json")))["weight_map"]
sbfiles = set(f for f in os.listdir(SB) if f.endswith(".safetensors"))
if not sbfiles or not sbfiles.issubset(set(wi.values())):
    sys.exit("missing or unrecognized Swift + Spellbreaker shards")
src = lambda n: os.path.join(SB if wi[n] in sbfiles else W, wi[n])
missing = [n for n in di if n not in wi]
print("dense tensors", len(di), "not in Swift", len(missing), missing[:5])
if missing:
    sys.exit("stock dense tensor(s) missing from Swift index")
for dst in (OUT, OJ):
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
byfile = collections.defaultdict(list)
for n in di:
    if n in wi:
        byfile[src(n), di[n]].append(n)
edit, rows = {}, []
for (f, dense_file), ns in sorted(byfile.items()):
    with opened(f) as s, opened(os.path.join(D, dense_file)) as d:
        for n in ns:
            y, x = s.get_tensor(n), d.get_tensor(n)
            if y.shape != x.shape or y.dtype != x.dtype:
                sys.exit(f"shape or dtype mismatch for {n}")
            if not torch.equal(x, y):
                edit[n] = y.contiguous()
                rows.append(
                    {
                        "name": n,
                        "from": os.path.basename(os.path.dirname(f))
                        + "/"
                        + os.path.basename(f),
                        "rel": float((y.float() - x.float()).norm() / x.float().norm()),
                    }
                )
    print(os.path.basename(f), len(ns), "edit so far", len(edit), flush=True)
if not edit or not any(row["from"].split("/")[-1] in sbfiles for row in rows):
    sys.exit("no edited tensors from overlay shards")
save_file(
    edit,
    OUT,
    metadata={
        "source": "Swift-Qwen4-35B-A3B BF16 + Spellbreaker transplant (Swift-SB-shards)",
        "n": str(len(edit)),
    },
)
kind = lambda k: re.sub(r"\.\d+\.", ".N.", k)
json.dump(
    {
        "n": len(edit),
        "by_kind": dict(collections.Counter(kind(r["name"]) for r in rows)),
        "tensors": rows,
    },
    open(OJ, "w"),
    indent=1,
)
print(
    "wrote",
    len(edit),
    "tensors",
    dict(collections.Counter(kind(r["name"]) for r in rows)),
)
