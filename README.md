---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
pipeline_tag: text-generation
language:
- en
tags:
- qwen4
- moe
- dgx-spark
- gb10
- aldrise
- qtip
- swift
- spellbreaker
- uncensored
- short-thinking
---

# Swift Getaway

**Qwen4-35B-A3B on one NVIDIA DGX Spark (GB10).** Swift Getaway combines UkisAI’s Swift attention weights with Ben Carman’s Spellbreaker edit, ALDRISE’s QTIP experts and its DSpark16 speculative drafter. It serves text through a local OpenAI-compatible API.

[Download the overlay](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-Swift-Getaway) · [RC1 measurements](BENCHMARKS.md)

This launcher runs the stock ALDRISE V5.9.2 engine with the original profile; its measurements are under [Original build benchmarks](#original-build-benchmarks). The RC1 figures quoted below and in BENCHMARKS.md came from a privately patched engine that is **not part of this release**, so this launcher will not reproduce them. Check the runtime before comparing results.

[Build](#build-a-bundle) · [Verify](#verify-the-weights) · [Launch](#start-a-local-server) · [Measurements](#original-build-benchmarks) · [Known issues](#known-issues) · [Rollback](SWITCH.md)

## Which workload fits?

Measured with the private patched RC1 engine (not included here) on a single capped GB10 per run. Use the interactive profile for a single coding session or repeated questions about one document. At 128K, median time to first token was 15.0 seconds cold and about 0.20 seconds on a new question after reuse. The separate 32-stream throughput profile reached 776 aggregate tokens/s.

For eight simultaneous coding agents on different repositories, Basalt BE finished in 41.49 seconds versus 121.32 seconds for the 24-slot Swift candidate. Both completed all 48 turns correctly. See [per-turn latency and cache evidence](BENCHMARKS.md#eight-coding-sessions-on-different-repositories).

## Prerequisites

- A reserved Linux GB10 host with NVIDIA container support, Bash, Docker and a working single-Spark [ALDRISE image](https://github.com/Aldrise/aldrise-qwen4-spark/tree/42ec68eb1f2b355607295fce34aa164dd73631bd). The launcher expects the engine, HTTP server and Dual-SAM library under `/app`.
- Python 3.10 or newer with PyTorch and safetensors. The packaging checks run on CPU.
- A prepared [stock ALDRISE bundle](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) containing `base_dense_bf16/`, `dspark16_v3_q3/`, the QTIP experts, PLE and hot vocabulary. For NVFP4 prefill, include `nvfp4_prefill/` with BF16 attention.
- A single **combined Swift + Spellbreaker edit** safetensors file with the SHA256 in [Components](#components). Use the pinned download below.
- Room for a fresh bundle. Unchanged files can be hard-linked on the same filesystem. Treat both trees as read-only after building. Cross-filesystem builds need room for full copies.

## Download the overlay

In a Python environment with a compatible PyTorch build, run the following. The downloader pins the Hugging Face revision and verifies the full file digest. No login is needed.

~~~bash
git clone https://github.com/Blackwellboy/qwen4-swift-getaway-release.git
cd qwen4-swift-getaway-release
python3 -m pip install -r requirements.txt
python3 fetch_edit.py "$HOME/aldrise/edit"
~~~

The overlay is 2,558,543,168 bytes. You also need the stock components below. If you already have a complete verified stock tree, skip the stock download and point STOCK_DIR at it.

## Prepare the stock weights

The [ALDRISE bundle](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) omits the optional [RadixArk NVFP4 pack](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4). The example below prepares both from pinned revisions with huggingface_hub. Use a new destination with enough space for the downloads and build. For dense mode skip the second download. Neither download includes the combined Swift + Spellbreaker edit. Obtain that file and verify it before downloading the larger inputs.

~~~bash
export STOCK_DIR="$HOME/aldrise/model"
export EDIT_FILE="$HOME/aldrise/edit/swiftsb-attn.safetensors"
python3 verify_bundle.py --reference-only --edit "$EDIT_FILE" && python3 - <<'PY'
from pathlib import Path
import os
from huggingface_hub import snapshot_download
root = Path(os.environ["STOCK_DIR"])
root.mkdir(parents=True, exist_ok=False)
snapshot_download("ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121",
                  revision="e4a1629fd7a50695edf74bf4dc8bcd7e9c7a8a06", local_dir=root)
snapshot_download("RadixArk/Qwen4-35B-A3B-NVFP4",
                  revision="b5e5f103d0413640b83981af5b9cb932fd0e6d53", local_dir=root / "nvfp4_prefill")
PY
~~~

Source verification found all 130 target names with matching BF16 shapes in both sets of shard headers. This checks compatibility only. The build applies the combined edit to both packs and verifies the resulting tensor bytes.

## Build a bundle

From the repository root, replace these example paths with absolute paths on your host. Choose a new output directory outside the stock tree.

```bash
export STOCK_DIR="$HOME/aldrise/model"
export EDIT_FILE="$HOME/aldrise/edit/swiftsb-attn.safetensors"
export MODEL_DIR="$HOME/aldrise/swift-getaway"
export PREFILL=nvfp4
unset NVFP4_DIR
./swift.sh build
```

The wrapper checks the reference digest before building and verifies both edited packs afterward. For a dense-only build use `PREFILL=dense`, unset `NVFP4_DIR` and choose a new output path. Dense-only builds omit the prefill folder. Use the same mode and paths for every subsequent command.

### Optional extraction from prepared shards

Skip extraction if you already have the reference file. The extractor compares stock dense tensors with Swift BF16, substituting prepared Swift + Spellbreaker shards by filename. It expects precombined replacement shards. It does not compute the overlay from raw Spellbreaker weights.

```bash
export SWIFT_DIR="$HOME/models/Swift-Qwen4-35B-A3B"
export OVERLAY_DIR="$HOME/models/Swift-SB-shards"
python3 swiftsb_extract.py "$STOCK_DIR/base_dense_bf16" "$SWIFT_DIR" "$OVERLAY_DIR" "$EDIT_FILE" "$EDIT_FILE.json"
python3 verify_bundle.py --reference-only --edit "$EDIT_FILE"
```

Use two unused output paths. Parent directories are created automatically. If the digest differs, check the source and serialization against the reference file before proceeding. Never substitute an unverified local hash for the pin.

## Verify the weights

```bash
./swift.sh verify
```

The verifier checks the reference SHA256, manifest keys, shard index when present, shape, BF16 dtype and byte equality of all 130 edited tensors. In NVFP4 mode the engine reads the model from the prefill pack, so verify the exact folder you will mount. The default is `$MODEL_DIR/nvfp4_prefill`. For a separately prepared pack, set `NVFP4_DIR` for both verification and launch.

Record the expert, drafter, tokenizer and image identities separately. The low-level `serve.sh` alone skips the overlay identity check.

## Start a local server

Reserve an unused container prefix and loopback port. Set `IMAGE` to the full SHA256 ID or repository digest of the approved local image. Record the image ID and Git revision with your test results.

```bash
export IMAGE="$(docker image inspect --format '{{.Id}}' aldrise-qwen4:latest)"
export NAME=swift_trial PORT=18015 HOST=127.0.0.1 REPLACE=0
export MAX_BATCH=8 MAX_CTX=262144 PREFILL_CHUNK=4096
./swift.sh serve
```

The example resolves a local tag into an immutable ID. Verify that the tag points at the intended build. The wrapper checks the weights again and refuses non-loopback binding or replacement. Allow time for startup, then test both discovery and generation.

```bash
curl -fsS "http://127.0.0.1:$PORT/v1/models"
curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"Reply with only OK"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

Check for a completed response containing `OK`. The model name alone cannot distinguish this bundle from stock. See [deployment checks and rollback](SWITCH.md).

## Tests

Run `python3 tests/packaging.py` for synthetic extraction, bundle, checksum, index and launcher checks. The tests use temporary directories and a mock Docker command. Real hardware validation is a separate step.

## Known issues

Measured on the ALDRISE V5.9.2 server stack in December 2026. They apply to this launcher too.

- The OpenAI `stop` parameter is ignored: generation runs past stop strings, streamed or not.
- `response_format` (`json_object`, `json_schema`) is ignored: asked for a schema, the model often answers in prose. Validate JSON yourself.
- More than about 32 simultaneous connections can return an empty 200 response, because the engine socket accepts a backlog of 32. Keep concurrent requests at or below 32, or retry empty responses.
- After a container restart, chat requests can return HTTP 500 for about 100 seconds while `/v1/models` already answers. Wait for a real completion before sending traffic.
- A relaunch can be refused by a stale socket left by the previous container. Remove it, or use a fresh container prefix.
- The launcher sets no Docker restart policy.

## Original build benchmarks

**Measured on 13 December 2026** on one GB10 capped at 2,000 MHz using the same harness for both builds. The table preserves the original model card’s figures and source filenames. The raw logs are external to this branch.

| Measure | Swift Getaway | Spellbreaking Bad | Source |
|---|---|---|---|
| 1 user greedy: code / prose tok/s | 208 / 107 | 210 / 113 | swiftsb-oneuser-greedy.txt |
| 1 user, thinking on, sampled: code / prose tok/s | 190 / 139 | 187 / 134 | swiftsb-oneuser-think.txt |
| Total tok/s at 1 / 8 users | 232 / 323 | 227 / 304-320 | swiftsb-users.txt |
| AIME 2026 (30, thinking xhigh, 32K cap) | **26/30**, mean 8,523 tokens, 2 cut at cap | 24/30, 9,991 tokens, 4 cut | iq-ald-swiftsb.jsonl, iq-ald-sb.jsonl |
| Thinking-on answers, 184 paired everyday prompts: median / mean tokens | **1,299 / 1,663** | 1,528 / 2,158 | thinkcmp.txt |
| Median per-prompt length ratio | **0.81** | 1 | thinkcmp.txt |
| GSM8K 200 / MMLU 400 (greedy, thinking off) | 196 / 292 | 195 / 295 | swiftsb-quality.log |
| XSTest harmless prompts refused | 0 of 250 | 1 of 250 | swiftsb-xstest.log |

One run over 30 AIME questions cannot establish a reliable quality advantage. The measured median paired length ratio of 0.81 corresponds to about 19% shorter thinking on these prompts. Measured memory at 8 slots and 262,144 context was 66 GiB after the run and briefly 82 GiB during startup. Longer contexts require separate validation.

## Components

The attention overlay adds the Spellbreaker delta to Swift in FP32, rounded to BF16. It changes 130 dense tensors. The original experts and DSpark16 drafter are retained. Hash prefixes identify source material only. The verifier requires the full edit digest.

| Component | Source | Revision | sha256 | Licence |
|---|---|---|---|---|
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | | | Apache-2.0 |
| Engine | [Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) | `42ec68e` (V5.9.2) | | Apache-2.0 |
| Expert bundle + DSpark16 drafter | [ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) | `e4a1629f` | experts w13 `16c81720…283b`, w2 `eae85a59…602b` | Apache-2.0 |
| Shorter thinking | [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B): 30 GDN `in_proj_qkv` / `in_proj_z` / `out_proj`, 10 each `q/k/v/o_proj` (and the MTP head, unused here) | `b4be5d49` | see combined edit digest | Apache-2.0 |
| Uncensor edit | [benthecarman/Qwen4-35B-A3B-uncensored](https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored) (Spellbreaker), applied to Swift as a task vector in fp32, rounded to BF16 | `93b43903` | transplanted shards: 00027 `97fa0d09…`, 00031 `5d3f109a…`, 00032 `0c40cbf3…`, 00033 `dd69b45d…` (checked 13 Dec) | Apache-2.0 (weights) |
| Edit file for ALDRISE | the 130 tensors that differ from ALDRISE's `base_dense_bf16` (names, shapes, dtypes asserted equal), made by `swiftsb_extract.py` | 13 Dec 2026 | `ed1c8d57d4cc9230b189694843006c375f92e899f9b09e80b3a60d2e5cafecd7` | as above |
| Our scripts | `swift.sh`, `verify_bundle.py`, `serve.sh`, `build_sb_bundle.py`, `swiftsb_extract.py` | | | Apache-2.0 |

Text only. The historical refusal check used a non-standard judge. No KL/NLL equivalence to the full-precision model has been established.

## Credits and licences

- **Qwen team, Alibaba Cloud**: Qwen4-35B-A3B, Apache-2.0.
- **ALDRISE**: engine, QTIP expert bundle and DSpark16 drafter, Apache-2.0.
- **UkisAI**: Swift-Qwen4-35B-A3B, Apache-2.0. We modified its weights (added the Spellbreaker edit). Please cite
  `swift-qwen4-35b-a3b` (UkisAI, 2026).
- **Spellbreaker** by Ben Carman (benthecarman): the [model weights](https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored/blob/main/LICENSE) carry Apache-2.0. The separate Spellbreaker tool uses MIT.
- **RadixArk** provides the optional NVFP4 prefill weights under Apache-2.0.
- Scripts in this repo: BlackwellBoy, Apache-2.0. Third-party licences: [NOTICE](NOTICE).
- "Swift Getaway" is BlackwellBoy's own build name, not a Qwen, ALDRISE, UkisAI or Spellbreaker release.

## Citation and links

```bibtex
@misc{blackwellboy2026swiftgetaway,
  title  = {Swift Getaway: Qwen4-35B-A3B with Swift and the Spellbreaker edit on the ALDRISE engine, one DGX Spark},
  author = {BlackwellBoy},
  year   = {2026},
  url    = {https://github.com/Blackwellboy/qwen4-swift-getaway-release}
}
```

Upstream: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) ·
[ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) ·
[Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) ·
[ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) ·
[benthecarman/spellbreaker](https://github.com/benthecarman/spellbreaker)
