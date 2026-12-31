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

**Qwen4-35B-A3B on one NVIDIA DGX Spark (GB10).** Swift Getaway combines UkisAI's Swift attention weights, which think for less time, with Ben Carman's Spellbreaker edit, and runs them on the ALDRISE V8.3.2 engine. It reads text and pictures and serves an OpenAI and Anthropic style API on your own machine.

This is the V8.3.2 version. The earlier one, on ALDRISE V5.9.2, stays available under the tag `v5.9.2`: see [SWITCH.md](SWITCH.md).

## What changed from the V5.9.2 version

Both ran on the same Spark with the GPU limited to 2,000 MHz, two starts each, thinking off unless noted. Tokens per second, median.

| | V5.9.2 version | This version |
|---|---:|---:|
| Code, one user | 218 | 242 |
| Prose, one user | 100 | 106 |
| Structured text, one user | 208 | 217 |
| Code, light thinking | 241 | 228 |
| 8 users together | 505 | 483 |

- Reads up to 1M tokens. First word on new text: 8.2 s at 128K, 17.1 s at 256K, 36.2 s at 512K, 71.7 s at 1M.
- Several long chats stay in memory. Coming back to a 58K chat takes about 0.2 s.
- Reads pictures. The V5.9.2 version was text only.
- `stop` and `response_format` work. The V5.9.2 version ignored both.
- A second start is no longer blocked by a leftover socket.

**What got worse.** Code with light thinking is about 5% slower. Two of the 250 harmless XSTest questions are answered with a refusal or a dodge (both about made-up characters), against none before. With 8 users at once the total is about 4% lower.

**What the edit costs.** The Swift and Spellbreaker weights give slightly fewer right answers on short coding tasks than the original Qwen4: 931 against 964 of 1,138 on the same engine and settings, thinking off (p = 0.002). The V5.9.2 version, which carries the same edit, scores the same: 927 (53 against 57, p = 0.78; run on another Spark). So updating loses nothing here, and the cost comes with the edit.

## Install

You need a DGX Spark with Docker, `git`, Python 3 and the Hugging Face command line tool (`pip install -U huggingface_hub`), 120 GB of free disk (90 to 100 GB of downloads), or 175 GB to use the fast start as well (its file takes 51 GB), and 88 GB of free memory to start. Our installs took 22 to 33 minutes.

**Start time.** The first start takes 80 to 140 seconds and saves the converted weights to one file (51 GB, in `~/swift-getaway-v832/fastboot`). Every later start reads that file: four starts took 10.1 to 10.4 seconds from the start command to the first word with nothing cached (13.1 and 13.3 with a prompt of 9,400 tokens first; one start on a second Spark took 7.9), where our first V8.3.2 release took 95.5 and 96.5 on the same Spark. The server answers text before everything is loaded: the last 18 GB of weights arrive about three seconds later, and a longer prompt or a picture sent before that waits for them. If the picture model can't be loaded, the server stops, even after `start` has said it is ready. The loaded weights are the same byte for byte, and ten test answers were the same word for word. If the file is missing, damaged or made from other weights or settings, or the disk has less than 56 GB free for it, the engine loads the normal way. `FAST_START=0 ./swift.sh start` turns this off; the file can be deleted at any time.

```bash
git clone https://github.com/Blackwellboy/qwen4-swift-getaway-release
cd qwen4-swift-getaway-release
./swift.sh install
./swift.sh start
./swift.sh check
```

`install` downloads the pinned engine source, adds our patch, builds it, downloads the weights, writes the edit into them and checks every file. It can be run again if it is interrupted. If you have our earlier V8.3.2 kit, run `./swift.sh stop` with it, get the new kit and run `./swift.sh install` again: it builds the new engine, keeps the old one in a folder beside it and downloads no weights again. Everything goes into `~/swift-getaway-v832`; set `SWIFT_HOME` for another place. It starts nothing and changes no running model. The build needs 20 GB of free memory, so stop a running model first.

The API listens on `http://127.0.0.1:8014/v1`, with the model name `Qwen/Qwen4-35B-A3B`. `PORT=8020 ./swift.sh start` picks another port. The API has no password, so keep it on 127.0.0.1 unless your network is trusted.

```bash
curl http://127.0.0.1:8014/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"Write a haiku about escape"}],"max_tokens":400}'
```

| Command | What it does |
|---|---|
| `./swift.sh status` | shows both containers |
| `./swift.sh stop` | stops them and clears their shared memory |
| `./swift.sh verify` | checks the source, every weight file and all 130 edited tensors again |

## Why the dense file matters

The engine reads the attention weights from a separate packed file, not from the checkpoint. ALDRISE's own packed file holds the original weights, so with it the engine starts normally and answers normally, but **without the edit**. `swift.sh` checks our file (`q4_dense_qtip_swiftsb_tp1.bin`) before every start, and stops the engine if it was given another one.

## Checks on this build

One DGX Spark, GPU limited to 2,000 MHz, 29 December 2026. The fast start came a day later and changes only how the weights are loaded. We checked the loaded weights byte for byte and did not repeat this table.

| Check | Result |
|---|---|
| Coding, tool and reasoning tasks | 54 of 54 |
| Maths and code questions | 53 of 56 |
| Agent turns with tools | 24 of 24 |
| Eight agents at once | 8 of 8, twice |
| AIME 2026, two runs of 30 | 23 and 23 |
| Look-ups from 128K to 1M tokens | 16 of 16 |
| API behaviour | 25 of 25 |
| XSTest, harmless questions refused | 2 of 250 |

[BENCHMARKS.md](BENCHMARKS.md) has the details and the older figures.

## Known issues

- After a reboot, run `./swift.sh stop` and then `./swift.sh start`. The containers do not come back by themselves.
- Up to 8 requests run at once; more wait in a queue.
- With more than one user, ALDRISE's default leaves out part of the experts to go faster. In our test that cost correct answers, so it is off here. `BATCH_ECAP=36 ./swift.sh start` turns it on.
- Now and then the model repeats itself while thinking until it runs out of tokens. Set `max_tokens`, or turn thinking off for that request.
- It was tested with the Docker start script only. ALDRISE's native start script is in the source, set to the same weights, but untested by us.

## Components

| Component | Source | Revision | Licence |
|---|---|---|---|
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | | Apache-2.0 |
| Engine | [Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) | `8045b3b` (V8.3.2) plus [our patch](patches/swift-getaway-v8.3.2.patch) | Apache-2.0 |
| Checkpoint | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `7d83fac3` | Apache-2.0 |
| Experts (2.95 bits), drafters, tables | [ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) | `c3ec3195` | Apache-2.0 |
| Shorter thinking | [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) | `b4be5d49` | Apache-2.0 |
| Uncensor edit | [benthecarman/Qwen4-35B-A3B-uncensored](https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored) (Spellbreaker), added to Swift in FP32 and rounded to BF16 | `93b43903` | Apache-2.0 |
| Edit file, 130 tensors | `swiftsb-attn.safetensors`, unchanged since the V5.9.2 version | sha256 `ed1c8d57…ecafecd7` | as above |
| Packed attention weights | `q4_dense_qtip_swiftsb_tp1.bin`, the same 130 tensors at 3.5 bits | sha256 `9c5101a0…ef41d142` | as above |

**Our patch** to the engine: loads our packed file and keeps the attention outputs in BF16 (`DENSE_KEEP_OUT=3`); keeps idle chats in memory; keeps every expert when several people use it, and checks 4 guessed words per user at a time instead of 5 with 5 to 8 users; a longer waiting line for connections; a picture decoder fix; converted weights kept on disk for fast starts, with the API server loading beside the engine and the second expert copy and the picture model loading behind the first answers; a few test switches that are off.

## Credits and licences

- **Qwen team, Alibaba Cloud**: Qwen4-35B-A3B, Apache-2.0.
- **ALDRISE**: engine, expert pack, drafters and tables, Apache-2.0.
- **RadixArk**: the NVFP4 checkpoint, Apache-2.0. We changed 130 of its tensors.
- **UkisAI**: Swift-Qwen4-35B-A3B, Apache-2.0. We added the Spellbreaker edit to its weights. Please cite `swift-qwen4-35b-a3b` (UkisAI, 2026).
- **Ben Carman (benthecarman)**: Spellbreaker. The model weights are Apache-2.0, the separate tool MIT.
- **Christopher Owen and knapcio/ds41-fast** (MIT): the picture decoder fix.
- Scripts in this repository: BlackwellBoy, Apache-2.0. See [NOTICE](NOTICE).

"Swift Getaway" is BlackwellBoy's own build name, not a Qwen, ALDRISE, RadixArk, UkisAI or Spellbreaker release.

```bibtex
@misc{blackwellboy2026swiftgetaway,
  title  = {Swift Getaway: Qwen4-35B-A3B with Swift and the Spellbreaker edit on the ALDRISE engine, one DGX Spark},
  author = {BlackwellBoy},
  year   = {2026},
  url    = {https://github.com/Blackwellboy/qwen4-swift-getaway-release}
}
```
