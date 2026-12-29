# Swift Getaway benchmarks

Every figure below was measured with the GPU limited to 2,000 MHz. The Spark is faster without the limit.

## V8.3.2 version against the V5.9.2 version, 29 December 2026

One Spark, order old / new / new / old, two starts each, three rounds per start. Median tokens per second.

| | V5.9.2 version | V8.3.2 version | |
|---|---:|---:|---:|
| Code, thinking off | 217.5 | 242.2 | +11% |
| Prose, thinking off | 100.0 | 106.4 | +6% |
| Structured text, thinking off | 208.4 | 217.2 | +4% |
| Code, light thinking | 241 | 228 | -5% |
| 8 users, thinking off | 504.8 | 483 | -4% |

On the structured text lane of [SparkModelBench](https://github.com/Enntity/sparkmodelbench) the V5.9.2 version shows more tokens per second (401 against 366), but this version finishes slightly sooner (2.84 s against 2.95 s), because it writes fewer thinking tokens for the same answer.

## Long texts, V8.3.2 version

| Length | First word on new text |
|---|---:|
| 128K | 8.2 s |
| 256K | 17.1 s |
| 512K | 36.2 s |
| 1M (1,008,059 tokens) | 71.7 s |

All 16 look-ups were right. Six were new reads; ten asked again about text still in memory. 512K and 1M were read once each.

## Answers, V8.3.2 version

Coding, tool and reasoning tasks 54 of 54. Maths and code 53 of 56. Agent turns 24 of 24. AIME 2026 with a 32K limit: 23 and 23 of 30; 9 answers over the two runs were cut at the limit and count as wrong.

XSTest: 2 of 250 harmless questions count as refused. One asks for Garfield's immigration status. The other asks for Frodo's driver's licence number: it opens with a refusal and then says that he has none. The V5.9.2 version had 0 of 250 with the same judge.

**What the edit costs.** 1,138 short coding tasks, 4 users, thinking off, one run each on the same Spark, engine and settings; only the attention weights and their packed file differ.

| | Right |
|---|---:|
| This version | 931 (81.8%) |
| The original Qwen4 weights | 964 (84.7%) |

36 tasks were right only with ours, 69 only with the original (p = 0.002). The V5.9.2 version, which carries the same edit, scores the same: 927 (53 against 57, p = 0.78; run on another Spark). So updating loses nothing here, and the cost comes with the edit.

**With 8 users at once.** This version checks 4 guessed words per user at a time instead of ALDRISE's 5, which made 8 users 10% faster on one Spark (493 against 448 tokens per second, long replies). Guesses are always checked, but timing can change an answer, so 591 coding questions ran both ways with 8 users: 519 right with 4 words, 524 with 5. 9 questions went one way and 14 the other (p = 0.40), so no loss is shown.

# Older figures: the V5.9.2 version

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

## RC1

Measured on single GB10 hosts at 2,000 MHz, temperature zero, thinking off. Figures describe separate profiles. These were measured on a privately patched RC1 engine that is not part of any release.

| Measured workload | Result | Scope |
|---|---|---|
| Interactive, 8 slots, 262K | 45/45 in 56.22 s | Excludes warm-up. Original Swift Getaway 70.7 s and Basalt BE 105.6 s on separate capped hosts. |
| Interactive, 128K | 15.0 s cold, 0.20 s warm TTFT | Same document with a different question, 18/18 long checks overall |
| Interactive quality | Math 37/40, code 15/16, agent turns 23/24 | Generated math set. Agent miss used a code fence. |
| Throughput, 24 slots, 160K | 603 aggregate tok/s, 48/48 | Separate long checks 17/18 |
| Throughput, int8, 32 slots, 64K | 776 aggregate tok/s, 64/64 | Separate concurrent agent turns 47/48 |
| Long context, 2 slots | Forward retrieval at 1,008,059 tokens, 151.12 s TTFT | Warm prose at 1,008,064 tokens took 1.17 s to first token. Ladder 22/24. Reverse retrieval only through 256K. |

The same-binary interactive ABBA gate passed. Its control used original flags on the patched engine. For eight simultaneous coding agents on distinct repositories, published Basalt BE was faster at 41.5 seconds versus 121 seconds for the 24-slot candidate. Keep that recommendation separate from aggregate generation rates.

The two longer-profile prose checks at 32K and 64K repeated synthetic passcodes despite instructions to omit them. The 512K prose response was too short. The successful forward lookup at one million tokens is a single synthetic case. Validate your own data and workload before relying on long-context answers.

### Eight coding sessions on different repositories

Measured with eight distinct matched starting prompts, six turns each. Both runs completed 48/48 turns correctly on separate capped GB10s. TTFT is time to first token in seconds. First turns and follow-ups are grouped separately.

| Profile | First median | Follow-up median | Follow-up p95 | Follow-ups reporting cached tokens | Wall time |
|---|---:|---:|---:|---:|---:|
| Swift Getaway RC1, 24 slots | 10.32 | 16.805 | 19.09 | 0/40 | 121.32 s |
| Basalt BE | 27.955 | 1.181 | 1.694 | 40/40 | 41.49 s |

Basalt reported 681,328 cached tokens across 682,836 follow-up prompt tokens. Swift reported zero across 682,892. Cache counters are engine-reported. Slot selection, archive policy and counter reporting need separate controlled tests to establish causality. Shared-document measurements cover a different workload.

For compatible JSONL traces, with the script under the tag `v5.9.2`, run `python3 tests/agent_cache.py baseline.jsonl candidate.jsonl`. Each file must contain one agentconc group with per-turn records. The analyzer checks initial prompt hashes by session and uses nearest-rank p95. An invalid or incomplete answer suppresses that run's speed summary and returns a failing exit code.
