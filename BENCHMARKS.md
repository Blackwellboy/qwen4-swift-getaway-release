# Swift Getaway RC1 benchmarks

Measured on single GB10 hosts at 2,000 MHz, temperature zero, thinking off. Figures describe separate profiles. These were measured on a privately patched RC1 engine that is not part of this release; the public launcher runs stock ALDRISE V5.9.2 and will not reproduce them. The stock-engine measurements are in the README.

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

## Eight coding sessions on different repositories

Measured with eight distinct matched starting prompts, six turns each. Both runs completed 48/48 turns correctly on separate capped GB10s. TTFT is time to first token in seconds. First turns and follow-ups are grouped separately.

| Profile | First median | Follow-up median | Follow-up p95 | Follow-ups reporting cached tokens | Wall time |
|---|---:|---:|---:|---:|---:|
| Swift Getaway RC1, 24 slots | 10.32 | 16.805 | 19.09 | 0/40 | 121.32 s |
| Basalt BE | 27.955 | 1.181 | 1.694 | 40/40 | 41.49 s |

Basalt reported 681,328 cached tokens across 682,836 follow-up prompt tokens. Swift reported zero across 682,892. Cache counters are engine-reported. Slot selection, archive policy and counter reporting need separate controlled tests to establish causality. Shared-document measurements cover a different workload.

For compatible JSONL traces run `python3 tests/agent_cache.py baseline.jsonl candidate.jsonl`. Each file must contain one agentconc group with per-turn records. The analyzer checks initial prompt hashes by session and uses nearest-rank p95. An invalid or incomplete answer suppresses that run's speed summary and returns a failing exit code.
