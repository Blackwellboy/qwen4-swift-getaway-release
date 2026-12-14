"""Compare eight-session coding traces offline. Never print prompts or answers."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(run):
    rows = run["records"]
    sessions = {r["session"] for r in rows}
    pairs = {(r["session"], r["turn"]) for r in rows}
    if (len(sessions) != 8 or len(rows) != 48 or
            pairs != {(s, t) for s in sessions for t in range(6)}):
        raise ValueError("Expected eight complete six-turn sessions")
    cold = [r for r in rows if r["turn"] == 0]
    warm = [r for r in rows if r["turn"] > 0]
    prompts = {r["session"]: r["prompt_sha256"] for r in cold}
    if len(set(prompts.values())) != 8 or not all(prompts.values()):
        raise ValueError("Expected distinct initial prompts")
    for r in rows:
        if not (0 <= r["cached_tokens"] <= r["prompt_tokens"] and
                math.isfinite(r["ttft"]) and r["ttft"] > 0):
            raise ValueError("Missing or invalid cache or timing data")
    valid = sum(r["valid"] is True and r["finish_reason"] == "stop"
                and r["stream_done"] is True and bool(r["out"].strip()) for r in rows)
    result = dict(valid=valid, followup_hits=sum(r["cached_tokens"] > 0 for r in warm),
                  followup_cached=sum(r["cached_tokens"] for r in warm),
                  followup_prompt=sum(r["prompt_tokens"] for r in warm))
    if valid == 48:
        result.update(wall_s=round(run["wall_s"], 2),
                      first_median_s=round(median(r["ttft"] for r in cold), 3),
                      followup_median_s=round(median(r["ttft"] for r in warm), 3),
                      followup_p95_s=round(sorted(r["ttft"] for r in warm)[37], 3))
    return prompts, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    reference = None
    results = []
    for path in parser.parse_args().files:
        with path.open(encoding="utf-8") as f:
            runs = [r for r in map(json.loads, f) if r.get("part") == "agentconc"]
        if len(runs) != 1:
            raise ValueError("Expected one concurrent-agent run per file")
        prompts, result = summarize(runs[0])
        if reference is not None and prompts != reference:
            raise ValueError("Initial prompts differ across files")
        reference = prompts
        results.append(result)
    print(json.dumps(results, indent=2))
    return int(any(r["valid"] != 48 for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
