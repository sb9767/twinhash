#!/usr/bin/env python3
"""B2: measured per-tier KV-object fetch latency.

Server: vLLM(:8200) + LMCacheConnectorV1, **GPU prefix cache disabled**
(--no-enable-prefix-caching) -> resending the same prompt is forced through the LMCache tier
(CPU DRAM or disk) instead of vLLM's own internal cache.

Measures, per prompt size (~1K/2K/4K/8K tokens):
  - cold TTFT: content seen for the first time -> full prefill (the measured recompute-cost
    baseline)
  - tier-hit TTFT: the same prompt resent -> LMCache tier fetch + residual prefill
TTFT proxy = end-to-end latency of a max_tokens=1 request. Median of 3 repeats. LMCache's own
store/retrieve throughput (GB/s) is separately collected from its log.

Usage: --phase cpu | disk (start the server in that tier configuration first), --label for
the output row label.

Live launcher: requires a vLLM server already serving on :8200.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW  # noqa: E402

OUT = RAW / "b2_tier_latency"

WORD = "object "  # ~1.2 tokens/word approximation; the actual token count is recorded from the response usage


def request_once(prompt: str, base: str = "http://127.0.0.1:8200/v1") -> tuple[float, int]:
    payload = {
        "model": "Qwen/Qwen3-8B",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1,
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as handle:
        body = json.loads(handle.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    return dt, int(body["usage"]["prompt_tokens"])


def make_prompt(n_words: int) -> str:
    salt = uuid.uuid4().hex  # unique content per measurement combination (isolated from any prior cache)
    return f"[{salt}] " + WORD * n_words + " Reply with the single word OK."


def main() -> None:
    parser = argparse.ArgumentParser()
    # The disk tier has a CPU buffer layered above it, so a resend would hit CPU first -- to
    # measure a pure disk hit: disk_store (cold send + save the prompt) -> restart the server
    # (CPU cache gone, disk persists) -> disk_hit.
    parser.add_argument("--phase", required=True, choices=["cpu", "disk_store", "disk_hit"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sizes", default="800,1600,3200,6400")  # words ~= 1K/2K/4K/8K tokens
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    prompts_json = OUT / "disk_prompts.json"
    sizes = [int(s) for s in args.sizes.split(",")]
    rows = []

    if args.phase == "disk_store":
        saved: dict[str, list[dict]] = {"entries": []}
        for n_words in sizes:
            for rep in range(args.repeats):
                prompt = make_prompt(n_words)
                cold, ptoks = request_once(prompt)
                saved["entries"].append(
                    {"n_words": n_words, "rep": rep, "prompt": prompt,
                     "prompt_tokens": ptoks, "cold_ms": round(cold * 1000, 1)}
                )
                print(f"stored n_words={n_words} rep={rep} cold={cold*1000:.1f}ms toks={ptoks}")
                time.sleep(0.8)  # allow the async disk flush to complete
        prompts_json.write_text(json.dumps(saved), encoding="utf-8")
        print("saved", prompts_json, "-- now restart the server and run --phase disk_hit")
        return

    if args.phase == "disk_hit":
        saved = json.loads(prompts_json.read_text(encoding="utf-8"))
        by_size: dict[int, dict] = {}
        for entry in saved["entries"]:
            hit, ptoks = request_once(entry["prompt"])
            grp = by_size.setdefault(entry["n_words"], {"colds": [], "hits": [], "ptoks": ptoks})
            grp["colds"].append(entry["cold_ms"])
            grp["hits"].append(hit * 1000)
            print(f"hit n_words={entry['n_words']} rep={entry['rep']} {hit*1000:.1f}ms (cold was {entry['cold_ms']}ms)")
            time.sleep(0.3)
        for n_words, grp in by_size.items():
            rows.append(
                {
                    "phase": "disk",
                    "prompt_tokens": grp["ptoks"],
                    "cold_ttft_ms_median": round(statistics.median(grp["colds"]), 1),
                    "tier_hit_ttft_ms_median": round(statistics.median(grp["hits"]), 1),
                    "speedup": round(statistics.median(grp["colds"]) / statistics.median(grp["hits"]), 2),
                    "cold_all_ms": [round(c, 1) for c in grp["colds"]],
                    "warm_all_ms": [round(h, 1) for h in grp["hits"]],
                }
            )
        out_csv = OUT / "b2_disk_tier.csv"
    else:
        for n_words in sizes:
            colds, warms, ptoks = [], [], 0
            for _ in range(args.repeats):
                prompt = make_prompt(n_words)
                cold, ptoks = request_once(prompt)
                time.sleep(0.6)  # allow the async LMCache store to complete
                warm, _ = request_once(prompt)
                colds.append(cold)
                warms.append(warm)
                time.sleep(0.3)
            rows.append(
                {
                    "phase": args.phase,
                    "prompt_tokens": ptoks,
                    "cold_ttft_ms_median": round(statistics.median(colds) * 1000, 1),
                    "tier_hit_ttft_ms_median": round(statistics.median(warms) * 1000, 1),
                    "speedup": round(statistics.median(colds) / statistics.median(warms), 2),
                    "cold_all_ms": [round(c * 1000, 1) for c in colds],
                    "warm_all_ms": [round(w * 1000, 1) for w in warms],
                }
            )
            print(rows[-1])
        out_csv = OUT / f"b2_{args.phase}_tier.csv"

    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", out_csv)


if __name__ == "__main__":
    main()
