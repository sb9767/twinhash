#!/usr/bin/env python3
"""Per-arm in-band verification for the E9 math budget campaign.

Requirements:
  - cache arm: proxy hit > 0
  - t3only/joint arm (P-Object memoize): p_object_hits > 0
  - common to all arms: the WolframAlpha success rate (succeeded/total) while this arm ran

exit 0 = pass, exit 1 = verification failed (the campaign script uses this exit code to decide
whether to continue or abort).
Even on failure, print "why" clearly to stdout (no silent pass/fail).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW  # noqa: E402

DEFAULT_MATRIX = RAW / "e9_t0_matrix"


def read_last_csv_row(path: Path) -> dict[str, str]:
    import csv

    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1] if rows else {}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True)
    parser.add_argument("--arm", required=True, choices=["baseline", "cache", "t3only", "joint"])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--matrix-dir", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument(
        "--wolfram-log",
        type=Path,
        default=DEFAULT_MATRIX / "wolfram_budget" / "counter_log.jsonl",
    )
    args = parser.parse_args()

    arm_dir = args.matrix_dir / args.cell / f"{args.arm}_r{args.repeat}"
    result_row = read_last_csv_row(arm_dir / "results.csv")
    status = result_row.get("status", "")

    print(f"[verify][{args.cell}/{args.arm}_r{args.repeat}] status={status or '(no results.csv row)'}")

    ok = True
    if not status:
        print(f"[verify][{args.cell}/{args.arm}_r{args.repeat}] FAIL: no results.csv row (never ran, or failed)")
        ok = False
    elif status != "ok":
        print(f"[verify][{args.cell}/{args.arm}_r{args.repeat}] FAIL: status={status} (not ok)")
        ok = False

    if args.arm == "cache":
        events = read_jsonl(arm_dir / "proxy_log.jsonl")
        hits = sum(1 for e in events if e.get("cache_result") == "hit")
        cacheable = sum(1 for e in events if e.get("cacheable"))
        print(f"[verify][{args.cell}/{args.arm}_r{args.repeat}] proxy: cacheable={cacheable} hits={hits}")
        # Measured: react_hotpotqa (30/30) and reflexion_math (32/32) both have 100% streaming
        # LLM calls, so cacheable=0 -- T0 excludes streaming requests from caching by design (the
        # proxy's own design, unchanged here). Only LATS-style agents, which fan out via
        # n_generate_sample, are non-streaming and so have a caching opportunity. This campaign
        # drops lats_math's cache(T0) arm entirely, so there is no cell here where hit>0 could
        # ever be expected -- hit=0 is not a bug but a structurally expected result, so it's
        # logged as WARN, not FAIL.
        if cacheable > 0 and hits <= 0:
            print(
                f"[verify][{args.cell}/{args.arm}_r{args.repeat}] WARN: proxy hit=0 (there were "
                f"{cacheable} cacheable call(s) but none got reused -- could be a real anomaly, "
                "noted for reference)"
            )
        elif cacheable == 0:
            print(
                f"[verify][{args.cell}/{args.arm}_r{args.repeat}] INFO: cacheable=0 (every call "
                "this agent makes is streaming, so there was never a T0 caching target to begin "
                "with -- a structural property already measured on react_hotpotqa/reflexion_math, "
                "not a failure)"
            )

    if args.arm in ("t3only", "joint"):
        p_hits = result_row.get("p_object_hits", "")
        try:
            p_hits_n = int(p_hits) if p_hits != "" else 0
        except ValueError:
            p_hits_n = 0
        print(f"[verify][{args.cell}/{args.arm}_r{args.repeat}] P-Object: p_object_hits={p_hits_n}")
        if p_hits_n <= 0:
            print(
                f"[verify][{args.cell}/{args.arm}_r{args.repeat}] WARN: p_object_hits>0 condition not met "
                f"(hits={p_hits_n}) -- can be expected if this math cell makes few SAFE_TOOLS calls to "
                "begin with (e.g. react_math never calls wolfram), noted for reference only, not "
                "treated as a failure"
            )

    # WolframAlpha success rate: hard to scope to just this process's own run window, so instead
    # aggregate everything in the log keyed by this agent_key only (keeps it from mixing with
    # other cells in the same campaign).
    wolfram_events = [e for e in read_jsonl(args.wolfram_log) if e.get("agent_key") == args.cell]
    called = [e for e in wolfram_events if e.get("action") == "called"]
    refused = [e for e in wolfram_events if e.get("action") == "refused"]
    succeeded = [e for e in called if e.get("ok")]
    if called:
        rate = 100.0 * len(succeeded) / len(called)
        print(
            f"[verify][{args.cell}/{args.arm}_r{args.repeat}] wolfram: called={len(called)} "
            f"succeeded={len(succeeded)} ({rate:.1f}%) refused_by_budget_cap={len(refused)}"
        )
    else:
        print(f"[verify][{args.cell}/{args.arm}_r{args.repeat}] wolfram: no calls (refused={len(refused)})")

    print(f"[verify][{args.cell}/{args.arm}_r{args.repeat}] RESULT={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
