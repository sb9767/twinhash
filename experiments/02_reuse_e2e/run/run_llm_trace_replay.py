#!/usr/bin/env python3
"""LLM trace-replay A/B: measures the GPU-serving-layer gain in **isolation**.

Why this is needed: a free-running pair (baseline vs joint) lets serving
change the agent's own behavior (AB-MCTS explores wider once the cache makes
it cheaper and so calls tools more; AFlow's DAG ends up different outright).
That compares "doing different work," not "doing the same work more
cheaply," which contaminates the delta.

This harness **fixes the workload**: it replays the exact request-body
sequence recorded by a capture run, in the same order and at the same
concurrency, twice (T0 off / T0 on). Since the trajectory is identical by
construction, the only difference between the two arms is "recompute vs
serve."

  capture: bring up the proxy with T0_RECORD_BODIES=<trace.jsonl> and run the
           agent once
  replay:  run this script against the T0-off and T0-on proxies in turn

Scope limit (stated plainly): this measures the serving gain on a fixed
workload with agent feedback removed, which is a different question from a
free-running E2E pair. Reporting both side by side is the intended use.

Output: <out>/replay_result.csv (request count/hits/wall time/success rate);
energy.csv is written by the calling energy monitor.
"""
from __future__ import annotations

import argparse
import csv
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def load_trace(path: Path) -> list[dict]:
    """The recorded requests, in order. If the upstream died mid-capture,
    even the resulting 502 error responses get recorded (measured: a retry
    storm piled up 3000 of them after one server death), and replaying such
    a trace would be meaningless -- so reject it if too large a share of
    records look like failures."""
    rows = []
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("body"):
            rows.append(r)
    rows.sort(key=lambda r: (r.get("seq") or 0))
    # Only reject on server death (5xx/connection-refused). 4xx (e.g. context
    # exceeded) is a real part of the workload that occurs during agent
    # execution and reproduces identically in both arms, so it doesn't break
    # the A/B.
    have_status = any("status" in r for r in rows)
    if have_status:
        dead = sum(1 for r in rows if (r.get("status") or 0) >= 500 or (r.get("status") or 0) == 0)
    else:  # older traces: status was never recorded -> fall back to a looser byte-size heuristic
        dead = sum(1 for r in rows if (r.get("response_bytes") or 0) < 200)
    if rows and dead / len(rows) > 0.50:
        raise SystemExit(f"[replay] trace rejected: {dead}/{len(rows)} records look like server-side "
                         f"failures -- the upstream likely died mid-capture, re-capture needed")
    return rows


def estimate_concurrency(rows: list[dict]) -> int:
    """Peak concurrent in-flight request count at capture time (overlap of
    arrival/done intervals)."""
    ev = []
    for r in rows:
        a, d = r.get("t_arrival"), r.get("t_done")
        if a is None or d is None:
            continue
        ev.append((a, 1))
        ev.append((d, -1))
    if not ev:
        return 1
    ev.sort()
    cur = peak = 0
    for _, delta in ev:
        cur += delta
        peak = max(peak, cur)
    return max(peak, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, type=Path)
    ap.add_argument("--base", required=True, help="proxy base URL (e.g. http://127.0.0.1:8020)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--arm", required=True, help="off | on (label only, for the record)")
    ap.add_argument("--concurrency", type=int, default=0, help="0 means estimate from the trace")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--warmup", type=int, default=3,
                    help="number of requests to send before timing starts -- removes the ordering "
                         "artifact of the first arm absorbing the server's warm-up cost (measured "
                         "on aflow_hotpotqa)")
    ap.add_argument("--warmup-base", default="",
                    help="base URL to send warm-up requests to. Set this to go **straight to the "
                         "upstream, bypassing the T0 proxy**. Falls back to --base if unset, but then "
                         "the on-arm's warm-up pre-fills the cache and the same request becomes a free "
                         "hit inside the timed window (measured bug: llmcompiler_hotpotqa had zero "
                         "duplicate keys in its trace yet recorded 3 hits, so its entire 5.0%% saving "
                         "was a harness artifact). The campaign always passes this.")
    args = ap.parse_args()
    warm_base = args.warmup_base or args.base

    rows = load_trace(args.trace)
    if not rows:
        print("[replay] trace is empty", flush=True)
        return 1
    conc = args.concurrency or estimate_concurrency(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    stats = {"sent": 0, "ok": 0, "fail": 0, "http_err": 0, "hit": 0, "resp_bytes": 0, "upstream_ms": 0.0}

    def issue(r: dict, base: str | None = None) -> None:
        url = (base or args.base).rstrip("/") + r.get("path", "/v1/chat/completions")
        data = r["body"].encode("utf-8")
        req = urllib.request.Request(url, data=data, method=r.get("method", "POST"),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        http_err = False
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                body = resp.read()
                hit = resp.headers.get("X-T0-Cache-Result") == "hit"
                ok = True
        except urllib.error.HTTPError as exc:
            # The server rejected the request (4xx) -- part of the workload, reproduces identically
            # in both arms.
            body = exc.read() if hasattr(exc, "read") else b""
            hit, ok, http_err = False, exc.code < 500, exc.code < 500
        except (urllib.error.URLError, TimeoutError, OSError):
            body, hit, ok = b"", False, False
        dt = (time.perf_counter() - t0) * 1000.0
        with lock:
            stats["sent"] += 1
            stats["ok" if ok else "fail"] += 1
            stats["http_err"] += int(http_err)
            stats["hit"] += int(hit)
            stats["resp_bytes"] += len(body)
            stats["upstream_ms"] += dt

    # Warm-up: send the front of the trace outside the timed window first, to equalize
    # server/kernel state between the two arms.
    # Goes **straight to the upstream, bypassing the T0 proxy** -- sending it through the proxy
    # would fill the cache only on the on-arm, turning the same request into a free hit inside the
    # timed window and manufacturing a saving even on a workload with zero real reuse.
    n_warm = min(args.warmup, len(rows)) if args.warmup > 0 else 0
    if n_warm:
        for r in rows[:n_warm]:
            issue(r, base=warm_base)
        with lock:
            for k in stats:
                stats[k] = 0 if isinstance(stats[k], int) else 0.0

    t_start = time.time()
    # Replay as fast as possible, at the same order and the same concurrency cap as the capture.
    # (Reproducing the original arrival timestamps would let wall-clock scheduling dominate and
    # hide the serving gain.)
    with ThreadPoolExecutor(max_workers=conc) as ex:
        list(ex.map(issue, rows))
    wall = time.time() - t_start

    row = {
        "arm": args.arm, "trace": str(args.trace), "requests": len(rows),
        "concurrency": conc, "wall_s": round(wall, 3),
        "warmup": n_warm, "warmup_bypassed_cache": int(bool(warm_base != args.base)),
        "ok": stats["ok"], "failed": stats["fail"], "http_4xx": stats["http_err"],
        "t0_hits": stats["hit"],
        "hit_pct": round(100 * stats["hit"] / max(stats["sent"], 1), 2),
        "response_bytes": stats["resp_bytes"],
        "mean_request_ms": round(stats["upstream_ms"] / max(stats["sent"], 1), 2),
    }
    out = args.out_dir / "replay_result.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    print("[replay]", json.dumps(row), flush=True)
    return 0 if stats["fail"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
