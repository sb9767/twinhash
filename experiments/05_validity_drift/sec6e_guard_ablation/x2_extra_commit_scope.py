#!/usr/bin/env python3
"""X2 extras: commit-only-successful-results and response-session-scope exposure.

Read-only.
(E1) tau-bench tool layer: what if failed tool results (output starting with "Error", the
     load_tau success rule) were committed too? Replays the vendor transcripts with the
     same key rule as replay() (epochs on), once committing only successes (as designed)
     and once committing every output, and counts hits whose served bytes differ from what
     the call actually returned. Also counts same-trajectory error->success retries.
(E2) T0 response proxy: error responses the proxy refused to commit (cache_result
     miss_error, by HTTP status) and mid-stream truncations (status 0) across all unique
     cache-on proxy logs (from evidence/proxy_log_scan.csv, produced by
     x2_scan_proxy_runaways.py).
(E3) Response session scope: keys whose FIRST appearance in an arm's proxy log is already
     a hit (served from a store that outlived an earlier arm — the proxy process was reused).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

from common.tool_reuse_replay import load_tau  # noqa: E402

RES = RAW
OUT = PROCESSED / "sec6e_guard_ablation" / "evidence"


def replay_commit(events, policy: str, commit_failures: bool) -> dict:
    epoch = defaultdict(int)
    cache: dict[tuple, tuple[str, bool]] = {}
    c = Counter()
    for ev in events:
        if ev.is_write:
            epoch[ev.task_scope] += 1
            continue
        if not ev.is_read:
            continue
        c["reads"] += 1
        c["failed_reads"] += not ev.success
        e = epoch[ev.task_scope]
        keys = [("task", ev.task_scope, ev.tool, ev.input_key, e)]
        if policy == "global" and e == 0:
            keys.append(("domain", ev.share_domain, ev.tool, ev.input_key, 0))
        prov = next((cache[k] for k in keys if k in cache), None)
        if prov is not None:
            fp, prov_ok = prov
            c["hits"] += 1
            if fp != ev.output_fp:
                c["mismatch"] += 1
                if not prov_ok:
                    c["served_stored_error_instead_of_fresh_result"] += 1
                    c["...of_which_fresh_call_succeeded"] += ev.success
            continue
        if ev.success or commit_failures:
            for k in keys:
                cache[k] = (ev.output_fp, ev.success)
    return dict(c)


def warm_start(p: Path) -> tuple[int, int, int]:
    seen, warm = set(), set()
    hits = warm_hits = 0
    for line in p.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        k, cr = r.get("key_sha256"), r.get("cache_result")
        if k not in seen:
            seen.add(k)
            if cr == "hit":
                warm.add(k)
        if cr == "hit":
            hits += 1
            warm_hits += k in warm
    return len(warm), warm_hits, hits


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tau = load_tau()
    e1 = {f"{pol}_{'commit_all' if cf else 'commit_success_only'}": replay_commit(tau, pol, cf)
          for pol in ("same_task", "global") for cf in (False, True)}

    scan = [r for r in csv.DictReader((OUT / "proxy_log_scan.csv").open(encoding="utf-8"))
            if not r["duplicate_of"] and r["mode_on"] == "True"]
    status = Counter()
    for r in scan:
        cr = json.loads(r["cache_result"])
        if cr.get("miss_error"):
            for s, n in json.loads(r["status"]).items():
                if s != "200":
                    status[s] += n
    live = [r for r in scan if not r["path"].startswith("llm_trace_replay/")]
    e2 = {"cache_on_logs": len(scan), "non_2xx_responses_not_committed_by_status": dict(status),
          "live_agent_logs": len(live),
          "live_non_2xx_not_committed": sum(json.loads(r["cache_result"]).get("miss_error", 0) for r in live),
          "stream_truncations_status0": status.get("0", 0)}

    e3 = []
    for r in scan:
        w, wh, h = warm_start(RES / r["path"])
        if w:
            e3.append({"path": r["path"], "warm_start_keys": w, "hits_on_warm_keys": wh, "hits": h,
                       "share_of_hits_pct": round(100 * wh / h, 1) if h else 0.0})
    out = {"E1_tau_tool_commit": e1, "E2_proxy_refused_commits": e2, "E3_response_session_scope": e3}
    (OUT / "extra_commit_scope.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
