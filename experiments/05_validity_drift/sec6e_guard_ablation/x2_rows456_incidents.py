#!/usr/bin/env python3
"""X2 rows 4-6: liveness incidents recomputed from raw proxy logs / run files.

Read-only. Every number comes from the files listed in each section; nothing is taken
from summaries or notes.

Row 4  (E9, LATS HotpotQA, T0 response cache): attempt 1 coalesced in-flight identical
       requests; the preserved log proxy_log.attempt1_infinite_loop.jsonl vs. the rerun
       without coalescing (cache/proxy_log.jsonl, cache/results.csv) and the baseline arm.
Row 5  (E9 matrix, LATS MATH, joint = T0 + P-Object memoize): arms that ran with the
       single-flight wait (unbounded, then 300 s-bounded) vs. arms with
       P_OBJECT_NO_SINGLEFLIGHT. Stall signature = gaps between consecutive LLM requests.
Row 6  (E10 width 2, LATS HotpotQA joint): the two _runaway_* arms (proxy without the
       livelock breaker) vs. the reruns after the breaker was added.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

RES = RAW
OUT = PROCESSED / "sec6e_guard_ablation" / "evidence"


def log_en(line: str) -> str:
    """A recorded launcher log line, in English and without the machine-specific path prefix."""
    if line.startswith("[rerun]") and "livelock breaker" in line:
        return "[rerun] (3) retry the failed LATS width arms (livelock breaker applied; the launcher manages its own server)"
    line = re.sub(r"^\[rerun\] [^:]+: \S*/(?:claude/)?results/(?:raw/)?(\S+) -> ", r"[rerun] evidence kept: results/raw/\1 -> ", line)
    return re.sub(r"^(\[e10\]\S+) [^\x00-\x7f]+ \(", r"\1 start (", line)


FROZEN_README_EN = (
    "lats_math joint_r1: the original run hit the 3600 s timeout from a P-Object single-flight deadlock (status blank).\n"
    "The original hung snapshot is kept in ../_retry_archive_lats_math_joint_r1/.\n"
    "Debugging identified the cause as the single-flight deadlock (faulthandler stack: every pool worker blocked in P_OBJECT.wait).\n"
    "The completed rerun with the fix (P_OBJECT_NO_SINGLEFLIGHT=1) is in ./joint_r1_fix_nosingleflight/\n"
    "(status=ok, 1124.6s, quality 9/10, p_object hit 38/112=33.9%, p_object_wait_ms=0, gpu_net_j=384632).\n"
    "The frozen e9_matrix_summary.csv / e4 / e8 do not include this fix result (they keep the old hung state).\n"
)


def ts(x: float) -> str:
    return dt.datetime.fromtimestamp(x).strftime("%Y-%m-%d %H:%M:%S")


def proxy_stats(p: Path) -> dict:
    res = Counter(); keys = Counter(); key_res: dict[str, Counter] = {}
    times = []; upstream = 0; first_seen: dict[str, float] = {}
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            cr = r.get("cache_result"); k = r.get("key_sha256") or ""
            res[cr] += 1; keys[k] += 1
            key_res.setdefault(k, Counter())[cr] += 1
            t = float(r["ts"]); times.append(t)
            first_seen.setdefault(k, t)
            if r.get("upstream_elapsed_ms") is not None:
                upstream += 1
    times.sort()
    n = len(times)
    top_k, top_n = keys.most_common(1)[0] if keys else ("", 0)
    gaps = [b - a for a, b in zip(times, times[1:])]
    cacheable_hits = res.get("hit", 0)
    return {
        "file": str(p.relative_to(RES)), "requests": n, "cache_result": dict(res),
        "unique_keys": len(keys), "upstream_decodes": upstream,
        "top_key": top_k[:16], "top_key_requests": top_n, "top_key_share": round(top_n / n, 5) if n else 0,
        "top_key_cache_result": dict(key_res.get(top_k, {})),
        "max_requests_per_key": top_n,
        "t_first": ts(times[0]) if n else "", "t_last": ts(times[-1]) if n else "",
        "span_s": round(times[-1] - times[0], 1) if n else 0.0,
        "top_key_first_seen_s": round(first_seen[top_k] - times[0], 1) if n else None,
        "hit_rate_pct": round(100 * cacheable_hits / n, 2) if n else 0.0,
        "gaps_280_320s": sum(1 for g in gaps if 280 <= g <= 320),
        "max_gap_s": round(max(gaps), 1) if gaps else 0.0,
        "other_key_patterns": {" + ".join(f"{c}x{n}" for c, n in pat): cnt for pat, cnt in
                               Counter(tuple(sorted(v.items())) for k, v in key_res.items() if k != top_k)
                               .most_common(6)} if len(keys) < 50 else "n/a (>=50 keys)",
    }


def fanout_diversity(p: Path, window_s: float = 1.0, max_group: int = 10) -> dict:
    """Concurrent fan-outs = requests with the same key whose arrival (ts - elapsed) lies
    within window_s of the group's first request (2..max_group requests; the runaway key's
    retry storm is excluded by max_group). Per group: upstream decodes (miss /
    livelock_break) and distinct response sizes (a proxy for distinct samples)."""
    by: dict[str, list] = {}
    for line in p.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        arrival = float(r["ts"]) - float(r.get("elapsed_ms") or 0.0) / 1000.0
        by.setdefault(r.get("key_sha256") or "", []).append(
            (arrival, r.get("cache_result"), r.get("response_bytes")))
    groups = []
    for v in by.values():
        v.sort()
        cur = [v[0]]
        for x in v[1:]:
            if x[0] - cur[0][0] <= window_s:
                cur.append(x)
            else:
                groups.append(cur)
                cur = [x]
        groups.append(cur)
    fo = [g for g in groups if 2 <= len(g) <= max_group]
    decodes = Counter(sum(1 for x in g if x[1] in ("miss", "livelock_break")) for g in fo)
    distinct = Counter(len({x[2] for x in g}) for g in fo)
    return {"concurrent_groups": len(fo), "upstream_decodes_per_group": dict(sorted(decodes.items())),
            "distinct_response_sizes_per_group": dict(sorted(distinct.items()))}


def results_row(d: Path) -> dict:
    p = d / "results.csv"
    if not p.exists():
        return {"results_csv": "missing"}
    r = list(csv.DictReader(p.open(encoding="utf-8-sig")))[-1]
    keep = ("status", "elapsed_s", "llm_calls", "quality_pass_count", "quality_samples", "quality_accuracy",
            "p_object_mode", "p_object_eligible_calls", "p_object_hits", "p_object_pending_matches",
            "p_object_wait_ms", "backend")
    return {k: r.get(k) for k in keep if k in r}


def energy_row(d: Path) -> dict:
    p = d / "energy.csv"
    if not p.exists():
        return {"energy_csv": "missing"}
    e = list(csv.DictReader(p.open(encoding="utf-8-sig")))[-1]
    return {"returncode": e["returncode"], "duration_s": round(float(e["duration_s"]), 1),
            "gpu_net_j": round(float(e["gpu_net_j"]), 1),
            "timeout_in_command": "timeout 3600" in e["command"] or "timeout" in e["command"]}


def arm(d: str) -> dict:
    p = RES / d
    out = {"dir": d, **energy_row(p), **results_row(p)}
    pl = p / "proxy_log.jsonl"
    if pl.exists():
        s = proxy_stats(pl)
        out.update({k: s[k] for k in ("requests", "cache_result", "unique_keys", "max_requests_per_key",
                                       "span_s", "t_first", "t_last", "gaps_280_320s", "max_gap_s")})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    e9 = RES / "e9_t0_response_cache"
    orch = (e9 / "orchestrator.log").read_text(encoding="utf-8")
    row4 = {
        "attempt1_coalescing": proxy_stats(e9 / "cache" / "proxy_log.attempt1_infinite_loop.jsonl"),
        "attempt1_orchestrator_status_line": [l for l in orch.splitlines() if "cache_status" in l],
        "rerun_no_coalescing": {**proxy_stats(e9 / "cache" / "proxy_log.jsonl"), **results_row(e9 / "cache"),
                                **energy_row(e9 / "cache")},
        "baseline_T0_off": {**results_row(e9 / "baseline"), **energy_row(e9 / "baseline")},
    }
    row4["fanout_diversity_attempt1"] = fanout_diversity(e9 / "cache" / "proxy_log.attempt1_infinite_loop.jsonl")
    row4["fanout_diversity_rerun"] = fanout_diversity(e9 / "cache" / "proxy_log.jsonl")
    a1 = row4["attempt1_coalescing"]
    row4["attempt1_derived"] = {
        "coalesced_hit_total": a1["cache_result"].get("coalesced_hit", 0),
        "retry_rate_hits_per_s_after_loop_start": round(
            a1["top_key_cache_result"].get("hit", 0) / max(1e-9, a1["span_s"] - a1["top_key_first_seen_s"]), 1),
    }

    m = "e9_t0_matrix"
    row5 = {
        "single_flight_unbounded_wait": [arm(f"{m}/_retry_archive_lats_math_joint_r1"),
                                         arm(f"{m}/_retry_archive_lats_math_joint_r2")],
        "single_flight_300s_bounded_wait": [arm(f"{m}/_frozen_singleflight_archive_20260717/lats_math/joint_r2"),
                                            arm(f"{m}/lats_math/t3only_r1"),
                                            arm(f"{m}/lats_math/_failed_timeout_joint_r3"),
                                            arm(f"{m}/lats_math/_failed_timeout_joint_r4"),
                                            arm(f"{m}/lats_math/_failed_timeout_joint_r5")],
        "no_singleflight": [arm(f"{m}/lats_math/joint_r1_fix_nosingleflight"), arm(f"{m}/lats_math/joint_r1"),
                            arm(f"{m}/lats_math/joint_r2"), arm(f"{m}/lats_math/joint_r3"),
                            arm(f"{m}/lats_math/joint_r4"), arm(f"{m}/lats_math/joint_r5")],
        "p_object_off_or_observe_same_cell": [arm(f"{m}/lats_math/baseline_r{i}") for i in range(1, 6)]
                                             + [arm(f"{m}/lats_math/cache_r1"), arm(f"{m}/lats_math/cache_r2")],
        "frozen_readme": FROZEN_README_EN,  # English translation of the README.txt kept in that archive directory
    }

    w = "e10_width_sweep/n2/lats_hotpotqa"
    row6 = {
        "without_breaker": [{**proxy_stats(RES / w / d / "proxy_log.jsonl"), **energy_row(RES / w / d)}
                            for d in ("_runaway_joint_r1", "_runaway_joint_r2")],
        "with_breaker_rerun": [{**proxy_stats(RES / w / d / "proxy_log.jsonl"), **results_row(RES / w / d),
                                **energy_row(RES / w / d)} for d in ("joint_r1", "joint_r2")],
        "baseline_same_cell": [{**results_row(RES / w / d), **energy_row(RES / w / d)}
                               for d in ("baseline_r1", "baseline_r2")],
        "campaign_log_lines": [log_en(l) for l in (RES / "e10_width_sweep/campaign_n2.log").read_text(encoding="utf-8")
                               .splitlines() if "lats_hotpotqa" in l and "joint" in l],
        "rerun_log_lines": [log_en(l) for l in (RES / "e10_width_sweep/rerun_queue.log").read_text(encoding="utf-8")
                            .splitlines() if "runaway" in l or "livelock" in l],
    }
    out = {"row4": row4, "row5": row5, "row6": row6}
    (OUT / "rows456_incidents.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:20000])


if __name__ == "__main__":
    main()
