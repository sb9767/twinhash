#!/usr/bin/env python3
"""X2: scan every T0 response-proxy log under RAW for runaway arms.

Read-only. For each proxy_log*.jsonl: line count, cache_result mix, the most frequent
key and its share, time span, and whether the livelock breaker fired. A log is flagged
RUNAWAY when one key takes >= 50% of >= 10,000 lines (healthy arms have <= ~1.6K lines and
max per-key counts in the tens). Byte-identical copies (e.g. *_batchA) are de-duplicated by
(size, sha1 of the file).

Breaker era: the livelock breaker was added to run_t0_cache_proxy.py on 2026-07-19 after the
E10 width-2 runaways (module docstring of CacheStore); arms whose first request is before
BREAKER_CUTOFF ran a proxy without it. The cutoff is taken from the data: last runaway log end
(07-19 15:51) < cutoff < first log that contains a livelock_break row.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

RES = RAW
OUT = PROCESSED / "sec6e_guard_ablation" / "evidence"


def sha1(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(p: Path) -> dict:
    res = Counter(); keys = Counter(); t0 = t1 = None; n = bad = 0; status = Counter()
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            n += 1
            res[r.get("cache_result")] += 1
            status[r.get("status")] += 1
            keys[r.get("key_sha256")] += 1
            t = r.get("ts")
            if t is not None:
                t0 = t if t0 is None else min(t0, t)
                t1 = t if t1 is None else max(t1, t)
    top_key, top_n = keys.most_common(1)[0] if keys else ("", 0)
    mode_on = any(k in res for k in ("hit", "miss", "miss_error", "livelock_break", "coalesced_hit"))
    return {
        "path": str(p.relative_to(RES)), "lines": n, "bad_lines": bad,
        "mode_on": mode_on, "cache_result": dict(res), "status": dict(status),
        "unique_keys": len(keys), "top_key": (top_key or "")[:16], "top_key_count": top_n,
        "top_key_share": round(top_n / n, 5) if n else 0.0,
        "livelock_breaks": res.get("livelock_break", 0),
        "t_first": dt.datetime.fromtimestamp(t0).strftime("%Y-%m-%d %H:%M:%S") if t0 else "",
        "t_last": dt.datetime.fromtimestamp(t1).strftime("%Y-%m-%d %H:%M:%S") if t1 else "",
        "span_s": round(t1 - t0, 1) if t0 else 0.0,
        "runaway": bool(n >= 10000 and top_n / n >= 0.5),
        # cache_served = the storm was answered from the cache (hits); upstream_error_loop =
        # every repeat went upstream and failed (miss_error), i.e. not produced by reuse.
        "runaway_kind": ("" if not (n >= 10000 and top_n / n >= 0.5) else
                         "cache_served" if res.get("hit", 0) >= 0.5 * n else
                         "upstream_error_loop" if res.get("miss_error", 0) >= 0.5 * n else "other"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seen: dict[tuple, str] = {}
    rows = []
    for p in sorted(RES.rglob("proxy_log*.jsonl")):
        if "rev1" in p.parts:
            continue
        ident = (p.stat().st_size, sha1(p))
        dup_of = seen.get(ident, "")
        if not dup_of:
            seen[ident] = str(p.relative_to(RES))
        r = scan(p)
        r["duplicate_of"] = dup_of
        rows.append(r)
    fields = ["path", "duplicate_of", "lines", "bad_lines", "mode_on", "runaway", "runaway_kind", "unique_keys",
              "top_key", "top_key_count", "top_key_share", "livelock_breaks", "t_first", "t_last",
              "span_s", "cache_result", "status"]
    with (OUT / "proxy_log_scan.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "cache_result": json.dumps(r["cache_result"]), "status": json.dumps(r["status"])})
    uniq = [r for r in rows if not r["duplicate_of"]]
    on = [r for r in uniq if r["mode_on"] and r["lines"] > 0]
    first_break = min((r["t_first"] for r in on if r["livelock_breaks"] > 0), default="")
    last_runaway_end = max((r["t_last"] for r in on if r["runaway"]), default="")
    cutoff = "2026-07-19 16:00:00"
    assert last_runaway_end < cutoff <= first_break, (last_runaway_end, first_break)
    pre = [r for r in on if r["t_first"] < cutoff]
    post = [r for r in on if r["t_first"] >= cutoff]
    summary = {
        "logs_total": len(rows), "logs_unique": len(uniq), "cache_on_logs_unique": len(on),
        "breaker_cutoff_used": cutoff, "last_runaway_end": last_runaway_end,
        "first_log_with_livelock_break": first_break,
        "pre_breaker": {"arms": len(pre), "runaway_arms": sum(r["runaway"] for r in pre),
                        "runaways": [(r["path"], r["lines"], r["top_key_count"], r["top_key_share"],
                                      r["span_s"], r["cache_result"]) for r in pre if r["runaway"]]},
        "pre_breaker_cache_served_runaways": sum(r["runaway_kind"] == "cache_served" for r in pre),
        "post_breaker": {"arms": len(post), "runaway_arms": sum(r["runaway"] for r in post),
                         "arms_with_breaks": sum(1 for r in post if r["livelock_breaks"] > 0),
                         "total_breaks": sum(r["livelock_breaks"] for r in post),
                         "max_top_key_count": max((r["top_key_count"] for r in post), default=0),
                         "max_lines": max((r["lines"] for r in post), default=0)},
    }
    # LATS HotpotQA joint arms (T0 cache + P-Object memoize), live runs only
    def lh(rs):
        sel = [r for r in rs if "lats_hotpotqa" in r["path"] and "joint" in r["path"]
               and not r["path"].startswith("llm_trace_replay/")]
        return {"arms": len(sel), "cache_served_runaways": sum(r["runaway_kind"] == "cache_served" for r in sel),
                "arms_with_breaks": sum(r["livelock_breaks"] > 0 for r in sel),
                "total_breaks": sum(r["livelock_breaks"] for r in sel),
                "paths": [(r["path"], r["lines"], r["top_key_count"], r["livelock_breaks"], r["t_first"]) for r in sel]}
    summary["lats_hotpotqa_joint_pre_breaker"] = lh(pre)
    summary["lats_hotpotqa_joint_post_breaker"] = lh(post)
    (OUT / "proxy_log_scan_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
