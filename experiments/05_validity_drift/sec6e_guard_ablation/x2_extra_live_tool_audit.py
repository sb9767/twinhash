#!/usr/bin/env python3
"""X2 extra: in-run output-fingerprint audit recorded by the live tool memoizer.

Read-only. Every v2 campaign run directory has tool_events.jsonl written by the live
memoizer (fields: mode, tool, input_digest, output_digest, hit, verified, mismatch, served,
error). In observe mode the tool always executes, so for every repeated key ("hit") the
recorder compares the fresh output digest with the first one: verified vs. mismatch.
This is a live (not replayed) measurement of how often an argument-only cache would have
served different bytes, per tool and per session date. Memoize-mode rows are served without
re-execution, so they carry no mismatch information and are only counted as `served`.
Byte-identical copies (…_batchA) are skipped.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

RES = RAW
OUT = PROCESSED / "sec6e_guard_ablation" / "evidence"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seen = set()
    agg = defaultdict(lambda: defaultdict(int))
    per_run = []
    for p in sorted(RES.glob("*/*/*/tool_events.jsonl")):
        h = hashlib.sha1(p.read_bytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
        if not rows:
            continue
        date = dt.datetime.fromtimestamp(rows[0]["ts"]).strftime("%Y-%m-%d")
        system = p.parts[-4]
        for r in rows:
            key = (system.split("_")[0] if system.startswith("abmcts") else "aflow", r.get("bench"), r.get("tool"),
                   r.get("mode"), date)
            a = agg[key]
            a["events"] += 1
            a["hit"] += bool(r.get("hit"))
            a["verified"] += bool(r.get("verified"))
            a["mismatch"] += bool(r.get("mismatch"))
            a["served"] += bool(r.get("served"))
            a["error"] += bool(r.get("error"))
        mm = sum(bool(r.get("mismatch")) for r in rows)
        if mm:
            per_run.append({"run": str(p.parent.relative_to(RES)), "date": date, "mismatch": mm,
                            "hits": sum(bool(r.get("hit")) for r in rows)})
    table = [{"system": k[0], "bench": k[1], "tool": k[2], "mode": k[3], "date": k[4], **v}
             for k, v in sorted(agg.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]
    obs = [t for t in table if t["mode"] == "observe"]
    by_tool = defaultdict(lambda: defaultdict(int))
    for t in obs:
        b = by_tool[t["tool"]]
        b["hits"] += t["hit"]; b["mismatch"] += t["mismatch"]; b["verified"] += t["verified"]
    out = {"observe_by_tool": {k: dict(v) for k, v in by_tool.items()},
           "observe_by_tool_date": [t for t in obs if t["hit"]],
           "runs_with_mismatch": per_run,
           "memoize_served_by_tool": {t["tool"]: 0 for t in table if t["mode"] == "memoize"}}
    for t in table:
        if t["mode"] == "memoize":
            out["memoize_served_by_tool"][t["tool"]] += t["served"]
    (OUT / "extra_live_tool_audit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
