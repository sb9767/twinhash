#!/usr/bin/env python3
"""Paired tool-time and end-to-end reductions of a live run_live_llmcompiler.sh cell.

Compares, per repeat r, baseline_r<r> (--p-object-mode off) with t3only_r<r> (--p-object-mode
memoize) -- and, if present, t3only_noaudit_r<r> (same, with the continuous-audit default turned
back off) -- produced by run_live_llmcompiler.sh with this repo's revised runtime, and prints
the two numbers Fig. 12 uses for this cell (paired tool-time reduction and e2e reduction), next to
the original July runs
(RAW/e9_t0_matrix/<cell>). Also checks in the t3only events that every served web-search hit came
from the same task, and reports the runtime's own audit_stats() for any arm whose run.log logged one.

CELL (default llmcompiler_hotpotqa, matching run_live_llmcompiler.sh's own default -- so existing
behavior is unchanged) selects which cell's RAW/live_<cell>/ and original reference to read;
pass it as the first CLI arg or via the CELL env var.

Usage: python analyze_live_llmcompiler.py [cell]   (writes RAW/live_<cell>/summary.csv)
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW  # noqa: E402

CELL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CELL", "llmcompiler_hotpotqa")
LIVE = RAW / f"live_{CELL}"
SUBMITTED = RAW / "e9_t0_matrix" / CELL


def last_row(path: Path) -> dict:
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))[-1]


def arm(root: Path, name: str) -> dict | None:
    d = root / name
    if not (d / "results.csv").exists() or not (d / "energy.csv").exists():
        return None
    r, e = last_row(d / "results.csv"), last_row(d / "energy.csv")
    return {"tool_s": float(r["tool_time_s"]), "dur_s": float(e["duration_s"]),
            "quality": r.get("quality_accuracy") or r.get("accuracy") or "",
            "hits": r.get("p_object_hits", ""), "reused": r.get("p_object_reused_calls", ""),
            "status": r.get("status", "")}


def paired(root: Path, t3_label: str) -> list[dict]:
    rows = []
    for rep in (1, 2, 3):
        b, t = arm(root, f"baseline_r{rep}"), arm(root, f"{t3_label}_r{rep}")
        if b and t:
            rows.append({"rep": rep, "tool_reduction_pct": 100 * (1 - t["tool_s"] / b["tool_s"]),
                         "e2e_reduction_pct": 100 * (1 - t["dur_s"] / b["dur_s"]),
                         "baseline_quality": b["quality"], "t3only_quality": t["quality"],
                         "t3only_hits": t["hits"], "t3only_reused": t["reused"]})
    return rows


AUDIT_STATS_RE = re.compile(r"\[p_object\] audit_stats=(\{.*\})\s*$")


def audit_stats_from_log(run_log: Path) -> str | None:
    """The harness prints one `[p_object] audit_stats={...}` line at run end
    (agentbench_probe.py's main()) whenever P_OBJECT is on; None for
    --p-object-mode off, or for a run.log predating that log line. run.log
    holds the whole run_with_gpu_cpu_energy_monitor.py-wrapped invocation's
    stdout+stderr, so the line (if any) is read back from there rather than
    needing its own file."""
    if not run_log.exists():
        return None
    match = None
    with open(run_log, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            found = AUDIT_STATS_RE.search(line)
            if found:
                match = found.group(1)
    return match


def hit_locality(events_path: Path) -> tuple[int, int, dict]:
    """(served web hits, of which the key was first seen in the same task, scope counts)."""
    first_task, same, total, scopes = {}, 0, 0, {}
    with open(events_path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rows.sort(key=lambda r: float(r.get("start_offset_s") or 0))
    for r in rows:
        # the memoizer's per-call record is the "object" event (kind "tool" is the plain tool timing)
        if r.get("kind") != "object" or r.get("p_object_eligible") not in (True, "True"):
            continue
        scope = str(r.get("p_object_scope", ""))
        scopes[scope] = scopes.get(scope, 0) + 1
        key = r.get("p_object_digest")
        task = r.get("sample_key") or r.get("sample_index")
        if r.get("p_object_reused") in (True, "True"):
            total += 1
            same += first_task.get(key) == task
        first_task.setdefault(key, task)
    return total, same, scopes


def main() -> None:
    out = []
    for label, root in (("revised runtime (live)", LIVE), ("original July runs", SUBMITTED)):
        rows = paired(root, "t3only")
        for r in rows:
            out.append({"runs": label, **r})
        if rows:
            tr = sum(r["tool_reduction_pct"] for r in rows) / len(rows)
            er = sum(r["e2e_reduction_pct"] for r in rows) / len(rows)
            print(f"{label:26s} reps={len(rows)} tool-time reduction {tr:5.1f}%  e2e reduction {er:5.1f}%  "
                  f"quality {[r['t3only_quality'] for r in rows]} vs baseline {[r['baseline_quality'] for r in rows]}  "
                  f"served hits {[r['t3only_reused'] for r in rows]}")
    # t3only_noaudit: optional arm, live only -- the original July runs
    # predate it, so there's nothing to compare it against there.
    noaudit_rows = paired(LIVE, "t3only_noaudit")
    for r in noaudit_rows:
        out.append({"runs": "revised runtime (live) [t3only_noaudit]", **r})
    if noaudit_rows:
        tr = sum(r["tool_reduction_pct"] for r in noaudit_rows) / len(noaudit_rows)
        er = sum(r["e2e_reduction_pct"] for r in noaudit_rows) / len(noaudit_rows)
        print(f"{'revised runtime (live) [t3only_noaudit]':26s} reps={len(noaudit_rows)} "
              f"tool-time reduction {tr:5.1f}%  e2e reduction {er:5.1f}%")

    for t3_label in ("t3only", "t3only_noaudit"):
        for rep in (1, 2, 3):
            ev = LIVE / f"{t3_label}_r{rep}" / "results.events.jsonl"
            if ev.exists():
                total, same, scopes = hit_locality(ev)
                if not scopes:
                    # hit_locality reads the memoizer's "object" events, which only the
                    # HotpotQA web tools emit; other cells' served hits are in the paired rows above.
                    print(f"live {t3_label}_r{rep}: task locality n/a (no object-layer events in this cell)")
                    continue
                print(f"live {t3_label}_r{rep}: served hits {total}, first executed in the same task "
                      f"{same}; eligible calls by scope {scopes}")

    # audit_stats(): print whatever the harness itself logged at run end for
    # every live arm directory that exists, however many repeats/arms that
    # turns out to be -- nothing to report if audits were off (p-object-mode
    # off, or P_OBJECT_AUDIT_P=0 as in t3only_noaudit) or the run predates
    # the log line.
    if LIVE.exists():
        for arm_dir in sorted(LIVE.iterdir()):
            stats = audit_stats_from_log(arm_dir / "run.log")
            if stats is not None:
                print(f"live {arm_dir.name}: audit_stats={stats}")

    if out:
        # Previously always true by coincidence (LIVE was the one, already-run
        # live_llmcompiler/ directory); now that LIVE varies with CELL, a cell
        # with original-but-not-yet-live data would have no directory yet.
        LIVE.mkdir(parents=True, exist_ok=True)
        with open(LIVE / "summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
