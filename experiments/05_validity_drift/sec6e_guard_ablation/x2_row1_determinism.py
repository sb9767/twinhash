#!/usr/bin/env python3
"""X2 row 1: argument-only cache poisoning vs. SafeTools + output fingerprint.

Read-only forensic recomputation. Nothing outside PROCESSED/sec6e_guard_ablation/evidence/ is written.

What it does
  1. Rebuilds every (tool, agent, bench) cell of tool_determinism_spectrum.csv from the raw
     traces by calling 01_characterization's tool_determinism.collect() (loaders parse the raw files;
     main() is NOT called, so the paper CSV is untouched).
  2. Re-counts each cell with an independent argument-only-cache loop (_argonly below) and
     asserts it matches replay(); diffs the result against the frozen paper CSV.
  3. Cross-checks the LATS `search` cell straight from the raw AgentBench observe traces
     (no loader), because it is the lower end of the paper's "18-100%" range.
  4. Guard side: (a) SafeTools by profiling = tools whose repeated keys never produced two
     fingerprints in the trace -> poisoned serves 0 by construction; (b) the semantic
     allowlist (class 1 lookup + class 2 compute, declared read-only/deterministic before
     looking at outputs) -> measured mismatches on its hits; (c) for every cell that does
     poison, the 1-based index of the first mismatched hit (how long a profiling pass must
     observe before it catches the tool).

Definitions (identical to common.tool_reuse_replay.replay):
  hit       = input key already cached (argument-only cache would answer)
  mismatch  = hit whose recorded output fingerprint differs from the cached one
  poisoned% = mismatch / hits          (paper Fig. 6 "Poisoned (%)", policy=global)
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_characterization" / "_shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_characterization" / "fig06_tool_determinism"))

from common import figdata as D  # noqa: E402
import tool_determinism as TD  # noqa: E402
import v2_events_to_toolevent as V  # noqa: E402
from common.tool_reuse_replay import (  # noqa: E402
    AGENTBENCH_GLOB, load_agentbench, load_swe_bench_lite, load_tau, replay,
)

OUT = PROCESSED / "sec6e_guard_ablation" / "evidence"
PAPER_CSV = RAW / "figs_paper" / "data" / "tool_determinism_spectrum.csv"


def _argonly(evs, policy: str):
    """Independent re-implementation of the argument-only cache used for the poison count.

    Returns (reads, hits, mismatches, verified, first_mismatch_hit_index or None).
    Keys: task-local key always; plus a domain key when policy == global and epoch == 0
    (same legality rule as replay()). Cache stores the first successful output; a hit never
    refreshes the cache (a real argument-only cache would keep serving the stored bytes)."""
    epoch = defaultdict(int)
    cache: dict[tuple, str] = {}
    reads = hits = mism = ver = 0
    first_bad = None
    for e in evs:
        if e.is_write:
            epoch[e.task_scope] += 1
            continue
        if not e.is_read:
            continue
        reads += 1
        ep = epoch[e.task_scope]
        keys = [("task", e.task_scope, e.tool, e.input_key, ep)]
        if policy == "global" and ep == 0:
            keys.append(("domain", e.share_domain, e.tool, e.input_key, 0))
        fp = next((cache[k] for k in keys if k in cache), None)
        if fp is not None:
            hits += 1
            if fp != e.output_fp:
                mism += 1
                if first_bad is None:
                    first_bad = hits
            else:
                ver += 1
            continue
        if e.success:
            for k in keys:
                cache[k] = e.output_fp
    return reads, hits, mism, ver, first_bad


def _cell_events():
    """Same cell enumeration as tool_determinism.collect(), but keeps the event lists."""
    pools = D.load_pools()
    cells = []
    tau = load_tau()
    for dom, label in (("tau::airline", "τ-airline"), ("tau::retail", "τ-retail")):
        evs = [e for e in tau if e.share_domain == dom]
        for tool in sorted({e.tool for e in evs if e.is_read}):
            cells.append((tool, "τ-bench (ReAct tool agent)", label, evs))
    ab = load_agentbench()
    for tool in sorted({e.tool for e in ab if e.is_read}):
        cells.append((tool, "LATS (tree search)", "HotpotQA", ab))
    sw = load_swe_bench_lite()
    for tool in sorted({e.tool for e in sw if e.is_read}):
        cells.append((tool, "mini-SWE (bash-only)", "SWE-bench Lite", sw))
    for key in ("af_by", "a1_by"):
        for bench, evs in sorted(pools[key].items()):
            for tool in sorted({e.tool for e in evs if e.is_read}):
                cells.append((tool, "AgentFlow (linear planner)", bench, evs))
    for loader, label, benches in ((V.load_abmcts_v2_bench, "AB-MCTS (adaptive branching)",
                                    V.ABMCTS_V2_WORKLOADS),
                                   (V.load_aflow_v2_bench, "AFlow (workflow optimizer)",
                                    V.AFLOW_V2_BENCHES)):
        for bench in benches:
            evs, _ = loader(bench)
            for tool in sorted({e.tool for e in evs if e.is_read}):
                cells.append((tool, label, bench, evs))
    return cells


def _lats_search_raw():
    """LATS `search` straight from raw observe traces (no ToolEvent loader)."""
    first: dict[str, str] = {}
    reads = hits = mism = 0
    files = sorted(glob.glob(AGENTBENCH_GLOB))
    for p in files:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") != "tool" or r.get("is_finish_or_reset"):
                continue
            if str(r.get("name", "search")) != "search":
                continue
            reads += 1
            k = str(r["input_digest"])
            fp = str(r.get("output_digest", ""))
            if k in first:
                hits += 1
                mism += int(first[k] != fp)
            else:
                first[k] = fp
    return {"files": len(files), "reads": reads, "hits": hits, "mismatch": mism,
            "poisoned_pct": round(100 * mism / hits, 1) if hits else None}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # (1) builder recomputation from raw traces
    rows = TD.collect()
    if TD.UNMAPPED:
        raise SystemExit(f"unmapped tools: {sorted(TD.UNMAPPED)}")
    by_cell = {(r["tool"], r["agent_framework"], str(r["benchmark"])): r for r in rows}

    # (2) independent recount + assert against replay()
    out_rows = []
    for tool, agent, bench, evs in _cell_events():
        sub = [e for e in evs if e.tool == tool or e.is_write]
        rd, h, m, v, fb = _argonly(sub, "global")
        g = replay(sub, "global")
        assert (rd, h, m, v) == (g.read_calls, g.hits, g.mismatch_hits, g.verified_hits), (tool, bench)
        rd_t, h_t, m_t, v_t, fb_t = _argonly(sub, "same_task")
        r = by_cell[(tool, agent, str(bench))]
        assert (r["read_calls"], r["naive_hits"], r["mismatch_hits"]) == (rd, h, m), (tool, bench)
        out_rows.append({
            "class_rank": r["class_rank"], "determinism_class": r["determinism_class"],
            "tool": tool, "agent_framework": agent, "benchmark": bench,
            "read_calls": rd, "argkey_hits_global": h, "mismatch_hits_global": m,
            "verified_hits_global": v,
            "poisoned_pct_global": round(100 * m / h, 1) if h else "n/a",
            "first_mismatch_hit_index_global": fb if fb is not None else "",
            "argkey_hits_same_task": h_t, "mismatch_hits_same_task": m_t,
            "poisoned_pct_same_task": round(100 * m_t / h_t, 1) if h_t else "n/a",
        })
    out_rows.sort(key=lambda x: (x["class_rank"], -x["read_calls"]))

    # (3) diff vs frozen paper CSV
    paper = {(p["tool"], p["agent_framework"], p["benchmark"]): p
             for p in csv.DictReader(PAPER_CSV.open(encoding="utf-8-sig")) if p["row_kind"] == "tool_cell"}
    diffs = []
    for o in out_rows:
        p = paper.get((o["tool"], o["agent_framework"], str(o["benchmark"])))
        if p is None:
            diffs.append(f"missing in paper CSV: {o['tool']}/{o['benchmark']}")
            continue
        for a, b in (("read_calls", "read_calls"), ("argkey_hits_global", "naive_hits"),
                     ("mismatch_hits_global", "mismatch_hits"), ("verified_hits_global", "verified_hits")):
            if str(o[a]) != str(p[b]):
                diffs.append(f"{o['tool']}/{o['benchmark']} {b}: recomputed={o[a]} paper={p[b]}")
        if str(o["poisoned_pct_global"]) != str(p["unsafe_if_naive_pct"]):
            diffs.append(f"{o['tool']}/{o['benchmark']} unsafe%: recomputed={o['poisoned_pct_global']} "
                         f"paper={p['unsafe_if_naive_pct']}")

    # class aggregation (hits-weighted, same as builder)
    cls = defaultdict(lambda: {"reads": 0, "hits": 0, "mism": 0, "ver": 0, "cells": 0})
    for o in out_rows:
        c = cls[(o["class_rank"], o["determinism_class"])]
        c["reads"] += o["read_calls"]; c["hits"] += o["argkey_hits_global"]
        c["mism"] += o["mismatch_hits_global"]; c["ver"] += o["verified_hits_global"]; c["cells"] += 1
    classes = [{"class_rank": k[0], "class": k[1], **v,
                "poisoned_pct": round(100 * v["mism"] / v["hits"], 1) if v["hits"] else None}
               for k, v in sorted(cls.items())]

    nondet = [o for o in out_rows if o["class_rank"] >= 3 and o["argkey_hits_global"] > 0]
    poisoning = [o for o in out_rows if o["mismatch_hits_global"] > 0]
    det = [o for o in out_rows if o["class_rank"] in (1, 2)]
    # (4a) SafeTools by profiling: tool cells whose repeats never disagreed
    allow = [o for o in out_rows if o["mismatch_hits_global"] == 0 and o["argkey_hits_global"] > 0]
    excluded = [o for o in out_rows if o["mismatch_hits_global"] > 0]
    summary = {
        "cells": len(out_rows),
        "paper_csv_diffs": diffs,
        "classes": classes,
        "argument_only_cache_all_tools": {
            "hits": sum(o["argkey_hits_global"] for o in out_rows),
            "poisoned_serves": sum(o["mismatch_hits_global"] for o in out_rows)},
        "nondeterministic_cells_with_hits(class3-7)": [
            (o["tool"], o["benchmark"], o["mismatch_hits_global"], o["argkey_hits_global"], o["poisoned_pct_global"])
            for o in nondet],
        "poisoning_cells_range_pct": [min(float(o["poisoned_pct_global"]) for o in poisoning),
                                      max(float(o["poisoned_pct_global"]) for o in poisoning)],
        "poisoning_cells_first_mismatch_hit_index": [
            (o["tool"], o["benchmark"], o["first_mismatch_hit_index_global"], o["argkey_hits_global"])
            for o in poisoning],
        "semantic_allowlist_class1_2": {
            "tools_cells": len(det), "reads": sum(o["read_calls"] for o in det),
            "hits": sum(o["argkey_hits_global"] for o in det),
            "mismatch": sum(o["mismatch_hits_global"] for o in det)},
        "safetools_by_profiling": {
            "allowlisted_cells": len(allow), "excluded_cells": len(excluded),
            "served_hits": sum(o["argkey_hits_global"] for o in allow),
            "poisoned_serves": sum(o["mismatch_hits_global"] for o in allow),
            "verified_hits_forgone_by_exclusion": sum(o["verified_hits_global"] for o in excluded),
            "poisoned_serves_blocked": sum(o["mismatch_hits_global"] for o in excluded)},
        "lats_search_raw_crosscheck": _lats_search_raw(),
    }
    with (OUT / "row1_determinism_cells.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)
    (OUT / "row1_determinism_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
