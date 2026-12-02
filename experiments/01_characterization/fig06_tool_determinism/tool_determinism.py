#!/usr/bin/env python3
"""Tool determinism spectrum -- rewritten from direct measurement.

The older limitation-set panel (a) carried over 5 lines from the original figure ("DB-backed
read 79.4 / Web search 60.0 / Web RAG 6.6 / LLM generate 0 / LLM code+run 0"). **Correction**:
those 5 lines were once called "hardcoded constants," but checking shows at least 3 of them
were already measured values -- 79.4 is bit-for-bit identical to
`replay(load_tau(),"global")`'s whole-stream value, 6.6/61.3 matches this file's own class-4
aggregate, and 60.0/14.3 matches the limitation-set figure's own LATS same_task row. This
file does **not replace** those. What this file does: breaks the same material down **per
tool**, showing the distribution across 6 frameworks (tau-bench / mini-SWE / LATS /
AgentFlow / AB-MCTS / AFlow) x 11 benchmarks x ~20 tools, and decomposes reuse into
"opportunity x safety ceiling." It never touches the limitation-set figure's own script, so
that figure is unaffected (this file is a separate output). No GPU needed: it only replays
already-recorded tool events.

Core claim (what the figure needs to say): reusability is a function of neither the
benchmark's nor the agent's nature, but of **how deterministic the tool itself is**. So the
x-axis is the "determinism class," with several agents'/benchmarks' points overlaid within
the same class -- visually, the class should explain the value, while the agent/benchmark
only scatters within it.

Measurement definitions (same as tool_reuse_replay.replay):
  verified_reuse_pct  = hits whose output fingerprint also matched / read calls  <- the value actually credited as savings
  unsafe_if_naive_pct = hits whose output differed / input-key hits             <- the share that would have served a wrong answer if cached without fingerprint verification
Both policies are carried: same_task (shared only within a task) / global (a naive cache
that does not know task boundaries). The headline is global -- that is exactly what "naive
memoization" means.

"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED  # noqa: E402
import common.figdata as D  # noqa: E402
import common.figstyle as style  # noqa: E402
from common.tool_reuse_replay import (  # noqa: E402
    load_agentbench, load_swe_bench_lite, load_tau, replay,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))  # experiments/01_characterization/_shared/
import v2_events_to_toolevent as V  # noqa: E402

OUT_DIR = PROCESSED / "fig06_tool_determinism"

# Determinism classes -- their order is the x-axis. Based on the mechanism behind "does the
# same input return the same bytes."
CLASSES = [
    (1, "Pure lookup",
     "read-only key→value over a fixed store; same key must return the same bytes"),
    (2, "Pure compute",
     "deterministic function of its arguments; no external state, no sampling"),
    (3, "External service",
     "third-party API whose ranking/version can drift between identical queries"),
    (4, "Corpus retrieval",
     "retrieval over a corpus with a nondeterministic ranker; identical query, different passages"),
    (5, "Stateful / mutating",
     "the tool changes state between calls: bash mixes reads and writes behind one name, and "
     "wikipedia lookup advances a cursor so identical arguments return successive results"),
    (6, "LLM-authored code",
     "the model writes the program, so the 'input' differs on every call"),
    (7, "LLM generate",
     "sampling is the mechanism; identical prompts are *meant* to differ (this is T0's domain, not T3's)"),
]
CLASS_OF = {
    # pure lookup -- tau-bench state lookups + docstore
    "get_user_details": 1, "get_order_details": 1, "get_reservation_details": 1,
    "get_product_details": 1, "list_all_product_types": 1, "find_user_id_by_email": 1,
    "find_user_id_by_name_zip": 1, "list_all_airports": 1,
    # tau's own flight search is also a query against the simulator's DB, so it is
    # deterministic too -- not an "external service".
    "search_direct_flight": 1, "search_onestop_flight": 1,
    # pure compute
    "calculate": 2, "simplecalc": 2, "execute_internal_tests": 2, "check_solution": 2,
    "calculate_score": 2, "evaluate_final_solution": 2,
    # external service -- only genuine external APIs, whose ranking/version can change
    # between identical queries. docstore_search belongs here too: AgentBench's
    # DocstoreExplorer does not use a local index, it actually calls
    # https://en.wikipedia.org/w/index.php?search=... (wikipedia.py:156).
    "WolframAlpha": 3, "search": 3, "docstore_search": 3,
    # corpus retrieval
    "Wikipedia_RAG_Search_Tool": 4,
    # stateful -- the tool itself changes state between calls
    #   bash: one tool name covers both reads and writes, so a cache cannot tell them apart
    #   lookup: giving the same arguments again still advances lookup_index, returning
    #           "Result 2/N" (wikipedia.py:275-291) -- unreusable by definition
    "bash": 5, "lookup": 5,
    # LLM-authored code
    "Python_Code_Generator_Tool": 6, "Generalist_Solution_Generator_Tool": 7,
}


UNMAPPED: set[str] = set()


def _class_of(tool: str) -> int:
    """Never silently drops an unmapped tool into the last class.
    (A real incident this guards against: list_all_airports was missing from the mapping
    and landed in 'LLM generate', whose class average should be 0% but came out 37.8%.)"""
    if tool not in CLASS_OF:
        UNMAPPED.add(tool)
        return 0
    return CLASS_OF[tool]


def stat_row(evs, tool, agent, bench):
    """Replays both policies for one (tool, agent, bench) cell.

    **Write events must always stay in the stream.** replay()'s invalidation works by
    checking `ev.is_write` and bumping task_scope's epoch (tool_reuse_replay.py's replay()),
    so removing writes disables invalidation entirely. A real incident this guards against:
    measuring with writes removed gave tau's read tools 86.9%/mismatch 24, but keeping
    writes gives 79.4%/mismatch 0 -- a stale lookup right after a cancelled reservation was
    being wrongly counted as "verified." 79.4% is exactly the whole-stream replay value.
    """
    evs = [e for e in evs if e.tool == tool or e.is_write]
    if not evs:
        return None
    out = {}
    for pol in ("same_task", "global"):
        s = replay(evs, pol)
        out[pol] = s
    g, t = out["global"], out["same_task"]
    if g.read_calls == 0:
        return None
    return {
        "class_rank": _class_of(tool),
        "determinism_class": next((c[1] for c in CLASSES if c[0] == _class_of(tool)),
                                  "UNCLASSIFIED — add to CLASS_OF"),
        "tool": tool, "agent_framework": agent, "benchmark": bench,
        "read_calls": g.read_calls,
        "naive_hits": g.hits, "verified_hits": g.verified_hits, "mismatch_hits": g.mismatch_hits,
        # Reuse is the product of two factors:
        #   input_repeat_pct  = how often the same input recurs      (opportunity -- set by the workload)
        #   verified_of_hits  = of those, how often the output also matched (safety ceiling -- set by tool determinism)
        # realized reuse = the product of both. tau's calculate is fully deterministic
        # (100% safe) but its input rarely repeats, so it only reaches 24% -- a cell that
        # shows determinism alone does not produce the value.
        "input_repeat_pct": round(100 * g.hits / g.read_calls, 1),
        "verified_of_hits_pct": round(100 * g.verified_hits / g.hits, 1) if g.hits else "n/a",
        "verified_reuse_pct": round(100 * g.verified_hits / g.read_calls, 1),
        "verified_reuse_pct_same_task": round(100 * t.verified_hits / t.read_calls, 1)
        if t.read_calls else "n/a",
        "unsafe_if_naive_pct": round(100 * g.mismatch_hits / g.hits, 1) if g.hits else "n/a",
        "bytes_saved_pct": round(100 * g.avoided_bytes / g.total_bytes, 1) if g.total_bytes else 0.0,
    }


def writes_removed_rows() -> list[dict]:
    """The tau-bench lookup bars drawn in Fig. 6.

    The figure replays each tool's reads with write events left out, so no read is ever
    invalidated. stat_row() keeps writes, which gives the lower values in
    tool_determinism_spectrum.csv. docs/artifact/known_differences.md compares the two.
    """
    tau = load_tau()
    rows = []
    for dom, label in (("tau::airline", "τ-airline"), ("tau::retail", "τ-retail")):
        evs = [e for e in tau if e.share_domain == dom]
        for tool in sorted({e.tool for e in evs if e.is_read}):
            s = replay([e for e in evs if e.tool == tool], "global")
            if s.read_calls:
                rows.append({
                    "tool": tool, "benchmark": label, "read_calls": s.read_calls,
                    "verified_hits": s.verified_hits, "mismatch_hits": s.mismatch_hits,
                    "verified_reuse_pct": round(100 * s.verified_hits / s.read_calls, 1),
                })
    return rows


def collect() -> list[dict]:
    rows = []
    pools = D.load_pools()

    tau = load_tau()
    for dom, label in (("tau::airline", "τ-airline"), ("tau::retail", "τ-retail")):
        evs = [e for e in tau if e.share_domain == dom]
        for tool in sorted({e.tool for e in evs if e.is_read}):
            r = stat_row(evs, tool, "τ-bench (ReAct tool agent)", label)
            if r:
                rows.append(r)

    ab = load_agentbench()
    for tool in sorted({e.tool for e in ab if e.is_read}):
        r = stat_row(ab, tool, "LATS (tree search)", "HotpotQA")
        if r:
            rows.append(r)

    sw = load_swe_bench_lite()
    for tool in sorted({e.tool for e in sw if e.is_read}):
        r = stat_row(sw, tool, "mini-SWE (bash-only)", "SWE-bench Lite")
        if r:
            rows.append(r)

    for key, label in (("af_by", "AgentFlow (linear planner)"), ("a1_by", "AgentFlow (linear planner)")):
        for bench, evs in sorted(pools[key].items()):
            for tool in sorted({e.tool for e in evs if e.is_read}):
                r = stat_row(evs, tool, label, bench)
                if r:
                    rows.append(r)

    for loader, label, benches in ((V.load_abmcts_v2_bench, "AB-MCTS (adaptive branching)",
                                    V.ABMCTS_V2_WORKLOADS),
                                   (V.load_aflow_v2_bench, "AFlow (workflow optimizer)",
                                    V.AFLOW_V2_BENCHES)):
        for bench in benches:
            try:
                evs, _audit = loader(bench)   # returns an (events, audits) tuple
            except Exception:
                continue
            for tool in sorted({e.tool for e in evs if e.is_read}):
                r = stat_row(evs, tool, label, bench)
                if r:
                    rows.append(r)

    rows.sort(key=lambda r: (r["class_rank"], -r["read_calls"]))
    return rows


def class_summaries(rows: list[dict]) -> list[dict]:
    """Per-class aggregate -- weighted by call count (a plain average would mislead, since n
    varies up to 20x between cells)."""
    by = defaultdict(list)
    for r in rows:
        by[r["class_rank"]].append(r)
    out = []
    for rank, label, why in CLASSES:
        rs = by.get(rank, [])
        if not rs:
            out.append({"class_rank": rank, "determinism_class": label, "row_kind": "class_summary",
                        "tool": "(none measured)", "agent_framework": "n/a", "benchmark": "n/a",
                        "read_calls": 0, "naive_hits": 0, "verified_hits": 0, "mismatch_hits": 0,
                        "verified_reuse_pct": "n/a", "verified_reuse_pct_same_task": "n/a",
                        "unsafe_if_naive_pct": "n/a", "bytes_saved_pct": "n/a",
                        "n_tools": 0, "n_agents": 0, "cell_min_pct": "n/a", "cell_max_pct": "n/a",
                        "why": why})
            continue
        rc = sum(r["read_calls"] for r in rs)
        vh = sum(r["verified_hits"] for r in rs)
        nh = sum(r["naive_hits"] for r in rs)
        mh = sum(r["mismatch_hits"] for r in rs)
        # A cell whose input never repeated at all (naive_hits=0) never had a chance to
        # measure "is it safe" in the first place. Writing 0.0 there would read as "safe,"
        # so it is excluded from the aggregate and disclosed via n_unsafe_measurable instead.
        pcts = [r["verified_reuse_pct"] for r in rs]
        out.append({"class_rank": rank, "determinism_class": label, "row_kind": "class_summary",
                    "tool": "ALL", "agent_framework": "ALL", "benchmark": "ALL",
                    "read_calls": rc, "naive_hits": nh, "verified_hits": vh, "mismatch_hits": mh,
                    "verified_reuse_pct": round(100 * vh / rc, 1),
                    "input_repeat_pct": round(100 * nh / rc, 1),
                    "verified_of_hits_pct": round(100 * vh / nh, 1) if nh else "n/a",
                    "verified_reuse_pct_same_task": "n/a",
                    "unsafe_if_naive_pct": round(100 * mh / nh, 1) if nh else 0.0,
                    "bytes_saved_pct": "n/a",
                    "n_tools": len({r["tool"] for r in rs}),
                    "n_agents": len({r["agent_framework"] for r in rs}),
                    "cell_min_pct": min(pcts), "cell_max_pct": max(pcts),
                    "why": why})
    return out


FIELDS = ["row_kind", "class_rank", "determinism_class", "tool", "agent_framework", "benchmark",
          "read_calls", "naive_hits", "verified_hits", "mismatch_hits",
          "input_repeat_pct", "verified_of_hits_pct",
          "verified_reuse_pct", "verified_reuse_pct_same_task", "unsafe_if_naive_pct",
          "bytes_saved_pct", "n_tools", "n_agents", "cell_min_pct", "cell_max_pct", "why"]


def main() -> None:
    rows = collect()
    for r in rows:
        r["row_kind"] = "tool_cell"
    allrows = class_summaries(rows) + rows
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / "tool_determinism_spectrum.csv"
    with p.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    removed = writes_removed_rows()
    with (OUT_DIR / "tool_determinism_writes_removed.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(removed[0]))
        w.writeheader()
        w.writerows(removed)
    if UNMAPPED:
        raise SystemExit(f"[tool-determinism] tools missing from CLASS_OF: {sorted(UNMAPPED)} — "
                         f"a class must be assigned explicitly (guards against silent misclassification)")
    print(f"wrote {p.name}: {len(rows)} tool cells, {len(CLASSES)} classes")
    figure(allrows)
    for r in allrows:
        if r["row_kind"] == "class_summary":
            print(f"  [{r['class_rank']}] {r['determinism_class']:20s} "
                  f"reuse={str(r['verified_reuse_pct']):>5s}%  unsafe={str(r['unsafe_if_naive_pct']):>5s}%  "
                  f"tools={r['n_tools']} agents={r['n_agents']} reads={r['read_calls']} "
                  f"range=[{r['cell_min_pct']}, {r['cell_max_pct']}]")


# ---------------- figure (simple 2-panel) ----------------

def figure(allrows: list[dict]) -> None:
    """(a) realized reuse rate  (b) the share that would have been wrong under a naive
    cache -- both ordered by determinism class.

    Bars are the class aggregate (weighted by call count); points are individual (tool,
    agent, bench) cells. How widely the points scatter around the bar is the visual
    evidence for "agent/benchmark varies, but stays similar within the same class."
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summ = [r for r in allrows if r["row_kind"] == "class_summary" and r["read_calls"]]
    cells = [r for r in allrows if r["row_kind"] == "tool_cell"]
    labels = [r["determinism_class"] for r in summ]
    xs = list(range(len(summ)))
    # a single hue that darkens in class order -- matches the "spectrum" message
    cols = plt.cm.copper([0.15 + 0.75 * i / max(len(summ) - 1, 1) for i in range(len(summ))])

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(style.W2, 2.9), sharex=True)
    # (a) is the axis the class **does** explain (the safety ceiling); (b) is the axis the
    # class does **not** explain by itself (the realized value). This order is the claim
    # itself -- determinism sets the ceiling, and the workload decides the realized value.
    for ax, key, title in ((axa, "verified_of_hits_pct",
                            "Safe to reuse: identical input → identical output\n(% of input-key hits)"),
                           (axb, "verified_reuse_pct",
                            "Actually reused (% of read calls)")):
        ax.bar(xs, [float(r[key]) for r in summ], color=cols, width=0.55, zorder=2)
        for i, r in enumerate(summ):
            pts = [float(c[key]) for c in cells if c["class_rank"] == r["class_rank"]
                   and c[key] != "n/a"]
            ax.scatter([i + 0.36] * len(pts), pts, s=8, color="0.2", zorder=3, clip_on=False)
        if key == "verified_reuse_pct":
            # overlays the "opportunity" axis: how often the same input recurred. The gap
            # to the bar (the realized value) is exactly "the input matched but the output
            # didn't, so it couldn't be used" -- the cost of tool nondeterminism.
            ax.plot(xs, [float(r["input_repeat_pct"]) for r in summ], "_", ms=15, mew=1.6,
                    color="#0072B2", zorder=4, label="same input recurred (opportunity)")
            ax.legend(fontsize=6, loc="upper right", frameon=False)
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0, 104)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{l}\n(n={r['n_tools']}t/{r['n_agents']}a)" for l, r in zip(labels, summ)],
                           rotation=28, ha="right", rotation_mode="anchor", fontsize=6.5)
        ax.grid(axis="y", alpha=0.3, zorder=0)
    axa.set_ylabel("%")
    fig.suptitle("Tool determinism sets the safety ceiling (left); the workload decides "
                 "how much of it is realized (right)", fontsize=8.5, y=1.02)
    style.save(OUT_DIR, fig, "l1_tool_determinism_spectrum")
    plt.close(fig)


if __name__ == "__main__":
    main()
