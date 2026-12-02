#!/usr/bin/env python3
"""M3 -- memory pressure -> recompute loss -- direct recompute (floorless).

An earlier version only read RAW/b1_placement_sim/b1_capacity_curve.csv (precomputed,
with a 4096-byte capacity floor baked in). This version switches to the same convention a
sibling figure (the planner-size scaling figure) uses: simulate()/unique_footprint() are
called directly at build time, with a floorless cap = max(int(fp*frac), 1) (the same
constant expression that figure uses -- the 4096B floor was already judged, when that
figure adopted this convention, to be an artifact that artificially flattens a
small-footprint workload; see that figure's own docstring).

3 curves (all the same engine, the same 9-point fraction sweep -- identical to the old
b1_capacity_curve.csv and scan_m3_candidates.py::CAPACITY_FRACS:
(0.001,0.005,0.01,0.05,0.1,0.25,0.5,1.0,2.0)):

  1. tau-bench -- tau's entire historical set (airline+retail combined), via
     figdata.py's load_tau(). Floorless, so the low-capacity end (frac=0.001) drops lower
     than the earlier floored value (hit 11.39%) -- measured: hit 7.43%, loss 71.97% (see
     build()'s own printed log).

  2. HotpotQA (LATS) -- **replaced with a new trace**: RAW/unified_energy_pairs/
     lats_hotpotqa/observe/results.events.jsonl (agent_key="lats_hotpotqa",
     n_events=406, footprint=94,920B). The loader reuses
     _shared/scan_m3_candidates.py::load_object_trace_group(). This replaces the earlier codex LATS trace (33KB, where 5
     of 9 sweep points were flattened by the 4096B floor and came out completely flat).
     The new trace is confirmed, floorless, to increase hit% monotonically from 0.0%
     (frac=0.001) to 55.67% (frac=1.0) (= loss decays monotonically the other way, 55.67%
     -> 0%).

  3. AgentFlow (7B, all benchmarks) -- the "little to lose" control group, kept as-is.
     Source: figdata.py's AGENTFLOW_E1_TRACE (=af7, the identical trace as the old
     b1_capacity_curve.csv's agentflow_7b_planner row). Loss stays <=1.65% across the
     whole range, so the "there is almost nothing to lose in the first place" control
     character is preserved even floorless (only a small numeric shift: the old floored
     max of 0.55% becomes a floorless max of 1.65%, only at the frac=0.001 point).

  4. HumanEval (LATS) -- added to complete the 3 winning tool classes (tau, HotpotQA
     (LATS), HumanEval (LATS)). Pools 3 traces (all agent_key "lats_humaneval", reusing
     load_object_trace_group() as-is):
       - RAW/e9_t0_matrix/lats_humaneval/baseline_r1/results.events.jsonl (n=58)
       - RAW/e9_t0_matrix/lats_humaneval/baseline_r2/results.events.jsonl (n=58)
       - RAW/unified_matrix_14b/P_Object_observe_raw.events.jsonl's
         agent_key=="lats_humaneval" slice (n=78, the same raw source M1/M2 use)
     Run-boundary tagging (the same intent as figdata.py's own _tagged(), but a different
     scope -- see _run_tagged() below): the three sources are different process runs
     (independent runs), so one must never be mistaken for "reusing" another's objects.
     figdata.py's _tagged() only tags share_domain, but this loader
     (scan_m3_candidates.load_object_trace_group, the agentbench_object_trace_v1 schema)
     has sample_key as an empty string in all three sources and no question_digest field
     at all (confirmed directly), so task_scope is effectively constant too
     (f"{agent_key}::{run_dir}::unknown") -- placement_sim.simulate() checks the "task" key
     (by task_scope) before the "domain" key (by share_domain), so tagging only
     share_domain would let a task_scope collision defeat the domain tagging. So
     _run_tagged() tags both.
     Double-logging pre-check (checking for the same bare-string-vs-dict-args input
     double-logging pattern found in llmcompiler_humaneval/math): directly inspecting the
     raw JSON of all three sources found none (_check_no_double_logging() reconfirms this
     on every build -- if it ever appears, it stops the build with an assert, rather than
     silently producing a wrong number).
     Measured result: pooled footprint 6,798B (much smaller than the other two measured
     curves -- tau 605KB, HotpotQA (LATS) 94,920B), hit_at_100%=8.76% (low), and loss is
     completely flat at 0% from frac>=0.05 onward (= this workload is unaffected by
     pressure even with a tiny absolute capacity -- "almost nothing to lose," similar in
     direction to the AgentFlow control group but different in mechanism: AgentFlow simply
     has few identity hits to begin with (little reuse opportunity), while HumanEval
     (LATS) has a real identity-hit ceiling (8.76%) but needs only a tiny absolute number
     of bytes to fill it). Plotted and reported at its measured value, unmodified (whether
     to include it in the headline is a judgment call for the paper, not this script).

y = known reuse lost to recompute (%) = evicted_identity_pct = 100 * evicted_identity_hits
/ reads (same definition as before -- taken directly from placement_sim.simulate()'s own
return value, no separate redefinition).

CSV columns: known_but_lost_pct/retainable_fraction_pct (kept as the existing column names,
for plotting backward compatibility) + capacity_frac/capacity_bytes/footprint_bytes/reads/
resident_hit_pct (new diagnostic columns) + old_4096_floor_would_apply (whether the old
4096B floor would actually have kicked in at this point, as a bool -- for audit; in the
current data this is only True for the 9 low-capacity points (each workload's frac
0.001/0.005/0.01), and this column lets anyone confirm the other 18 points were unaffected
by this floorless change either way).

  5. AB-MCTS/AFlow (v2 data, new -- replacing the earlier "AB-MCTS/AFlow cannot be added"
     verdict): that earlier verdict was based on the older traces (RAW/abmcts_probe/,
     RAW/e10_aflow_t0/) having no output digest/bytes/timestamp at all (a schema already
     confirmed by M1/E2). The v2 campaigns' (RAW/e10_aflow_v2/, RAW/abmcts_probe_v2/)
     tool_events.jsonl measures and records these fields (input_digest/output_digest/
     output_bytes/elapsed_s/mismatch, a 14-field schema) -- so the ToolEvent
     placement_sim.simulate() needs can finally be built. v2_events_to_toolevent.py
     (new) handles that conversion (see that module's own docstring for the field-mapping
     table). Only baseline_r1+r2 (mode=="observe", pure observation with the cache
     disabled -- the same convention HotpotQA (LATS)'s "observe" source selection above
     uses) are used; joint_r* (mode=="memoize", cache enabled) is not.

     task_scope handling differs per system (full detail in v2_events_to_toolevent.py's
     own docstring, summarized here): AB-MCTS recovers the real episode boundary by
     matching task_index from the same directory's results.events.jsonl to
     tool_events.jsonl by order (verified across all 12 run directories -- the count and
     tool-name sequence match exactly in every file). AFlow has no task-boundary field in
     tool_events.jsonl or anywhere else in the same directory (round_N/*.csv has a
     per-sample score, but no shared key to join it to tool_events.jsonl, confirmed
     directly), so the entire run is treated as one task_scope -- the STYLE label below,
     "AFlow (per-run reuse, lower bound)," states this directly: this curve only measures a
     **lower bound** on reuse distance (it cannot distinguish within-episode reuse from
     reuse across several samples of the same run), with no overclaiming. AB-MCTS, in
     contrast, has actually been verified -- the same_task and global policies give
     identical hit counts across all 5 tool_classes (reconfirmed by running
     v2_events_to_toolevent.py's own self-check directly), meaning the measured reuse is
     essentially all within-episode, so its label is distinguished as "AB-MCTS (task
     boundary recovered)," stating this verified fact.

     Measured (both pooling baseline_r1+r2, floorless 9-point sweep): AB-MCTS
     footprint=128,737B, hit% (frac=1.0)=76.97% -> hit% (frac=0.001)=29.87% (loss 47.10%),
     monotonic decay. AFlow footprint=92,652B, hit% (frac=1.0)=38.35% -> hit%
     (frac=0.001)=24.72% (loss 13.64%), monotonic decay. Both are curves genuinely
     sensitive to pressure, like tau-bench/HotpotQA (LATS) (a different pattern from the
     AgentFlow control group's "almost nothing to lose in the first place") -- so all 6
     curves are shown.

"""
from __future__ import annotations

import json
import sys
from dataclasses import replace as _dcreplace
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402
from common.figdata import load_pools  # noqa: E402
from common.placement_sim import simulate, unique_footprint  # noqa: E402
from common.figstyle import OI, W, save, write_csv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))  # experiments/01_characterization/_shared/
from scan_m3_candidates import load_object_trace_group  # noqa: E402
from v2_events_to_toolevent import load_abmcts_v2_all, load_aflow_v2_all  # noqa: E402

OUT_DIR = PROCESSED / "fig07_memory_pressure"

# Same 9-point sweep as the old b1_capacity_curve.csv / scan_m3_candidates.py::CAPACITY_FRACS.
FRACS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
OLD_FLOOR_BYTES = 4096  # the old b1/placement-gain floor -- not used in the computation, only reflected in the audit column (old_4096_floor_would_apply)

LATS_TRACE_GLOB = str(RAW / "unified_energy_pairs" / "lats_hotpotqa" / "observe" / "results.events.jsonl")

# HumanEval (LATS) -- pools 3 sources (see module docstring, "4. HumanEval (LATS)"). (path,
# agent_key, run_tag) -- run_tag is used by _run_tagged() to tag share_domain/task_scope.
HUMANEVAL_LATS_SOURCES: list[tuple[Path, str, str]] = [
    (RAW / "e9_t0_matrix" / "lats_humaneval" / "baseline_r1" / "results.events.jsonl",
     "lats_humaneval", "e9_baseline_r1"),
    (RAW / "e9_t0_matrix" / "lats_humaneval" / "baseline_r2" / "results.events.jsonl",
     "lats_humaneval", "e9_baseline_r2"),
    (RAW / "unified_matrix_14b" / "P_Object_observe_raw.events.jsonl",
     "lats_humaneval", "unified_matrix_14b"),
]

# (color, marker, linestyle) -- keeps the same visual language as the original NAMES dict
STYLE = {
    "τ-bench": (OI["verm"], "o", "-"),
    "HotpotQA (LATS)": (OI["orange"], "s", "-"),
    "HumanEval (LATS)": (OI["green"], "D", "-"),
    "AgentFlow (contrast: low-reuse workload — little to lose)": (OI["gray"], "^", "--"),
    "AB-MCTS (task boundary recovered)": (OI["blue"], "v", "-"),
    "AFlow (per-run reuse, lower bound)": (OI["pink"], "P", "-"),
}


def _run_tagged(events: list, run: str) -> list:
    """Same intent as figdata.py::_tagged() (tagging a run boundary when pooling, so
    different process runs are never mistaken for "reusing" each other), but unlike
    _tagged() (which only tags share_domain), this also tags task_scope -- the reason is
    in the module docstring's "4. HumanEval (LATS)" paragraph (in short: this loader's
    task_scope is effectively constant, so tagging only share_domain would let
    placement_sim.simulate()'s "task" key defeat the domain tagging)."""
    return [_dcreplace(e, share_domain=f"{run}::{e.share_domain}", task_scope=f"{run}::{e.task_scope}")
            for e in events]


def _check_no_double_logging(path: Path, agent_key: str, label: str) -> None:
    """Pre-checks for the execute-style double-logging pattern (input as bare-string vs
    dict-args, or output as bare vs blob dict) -- the same pattern actually found in
    llmcompiler_humaneval/llmcompiler_math -- confirming directly from the raw JSON whether
    this source has it too (ToolEvent only carries input_digest, not input_preview, so this
    check is only possible at the raw level, before load_object_trace_group() collapses it
    to a digest). All three of these sources were confirmed to have none, and this assert
    reconfirms that on every build (so a future data change cannot silently produce a wrong
    number -- if one ever does show up, a collapsing step using
    analyze_math_dup_audit.py's pairing method would need to be added; not implemented
    here since it was not needed at integration time)."""
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    real = [r for r in rows if r.get("kind") == "tool" and not r.get("is_finish_or_reset")
            and r.get("agent_key") == agent_key]
    dict_args = sum(1 for r in real if r.get("input_preview", "").startswith('{"args"'))
    blob_out = sum(1 for r in real if r.get("output_preview", "").startswith('{"done"'))
    print(f"    double-logging check [{label}]: n={len(real)} dict_args_input={dict_args} blob_output={blob_out}")
    assert dict_args == 0 and blob_out == 0, (
        f"{label}: double-logging detected (dict_args={dict_args}, blob={blob_out}) among "
        f"{len(real)} events -- collapse before pooling (see analyze_math_dup_audit.py's "
        "pairing method), not implemented here since it wasn't needed at integration time")


def _curve(label: str, events: list) -> list[dict]:
    fp = unique_footprint(events)
    rows = []
    for frac in FRACS:
        cap = max(int(fp * frac), 1)  # floorless -- same convention as the planner-size scaling figure (no 4096B floor)
        s = simulate(events, [("DRAM", cap)])
        reads = s["reads"]
        hit_pct = round(100 * s["resident_hits"] / reads, 2) if reads else 0.0
        lost_pct = round(100 * s["evicted_identity_hits"] / reads, 2) if reads else 0.0
        rows.append({
            "workload": label, "retainable_fraction_pct": round(frac * 100, 4),
            "known_but_lost_pct": lost_pct,
            "capacity_frac": frac, "capacity_bytes": cap, "footprint_bytes": fp,
            "reads": reads, "resident_hit_pct": hit_pct,
            "old_4096_floor_would_apply": int(fp * frac) < OLD_FLOOR_BYTES,
        })
    return rows


def build(tau_events: list, af7_events: list) -> list[dict]:
    lats_by_agent = load_object_trace_group(LATS_TRACE_GLOB, "grandparent")
    lats_events = lats_by_agent["lats_hotpotqa"]
    print(f"HotpotQA (LATS) new trace: n_events={len(lats_events)} "
          f"footprint={unique_footprint(lats_events)}B (expected 406 / 94920B)")

    # HumanEval (LATS) -- pools 3 sources, run-boundary tagged (see module docstring, "4.
    # HumanEval (LATS)").
    print("HumanEval (LATS) pooling 3 sources (run-tagged, see module docstring):")
    humaneval_events: list = []
    for path, agent_key, run_tag in HUMANEVAL_LATS_SOURCES:
        _check_no_double_logging(path, agent_key, run_tag)
        by_agent = load_object_trace_group(str(path), "stem")
        src_events = by_agent.get(agent_key, [])
        print(f"    [{run_tag}] {path.relative_to(RAW)}: n_events={len(src_events)}")
        humaneval_events += _run_tagged(src_events, run_tag)
    print(f"    pooled: n_events={len(humaneval_events)} footprint={unique_footprint(humaneval_events)}B")

    # AB-MCTS/AFlow (v2 data, new -- see module docstring, "5. AB-MCTS/AFlow"). The adapter
    # returns baseline_r1+r2 (observe), pooled across all 3 benches -- the run boundary is
    # already baked into share_domain by the adapter at load time (no post-hoc tagging like
    # _run_tagged() needed).
    abmcts_v2_events, abmcts_v2_audits = load_abmcts_v2_all()
    aflow_v2_events, aflow_v2_audits = load_aflow_v2_all()
    for label, audits, events in (("AB-MCTS", abmcts_v2_audits, abmcts_v2_events),
                                   ("AFlow", aflow_v2_audits, aflow_v2_events)):
        n_raw = sum(a["n_raw"] for a in audits)
        n_err = sum(a["n_excluded_error"] for a in audits)
        print(f"{label} v2 adapter: {len(audits)} files raw={n_raw} excluded_error={n_err} "
              f"converted={len(events)} footprint={unique_footprint(events)}B")

    workloads = {
        "τ-bench": tau_events,
        "HotpotQA (LATS)": lats_events,
        "HumanEval (LATS)": humaneval_events,
        "AgentFlow (contrast: low-reuse workload — little to lose)": af7_events,
        "AB-MCTS (task boundary recovered)": abmcts_v2_events,
        "AFlow (per-run reuse, lower bound)": aflow_v2_events,
    }

    rows: list[dict] = []
    for label, events in workloads.items():
        curve = _curve(label, events)
        rows += curve
        lost = [r["known_but_lost_pct"] for r in curve]
        monotonic = all(a >= b - 1e-9 for a, b in zip(lost, lost[1:]))
        print(f"{label:62s} footprint={curve[0]['footprint_bytes']:>7}B reads={curve[0]['reads']:>6} "
              f"loss(frac=0.001->2.0)={lost[0]:6.2f}%->{lost[-1]:6.2f}% monotonic_nonincreasing={monotonic}")
        for r in curve:
            print(f"    frac={r['capacity_frac']:<6} cap={r['capacity_bytes']:<8} "
                  f"hit={r['resident_hit_pct']:6.2f}% lost={r['known_but_lost_pct']:6.2f}% "
                  f"old_4096_floor_would_apply={r['old_4096_floor_would_apply']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR, "m3_pressure_to_loss", rows)

    fig, ax = plt.subplots(figsize=(W, 2.0))
    for label, (color, marker, ls) in STYLE.items():
        sub = [r for r in rows if r["workload"] == label]
        # line break only in the legend (the CSV/matching workload string stays one line)
        disp_label = label.replace(" (contrast", "\n(contrast")
        ax.plot([r["retainable_fraction_pct"] for r in sub],
                [r["known_but_lost_pct"] for r in sub],
                color=color, marker=marker, ms=3.5, lw=1.5, ls=ls, label=disp_label)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Retainable footprint (%)  →  memory pressure")
    ax.set_ylabel("Known reuse lost\nto recompute (%)")
    ax.set_ylim(0, 80)
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.set_title("Under pressure, known reuse is lost to recompute\n(direct recompute, floorless)",
                 fontsize=8.3)
    fig.text(0.01, -0.20,
              "Floorless: cap = max(int(footprint×frac), 1), no 4096B floor (matches the "
              "planner-size scaling figure's convention). "
              "HotpotQA (LATS) uses a new trace (RAW/unified_energy_pairs/"
              "lats_hotpotqa/observe/results.events.jsonl, 406 events, 94,920B footprint), "
              "replacing the earlier ~33KB trace whose small footprint let the old 4096B floor "
              "collapse 5 of 9 sweep points into one flat value. HumanEval (LATS) pools 3 "
              "independent runs (194 events, 6,798B footprint, run-boundary-tagged so they "
              "can't \"reuse\" across each other) -- hit ceiling is only 8.76% (vs 79.4% τ / "
              "55.67% HotpotQA), so the curve is low and flat by construction, not a "
              "pressure-sensitivity finding.",
              fontsize=4.5, color=OI["gray"], ha="left", wrap=True)
    fig.text(0.01, -0.44,
              "AB-MCTS/AFlow (v2 campaign, v2_events_to_toolevent.py) pool baseline_r1+r2 "
              "(observe mode), run-tagged. AB-MCTS recovers real episode boundaries via "
              "results.events.jsonl's task_index (order-matched, exact on all 12 run dirs); "
              "same_task/global policies give identical hit counts on every tool_class, "
              "confirming the measured reuse is entirely within-episode. AFlow has no "
              "task-boundary field in its logs, so task_scope=share_domain=the whole run (1 "
              "scope) -- its curve is a lower bound only, unable to distinguish within-episode "
              "from cross-sample reuse.",
              fontsize=4.5, color=OI["gray"], ha="left", wrap=True)
    save(OUT_DIR, fig, "m3_pressure_to_loss")
    return rows


if __name__ == "__main__":
    pools = load_pools()
    build(pools["tau"], pools["af7"])
