#!/usr/bin/env python3
"""Six-table layer breakdown: tool-layer / gpu-layer / total x time / energy.

Builds six files under results/processed/fig12_reduction/:
  tool_layer_time_saving.csv    -- sum elapsed(verified-hit reads)/sum elapsed(eligible reads), per-cell event-derived
  tool_layer_energy_saving.csv  -- tau is RAPL-bracket composed (measured), the rest are busy-time proxy (modeled)
  gpu_layer_time_saving.csv     -- group-mean-ratio LLM(decode+prefill) time, A/B
  gpu_layer_energy_saving.csv   -- joint-arm GPU board energy, A/B, net of idle
  total_time_saving.csv         -- wall-clock already spans both layers -> identical to gpu_layer_time by construction (stated explicitly)
  total_energy_saving.csv       -- measured GPU + a parameterized external-web model (100W/300W, the 6.12s median from the web-search latency measurement), combined

x-axis order: τ-bench, mini-SWE, ReAct, LLMCompiler | LATS, AB-MCTS, AFlow (single-trajectory
| search-based order preserved). Workload labels: τ-airline / τ-retail / SWE-bench Lite /
HotpotQA / Math / HumanEval. A genuine 0 is written as 0, not left blank.
No new GPU experiments here -- everything is derived from existing traces/energy.csv files.

"""
from __future__ import annotations
import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

OUT = PROCESSED / "fig12_reduction"
PAPER_FIGURE_DATA = RAW / "paper_figure_data"


def runs(pattern: str) -> list[str]:
    """Rep-directory glob -- but **excludes trace-capture runs**.

    Why: a replay-capture campaign ran the agent behind a T0_RECORD_BODIES-enabled proxy,
    baseline arm only, once each, leaving e10_aflow_v2/*/baseline_r6,r7. These are not
    measurement reps, they are runs made to capture a trace -- and since the free-running
    estimator is a baseline/joint group-mean ratio, an unpaired baseline in the pool only
    shakes the denominator (observed: regenerating with no code change, just these present,
    moved AFlow HotpotQA E2E from 45.9% to 35.1%). Also, MATH/baseline_r6 is a run where the
    upstream died mid-capture.

    Detected via a `.capture_run` marker inside the directory -- more explicit than inferring
    "no joint partner means capture run", and it won't break if a joint_r6 appears later.
    """
    return [p for p in glob.glob(pattern) if not (Path(p) / ".capture_run").exists()]


def aflow_runs(bench: str, arm: str) -> list[str]:
    return runs(str(RAW / "e10_aflow_v2" / bench / f"{arm}_r[0-9]"))


WEB_S = 6.12                 # web-search median latency (measured)
WEB_J = {"300w": 300.0 * WEB_S, "100w": 100.0 * WEB_S}   # parameterized provider draw

AGENTS = ["τ-bench", "mini-SWE", "ReAct", "LLMCompiler", "LATS", "AB-MCTS", "AFlow"]
WORKLOADS = {
    "τ-bench": ["τ-airline", "τ-retail"],
    "mini-SWE": ["SWE-bench Lite"],
    "ReAct": ["HotpotQA", "Math", "HumanEval"],
    "LLMCompiler": ["HotpotQA", "Math", "HumanEval"],
    "LATS": ["HotpotQA", "Math", "HumanEval"],
    "AB-MCTS": ["HotpotQA", "Math", "HumanEval"],
    "AFlow": ["HotpotQA", "Math", "HumanEval"],
}
WL_KEY = {"HotpotQA": "hotpotqa", "Math": "math", "HumanEval": "humaneval"}


def read_jsonl(p: Path):
    if not p.exists():
        return
    for line in p.open(encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


# ---------- tool-layer time: event-derived avoided-time share ----------

def unified_tool_share(agent_key: str, path: Path) -> tuple:
    """(share_pct|None, elig_n, hit_n, elig_s). share = sum elapsed(hit)/sum elapsed(eligible)."""
    es = hs = 0.0
    en = hn = 0
    for r in read_jsonl(path):
        if r.get("agent_key") != agent_key or r.get("kind") != "tool":
            continue
        if not r.get("p_object_eligible"):
            continue
        t = float(r.get("elapsed_s") or 0.0)
        en += 1
        es += t
        if r.get("p_object_hit"):
            hn += 1
            hs += t
    if en == 0:
        return None, 0, 0, 0.0
    return (100.0 * hs / es if es > 0 else 0.0), en, hn, es


def v2_tool_share(dirs: list) -> tuple:
    """abmcts_probe_v2 / e10_aflow_v2 tool_events.jsonl (eligible/verified/elapsed_s)."""
    es = hs = 0.0
    en = hn = 0
    used = 0
    for d in dirs:
        p = Path(d) / "tool_events.jsonl"
        if not p.exists():
            continue
        used += 1
        for r in read_jsonl(p):
            if not r.get("eligible"):
                continue
            t = float(r.get("elapsed_s") or 0.0)
            en += 1
            es += t
            if r.get("verified"):
                hn += 1
                hs += t
    if en == 0:
        return None, 0, 0, 0.0, used
    return (100.0 * hs / es if es > 0 else 0.0), en, hn, es, used


M1_CSV = PAPER_FIGURE_DATA / "m1_tool_llm_share.csv"
M1_GROUP = {"τ-bench": "τ-bench FC", "mini-SWE": "mini-SWE (SWE-bench Lite)"}


def m1_tool_share():
    """{(agent,wl): tool_share_pct} -- the tool's measured share of E2E wall-clock."""
    out = {}
    if not M1_CSV.exists():
        return out
    inv = {v: k for k, v in M1_GROUP.items()}
    for r in csv.DictReader(M1_CSV.open(encoding="utf-8-sig")):
        g = inv.get(r["group"], r["group"])
        try:
            out[(g, r["workload"])] = float(r["tool_share_pct"])
        except (KeyError, ValueError):
            pass
    return out


# Measured bracket: local CPU energy (J) saved per served call, from the tool-class RAPL bracket.
LOCAL_TOOL_J = {"db": 773e-6, "numexpr": 627e-6, "codeexec": 1.933}
TOOL_CLASS_BY_WL = {"τ-airline": "db", "τ-retail": "db", "Math": "numexpr",
                    "HumanEval": "codeexec", "HotpotQA": "web", "SWE-bench Lite": "bash"}


def _stat_cols(vals, basis):
    """(min,max,std,n,basis) -- n<2 means the stats are n/a. std=sample std-dev (n-1)."""
    import statistics as _st
    vals = [v for v in (vals or []) if v is not None]
    if len(vals) < 2:
        return {"stat_min": "n/a", "stat_max": "n/a", "stat_std": "n/a",
                "stat_n": len(vals), "stat_basis": basis}
    return {"stat_min": round(min(vals), 1), "stat_max": round(max(vals), 1),
            "stat_std": round(_st.stdev(vals), 2), "stat_n": len(vals), "stat_basis": basis}


def c1_tau_reps(domain: str, kind: str, hit_pct: float):
    """Per-rep (5) composition from the C1 RAPL-bracket results: (1-memo/exec) x hit%. kind=time|energy."""
    pth = RAW / "c1_rapl_energy" / "c1_results.csv"
    vals = []
    for r in csv.DictReader(pth.open(encoding="utf-8-sig")):
        if r.get("domain") != domain or r.get("flag"):
            continue
        try:
            if kind == "time":
                e, m = float(r["exec_s"]), float(r["memo_s"])
            else:
                e, m = float(r["exec_uj_per_call"]), float(r["memo_uj_per_call"])
        except (KeyError, ValueError):
            continue
        if e > 0 and m > 0:
            vals.append((1 - m / e) * hit_pct)
    return vals


REFLAG_EVENTS = RAW / "hotpot_observe_reflag" / "P_Object_observe_reflag.events.jsonl"


def reflag_per_task(cell: str):
    """Splits the reflag object-kind rows by sample_key (=task) into per-task time-share/call-share lists."""
    per = {}
    for r in read_jsonl(REFLAG_EVENTS):
        if r.get("kind") != "object" or r.get("agent_key") != cell:
            continue
        k = r.get("sample_key") or "?"
        v = per.setdefault(k, [0, 0, 0.0, 0.0])
        t_ = float(r.get("elapsed_s") or 0.0)
        v[0] += 1; v[2] += t_
        if r.get("p_object_hit"):
            v[1] += 1; v[3] += t_
    tvals, cvals = [], []
    for v in per.values():
        if v[0] == 0:
            continue
        cvals.append(100.0 * v[1] / v[0])
        tvals.append(100.0 * v[3] / v[2] if v[2] > 0 else 0.0)
    return tvals, cvals


def v2_per_rep_share(dirs):
    """v2 tool_events, per-rep (time_share, call_share) list."""
    tv, cv = [], []
    for d in dirs:
        pth = Path(d) / "tool_events.jsonl"
        if not pth.exists():
            continue
        en = hn = 0; es = hs = 0.0
        for r in read_jsonl(pth):
            if not r.get("eligible"):
                continue
            x = float(r.get("elapsed_s") or 0.0)
            en += 1; es += x
            if r.get("verified"):
                hn += 1; hs += x
        if en:
            cv.append(100.0 * hn / en)
            tv.append(100.0 * hs / es if es > 0 else 0.0)
    return tv, cv


def _pair_vals_from_dirs(base_dirs, joint_dirs):
    """Rep-matched paired savings list: [(time_pct, energy_pct)] -- from energy.csv's duration/gpu_net."""
    def load(d):
        pth = Path(d) / "energy.csv"
        if not pth.exists():
            return None
        rows = list(csv.DictReader(pth.open(encoding="utf-8-sig")))
        if not rows:
            return None
        r = rows[-1]
        try:
            return float(r["duration_s"]), float(r["gpu_net_j"])
        except (KeyError, ValueError):
            return None
    import re as _re
    def repno(d):
        m = _re.search(r"_r(\d+)$", str(d))
        return m.group(1) if m else None
    bmap = {repno(d): d for d in base_dirs}
    jmap = {repno(d): d for d in joint_dirs}
    out = []
    for rn in sorted(set(bmap) & set(jmap), key=lambda x: int(x)):
        vb, vj = load(bmap[rn]), load(jmap[rn])
        if vb and vj and vb[0] > 0 and vb[1] > 0:
            out.append((100 * (1 - vj[0] / vb[0]), 100 * (1 - vj[1] / vb[1])))
    return out


T3ONLY_CELLS = {  # single-trajectory cells: decode reuse is 0, so the t3only pair = this cell's whole E2E
    ("ReAct", "HotpotQA"): "react_hotpotqa",
    ("ReAct", "Math"): "react_math",
    ("LLMCompiler", "HotpotQA"): "llmcompiler_hotpotqa",
    ("LLMCompiler", "HumanEval"): "llmcompiler_humaneval",
}


def t3only_pairs():
    """baseline vs t3only (tool reuse only) rep-matched pairs.
    {(agent,wl): ([t%..],[e%..], meta)} -- replaces the cells where gpu_layer's own
    decode-zero-ness was mistakenly copied onto E2E-zero, with a real measurement."""
    out = {}
    for key, cell in T3ONLY_CELLS.items():
        pv = _pair_vals_from_dirs(
            runs(str(RAW / "e9_t0_matrix" / cell / "baseline_r[0-9]")),
            runs(str(RAW / "e9_t0_matrix" / cell / "t3only_r[0-9]")))
        if not pv:
            continue
        ru = el = 0
        for d in runs(str(RAW / "e9_t0_matrix" / cell / "t3only_r[0-9]")):
            rcsv = Path(d) / "results.csv"
            if not rcsv.exists():
                continue
            r = list(csv.DictReader(rcsv.open(encoding="utf-8-sig")))[-1]
            try:
                ru += int(r.get("p_object_reused_calls") or 0)
                el += int(r.get("p_object_eligible_calls") or 0)
            except ValueError:
                pass
        out[key] = ([a for a, _ in pv], [b for _, b in pv],
                    f"measured: baseline vs t3only rep-matched pairs (n={len(pv)}; "
                    f"{ru}/{el} tool reads served). Tool reuse shortens wall-clock but not GPU board "
                    f"energy, because avoided tool waits are GPU-idle time that the net-of-idle energy "
                    f"metric already excludes")
    return out


def _llm_time(d):
    """results.csv's llm_time_s (decode+prefill time) -- a direct measurement of the GPU layer's time."""
    rc = Path(d) / "results.csv"
    if not rc.exists():
        return None
    try:
        r = list(csv.DictReader(rc.open(encoding="utf-8-sig")))[-1]
        v = r.get("llm_time_s")
        return float(v) if v not in (None, "") else None
    except (ValueError, IndexError):
        return None


def llm_time_pairs(base_dirs, arm_dirs):
    """Rep-matched LLM-time saving% list -- the pure GPU-layer contribution, tool wait excluded."""
    import re as _re
    def rn(d):
        m = _re.search(r"_r(\d+)$", str(d))
        return m.group(1) if m else None
    b = {rn(d): d for d in base_dirs}
    a = {rn(d): d for d in arm_dirs}
    out = []
    for k in sorted(set(b) & set(a), key=int):
        x, y = _llm_time(b[k]), _llm_time(a[k])
        if x and y and x > 0:
            out.append(100 * (1 - y / x))
    return out


# GPU-layer time source: single-trajectory agents use t3only (T0 off -> confirms decode
# contribution is 0), search-based agents use joint (T0 on -> decode saving shows in llm_time).
GPU_TIME_ARMS = {
    ("ReAct", "HotpotQA"): ("e9_t0_matrix/react_hotpotqa", "t3only"),
    ("ReAct", "Math"): ("e9_t0_matrix/react_math", "t3only"),
    ("LLMCompiler", "HotpotQA"): ("e9_t0_matrix/llmcompiler_hotpotqa", "t3only"),
    ("LLMCompiler", "HumanEval"): ("e9_t0_matrix/llmcompiler_humaneval", "t3only"),
    ("LATS", "HotpotQA"): ("e9_t0_matrix/lats_hotpotqa", "joint"),
    ("LATS", "Math"): ("e9_t0_matrix/lats_math", "joint"),
    ("LATS", "HumanEval"): ("e9_t0_matrix/lats_humaneval", "joint"),
}


def _llm_group(dirs):
    v = []
    for d in dirs:
        x = _llm_time(d)
        if x:
            v.append(x)
    return v


def _upstream_group(dirs):
    """For AFlow: sum of proxy_log's upstream_elapsed_ms = that run's LLM time."""
    out = []
    for d in dirs:
        pth = Path(d) / "proxy_log.jsonl"
        if not pth.exists():
            continue
        s = 0.0
        for r in read_jsonl(pth):
            v = r.get("upstream_elapsed_ms")
            if v:
                s += float(v)
        if s > 0:
            out.append(s / 1000.0)
    return out


def gpu_layer_time_map():
    """{(agent,wl): (pt, ci, basis, std, n)} -- LLM time's group-mean ratio + bootstrap CI.
    Uses the same estimator as E2E (independent-sample group comparison) so the whole table's
    method is unified."""
    out = {}
    for key, (base, arm) in GPU_TIME_ARMS.items():
        b = _llm_group(runs(str(RAW / base / "baseline_r[0-9]")))
        a = _llm_group(runs(str(RAW / base / f"{arm}_r[0-9]")))
        bs = _bootstrap_ci(b, a)
        if bs:
            out[key] = (bs[0], bs[1], bs[2], bs[3],
                        f"measured: LLM(decode+prefill) time, group-mean ratio baseline vs {arm} "
                        f"(n={len(b)}+{len(a)}), bootstrap 5-95%. Excludes tool wait, so tool reuse "
                        f"cannot inflate it. CAVEAT: for concurrently-sampling agents (LATS/AB-MCTS) "
                        f"this is a SUM over overlapping calls, not GPU-busy wall time")
    # AB-MCTS: group-mean llm_time over v1+v2 joint
    for wl, k in (("HotpotQA", "hotpotqa"), ("Math", "math"), ("HumanEval", "humaneval")):
        b, a = [], []
        for camp in ("abmcts_probe", "abmcts_probe_v2"):
            b += _llm_group(runs(str(RAW / camp / k / "baseline_r[0-9]")))
            a += _llm_group(runs(str(RAW / camp / k / "joint_r[0-9]")))
        bs = _bootstrap_ci(b, a)
        if bs:
            out[("AB-MCTS", wl)] = (bs[0], bs[1], bs[2], bs[3],
                                    f"measured: LLM(decode+prefill) time, group-mean ratio "
                                    f"baseline vs joint (v1+v2, n={len(b)}+{len(a)}), bootstrap 5-95%. "
                                    f"CAVEAT: AB-MCTS samples concurrently, so this is a SUM over "
                                    f"overlapping calls, not GPU-busy wall time")
    # AFlow: has no results.csv -- LLM time is measured as the summed proxy upstream time
    for wl, bench in (("HotpotQA", "HotpotQA"), ("Math", "MATH"), ("HumanEval", "HumanEval")):
        b = _upstream_group(aflow_runs(bench, "baseline"))
        a = _upstream_group(aflow_runs(bench, "joint"))
        bs = _bootstrap_ci(b, a)
        if bs:
            out[("AFlow", wl)] = (bs[0], bs[1], bs[2], bs[3],
                                  f"measured: upstream LLM latency summed from the T0 proxy log, "
                                  f"group-mean ratio (n={len(b)}+{len(a)}), bootstrap 5-95% "
                                  f"(this runner writes no results.csv llm_time)")
    return out


def pair_stats_map():
    """Rep-matched pair stats for the gpu/total tables: {(agent,wl): ([t..],[e..],basis)}."""
    m = {}
    for wl, cell in (("HotpotQA", "lats_hotpotqa"), ("Math", "lats_math"), ("HumanEval", "lats_humaneval")):
        pv = _pair_vals_from_dirs(
            runs(str(RAW / "e9_t0_matrix" / cell / "baseline_r[0-9]")),
            runs(str(RAW / "e9_t0_matrix" / cell / "joint_r[0-9]")))
        if pv:
            m[("LATS", wl)] = ([a for a, _ in pv], [b for _, b in pv], f"rep-matched pairs (e9, n={len(pv)})")
    for wl, key in (("HotpotQA", "hotpotqa"), ("Math", "math"), ("HumanEval", "humaneval")):
        pv = []
        for camp in ("abmcts_probe", "abmcts_probe_v2"):
            pv += _pair_vals_from_dirs(
                runs(str(RAW / camp / key / "baseline_r[0-9]")),
                runs(str(RAW / camp / key / "joint_r[0-9]")))
        if pv:
            m[("AB-MCTS", wl)] = ([a for a, _ in pv], [b for _, b in pv], f"rep-matched pairs (v1+v2, n={len(pv)})")
    AF = {"HotpotQA": "HotpotQA", "Math": "MATH", "HumanEval": "HumanEval"}
    for wl, bench in AF.items():
        pv = _pair_vals_from_dirs(
            aflow_runs(bench, "baseline"), aflow_runs(bench, "joint"))
        if pv:
            m[("AFlow", wl)] = ([a for a, _ in pv], [b for _, b in pv],
                                f"rep-matched pairs (v2, n={len(pv)}; unseeded trajectories)")
    return m


UNIFIED = RAW / "unified_matrix_14b" / "P_Object_observe_raw.events.jsonl"
LLMC_MATH = RAW / "llmcompiler_math_cell" / "P_Object_observe_raw.events.jsonl"


def tool_time_rows():
    rows = []

    def add(agent, wl, val, basis, note="", hit_call_share=None, stat=None):
        rows.append({"agent": agent, "workload": wl,
                     "saving_pct": val if isinstance(val, str) else round(val, 1),
                     "basis": basis, "note": note,
                     "_hit_call_share": hit_call_share,
                     "_stat": stat})  # (vals, basis) -- expanded to stat_* columns at write time

    # τ-bench: measured composition (per-call wall ratio x verified hit%) -- frozen
    add("τ-bench", "τ-airline", 68.5, "measured: C1 per-call wall ratio x verified hit% (tool_time_avoided)",
        stat=(c1_tau_reps("airline", "time", 74.9), "c1 bracket reps (per-rep wall ratio x fixed hit 74.9%)"))
    add("τ-bench", "τ-retail", 68.1, "measured: C1 per-call wall ratio x verified hit% (tool_time_avoided)",
        stat=(c1_tau_reps("retail", "time", 81.0), "c1 bracket reps (per-rep wall ratio x fixed hit 81.0%)"))
    # mini-SWE: offline replay tool-time share (upper bound)
    add("mini-SWE", "SWE-bench Lite", 25.8,
        "offline replay: served-hit tool time / total tool time (swe_track)",
        "upper bound: bash mutates state, hits unverified in live run",
        stat=(None, "single pooled replay (no per-instance split materialized)"))
    # ReAct / LLMCompiler / LATS: unified observe events; the hotpot cells have no per-event
    # flags (pre-instrumentation runs) and fall back to an observed-counter call-share proxy.
    FALLBACK_CALL_SHARE = {
        ("ReAct", "HotpotQA"): (0.0, "verified 0/19 (observe counters)"),
        ("ReAct", "Math"): (0.0, "no eligible reads (observe counters)"),
        ("ReAct", "HumanEval"): (0.0, "verified 0/11 (observe counters)"),
        ("LLMCompiler", "HotpotQA"): (35.6, "verified 47/132 (t3only events)"),
        ("LLMCompiler", "Math"): (8.7, "verified 2/23 (llmcompiler_math_cell)"),
        ("LLMCompiler", "HumanEval"): (5.1, "verified 3/59 (t3only events)"),
        ("LATS", "HotpotQA"): (39.8, "verified 68/171 (observe counters)"),
    }
    reflag = reflag_hotpot_shares()
    for agent, prefix in [("ReAct", "react"), ("LLMCompiler", "llmcompiler"), ("LATS", "lats")]:
        for wl in ["HotpotQA", "Math", "HumanEval"]:
            key = f"{prefix}_{WL_KEY[wl]}"
            if wl == "HotpotQA" and key in reflag:
                ts, cs, en, hn = reflag[key]
                tvals, _cv = reflag_per_task(key)
                add(agent, wl, ts,
                    f"event replay (reflag observe run): sum elapsed(hit)/sum elapsed(eligible), n={en} ({hn} hits)",
                    hit_call_share=cs,
                    stat=(tvals, f"per-task time-shares (reflag, {len(tvals)} tasks)"))
                continue
            src = LLMC_MATH if (agent == "LLMCompiler" and wl == "Math") else UNIFIED
            share, en, hn, es = unified_tool_share(key, src)
            if share is not None and en > 0:
                add(agent, wl, share,
                    f"event replay: sum elapsed(hit)/sum elapsed(eligible), n={en} reads ({hn} hits)",
                    hit_call_share=(hn / en if en else None),
                    stat=(None, "single run; events carry no per-task id"))
            else:
                val, why = FALLBACK_CALL_SHARE[(agent, wl)]
                add(agent, wl, val,
                    "call-share proxy: verified hit% as time share (uniform per-call time; "
                    "per-event elapsed+flags absent for this cell)", why,
                    stat=(None, "single run; call-share proxy"))
    # AB-MCTS / AFlow: v2 tool_events (baseline=observe arms pooled)
    for wl in ["HotpotQA", "Math", "HumanEval"]:
        # v2 + v1's extra reps (r3-r5 also leave a tool_events.jsonl; a missing rep is just
        # skipped by v2_tool_share)
        dirs = (runs(str(RAW / "abmcts_probe_v2" / WL_KEY[wl] / "baseline_r[0-9]"))
                + runs(str(RAW / "abmcts_probe" / WL_KEY[wl] / "baseline_r[0-9]")))
        share, en, hn, es, used = v2_tool_share(dirs)
        tv, _cv = v2_per_rep_share(dirs)
        add("AB-MCTS", wl, share if share is not None else "n/a",
            f"event replay (v2 tool_events, {used} reps): sum elapsed(verified)/sum elapsed(eligible), n={en} ({hn} verified)",
            hit_call_share=(hn / en if en else None),
            stat=(tv, f"per-rep time-shares (v2 baseline reps, n={len(tv)})"))
    AFLOW_BENCH = {"HotpotQA": "HotpotQA", "Math": "MATH", "HumanEval": "HumanEval"}
    for wl in ["HotpotQA", "Math", "HumanEval"]:
        dirs = aflow_runs(AFLOW_BENCH[wl], "baseline")
        share, en, hn, es, used = v2_tool_share(dirs)
        tv, _cv = v2_per_rep_share(dirs)
        add("AFlow", wl, share if share is not None else "n/a",
            f"event replay (v2 tool_events, {used} reps): sum elapsed(verified)/sum elapsed(eligible), n={en} ({hn} verified)",
            hit_call_share=(hn / en if en else None),
            stat=(tv, f"per-rep time-shares (v2 baseline reps, n={len(tv)})"))
    return rows


def load_class_bracket():
    """tool_class_rapl bracket (numexpr/codeexec per-call energy reduction) -- {} if absent."""
    p = RAW / "tool_class_rapl" / "tool_class_bracket.csv"
    out = {}
    if not p.exists():
        return out
    for r in csv.DictReader(p.open(encoding="utf-8-sig")):
        if r.get("flag"):
            continue
        try:
            out[r["class"]] = float(r["per_call_reduction_pct"])
        except (KeyError, ValueError):
            continue
    return out


def tool_energy_rows(time_rows):
    """tau = RAPL composed (measured); Math/HumanEval = class-bracket composed (measured, if
    present); everything else (web class, etc.) = busy-time proxy (modeled, same value + note)."""
    bracket = load_class_bracket()
    CLASS = {"Math": "numexpr", "HumanEval": "codeexec"}
    tmap = {(r["agent"], r["workload"]): r for r in time_rows}
    rows = []
    for agent in AGENTS:
        for wl in WORKLOADS[agent]:
            if agent == "τ-bench":
                val = 69.1 if wl == "τ-airline" else 67.7
                dom, hp = ("airline", 74.9) if wl == "τ-airline" else ("retail", 81.0)
                rows.append({"agent": agent, "workload": wl, "saving_pct": val,
                             "basis": "measured: RAPL per-call energy ratio (9.1x) x verified hit% (tool_layer_rapl)",
                             "note": "",
                             "_stat": (c1_tau_reps(dom, "energy", hp),
                                       f"c1 bracket reps (per-rep uJ ratio x fixed hit {hp}%)")})
                continue
            t = tmap[(agent, wl)]
            cls = CLASS.get(wl)
            share = t.get("_hit_call_share")
            if cls and cls in bracket and share is not None:
                val = round(share * bracket[cls], 1)
                # replicate axis: v2 per-rep call-share x a fixed reduction rate (the unified single-run has none)
                st = t.get("_stat")
                evals = None; ebasis = "single run; fixed class reduction"
                if agent in ("AB-MCTS", "AFlow"):
                    dirs = ((runs(str(RAW / "abmcts_probe_v2" / WL_KEY[wl] / "baseline_r[0-9]"))
                             + runs(str(RAW / "abmcts_probe" / WL_KEY[wl] / "baseline_r[0-9]")))
                            if agent == "AB-MCTS" else
                            aflow_runs({"HotpotQA": "HotpotQA", "Math": "MATH", "HumanEval": "HumanEval"}[wl], "baseline"))
                    _tv, cvv = v2_per_rep_share(dirs)
                    evals = [c / 100.0 * bracket[cls] for c in cvv]
                    ebasis = f"per-rep call-share x fixed {cls} reduction (n={len(evals)})"
                rows.append({"agent": agent, "workload": wl, "saving_pct": val,
                             "basis": f"measured-composed: RAPL class bracket ({cls} per-call reduction {bracket[cls]}%) x verified hit call-share {share:.2f}",
                             "note": "class bracket from the tool-class RAPL bracket run (ratio-only claim)",
                             "_stat": (evals, ebasis)})
            else:
                st = t.get("_stat")
                rows.append({"agent": agent, "workload": wl, "saving_pct": t["saving_pct"],
                             "basis": "modeled: busy-time proxy (tool-worker energy ~ tool busy time at constant power); time value from tool_layer_time_saving.csv",
                             "note": t["note"] or "no per-tool RAPL bracket outside τ-bench (web class: provider-side energy is out of local RAPL scope)",
                             "_stat": (st[0] if st else None,
                                       ("mirrors time replicates (busy-time proxy): " + st[1]) if st else "n/a")})
    return rows


# ---------- gpu-layer & total-time: from the frozen e8b/e4b compiler tables ----------

def load_compiler_csv(name: str) -> dict:
    """{(agent, workload): saving} from the frozen e8b/e4b compiler tables (group/workload/saving_pct).

    The scripts that built those tables are not part of this repository, so their output
    is read as a reference from results/raw/paper_figure_data/."""
    m = {}
    src = PAPER_FIGURE_DATA / name
    GROUP = {"τ-bench": "τ-bench", "mini-SWE": "mini-SWE", "ReAct": "ReAct",
             "LLMCompiler": "LLMCompiler", "LATS": "LATS", "AB-MCTS": "AB-MCTS", "AFlow": "AFlow"}
    for r in csv.DictReader(src.open(encoding="utf-8-sig")):
        g = r.get("group", "")
        wl = r.get("workload", "")
        for agent, tag in GROUP.items():
            if tag in g:
                wln = {"τ-airline": "τ-airline", "τ-retail": "τ-retail",
                       "hotpotqa": "HotpotQA", "HotpotQA": "HotpotQA",
                       "math": "Math", "Math": "Math", "MATH": "Math",
                       "humaneval": "HumanEval", "HumanEval": "HumanEval",
                       "swebench_lite": "SWE-bench Lite", "SWE-bench Lite": "SWE-bench Lite",
                       "swe-lite": "SWE-bench Lite"}.get(wl, wl)
                v = r.get("saving_pct", "n/a")
                try:
                    v = round(float(v), 1)
                except (TypeError, ValueError):
                    v = "n/a"
                m[(agent, wln)] = v
                break
    return m


def copy_rows(src_map, basis, na_note, pair_stats=None, kind="time"):
    rows = []
    idx = 0 if kind == "time" else 1
    for agent in AGENTS:
        for wl in WORKLOADS[agent]:
            v = src_map.get((agent, wl), "n/a")
            st = None
            if pair_stats and (agent, wl) in pair_stats and v not in ("n/a", 0.0):
                ps = pair_stats[(agent, wl)]
                if len(ps) == 6:   # (tci, eci, basis, tstd, estd, n) -- bootstrap CI
                    ci = ps[idx]
                    st = {"stat_min": ci[0], "stat_max": ci[1], "stat_std": ps[3 + idx],
                          "stat_n": ps[5], "stat_basis": ps[2]}
                else:
                    st = (ps[idx], ps[2])
            elif v == 0.0:
                st = (None, "zero cell (structural / reported-as-0 decision)")
            elif v == "n/a":
                st = (None, NOT_EST_NOTE.format(NOT_ESTIMABLE[(agent, wl)])
                      if (agent, wl) in NOT_ESTIMABLE else "no live paired run exists for this cell")
            rows.append({"agent": agent, "workload": wl, "saving_pct": v, "basis": basis,
                         "note": na_note if v == "n/a" else "", "_stat": st})
    return rows


# ---------- total energy: GPU measured + parameterized external web ----------

def gpu_net_kj(d: Path):
    p = d / "energy.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(p.open(encoding="utf-8-sig")))
    if not rows:
        return None
    try:
        return float(rows[-1]["gpu_net_j"]) / 1e3
    except (KeyError, ValueError):
        return None


def mean_gpu(dirs):
    vals = [gpu_net_kj(Path(d)) for d in dirs]
    vals = [v for v in vals if v is not None]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def abmcts_web_counts(dirs):
    """(web tool calls, reused) per-rep mean -- results.events.jsonl's p_object flags."""
    tot = ru = n = 0
    for d in dirs:
        p = Path(d) / "results.events.jsonl"
        if not p.exists():
            continue
        t = r0 = 0
        for r in read_jsonl(p):
            if r.get("kind") == "tool" and "search" in str(r.get("tool") or "").lower():
                t += 1
                if r.get("p_object_reused"):
                    r0 += 1
        tot += t
        ru += r0
        n += 1
    return (tot / n, ru / n, n) if n else (None, None, 0)


def unified_web_stats(agent_key: str):
    """(external web calls per run, hit share) -- unified observe."""
    n = h = 0
    for r in read_jsonl(UNIFIED):
        if r.get("agent_key") != agent_key or r.get("kind") != "tool":
            continue
        name = str(r.get("name") or "").lower()
        if not (r.get("is_external_tool") and ("search" in name or "lookup" in name)):
            continue
        n += 1
        if r.get("p_object_eligible") and r.get("p_object_hit"):
            h += 1
    return n, (h / n if n else 0.0)


BASELINE_GLOBS = {
    ("LATS", "HotpotQA"): ["e9_t0_matrix/lats_hotpotqa/baseline_r[0-9]"],
    ("LATS", "Math"): ["e9_t0_matrix/lats_math/baseline_r[0-9]"],
    ("LATS", "HumanEval"): ["e9_t0_matrix/lats_humaneval/baseline_r[0-9]"],
    ("AB-MCTS", "HotpotQA"): ["abmcts_probe/hotpotqa/baseline_r[0-9]", "abmcts_probe_v2/hotpotqa/baseline_r[0-9]"],
    ("AB-MCTS", "Math"): ["abmcts_probe/math/baseline_r[0-9]", "abmcts_probe_v2/math/baseline_r[0-9]"],
    ("AB-MCTS", "HumanEval"): ["abmcts_probe/humaneval/baseline_r[0-9]", "abmcts_probe_v2/humaneval/baseline_r[0-9]"],
    ("AFlow", "HotpotQA"): ["e10_aflow_v2/HotpotQA/baseline_r[0-9]"],
    ("AFlow", "Math"): ["e10_aflow_v2/MATH/baseline_r[0-9]"],
    ("AFlow", "HumanEval"): ["e10_aflow_v2/HumanEval/baseline_r[0-9]"],
    ("LLMCompiler", "HotpotQA"): ["e9_t0_matrix/llmcompiler_hotpotqa/baseline_r[0-9]"],
    ("LLMCompiler", "HumanEval"): ["e9_t0_matrix/llmcompiler_humaneval/baseline_r[0-9]"],
    ("LLMCompiler", "Math"): ["llmc_math_pairs/baseline_r[0-9]"],
    ("ReAct", "HotpotQA"): ["e9_t0_matrix/react_hotpotqa/baseline_r[0-9]"],
    ("ReAct", "Math"): ["e9_t0_matrix/react_math/baseline_r[0-9]"],
}


# ---- single source: every E2E value is computed from rep-matched pairs (so the headline and
# its stat column are the same estimator) ----
E2E_PAIRS = {
    ("LATS", "HotpotQA"): [("e9_t0_matrix/lats_hotpotqa", "baseline", "joint")],
    ("LATS", "Math"): [("e9_t0_matrix/lats_math", "baseline", "joint")],
    ("LATS", "HumanEval"): [("e9_t0_matrix/lats_humaneval", "baseline", "joint")],
    ("AB-MCTS", "HotpotQA"): [("abmcts_probe/hotpotqa", "baseline", "joint"),
                              ("abmcts_probe_v2/hotpotqa", "baseline", "joint")],
    ("AB-MCTS", "Math"): [("abmcts_probe/math", "baseline", "joint"),
                          ("abmcts_probe_v2/math", "baseline", "joint")],
    ("AB-MCTS", "HumanEval"): [("abmcts_probe/humaneval", "baseline", "joint"),
                               ("abmcts_probe_v2/humaneval", "baseline", "joint")],
    ("LLMCompiler", "HotpotQA"): [("e9_t0_matrix/llmcompiler_hotpotqa", "baseline", "t3only")],
    ("LLMCompiler", "HumanEval"): [("e9_t0_matrix/llmcompiler_humaneval", "baseline", "t3only")],
    ("ReAct", "HotpotQA"): [("e9_t0_matrix/react_hotpotqa", "baseline", "t3only")],
    ("ReAct", "Math"): [("e9_t0_matrix/react_math", "baseline", "t3only")],
    ("ReAct", "HumanEval"): [("e9_t0_matrix/react_humaneval", "baseline", "t3only")],
}
# Not estimable: cells where the two estimators (rep-matched vs pooled) disagree by 40-90pt.
NOT_ESTIMABLE = {
    ("AFlow", "HotpotQA"): "rep-matched 1.7% vs pooled 45.9%",
    ("AFlow", "Math"): "rep-matched 42.7% vs pooled 74.0%",
    ("AFlow", "HumanEval"): "rep-matched -24.3% vs pooled 66.0%",
}
NOT_EST_NOTE = ("E2E saving not estimable: the optimizer runs an independent unseeded search per arm, "
                "so paired durations reflect trajectory divergence more than caching ({}). "
                "The trajectory-independent evidence for this agent is its response-cache hit rate "
                "(70-90% of model calls) in the decode-reuse figure, not an E2E delta")


PAIRED_TOOL_SRC = {
    ("LATS", "HotpotQA"): [("e9_t0_matrix/lats_hotpotqa", "joint")],
    ("LATS", "Math"): [("e9_t0_matrix/lats_math", "joint")],
    ("LATS", "HumanEval"): [("e9_t0_matrix/lats_humaneval", "joint")],
    ("LLMCompiler", "HotpotQA"): [("e9_t0_matrix/llmcompiler_hotpotqa", "t3only")],
    ("LLMCompiler", "HumanEval"): [("e9_t0_matrix/llmcompiler_humaneval", "t3only")],
    ("ReAct", "HotpotQA"): [("e9_t0_matrix/react_hotpotqa", "t3only")],
    ("ReAct", "Math"): [("e9_t0_matrix/react_math", "t3only")],
    ("ReAct", "HumanEval"): [("e9_t0_matrix/react_humaneval", "t3only")],
    ("AB-MCTS", "HotpotQA"): [("abmcts_probe/hotpotqa", "joint"), ("abmcts_probe_v2/hotpotqa", "joint")],
    ("AB-MCTS", "Math"): [("abmcts_probe/math", "joint"), ("abmcts_probe_v2/math", "joint")],
    ("AB-MCTS", "HumanEval"): [("abmcts_probe/humaneval", "joint"), ("abmcts_probe_v2/humaneval", "joint")],
}
PAIRED_FLAGS = {
    ("LATS", "Math"): "joint arm runs with P_OBJECT_NO_SINGLEFLIGHT (deadlock fix) which re-executes "
                      "concurrent duplicates -> paired tool time inflates; use the event-based column",
    ("AB-MCTS", "HumanEval"): "adaptive search issues MORE tool calls in the joint arm (trajectory "
                              "change), so paired tool time rises even though each repeat is served",
    ("ReAct", "Math"): "no eligible reads (0/0); paired delta is pure run-to-run noise",
}


def paired_tool_reduction():
    """Tool-time saving measured directly from paired runs. {(agent,wl): (tool_pct, tool_vals, e2e_pct, e2e_vals)}
    Unlike the event-based (would-be) column, this is 'how much the tool time actually dropped when it was turned on'."""
    import re as _re
    def rn(d):
        m = _re.search(r"_r(\d+)$", str(d))
        return m.group(1) if m else None
    def vals(d):
        rc, ec = Path(d) / "results.csv", Path(d) / "energy.csv"
        if not rc.exists() or not ec.exists():
            return None
        try:
            r = list(csv.DictReader(rc.open(encoding="utf-8-sig")))[-1]
            e = list(csv.DictReader(ec.open(encoding="utf-8-sig")))[-1]
            tt = r.get("tool_time_s")
            return (float(tt) if tt not in (None, "") else None, float(e["duration_s"]))
        except (ValueError, IndexError, KeyError):
            return None
    out = {}
    for key, srcs in PAIRED_TOOL_SRC.items():
        tv, cv = [], []
        for base, arm in srcs:
            b = {rn(d): d for d in runs(str(RAW / base / "baseline_r[0-9]"))}
            j = {rn(d): d for d in runs(str(RAW / base / f"{arm}_r[0-9]"))}
            for k in sorted(set(b) & set(j), key=int):
                vb, vj = vals(b[k]), vals(j[k])
                if not vb or not vj or not vb[0] or vb[1] <= 0:
                    continue
                tv.append(100 * (1 - vj[0] / vb[0]))
                cv.append(100 * (vb[0] - vj[0]) / vb[1])
        if tv:
            out[key] = (round(sum(tv) / len(tv), 1), tv, round(sum(cv) / len(cv), 1), cv)
    return out


def _group_vals(dirs, field):
    out = []
    for d in dirs:
        pth = Path(d) / "energy.csv"
        if not pth.exists():
            continue
        try:
            r = list(csv.DictReader(pth.open(encoding="utf-8-sig")))[-1]
            out.append(float(r[field]))
        except (ValueError, IndexError, KeyError):
            pass
    return out


def _bootstrap_ci(base, arm, iters=2000, seed=12345):
    """Two independent groups' saving = 1 - mean(arm)/mean(base). Bootstrap 5-95th percentile."""
    import random as _rd
    if not base or not arm:
        return None
    rng = _rd.Random(seed)
    point = 100 * (1 - (sum(arm) / len(arm)) / (sum(base) / len(base)))
    samples = []
    for _ in range(iters):
        b = [base[rng.randrange(len(base))] for _ in base]
        a = [arm[rng.randrange(len(arm))] for _ in arm]
        mb = sum(b) / len(b)
        if mb > 0:
            samples.append(100 * (1 - (sum(a) / len(a)) / mb))
    samples.sort()
    lo = samples[int(0.05 * len(samples))]
    hi = samples[int(0.95 * len(samples))]
    mean = sum(samples) / len(samples)
    var = sum((x - mean) ** 2 for x in samples) / max(len(samples) - 1, 1)
    return round(point, 1), [round(lo, 1), round(hi, 1)], round(var ** 0.5, 2), len(base) + len(arm)


def e2e_pairs_map():
    """{(agent,wl): (time_pt, time_ci, egy_pt, egy_ci, basis, tstd, estd, n)}.
    Estimator: the two arms are not seed-matched pairs but **independent samples** (rep-to-rep
    matching would be arbitrary), so this uses the group-mean ratio 1 - mean(arm)/mean(baseline),
    with uncertainty from a bootstrap 5-95%."""
    out = {}
    ALL = dict(E2E_PAIRS)
    ALL[("AFlow", "HotpotQA")] = [("e10_aflow_v2/HotpotQA", "baseline", "joint")]
    ALL[("AFlow", "Math")] = [("e10_aflow_v2/MATH", "baseline", "joint")]
    ALL[("AFlow", "HumanEval")] = [("e10_aflow_v2/HumanEval", "baseline", "joint")]
    for key, srcs in ALL.items():
        bw, jw, bg, jg = [], [], [], []
        arms = set()
        for base, ba, ja in srcs:
            bd = runs(str(RAW / base / f"{ba}_r[0-9]"))
            jd = runs(str(RAW / base / f"{ja}_r[0-9]"))
            bw += _group_vals(bd, "duration_s"); jw += _group_vals(jd, "duration_s")
            bg += _group_vals(bd, "gpu_net_j"); jg += _group_vals(jd, "gpu_net_j")
            arms.add(ja)
        tt_ = _bootstrap_ci(bw, jw)
        ee_ = _bootstrap_ci(bg, jg)
        if not tt_ or not ee_:
            continue
        arm = "/".join(sorted(arms))
        basis = (f"measured: group-mean ratio 1-mean(arm)/mean(baseline), baseline vs {arm} "
                 f"(n={len(bw)}+{len(jw)} independent runs; arms are not seed-paired, so per-rep "
                 f"matching would add noise). Uncertainty = bootstrap 5-95%")
        out[key] = (tt_[0], tt_[1], ee_[0], ee_[1], basis, tt_[2], ee_[2], tt_[3])
    return out


def gpu_baseline_map():
    """{(agent,wl): mean baseline gpu_net_j}"""
    out = {}
    for key, pats in BASELINE_GLOBS.items():
        vals = []
        for pat in pats:
            for d in runs(str(RAW / pat)):
                pth = Path(d) / "energy.csv"
                if not pth.exists():
                    continue
                try:
                    vals.append(float(list(csv.DictReader(pth.open(encoding="utf-8-sig")))[-1]["gpu_net_j"]))
                except (ValueError, IndexError, KeyError):
                    pass
        if vals:
            out[key] = sum(vals) / len(vals)
    return out


def m1_tool_calls():
    """{(agent,wl): tool_calls}"""
    out = {}
    if not M1_CSV.exists():
        return out
    inv = {v: k for k, v in M1_GROUP.items()}
    for r in csv.DictReader(M1_CSV.open(encoding="utf-8-sig")):
        g = inv.get(r["group"], r["group"])
        try:
            out[(g, r["workload"])] = float(r["tool_calls"])
        except (KeyError, ValueError):
            pass
    return out


def total_energy_rows(gpu_map, SHARE_CALLS=None, TOOLSAVE=None, GPUBASE=None, PSTATS_IN=None):
    SHARE_CALLS = SHARE_CALLS or {}
    TOOLSAVE = TOOLSAVE or {}
    GPUBASE = GPUBASE or {}
    rows = []

    PSTATS = PSTATS_IN if PSTATS_IN is not None else pair_stats_map()

    def add(agent, wl, gpu, c100, c300, wb, wj, gb, gj, basis, note=""):
        fmt = lambda x: x if isinstance(x, str) else round(x, 1)
        st = None
        if (agent, wl) in PSTATS and gpu not in ("n/a", 0.0):
            ps = PSTATS[(agent, wl)]
            if len(ps) == 6:
                st = {"stat_min": ps[1][0], "stat_max": ps[1][1], "stat_std": ps[4],
                      "stat_n": ps[5], "stat_basis": "gpu-only: " + ps[2]}
            else:
                st = (ps[1], "gpu-only replicates: " + ps[2])
        elif gpu == 0.0:
            st = (None, "zero cell (structural / reported-as-0 decision)")
        rows.append({"agent": agent, "workload": wl, "_stat": st, "gpu_only_saving_pct": fmt(gpu),
                     "combined_saving_pct_100w": fmt(c100), "combined_saving_pct_300w": fmt(c300),
                     "baseline_web_calls_per_run": wb, "executed_web_calls_joint_per_run": wj,
                     "gpu_baseline_kj_per_run": gb, "gpu_joint_kj_per_run": gj,
                     "basis": basis, "note": note})

    def combined(gb, gj, wb, wj):
        out = {}
        for tag, j in WEB_J.items():
            tb = gb + wb * j / 1e3
            tj = gj + wj * j / 1e3
            out[tag] = 100.0 * (1 - tj / tb)
        return out

    for agent in AGENTS:
        for wl in WORKLOADS[agent]:
            gpu = gpu_map.get((agent, wl), "n/a")
            if agent == "τ-bench":
                add(agent, wl, "n/a", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a",
                    "n/a", "no live E2E GPU run (historical replay); tool-layer tables carry τ's measured savings")
                continue
            web_free = ("web-tool-free cell (local tools only): external web energy = 0, "
                        "combined equals GPU-only")
            if agent == "AB-MCTS" and wl == "HotpotQA":
                base = runs(str(RAW / "abmcts_probe" / "hotpotqa" / "baseline_r[0-9]")) + \
                       runs(str(RAW / "abmcts_probe_v2" / "hotpotqa" / "baseline_r[0-9]"))
                joint = runs(str(RAW / "abmcts_probe" / "hotpotqa" / "joint_r[0-9]")) + \
                        runs(str(RAW / "abmcts_probe_v2" / "hotpotqa" / "joint_r[0-9]"))
                gb, _ = mean_gpu(base)
                gj, _ = mean_gpu(joint)
                wb, _, _ = abmcts_web_counts(base)
                wt, wr, _ = abmcts_web_counts(joint)
                wj = wt - wr
                c = combined(gb, gj, wb, wj)
                add(agent, wl, gpu, c["100w"], c["300w"], round(wb), round(wj), round(gb), round(gj),
                    "measured GPU (energy.csv 4-rep means) + parameterized web (6.12 s x assumed 100/300 W); "
                    "web counts from event p_object flags")
            elif agent == "LATS" and wl == "HotpotQA":
                gb, nb = mean_gpu(runs(str(RAW / "e9_t0_matrix" / "lats_hotpotqa" / "baseline_r[0-9]")))
                gj, nj = mean_gpu(runs(str(RAW / "e9_t0_matrix" / "lats_hotpotqa" / "joint_r[0-9]")))
                wb, hit = unified_web_stats("lats_hotpotqa")
                rf = reflag_hotpot_shares().get("lats_hotpotqa")
                if rf:
                    hit = rf[1]  # in-run measured call-share, from the reflag re-measurement
                elif hit == 0:
                    hit = 0.398
                if gb and gj and wb:
                    wj = wb * (1 - hit)
                    c = combined(gb, gj, wb, wj)
                    add(agent, wl, gpu, c["100w"], c["300w"], round(wb), round(wj), round(gb), round(gj),
                        "measured GPU (e9 energy.csv means) + parameterized web; web calls/hit-share from "
                        "unified observe run (different run than GPU pair -> modeled)",
                        "cross-run composition: web counts from observe run, GPU from e9 pair")
                else:
                    add(agent, wl, gpu, "n/a", "n/a", "n/a", "n/a", gb or "n/a", gj or "n/a",
                        "insufficient data")
            elif agent == "LLMCompiler" and wl == "HotpotQA":
                gb, nb = mean_gpu(runs(str(RAW / "e9_t0_matrix" / "llmcompiler_hotpotqa" / "baseline_r[0-9]")))
                gj, nj = mean_gpu(runs(str(RAW / "e9_t0_matrix" / "llmcompiler_hotpotqa" / "t3only_r[0-9]")))
                wb, hit = unified_web_stats("llmcompiler_hotpotqa")
                rf = reflag_hotpot_shares().get("llmcompiler_hotpotqa")
                if rf:
                    hit = rf[1]  # in-run measured call-share, from the reflag re-measurement
                elif hit == 0:
                    hit = 0.356
                if gb and gj and wb:
                    wj = wb * (1 - hit)
                    c = combined(gb, gj, wb, wj)
                    add(agent, wl, gpu, c["100w"], c["300w"], round(wb), round(wj), round(gb), round(gj),
                        "measured GPU (baseline vs t3only, e9 energy.csv) + parameterized web; hit share from "
                        "unified observe run (modeled)",
                        "GPU-only ~0 (decode unchanged); combined >0 purely from avoided external web work")
                else:
                    add(agent, wl, gpu, "n/a", "n/a", "n/a", "n/a", gb or "n/a", gj or "n/a",
                        "insufficient data")
            else:
                # web-free cells: external web energy is 0, but **local tool CPU energy does add up**
                cls = TOOL_CLASS_BY_WL.get(wl)
                jper = LOCAL_TOOL_J.get(cls)
                calls = SHARE_CALLS.get((agent, wl))
                svr = TOOLSAVE.get((agent, wl))
                if jper and calls and svr and isinstance(gpu, float) and gpu not in (0.0,):
                    gb = GPUBASE.get((agent, wl))
                    if gb:
                        tool_saved = calls * (svr / 100.0) * jper          # J
                        tool_base = calls * jper                           # J (if executed in full)
                        gpu_saved = gb * gpu / 100.0
                        comb = 100.0 * (gpu_saved + tool_saved) / (gb + tool_base)
                        add(agent, wl, gpu, comb, comb, 0, 0, round(gb / 1e3, 1), "n/a",
                            f"measured GPU + measured local tool CPU energy ({cls} bracket "
                            f"{jper * 1e6:.0f} uJ/call x {calls:.0f} calls); no external tool",
                            f"local tool energy is {100 * tool_base / gb:.4f}% of GPU baseline -- "
                            f"included but below visibility")
                        continue
                add(agent, wl, gpu, gpu, gpu, 0, 0, "n/a", "n/a",
                    "combined = GPU-only", web_free)
    return rows


def write(name, rows, fields):
    p = OUT / name
    fields = list(fields) + ["stat_min", "stat_max", "stat_std", "stat_n", "stat_basis"]
    for r in rows:
        st = r.get("_stat")
        if isinstance(st, dict):
            r.update(st)
        else:
            vals, basis = (st if st else (None, "n/a"))
            r.update(_stat_cols(vals, basis))
    # utf-8-sig (BOM): house convention -- without it, Excel-like readers mis-decode non-ASCII cells.
    with p.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {p.name} ({len(rows)} rows)")


def reflag_hotpot_shares():
    """Re-measurement (3 hotpot cells, object-kind events with eligible/hit/elapsed):
    {cell: (time_share_pct, call_share, elig_n, hit_n)} -- {} if the file is absent."""
    out = {}
    agg = {}
    for r in read_jsonl(REFLAG_EVENTS):
        if r.get("kind") != "object":
            continue
        k = r.get("agent_key", "?")
        v = agg.setdefault(k, [0, 0, 0.0, 0.0])
        t_ = float(r.get("elapsed_s") or 0.0)
        v[0] += 1
        v[2] += t_
        if r.get("p_object_hit"):
            v[1] += 1
            v[3] += t_
    for k, v in agg.items():
        if v[0] == 0:
            continue
        ts = 100.0 * v[3] / v[2] if v[2] > 0 else 0.0
        out[k] = (ts, v[1] / v[0], v[0], v[1])
    return out


def llmc_math_pair():
    """Paired measurement: (time_pct, energy_pct, note) -- None if incomplete. The
    attributable-to-reuse part of the saving is small (~2 WolframAlpha calls, ~4.3s), so that
    caveat is spelled out in the note."""
    base = RAW / "llmc_math_pairs"
    vals = {}
    for arm in ("baseline", "joint"):
        ws, gs, n = [], [], 0
        for d in sorted(base.glob(f"{arm}_r[0-9]")):
            g = gpu_net_kj(d)
            e = d / "energy.csv"
            if g is None or not e.exists():
                continue
            rows = list(csv.DictReader(e.open(encoding="utf-8-sig")))
            ws.append(float(rows[-1]["duration_s"]))
            gs.append(g)
            n += 1
        if n == 0:
            return None
        vals[arm] = (sum(ws) / n, sum(gs) / n)
    (wb, gb), (wj, gj) = vals["baseline"], vals["joint"]
    note = (f"CONFOUNDED: paired runs (wall {wb:.0f}->{wj:.0f}s, gpu {gb:.0f}->{gj:.0f} kJ) but "
            "attributable-to-reuse is only ~2 avoided WolframAlpha calls (~4.3 s); LLM-span delta "
            "26 s of 54 s gap -- decode/scheduling variance dominates, do not read as a clean caching win")
    return round(100 * (1 - wj / wb), 1), round(100 * (1 - gj / gb), 1), note


def tau_live_pairs():
    """Live tau campaign (tau_e2e_pairs) -> tau cell fill-in.
    Returns: {(workload, 'time'|'energy'): saving_pct} -- {} if the data is incomplete."""
    base = RAW / "tau_e2e_pairs"
    out = {}
    for env, wl in (("airline", "τ-airline"), ("retail", "τ-retail")):
        vals = {}
        for arm in ("baseline", "joint"):
            gs, ws, n = [], [], 0
            for d in sorted((base / env).glob(f"{arm}_r[0-9]")):
                g = gpu_net_kj(d)
                rcsv = d / "results.csv"
                if g is None or not rcsv.exists():
                    continue
                rows = list(csv.DictReader(rcsv.open(encoding="utf-8-sig")))
                if not rows:
                    continue
                gs.append(g)
                ws.append(float(rows[-1]["wall_s"]))
                n += 1
            if n == 0:
                return {}
            vals[arm] = (sum(ws) / n, sum(gs) / n, n)
        (wb, gb, nb), (wj, gj, nj) = vals["baseline"], vals["joint"]
        out[(wl, "time")] = round(100 * (1 - wj / wb), 1)
        out[(wl, "energy")] = round(100 * (1 - gj / gb), 1)
        # confound breakdown: llm_calls (trajectory length) and T0 hit pattern -- served calls
        # are also counted in llm_calls, so fewer calls means a shorter conversation (trajectory
        # branching), not reuse attribution
        def _calls(arm):
            s = n = 0
            for d_ in sorted((base / env).glob(f"{arm}_r[0-9]")):
                rcsv = d_ / "results.csv"
                if not rcsv.exists():
                    continue
                rows = list(csv.DictReader(rcsv.open(encoding="utf-8-sig")))
                s += int(rows[-1]["llm_calls"]); n += 1
            return s / max(n, 1)
        cb, cj = _calls("baseline"), _calls("joint")
        hits = 0
        njr = 0
        for pl in sorted((base / env).glob("joint_r[0-9]/proxy_log.jsonl")):
            hits += sum(1 for ln in pl.open() if '"cache_result": "hit"' in ln)
            njr += 1
        out[(wl, "meta")] = (
            f"live pairs (n={nb}+{nj}): wall {wb:.0f}->{wj:.0f}s, gpu {gb:.0f}->{gj:.0f} kJ. "
            f"CONFOUND: llm_calls {cb:.0f}->{cj:.0f} (served calls still counted -> fewer calls = shorter "
            f"trajectories, esp. airline where both arms score 0), T0 hits {hits/2:.0f}/run dominated by a "
            f"single verbatim-retry key (n_joint={njr}) -- the retry-boundary discussion point; "
            f"not a clean caching win")
    return out


def main():
    tt = tool_time_rows()
    te = tool_energy_rows(tt)
    e8 = load_compiler_csv("e8b_time_by_compiler.csv")
    e4 = load_compiler_csv("e4b_energy_by_compiler.csv")
    # llmcompiler_math: a cell with no pair in the e9 matrix -- structurally 0 (streaming T0:
    # 40 cacheable/0 hits, local tools only). Per decision, 0 is written as 0.
    p3 = llmc_math_pair()
    if p3:
        tval, eval_, p3note = p3
        # Per decision: a confounded pair -> shown as 0, the measured values go in the note.
        e8[("LLMCompiler", "Math")] = 0.0
        e4[("LLMCompiler", "Math")] = 0.0
        p3note = f"reported as 0 per decision (confounded pair; measured {tval}/{eval_}% t/e). " + p3note
    else:
        for m in (e8, e4):
            if m.get(("LLMCompiler", "Math"), "n/a") == "n/a":
                m[("LLMCompiler", "Math")] = 0.0
        p3note = None
    NA_T = ("no live paired E2E run for this cell (τ: historical replay; mini-SWE: no memoize arm) -- "
            "the measured tool-layer saving is in the tool-layer tables")
    # If the tau live pair campaign (tau_e2e_pairs) completed, fill in measured values instead of n/a.
    tau = tau_live_pairs()
    if tau:
        for wl in ("τ-airline", "τ-retail"):
            # Per decision: divergence-confounded -> shown as 0, the measured values go in the note.
            tau[(wl, "meta")] = (f"reported as 0 per decision (confounded pair; measured "
                                 f"{tau[(wl, 'time')]}/{tau[(wl, 'energy')]}% t/e; arms not interleaved). "
                                 + tau[(wl, "meta")])
            tau[(wl, "time")] = 0.0
            tau[(wl, "energy")] = 0.0
            e8[("τ-bench", wl)] = 0.0
            e4[("τ-bench", wl)] = 0.0
        print(f"[tau] live pairs loaded: "
              f"airline t/e={tau[('τ-airline','time')]}/{tau[('τ-airline','energy')]}  "
              f"retail t/e={tau[('τ-retail','time')]}/{tau[('τ-retail','energy')]}")
    # Recompute every E2E value with a single rep-matched estimator (so headline == stat basis)
    E2E = e2e_pairs_map()
    T3 = t3only_pairs()
    for key, (tm, tci, em, eci, basis, tsd, esd, nn) in E2E.items():
        e8[key] = tm
        e4[key] = em
    # mini-SWE: no live pair exists -> n/a, not 0
    e8[("mini-SWE", "SWE-bench Lite")] = "n/a"
    e4[("mini-SWE", "SWE-bench Lite")] = "n/a"
    PSTATS = {}
    for key, (tm, tci, em, eci, basis, tsd, esd, nn) in E2E.items():
        PSTATS[key] = (tci, eci, basis, tsd, esd, nn)
    # GPU-layer time = LLM(decode+prefill) time saving. Unlike wall-clock (=total), it excludes
    # tool wait, so tool reuse cannot inflate this value.
    GTM = gpu_layer_time_map()
    e8_gpu = dict(e8)
    PS_GPU = dict(PSTATS)
    for key, (pt, ci, sd, nn, basis) in GTM.items():
        e8_gpu[key] = pt
        PS_GPU[key] = (ci, ci, basis, sd, sd, nn)
    gt = copy_rows(e8_gpu, "measured: LLM(decode+prefill) time A/B -- GPU-layer contribution only", NA_T, PS_GPU, "time")
    # per-row basis correction: a cell absent from GTM has no llm_time instrumentation -> make the E2E fallback explicit
    for r in gt:
        k = (r["agent"], r["workload"])
        if k in GTM:
            r["basis"] = GTM[k][4]
        elif r["saving_pct"] not in ("n/a", 0.0):
            r["basis"] = ("fallback: E2E wall-clock (llm_time not instrumented for this runner); "
                          "usable as a GPU-layer proxy only because this agent's tool share is ~0% "
                          "of wall-clock, so wall-clock is decode-dominated")
            r["note"] = (r.get("note") or "") + " GPU-layer value falls back to E2E; see tool-layer table for the tool contribution."
    ge = copy_rows(e4, "measured: joint-arm GPU board energy A/B, net of idle (renamed from e4b E2E)", NA_T, PSTATS, "energy")
    tot_t = copy_rows(e8, "measured: wall-clock already spans tool + GPU layers (no wattage assumption applies to time); identical to gpu_layer_time_saving by construction", NA_T, PSTATS, "time")
    if p3:
        for rows in (gt, ge, tot_t):
            for r in rows:
                if r["agent"] == "LLMCompiler" and r["workload"] == "Math":
                    r["basis"] = "measured: llmc_math_pairs baseline vs joint (2+2 reps)"
                    r["note"] = p3note
    if tau:
        for rows in (gt, ge, tot_t):
            for r in rows:
                if r["agent"] == "τ-bench":
                    r["basis"] = "measured: live tau_e2e_pairs joint vs baseline (wall-clock A/B / GPU board energy A/B)"
                    r["note"] = tau[(r["workload"], "meta")]
    TOOLSAVE = {(r["agent"], r["workload"]): (float(r["saving_pct"]) if str(r["saving_pct"]).replace(".","",1).replace("-","",1).isdigit() else None)
                for r in tt}
    TOOLSAVE = {k: v for k, v in TOOLSAVE.items() if v is not None}
    tot_e = total_energy_rows(e4, m1_tool_calls(), TOOLSAVE, gpu_baseline_map(), PSTATS)
    if tau:
        # τ's tools are local DB reads -> external web energy is 0 -> combined = gpu-only
        for r in tot_e:
            if r["agent"] == "τ-bench":
                v = tau[(r["workload"], "energy")]
                r["gpu_only_saving_pct"] = v
                r["combined_saving_pct_100w"] = v
                r["combined_saving_pct_300w"] = v
                r["baseline_web_calls_per_run"] = 0
                r["executed_web_calls_joint_per_run"] = 0
                r["basis"] = "measured: live tau_e2e_pairs (local DB tools -> external web energy 0)"
                r["note"] = tau[(r["workload"], "meta")]

    # How much the tool-layer saving translates into E2E (resolves the denominator mismatch):
    # tool_share x tool_saving. **Time table only.** SHARE is a wall-clock share from
    # tool_time_union_s / llm_time_s (m1), so multiplying it into an energy saving mixes units
    # and the value comes out wrong by orders of magnitude (observed: AB-MCTS/HumanEval comes
    # out at 19.0% this way, but total_energy's actual upper bound there is 0.2% -- about 100x).
    # The energy side's E2E contribution is carried by total_energy_saving.csv's combined_* columns.
    SHARE = m1_tool_share()
    for r in tt:
        sh = SHARE.get((r["agent"], r["workload"]))
        try:
            sv = float(r["saving_pct"])
        except (TypeError, ValueError):
            sv = None
        if sh is None or sv is None:
            r["tool_share_of_e2e_pct"] = "n/a"
            r["e2e_contribution_pct"] = "n/a"
        else:
            r["tool_share_of_e2e_pct"] = round(sh, 1)
            r["e2e_contribution_pct"] = round(sh * sv / 100, 1)
    for r in te:
        sh = SHARE.get((r["agent"], r["workload"]))
        r["tool_share_of_e2e_pct"] = round(sh, 1) if sh is not None else "n/a"
        r["e2e_contribution_pct"] = "n/a -- tool_share is a wall-clock share; multiplying it by an "
        r["e2e_contribution_pct"] += "energy ratio mixes units. See total_energy_saving.csv."

    # Paired-measurement columns (the realized effect, measured in the same run), alongside the event-based would-be columns
    PT = paired_tool_reduction()
    for rows in (tt, te):
        for r in rows:
            k = (r["agent"], r["workload"])
            if k in PT:
                tp, tvv, ep, evv = PT[k]
                r["paired_tool_reduction_pct"] = tp
                r["paired_e2e_contribution_pct"] = ep
                r["paired_n"] = len(tvv)
                r["paired_flag"] = PAIRED_FLAGS.get(k, "")
            else:
                r["paired_tool_reduction_pct"] = "n/a"
                r["paired_e2e_contribution_pct"] = "n/a"
                r["paired_n"] = 0
                r["paired_flag"] = "no baseline/serving pair for this cell (replay-only evidence)"

    # Final honesty pass on `basis`: make sure an unmeasured cell is never labeled "measured"
    UNMEASURED = {
        ("mini-SWE", "SWE-bench Lite"): "not measured: no live memoize arm exists for this agent "
                                        "(offline replay only) -- see tool-layer table",
        ("LLMCompiler", "Math"): "reported as 0: the measured pair is confounded (see note); "
                                 "attributable reuse is ~2 avoided WolframAlpha calls",
        ("τ-bench", "τ-airline"): "reported as 0: live pair is divergence-confounded (see note)",
        ("τ-bench", "τ-retail"): "reported as 0: live pair is divergence-confounded (see note)",
    }
    for rows in (gt, ge, tot_t):
        for r in rows:
            k = (r["agent"], r["workload"])
            if k in UNMEASURED:
                r["basis"] = UNMEASURED[k]
    for r in tot_e:
        k = (r["agent"], r["workload"])
        if k in UNMEASURED:
            r["basis"] = UNMEASURED[k]

    # --- three corrections that came out of independent verification ---
    # (1) The NOT_ESTIMABLE warning was dead code -- it was only attached when the value was
    #     "n/a", but AFlow's pooled value is always filled in, so 45.9/74.0/66.0 were being
    #     published with no warning. The value stays (it was decided not to leave it blank),
    #     but the warning must always be attached.
    for rows, layer in ((tot_t, "E2E"), (tot_e, "E2E"), (gt, "GPU-layer"), (ge, "GPU-layer")):
        for r in rows:
            k = (r["agent"], r["workload"])
            val = r.get("saving_pct", r.get("gpu_only_saving_pct"))
            if k in NOT_ESTIMABLE and val not in ("n/a", None):
                cav = (f"CAVEAT: free-running arms are not comparable for this cell "
                       f"({NOT_ESTIMABLE[k]}) -- the optimizer runs an independent unseeded search "
                       f"per arm, so this {layer} number mixes caching with trajectory divergence. "
                       f"The isolated value is in replay_gpu_layer_*_saving.csv, where the request "
                       f"sequence is fixed by construction.")
                r["note"] = (r.get("note") or "") + ("; " if r.get("note") else "") + cav
    # (2) tool_layer_energy mixes two models into one column. Left buried in `basis` alone, a
    #     "time and energy agree to the decimal" row looks like a copy-paste bug -- pull the
    #     model out into its own column.
    for r in te:
        b = r.get("basis") or ""
        r["energy_model"] = ("rapl-per-call-measured" if "per-call energy ratio" in b else
                             "busy-time-proxy (energy ∝ tool busy time; equals the time-layer "
                             "value by construction)" if "busy-time proxy" in b else
                             "rapl-class-bracket (energy ∝ call count x per-class bracket; "
                             "does not track the time-layer value)" if "class bracket" in b else
                             "n/a")
    # (3) total_energy's stat_* columns belong to the gpu-only column, but sit next to the
    #     combined headline -- looking like the value is "outside its own error bars" (5
    #     rows observed). State which column the stats apply to.
    for r in tot_e:
        r["stat_applies_to"] = "gpu_only_saving_pct" if r.get("_stat") else "n/a"

    base_fields = ["agent", "workload", "saving_pct", "tool_share_of_e2e_pct",
                   "e2e_contribution_pct", "paired_tool_reduction_pct",
                   "paired_e2e_contribution_pct", "paired_n", "paired_flag", "basis", "note"]
    OUT.mkdir(parents=True, exist_ok=True)
    write("tool_layer_time_saving.csv", tt, base_fields)
    write("tool_layer_energy_saving.csv", te,
          base_fields[:-2] + ["energy_model", "basis", "note"])
    write("gpu_layer_time_saving.csv", gt, base_fields)
    write("gpu_layer_energy_saving.csv", ge, base_fields)
    write("total_time_saving.csv", tot_t, base_fields)
    write("total_energy_saving.csv", tot_e,
          ["agent", "workload", "gpu_only_saving_pct", "combined_saving_pct_100w",
           "combined_saving_pct_300w", "baseline_web_calls_per_run",
           "executed_web_calls_joint_per_run", "gpu_baseline_kj_per_run",
           "gpu_joint_kj_per_run", "stat_applies_to", "basis", "note"])

    # summary printout
    print("\n=== tool_layer_time ==="); [print(f"  {r['agent']:12s} {r['workload']:14s} {r['saving_pct']}") for r in tt]
    print("=== total_energy (gpu / 100W / 300W) ===")
    for r in tot_e:
        print(f"  {r['agent']:12s} {r['workload']:14s} {r['gpu_only_saving_pct']} / "
              f"{r['combined_saving_pct_100w']} / {r['combined_saving_pct_300w']}")


if __name__ == "__main__":
    main()
