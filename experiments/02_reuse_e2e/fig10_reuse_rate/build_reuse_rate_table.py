#!/usr/bin/env python3
"""Tool reuse rate + decode (LLM response) reuse rate, one unified-x-axis, 18-cell table.
-> reuse_rate_tool_llm.csv  (+ e2_reuse_by_tool_aligned.csv, the same reuse rates aligned to
   the determinism-spectrum x-axis)

Columns: tool_reuse_pct next to tool_saved_bytes_pct, llm_response_reuse_pct next to
decode_calls_saved (count) + decode_call_saving_pct (ratio). decode_call_saving_pct is, by
definition, the same thing as the reuse rate (calls saved / calls total); both are kept, and
`basis` says so explicitly.

Per-cell source (priority order, recorded verbatim in `basis`):
  tool --
    (a) offline replay of a trace with a recorded output digest (replay(), global policy,
        write events retained, only verified hits count): tau x2, mini-SWE, LATS/HotpotQA,
        AB-MCTS x3, AFlow x3
    (b) live tool-memoizer counters (e9 t3only/joint results.csv's
        p_object_eligible/hits): ReAct x3, LLMCompiler x3, LATS Math/HumanEval -- no digest
        trace exists, so byte savings are n/a
  decode --
    (c) fixed-workload replay, T0-on arm (llm_trace_replay, mean over reps): 11 agent cells
    (d) live tau pair joint-arm proxy log: tau x2 (the only source -- stated as free-running)
    (e) exact-duplicate count in the captured trace: mini-SWE (structurally 0 -- its context
        only grows)
"""
from __future__ import annotations

import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # experiments/
sys.path.insert(0, str(HERE.parents[1] / "01_characterization" / "_shared"))
sys.path.insert(0, str(HERE.parents[0] / "fig12_reduction"))  # build_replay_tables.py's home
from common.paths import PROCESSED, RAW  # noqa: E402
from common.tool_reuse_replay import (  # noqa: E402
    load_agentbench, load_swe_bench_lite, load_tau, replay,
)
import v2_events_to_toolevent as V  # noqa: E402

from build_replay_tables import CELLDIR as REPLAY_CELLS  # noqa: E402
from build_replay_tables import cell_reps  # noqa: E402

OUT = PROCESSED / "fig10_reuse_rate"
REPLAY_SRC = RAW / "llm_trace_replay"
PAPER_FIGURE_DATA = RAW / "paper_figure_data"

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
CELL_OF = {v: k for k, v in REPLAY_CELLS.items()}        # (agent, wl) -> dirname


# ---------- tool: (a) digest-trace replay ----------

def digest_cell(evs) -> dict:
    s = replay(evs, "global")
    return {
        "tool_reuse_pct": round(100 * s.verified_hits / s.read_calls, 1) if s.read_calls else "n/a",
        "tool_saved_bytes_pct": round(100 * s.avoided_bytes / s.total_bytes, 1) if s.total_bytes else "n/a",
        "tool_reads": s.read_calls,
        "tool_basis": (f"measured: offline replay of the recorded tool trace (global policy, write "
                       f"events retained for epoch invalidation); only fingerprint-verified hits "
                       f"count as reuse ({s.verified_hits}/{s.read_calls} reads, "
                       f"{s.mismatch_hits} mismatches rejected)"),
    }


def digest_sources() -> dict:
    out = {}
    tau = load_tau()
    for dom, wl in (("tau::airline", "τ-airline"), ("tau::retail", "τ-retail")):
        out[("τ-bench", wl)] = digest_cell([e for e in tau if e.share_domain == dom])
    out[("mini-SWE", "SWE-bench Lite")] = digest_cell(load_swe_bench_lite())
    out[("LATS", "HotpotQA")] = digest_cell(load_agentbench())
    for bench, wl in (("hotpotqa", "HotpotQA"), ("math", "Math"), ("humaneval", "HumanEval")):
        evs, _ = V.load_abmcts_v2_bench(bench)
        out[("AB-MCTS", wl)] = digest_cell(evs)
    for bench, wl in (("HotpotQA", "HotpotQA"), ("MATH", "Math"), ("HumanEval", "HumanEval")):
        evs, _ = V.load_aflow_v2_bench(bench)
        out[("AFlow", wl)] = digest_cell(evs)
    return out


# ---------- tool: (b) live tool-memoizer counters ----------

LIVE_TOOL_DIRS = {
    ("ReAct", "HotpotQA"): ["e9_t0_matrix/react_hotpotqa"],
    ("ReAct", "Math"): ["e9_t0_matrix/react_math"],
    ("ReAct", "HumanEval"): ["e9_t0_matrix/react_humaneval"],
    ("LLMCompiler", "HotpotQA"): ["e9_t0_matrix/llmcompiler_hotpotqa"],
    ("LLMCompiler", "Math"): ["llmc_math_pairs"],
    ("LLMCompiler", "HumanEval"): ["e9_t0_matrix/llmcompiler_humaneval"],
    ("LATS", "Math"): ["e9_t0_matrix/lats_math"],
    ("LATS", "HumanEval"): ["e9_t0_matrix/lats_humaneval"],
}


def live_tool_cell(bases: list[str]) -> dict | None:
    per_rep, arms = [], set()
    for base in bases:
        for pat in ("t3only_r[0-9]", "joint_r[0-9]"):
            for d in sorted(glob.glob(str(RAW / base / pat))):
                p = Path(d) / "results.csv"
                if not p.exists():
                    continue
                rows = list(csv.DictReader(p.open(encoding="utf-8-sig")))
                if not rows or rows[-1].get("status") != "ok":
                    continue
                r = rows[-1]
                try:
                    elig = int(float(r.get("p_object_eligible_calls") or 0))
                    hits = int(float(r.get("p_object_hits") or 0))
                except ValueError:
                    continue
                per_rep.append((elig, hits))
                arms.add(Path(d).name.rsplit("_r", 1)[0])
    if not per_rep:
        return None
    if sum(e for e, _ in per_rep) == 0:
        return {"tool_reuse_pct": 0.0, "tool_saved_bytes_pct": 0.0, "tool_reads": 0,
                "tool_stat_n": len(per_rep),
                "tool_basis": ("measured: live memoizer ran but the agent issued zero eligible "
                               "tool calls in these reps -- reuse is structurally 0, not unmeasured")}
    tot_e = sum(e for e, _ in per_rep)
    tot_h = sum(h for _, h in per_rep)
    rates = [100 * h / e for e, h in per_rep if e > 0]
    return {
        "tool_reuse_pct": round(100 * tot_h / tot_e, 1),
        "tool_saved_bytes_pct": "n/a",
        "tool_reads": tot_e,
        "tool_stat_min": round(min(rates), 1), "tool_stat_max": round(max(rates), 1),
        "tool_stat_n": len(per_rep),
        "tool_basis": (f"measured: live tool-memoizer counters (p_object hits/eligible) pooled over "
                       f"{len(per_rep)} {'/'.join(sorted(arms))} rep(s); no digest-recorded tool "
                       f"trace exists for this cell, so byte savings are not computable"),
    }


# ---------- decode ----------

def decode_from_replay(cell: str) -> dict | None:
    reps = cell_reps(REPLAY_SRC / cell)
    if not reps:
        return None
    rates = [100 * on["hits"] / max(on["requests"], 1) for _, on in reps]
    hits = [on["hits"] for _, on in reps]
    reqs = [on["requests"] for _, on in reps]
    return {
        "llm_response_reuse_pct": round(st.mean(rates), 1),
        "decode_calls_saved": round(st.mean(hits), 1),
        "decode_calls_total": round(st.mean(reqs), 1),
        "decode_call_saving_pct": round(st.mean(rates), 1),
        "llm_stat_min": round(min(rates), 1), "llm_stat_max": round(max(rates), 1),
        "llm_stat_n": len(reps),
        "llm_basis": (f"measured: fixed-workload trace replay, T0-on arm, mean over {len(reps)} "
                      f"repetition(s); decode_call_saving_pct equals the reuse rate by definition "
                      f"(served calls / total calls)"),
    }


def decode_from_tau(env: str) -> dict | None:
    per = []
    for d in sorted(glob.glob(str(RAW / "tau_e2e_pairs" / env / "joint_r[0-9]"))):
        p = Path(d) / "proxy_log.jsonl"
        if not p.exists():
            continue
        tot = hit = 0
        for line in p.open(encoding="utf-8"):
            if '"cache_result"' not in line:
                continue
            tot += 1
            hit += int('"cache_result": "hit"' in line or '"cache_result":"hit"' in line)
        if tot:
            per.append((tot, hit))
    if not per:
        return None
    rates = [100 * h / t for t, h in per]
    return {
        "llm_response_reuse_pct": round(st.mean(rates), 1),
        "decode_calls_saved": round(st.mean([h for _, h in per]), 1),
        "decode_calls_total": round(st.mean([t for t, _ in per]), 1),
        "llm_stat_min": round(min(rates), 1), "llm_stat_max": round(max(rates), 1),
        "llm_stat_n": len(per),
        "decode_call_saving_pct": round(st.mean(rates), 1),
        "llm_basis": (f"measured: live paired serving (tau_e2e_pairs joint arm, T0 on), proxy hit "
                      f"rate over {len(per)} rep(s). Free-running (not trace replay) -- the only "
                      f"live decode source for tau; supersedes the older 'no_proxy_data 0.0' entry "
                      f"in the e9 t0 spectrum data"),
    }


def decode_from_capture(cell: str) -> dict | None:
    tr = REPLAY_SRC / cell / "trace.jsonl"
    if not tr.exists():
        return None
    seen, dup, tot = set(), 0, 0
    for line in tr.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line).get("body") or ""
            s = json.dumps(json.loads(body).get("messages"), ensure_ascii=False, sort_keys=True)
        except (json.JSONDecodeError, TypeError):
            continue
        tot += 1
        if s in seen:
            dup += 1
        seen.add(s)
    if not tot:
        return None
    return {
        "llm_response_reuse_pct": round(100 * dup / tot, 1),
        "decode_calls_saved": dup,
        "decode_calls_total": tot,
        "decode_call_saving_pct": round(100 * dup / tot, 1),
        "llm_stat_n": 1,
        "llm_basis": (f"measured: exact-duplicate prompts in the captured baseline trace "
                      f"({dup}/{tot}) -- the upper bound a response cache could serve; for this "
                      f"agent the context grows monotonically so repeats are structurally absent"),
    }


def main() -> None:
    dig = digest_sources()
    e9_free = {}
    # Optional input: skipped when the file is absent.
    p = PAPER_FIGURE_DATA / "e9_t0_spectrum.csv"
    if p.exists():
        for r in csv.DictReader(p.open(encoding="utf-8-sig")):
            g = r["group"].replace(" FC", "").replace("mini-SWE (SWE-bench Lite)", "mini-SWE")
            try:
                e9_free[(g, r["workload"])] = float(r["hit_pct"])
            except ValueError:
                pass

    rows = []
    for a in AGENTS:
        for wl in WORKLOADS[a]:
            k = (a, wl)
            row = {"agent": a, "workload": wl,
                   "tool_reuse_pct": "n/a", "tool_saved_bytes_pct": "n/a", "tool_reads": "n/a",
                   "tool_stat_min": "n/a", "tool_stat_max": "n/a", "tool_stat_n": "n/a",
                   "llm_response_reuse_pct": "n/a", "decode_calls_saved": "n/a",
                   "decode_calls_total": "n/a", "decode_call_saving_pct": "n/a",
                   "llm_stat_min": "n/a", "llm_stat_max": "n/a", "llm_stat_n": "n/a",
                   "tool_basis": "", "llm_basis": "", "note": ""}
            t = dig.get(k) or (live_tool_cell(LIVE_TOOL_DIRS[k]) if k in LIVE_TOOL_DIRS else None)
            if t:
                row.update(t)
            else:
                row["tool_basis"] = "no tool trace or live memoizer run exists for this cell"
            if a == "τ-bench":
                d = decode_from_tau("airline" if "airline" in wl else "retail")
            elif a == "mini-SWE":
                d = decode_from_capture("swe_bench_lite")
            else:
                d = decode_from_replay(CELL_OF.get(k, ""))
            if d:
                row.update(d)
            free = e9_free.get(k)
            if free is not None and row["llm_response_reuse_pct"] != "n/a":
                row["note"] = (f"free-running live hit rate (e9 spectrum): {free:.1f}% -- replay "
                               f"value is the fixed-workload counterpart")
            rows.append(row)

    fields = ["agent", "workload",
              "tool_reuse_pct", "tool_saved_bytes_pct", "tool_reads",
              "tool_stat_min", "tool_stat_max", "tool_stat_n",
              "llm_response_reuse_pct", "decode_calls_saved", "decode_calls_total",
              "decode_call_saving_pct", "llm_stat_min", "llm_stat_max", "llm_stat_n",
              "tool_basis", "llm_basis", "note"]
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "reuse_rate_tool_llm.csv"
    with p.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {p.name} ({len(rows)} rows)")
    for r in rows:
        print(f"  {r['agent']:10s} {r['workload']:14s} tool={str(r['tool_reuse_pct']):>5s} "
              f"bytes={str(r['tool_saved_bytes_pct']):>5s} | llm={str(r['llm_response_reuse_pct']):>5s} "
              f"saved={str(r['decode_calls_saved']):>6s}/{str(r['decode_calls_total']):>6s}")

    # ---- the same reuse rates, aligned to the determinism-spectrum x-axis ----
    # Read from the stable RAW staging copy (not PROCESSED/fig06_tool_determinism/), so this
    # still resolves under a TWINHASH_PROCESSED override -- this is Fig.6's frozen output,
    # a cross-figure input here, not something this script regenerates itself.
    src = PAPER_FIGURE_DATA / "tool_determinism_spectrum.csv"
    if src.exists():
        out_rows = []
        for r in csv.DictReader(src.open(encoding="utf-8-sig")):
            if r.get("row_kind") != "tool_cell":
                continue
            out_rows.append({
                "class_rank": r["class_rank"], "determinism_class": r["determinism_class"],
                "tool": r["tool"], "agent_framework": r["agent_framework"],
                "benchmark": r["benchmark"], "reads": r["read_calls"],
                "verified_reuse_pct": r["verified_reuse_pct"],
                "poisoned_pct": r["unsafe_if_naive_pct"],
                "naive_hits": r["naive_hits"], "verified_hits": r["verified_hits"],
                "mismatch_hits": r["mismatch_hits"],
                "basis": ("derived from tool_determinism_spectrum.csv (same replay, write events "
                          "retained); poisoned_pct = mismatched hits / input-key hits"),
            })
        p2 = OUT / "e2_reuse_by_tool_aligned.csv"
        with p2.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
        print(f"wrote {p2.name} ({len(out_rows)} rows, determinism-class order)")


if __name__ == "__main__":
    main()
