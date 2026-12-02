#!/usr/bin/env python3
"""Within-task evidence for web-search reuse (read-only over existing run logs).

Two questions:
  (1) Where did the evaluation reuse web search? For every Fig. 11 HotpotQA tool hit
      (hotpot_observe_reflag object events, the builder's source), is the first execution of the
      same key in the same task (sample_key)? Plus: in the July 26 capture, are repeated keys ever
      seen in another task?
  (2) Within a task, does a repeated search return the same result as its first execution?
      Only baseline-arm runs count (every call executed, nothing served from a cache):
        - AB-MCTS probe baseline runs (tool_events.jsonl, output digest of {result, document})
          [7/25 set, and v2 = 7/20 set]. The memoizer key is {benchmark, tool, input, epoch}, i.e.
          term-only within a run (the "task" field is the benchmark name, not the question), so the
          task of each call comes from joining tool_events.jsonl with results.events.jsonl (kind=tool,
          which carries task_index) by position; elapsed_s must agree on every row.
        - LLMCompiler HotpotQA baseline runs (results.events.jsonl, search only)
        - July 26 capture (july_calls.jsonl): LATS by observation text (exact only; the env
          dict digest carries a step counter), AB-MCTS by object digest

Output: PROCESSED/sec6e_validity/web_wikipedia/within_task_summary.csv (+ printed table)
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from st_web_common import OUT as OUT_DIR, RAW_ROOT as RES, stage  # noqa: E402

OUT = OUT_DIR / "within_task_summary.csv"


def jl(p):
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def not_capture(p: str) -> bool:
    return not (Path(p).parent / ".capture_run").exists()


def truthy(x) -> bool:
    return x is True or str(x).strip().lower() == "true"


def abm_joined(run_dir: Path):
    """AB-MCTS tool_events rows with task_index attached (position join, checked by elapsed_s)."""
    te = list(jl(run_dir / "tool_events.jsonl"))
    ev = [r for r in jl(run_dir / "results.events.jsonl") if r.get("kind") == "tool"]
    assert len(te) == len(ev), (run_dir, len(te), len(ev))
    for a, b in zip(te, ev):
        assert abs(float(a.get("elapsed_s") or 0) - float(b.get("elapsed_s") or 0)) < 1e-6, run_dir
        a["task_index"] = b.get("task_index")
    return te


def main() -> None:
    rows = []

    # (1a) Fig. 11 hits: same task? LATS events carry sample_key (HotpotWikiEnv.reset marks each
    # question). LLMCompiler/ReAct events do NOT (sample_key "" / index 0 for every event), so their
    # task is recovered from the run log: questions run one at a time and the log prints each
    # question's latency, whose running sum reproduces the event timeline (checked: sum == last end).
    reflag_dir = RES / "hotpot_observe_reflag"
    all_ev = list(jl(reflag_dir / "P_Object_observe_reflag.events.jsonl"))

    def log_task_of(agent_key):
        import re
        log = reflag_dir / f"{agent_key}.log"
        if not log.exists():
            return None
        lat = [float(x) for x in re.findall(r"^Latency: ([\d.]+) sec", log.read_text(errors="replace"), re.M)]
        rows_a = [r for r in all_ev if r.get("agent_key") == agent_key and r.get("start_offset_s") not in (None, "")]
        if not lat or not rows_a:
            return None
        t0 = min(float(r["start_offset_s"]) for r in rows_a)
        ends, acc = [], t0
        for x in lat:
            acc += x
            ends.append(acc)
        return lambda t: next((i + 1 for i, e in enumerate(ends) if t <= e + 0.5), len(ends))

    ev = [r for r in all_ev if r.get("kind") == "object"]
    ev.sort(key=lambda r: (r.get("agent_key", ""), float(r.get("start_offset_s") or 0)))
    task_fn = {a: log_task_of(a) for a in {r.get("agent_key") for r in ev}
               if not any(x.get("sample_key") for x in ev if x.get("agent_key") == a)}
    seen, stat = {}, {}
    for r in ev:
        a = r.get("agent_key")
        task = task_fn[a](float(r["start_offset_s"])) if task_fn.get(a) else r.get("sample_key")
        k = (a, r.get("input_digest") or r.get("p_object_digest"))
        if r.get("p_object_hit") and str(r.get("p_object_hit")) != "False":
            s = stat.setdefault(a + (" [task from log]" if task_fn.get(a) else ""), [0, 0])
            s[0 if task in seen.get(k, set()) else 1] += 1
        seen.setdefault(k, set()).add(task)
    for cell, (same, other) in sorted(stat.items()):
        rows.append({"question": "Fig11 hit locality", "source": f"hotpot_observe_reflag {cell}",
                     "n": same + other, "same_task": same, "other_task": other, "identical": "", "different": ""})

    # (1a') AB-MCTS HotpotQA Fig. 11 tool source (v2 = 7/20 set, plus the 7/25 set used by the
    # later builder): verified would-be hits, first execution of the key in the same task?
    for pattern, label in (("abmcts_probe_v2/hotpotqa/baseline_r*", "AB-MCTS v2 (7/20 set)"),
                           ("abmcts_probe/hotpotqa/baseline_r*", "AB-MCTS 7/25 set")):
        same = other = 0
        cross = []
        for d in sorted(glob.glob(str(RES / pattern))):
            if not (Path(d) / "tool_events.jsonl").exists():
                continue
            first_task = {}
            for r in abm_joined(Path(d)):
                k = r.get("input_digest")
                if truthy(r.get("verified")):
                    if first_task.get(k) == r["task_index"]:
                        same += 1
                    else:
                        other += 1
                        cross.append(f"{Path(d).name}:{k[:8]}:task{first_task.get(k)}->task{r['task_index']}")
                first_task.setdefault(k, r["task_index"])
        rows.append({"question": "Fig11 hit locality", "source": label + (" [" + "; ".join(cross) + "]" if cross else ""),
                     "n": same + other, "same_task": same, "other_task": other, "identical": "", "different": ""})

    # (1b) July capture: repeated keys across tasks?
    calls = [r for r in jl(stage("july_calls.jsonl")) if not r["error"]]
    for system in ("lats", "abmcts"):
        cs = sorted((r for r in calls if r["system"] == system), key=lambda r: float(r["t_start"]))
        seen_k, same, other = {}, 0, 0
        for r in cs:
            k = r["input_key_digest"]
            if k in seen_k:
                if r["session"] in seen_k[k]:
                    same += 1
                else:
                    other += 1
            seen_k.setdefault(k, set()).add(r["session"])
        rows.append({"question": "repeat locality", "source": f"july26 capture {system}", "n": same + other,
                     "same_task": same, "other_task": other, "identical": "", "different": ""})

    # (2) within-task identity, baseline arms only
    def abm(pattern, label):
        same = diff = 0
        for d in sorted(glob.glob(str(RES / pattern))):
            if not (Path(d) / "tool_events.jsonl").exists() or not not_capture(str(Path(d) / "x")):
                continue
            first = {}
            for r in abm_joined(Path(d)):
                k, out = r.get("input_digest"), r.get("output_digest")
                if not k or not out:
                    continue
                kk = (r["task_index"], k)
                if kk in first:
                    same += out == first[kk]
                    diff += out != first[kk]
                else:
                    first[kk] = out
        rows.append({"question": "within-task identity", "source": label, "n": same + diff,
                     "same_task": "", "other_task": "", "identical": same, "different": diff})

    abm("abmcts_probe/hotpotqa/baseline_r*", "AB-MCTS baseline (7/25 set)")
    abm("abmcts_probe_v2/hotpotqa/baseline_r*", "AB-MCTS baseline v2 (7/20 set)")

    same = diff = 0
    for p in sorted(glob.glob(str(RES / "e9_t0_matrix/llmcompiler_hotpotqa/baseline_r*/results.events.jsonl"))):
        tools = sorted((r for r in jl(p) if r.get("kind") == "tool" and r.get("name") == "search"),
                       key=lambda r: float(r["start_offset_s"]))
        first = {}
        for r in tools:
            k = (r.get("sample_index"), r.get("input_digest"))
            if k in first:
                same += r.get("output_digest") == first[k]
                diff += r.get("output_digest") != first[k]
            else:
                first[k] = r.get("output_digest")
    rows.append({"question": "within-task identity", "source": "LLMCompiler baseline (search)", "n": same + diff,
                 "same_task": "", "other_task": "", "identical": same, "different": diff})

    for system in ("lats", "abmcts"):
        cs = sorted((r for r in calls if r["system"] == system), key=lambda r: float(r["t_start"]))
        first, same, diff = {}, 0, 0
        for r in cs:
            k = (r["session"], r["input_key_digest"])
            if system == "lats":
                h = r["july_obs_norm_sha"] if r["july_obs_status"] == "exact" else None
            else:
                h = r["july_output_digest"]
            if k in first:
                if h is None or first[k] is None:
                    continue
                same += h == first[k]
                diff += h != first[k]
            else:
                first[k] = h
        rows.append({"question": "within-task identity", "source": f"july26 capture {system}", "n": same + diff,
                     "same_task": "", "other_task": "", "identical": same, "different": diff})

    ident = [r for r in rows if r["question"] == "within-task identity"]
    tot_i = sum(r["identical"] for r in ident)
    tot_n = sum(r["n"] for r in ident)
    rows.append({"question": "within-task identity", "source": "TOTAL (baseline arms)", "n": tot_n,
                 "same_task": "", "other_task": "", "identical": tot_i, "different": tot_n - tot_i})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"within-task identical: {tot_i}/{tot_n} = {100 * tot_i / tot_n:.1f}%")


if __name__ == "__main__":
    main()
