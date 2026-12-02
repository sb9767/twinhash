#!/usr/bin/env python3
"""Offline equivalence check for tau_probe.py's fixed ToolMemo keying,
against every already-recorded memoize-arm tau-bench run.

Read-only, no server/GPU/network, no live run of tau_probe.py at all (hard
constraint for this task): replays each recorded run's agent trajectories
(tau_logs/*.json) and gold-action reward replays exactly like a prior
tau_live_check.py analysis already did (same action parsing, same
true-output resimulation on a fresh DB per task, same reward-phase/
gold-replay reconstruction from "###STOP###"/terminate-tool boundaries),
but drives it through BOTH the original ToolMemo's keying (OLD -- trusted
directly from the recorded events, since that's literally what the real,
already-run ToolMemo itself decided) and the fixed one (NEW -- an
independent simulation of tau_probe.py's ToolMemo.key()/begin_task(), call
for call, in the same traversal) side by side, so every row below is a
same-events, same-order comparison of the two keying rules.

Scope: every memoize arm, both domains -- joint_r1..joint_r5,
joint_cap2_r1..joint_cap2_r2, t3only_r1..t3only_r2, under
RAW/tau_e2e_pairs/{retail,airline}/. baseline_r* (observe mode, nothing
ever served) and _smoke_retail are out of scope and skipped.

Usage: ${PYTHON:-python}  (an environment with tau_bench and litellm, see envs/serving.txt)
       experiments/02_reuse_e2e/runtime_checks/tau_memo_epoch_check.py
Writes PROCESSED/runtime_checks/tau_memo_epoch_check.csv and prints a
per-run and per-domain-total summary.
"""
from __future__ import annotations

import copy
import csv
import glob
import hashlib
import importlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW, THIRD_PARTY  # noqa: E402

TAU_BENCH_ROOT = THIRD_PARTY / "tau-bench"
if str(TAU_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(TAU_BENCH_ROOT))

from integration.tau_probe import TAU_WRITE_TOOLS  # noqa: E402  (same constant tau_probe.py itself uses)

RES = RAW / "tau_e2e_pairs"
OUT_CSV = PROCESSED / "runtime_checks" / "tau_memo_epoch_check.csv"

RESPOND = "respond"
TERMINATE = {"transfer_to_human_agents"}
# Only these arms -- the memoize arms this check is for. baseline_r* is
# observe mode (nothing is ever served, so there is nothing for this script
# to re-key) and is out of scope.
ARM_DIRS = ("joint_r*", "joint_cap2_r*", "t3only_r*")


def digest128(text: str) -> str:  # == tau_probe._digest128
    return hashlib.blake2b(" ".join(str(text).split()).encode("utf-8", errors="replace"), digest_size=16).hexdigest()


def probe_key_old(env: str, tool: str, kwargs: dict, epoch: int) -> str:  # == original ToolMemo.key
    canon = json.dumps({"env": env, "tool": tool, "args": kwargs, "epoch": epoch},
                       sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.blake2b(canon.encode("utf-8"), digest_size=16).hexdigest()


def probe_key_new(env: str, task, tool: str, kwargs: dict, epoch: int) -> str:  # == fixed ToolMemo.key
    if epoch == 0:
        payload = {"env": env, "tool": tool, "args": kwargs, "epoch": 0}
    else:
        payload = {"env": env, "task": task, "tool": tool, "args": kwargs, "epoch": epoch}
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.blake2b(canon.encode("utf-8"), digest_size=16).hexdigest()


REG, PRISTINE = {}, {}
for _dom in ("airline", "retail"):
    _mod = importlib.import_module(f"tau_bench.envs.{_dom}.tools")
    REG[_dom] = {c.get_info()["function"]["name"]: c for c in _mod.ALL_TOOLS}
    PRISTINE[_dom] = importlib.import_module(f"tau_bench.envs.{_dom}.data").load_data()


def true_step(dom: str, data: dict, name: str, kwargs: dict) -> str:  # == Env.step tool branch
    cls = REG[dom].get(name)
    if cls is None:
        return f"Unknown action {name}"
    try:
        return cls.invoke(data=data, **copy.deepcopy(kwargs))
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}"


def actions_of(traj: list) -> list:
    """(name, kwargs, recorded_observation) for each agent step -- identical
    to tau_live_check.py's actions_of (ChatReActAgent.generate_next_step's own
    parsing: content.split("Action:")[-1] -> json, else respond)."""
    out = []
    i = 2  # [system, first user obs, (assistant, obs)*]
    while i < len(traj):
        msg = traj[i]
        assert msg["role"] == "assistant", (i, msg["role"])
        content = msg.get("content") or ""
        action_str = content.split("Action:")[-1].strip()
        try:
            parsed = json.loads(action_str)
            name, kwargs = parsed["name"], parsed["arguments"]
        except json.JSONDecodeError:
            name, kwargs = RESPOND, {"content": action_str}
        obs = traj[i + 1]["content"] if i + 1 < len(traj) else None
        if name != RESPOND and obs is not None:
            assert obs.startswith("API output: "), obs[:80]
            obs = obs[len("API output: "):]
        out.append((name, kwargs, obs))
        i += 2
    return out


GOLD = {}
from tau_bench.envs.retail.tasks_test import TASKS_TEST as _RT  # noqa: E402
from tau_bench.envs.airline.tasks_test import TASKS as _AT  # noqa: E402
GOLD["retail"], GOLD["airline"] = _RT, _AT


def analyze_process(dom: str, results: list, events: list, run_label: str) -> Counter:
    """Same agent-action + gold-replay traversal as tau_live_check.py's
    analyze_process, computing OLD (trusted from the recorded events -- what
    the original ToolMemo actually decided) and NEW (an independent
    simulation of the fixed ToolMemo, call for call, same order) served/stale
    counts side by side."""
    c = Counter()
    ev_i = [0]
    # NEW-scheme per-process state: persists across this process's tasks,
    # exactly like one real (fixed) ToolMemo instance's lifetime.
    new_epoch0: dict = {}          # key -> (task, true_digest) -- domain-wide, shared
    new_private: dict = {}         # (task, key) -> (task, true_digest) -- task-private
    new_epoch = {"v": 0}           # reset at every task boundary; untouched during gold phase

    def one_call(task, phase: str, data: dict, name: str, kwargs: dict) -> None:
        ev = events[ev_i[0]]
        ev_i[0] += 1
        assert ev["tool"] == name, (run_label, ev_i[0], ev["tool"], name, phase)
        truth = true_step(dom, data, name, kwargs)
        truth = "" if truth is None else str(truth)
        tdig = digest128(truth)

        if name in TAU_WRITE_TOOLS:
            c[f"{phase}_writes"] += 1
            if phase == "agent":
                new_epoch["v"] += 1  # NEW: only a LIVE write advances the live epoch
            return

        c[f"{phase}_reads"] += 1
        c["calls_old"] += 1

        # ---- OLD scheme: trust the recorded decision (that IS what the
        # original, already-run ToolMemo decided for this exact call) ----
        if ev.get("reused"):
            c["served_old"] += 1
            c[f"served_old_{phase}"] += 1
            stale_old = ev.get("output_digest") != tdig
            c["stale_old"] += int(stale_old)
            c[f"stale_old_{phase}"] += int(stale_old)

        # ---- NEW scheme: independent simulation of the fixed ToolMemo ----
        if phase == "gold":
            # Bypassed entirely by construction (Env.calculate_reward patch):
            # never looked up, never committed. Nothing to simulate -- this
            # IS the fix, not an approximation of it.
            c["calls_new_gold_bypassed"] += 1
            return
        c["calls_new"] += 1
        if new_epoch["v"] == 0:
            key_new = probe_key_new(dom, None, name, kwargs, 0)
            cache, cache_key = new_epoch0, key_new
        else:
            key_new = probe_key_new(dom, task, name, kwargs, new_epoch["v"])
            cache, cache_key = new_private, (task, key_new)
        if cache_key in cache:
            _prov_task, prov_dig = cache[cache_key]
            c["served_new"] += 1
            stale_new = prov_dig != tdig
            c["stale_new"] += int(stale_new)
        else:
            cache[cache_key] = (task, tdig)

    def gold_replay(task) -> None:
        data = copy.deepcopy(PRISTINE[dom])  # calculate_reward(): self.data = self.data_load_func()
        for a in GOLD[dom][task].actions:
            if a.name in TERMINATE:
                continue
            assert a.name != RESPOND
            one_call(task, "gold", data, a.name, a.kwargs)

    for res in results:
        task = res["task_id"]
        new_epoch["v"] = 0  # NEW: task boundary (Env.reset) -- live epoch resets to 0
        data = copy.deepcopy(PRISTINE[dom])
        for name, kwargs, obs in actions_of(res["traj"]):
            if name == RESPOND:
                if obs is not None and "###STOP###" in obs:
                    gold_replay(task)
                continue
            if name in TERMINATE:
                # tool executes first (no data effect), then calculate_reward()
                # (gold events), then the probe records the transfer event.
                gold_replay(task)
                one_call(task, "agent", data, name, kwargs)
                continue
            one_call(task, "agent", data, name, kwargs)
    assert ev_i[0] == len(events), (run_label, ev_i[0], len(events))
    return c


FIELDS = [
    "domain", "arm", "run", "tasks", "rewards",
    "calls_old", "served_old", "served_old_agent", "served_old_gold",
    "stale_old", "stale_old_agent", "stale_old_gold",
    "calls_new", "served_new", "stale_new", "calls_new_gold_bypassed",
]


def main() -> None:
    rows = []
    for dom_dir in sorted((RES).iterdir()):
        if not dom_dir.is_dir() or dom_dir.name not in ("retail", "airline"):
            continue
        dom = dom_dir.name
        run_dirs: list[Path] = []
        for pattern in ARM_DIRS:
            run_dirs.extend(sorted(dom_dir.glob(pattern)))
        for dpath in sorted(run_dirs):
            arm = dpath.name.rsplit("_r", 1)[0]
            events_path = dpath / "results.events.jsonl"
            if not events_path.exists():
                continue
            events = [json.loads(x) for x in events_path.read_text().splitlines() if x.strip()]
            logs = sorted(glob.glob(str(dpath / "tau_logs" / "*.json")))
            start = 0
            for li, lf in enumerate(logs):
                results = json.loads(Path(lf).read_text())
                n_tool = 0
                for r in results:
                    for a in actions_of(r["traj"]):
                        if a[0] == RESPOND:
                            if a[2] is not None and "###STOP###" in a[2]:
                                n_tool += sum(1 for g in GOLD[dom][r["task_id"]].actions if g.name not in TERMINATE)
                            continue
                        if a[0] in TERMINATE:
                            n_tool += sum(1 for g in GOLD[dom][r["task_id"]].actions if g.name not in TERMINATE)
                        n_tool += 1
                proc_events = events[start:start + n_tool]
                start += n_tool
                label = f"{dpath.parent.name}/{dpath.name}#{li + 1}"
                c = analyze_process(dom, results, proc_events, label)
                rows.append({
                    "domain": dom, "arm": arm, "run": label, "tasks": len(results),
                    "rewards": round(sum(float(r["reward"]) for r in results), 2),
                    **c,
                })
            assert start == len(events), (dpath, start, len(events))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, 0) for k in FIELDS})
    print(f"wrote {OUT_CSV}")

    for r in rows:
        print(
            f"[{r['run']}] tasks={r['tasks']} rewards={r['rewards']} "
            f"served_old={r.get('served_old', 0)} (agent={r.get('served_old_agent', 0)} "
            f"gold={r.get('served_old_gold', 0)}) stale_old={r.get('stale_old', 0)} "
            f"(agent={r.get('stale_old_agent', 0)} gold={r.get('stale_old_gold', 0)}) | "
            f"served_new={r.get('served_new', 0)} stale_new={r.get('stale_new', 0)}"
        )

    totals: dict[str, Counter] = {"retail": Counter(), "airline": Counter(), "TOTAL": Counter()}
    for r in rows:
        for k in FIELDS[5:]:
            totals[r["domain"]][k] += r.get(k, 0)
            totals["TOTAL"][k] += r.get(k, 0)
    print("--- per-domain / grand totals (memoize arms: joint, joint_cap2, t3only) ---")
    for dom_label in ("retail", "airline", "TOTAL"):
        t = totals[dom_label]
        print(
            f"[{dom_label}] served_old={t['served_old']} (agent={t['served_old_agent']} "
            f"gold={t['served_old_gold']}) stale_old={t['stale_old']} "
            f"(agent={t['stale_old_agent']} gold={t['stale_old_gold']}) | "
            f"served_new={t['served_new']} stale_new={t['stale_new']}"
        )
        if t["stale_new"] != 0:
            print(f"WARNING: stale_new != 0 for {dom_label} -- the fix did not eliminate stale serves!")


if __name__ == "__main__":
    main()
