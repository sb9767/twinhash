#!/usr/bin/env python3
"""Per-command-class split of the SWE-bench file-edit drift result (HPCA'27 #1288, Fig. 15 cells).

Uses the recorded Docker replays in RAW/rev1/st_swe/runs (no re-execution) and the analysis
module st_swe_analyze.py (imported read-only). For the out-of-band writer at its highest rate (mode dup,
p = 0.1, seeds 1-3) it re-runs the policy simulation of st_swe_analyze.simulate() for
  - ST-int-fine (the agent's own commands advance the epochs; no change signals), and
  - ST-full     (per-resource epochs: own writes + observed file changes),
both at file granularity, and counts reads, served hits and stale hits per command class.
The loop below is st_swe_analyze.simulate() with per-class counters added; every run asserts that its
totals equal simulate()'s, so the split cannot drift from the published numbers.

Classes (read-only commands): search = any command with grep (incl. cat|grep, find|grep);
view = cat / head / tail / sed -n / nl; list = find / ls / tree; git = git diff/show/log/status.

Usage: ${PYTHON:-python} experiments/05_validity_drift/fig15_drift/drift_pertool_swe.py
Output: PROCESSED/fig15_drift/swe_pertool.csv
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sec6e_validity" / "swe_files"))

import st_swe_analyze as A  # noqa: E402

OUT = PROCESSED / "fig15_drift" / "swe_pertool.csv"
POLICIES = ("ST-int-fine", "ST-full")
GRAN = "file"


def cmd_class(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^(cd\s+\S+\s*(&&|;)\s*)+", "", t)
    if re.search(r"\bgrep\b|\brg\b", t):
        return "search"
    first = t.split()[0] if t.split() else ""
    if first in ("cat", "head", "tail", "nl", "less", "more") or t.startswith("sed -n"):
        return "view"
    if first in ("find", "ls", "tree"):
        return "list"
    if first == "git":
        return "git"
    return "other"


def simulate_by_class(evs, iid, policy, gran, nondet_profile, cache_any_rc, wcache, acc):
    """st_swe_analyze.simulate() with per-class counters (same control flow, same cache)."""
    st = A.Stats()
    clocks = A.StateEpochs()
    cache: dict = {}
    ttl = {"ST-ttl10": 10.0, "ST-ttl60": 60.0}.get(policy)
    mode = {"ST-full": "walk", "ST-full-content": "content", "ST-full-git": "git"}.get(policy)
    injected_paths: set = set()

    def bump_all(scopes):
        for s in set(A.gran_map(x, iid, gran) for x in scopes):
            clocks.bump(s)
            st.bumps += 1

    for ev in evs:
        if ev.kind == "inject":
            injected_paths.add(ev.inj_path)
            if policy in A.SEES_EXTERNAL:
                bump_all(A.observed_scopes(ev, iid, mode))
            continue
        st.calls += 1
        if ev.is_ro:
            st.reads += 1
            cls = cmd_class(ev.text)
            acc[(policy, cls)]["reads"] += 1
            ok = ev.text not in nondet_profile
            if mode is not None:
                wroots = A.WATCH_ROOTS if mode != "git" else (A.REPO,)
                ok = ok and all(any(A.under(p, r) for r in wroots) for p in ev.reads)
            if ok:
                st.cacheable += 1
                scopes = [A.GLOBAL] if ev.read_unknown else [A.scope(iid, p) for p in ev.reads]
                scopes = sorted(set(A.gran_map(s, iid, gran) for s in scopes)) or [A.GLOBAL]
                token = clocks.epoch(scopes, now=ev.rec_start, ttl_s=ttl) if ttl else clocks.epoch(scopes)
                key = A.make_key("bash", A.TOOL_VERSION, {"command": ev.text}, token)
                ent = cache.get(key)
                if ent is not None:
                    st.served += 1
                    acc[(policy, cls)]["served"] += 1
                    if ent[0] != ev.fp:
                        if ev.nondet_run or ev.text in nondet_profile:
                            st.stale_nondet += 1
                            acc[(policy, cls)]["stale_nondet"] += 1
                        else:
                            st.stale += 1
                            acc[(policy, cls)]["stale"] += 1
                elif ev.success or cache_any_rc:
                    cache[key] = (ev.fp, ev.idx)
        if policy == "ST-int-coarse" and not ev.is_ro:
            bump_all([A.scope(iid, A.REPO)])
        elif policy == "ST-int-fine" and not ev.is_ro:
            bump_all(A.text_write_scopes(ev, iid, wcache))
        elif mode is not None:
            sc = A.observed_scopes(ev, iid, mode)
            if sc:
                bump_all(sc)
    return st


def main() -> None:
    ids = A.list_instance_ids()
    insts = {i: A.load_instance(i) for i in ids}
    # nondeterminism profile from the base run, exactly as st_swe_analyze.main() builds it
    nondet_profile: dict = {}
    for iid in ids:
        path = A.RUNS / A.BASE_TAG / f"{iid}.jsonl"
        if not path.exists():
            continue
        prof = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["type"] == "cmd" and r["is_ro"] and (r["out2_digest"] != r["out_digest"] or r["rc2"] != r["rc"]):
                prof.add(insts[iid].cmds[r["idx"]].text)
        nondet_profile[iid] = prof
    tags = sorted(d.name for d in A.RUNS.iterdir() if d.is_dir() and d.name.startswith("p0.10_") and d.name.endswith("_dup"))
    assert tags, "no dup p=0.1 runs"
    acc: dict = defaultdict(lambda: {"reads": 0, "served": 0, "stale": 0, "stale_nondet": 0})
    totals = defaultdict(lambda: [0, 0, 0])
    for tag in tags:
        for iid in ids:
            evs = A.load_run(tag, iid, insts[iid])
            if evs is None:
                continue
            prof = nondet_profile.get(iid, set())
            for pol in POLICIES:
                mine = simulate_by_class(evs, iid, pol, GRAN, prof, False, {}, acc)
                ref = A.simulate(evs, iid, pol, GRAN, prof, False, {})
                assert (mine.reads, mine.served, mine.stale, mine.stale_nondet) == \
                       (ref.reads, ref.served, ref.stale, ref.stale_nondet), (tag, iid, pol)
                totals[pol][0] += ref.reads
                totals[pol][1] += ref.served
                totals[pol][2] += ref.stale
    for pol, (rd, sv, stl) in totals.items():
        print(f"{pol:12s} runs={len(tags)} reads {rd} served {sv} ({100 * sv / rd:.2f}%) stale {stl} ({100 * stl / sv:.2f}% of served)")
    rows = []
    classes = sorted({c for (_, c) in acc})
    for cls in classes:
        a, b = acc[("ST-int-fine", cls)], acc[("ST-full", cls)]
        rows.append(dict(cls=cls, runs=len(tags), reads=a["reads"], int_served=a["served"], int_stale=a["stale"],
                         full_served=b["served"], full_stale=b["stale"],
                         int_stale_nondet=a["stale_nondet"], full_stale_nondet=b["stale_nondet"]))
        print(rows[-1])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(OUT)


if __name__ == "__main__":
    main()
