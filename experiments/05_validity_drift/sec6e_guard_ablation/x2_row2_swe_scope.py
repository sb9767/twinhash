#!/usr/bin/env python3
"""X2 row 2: mini-SWE shell reuse with vs. without a trajectory (task) scope.

Read-only. Parses the two SWE-bench Lite trace files named in
common.tool_reuse_replay.SWE_LITE_TRACE_PATHS directly (no loader), replays an
argument-only cache under two scopes, and classifies every hit by where the served bytes
came from:
  same_instance            provider = earlier call in the same SWE instance
  other_instance_same_repo provider = a different instance of the same GitHub repo
  other_instance_other_repo provider = a different repository
A hit is "unsafe" when the recorded output digest of the current call differs from the
provider's (the bytes an argument-only cache would have served were wrong).
Cache rule = replay(): first successful output per key, never refreshed by a hit.
Cross-check: the counts must equal replay(load_swe_bench_lite(), policy).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

from common.tool_reuse_replay import SWE_LITE_TRACE_PATHS, load_swe_bench_lite, replay  # noqa: E402

OUT = PROCESSED / "sec6e_guard_ablation" / "evidence"


def repo_of(agent_key: str) -> str:
    inst = agent_key.removeprefix("minisweagent_")
    return inst.rsplit("-", 1)[0]          # e.g. django__django-10914 -> django__django


def load_raw():
    evs = []
    for p in SWE_LITE_TRACE_PATHS:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") != "tool" or r.get("is_finish_or_reset"):
                continue
            ok = (r.get("returncode") == 0) and not r.get("exception_info")
            evs.append((r["agent_key"], str(r["input_digest"]), str(r.get("output_digest", "")), ok,
                        str(r.get("input_preview") or "")[:80]))
    return evs


def run(evs, scope: str):
    task_cache: dict[tuple, tuple[str, str]] = {}
    dom_cache: dict[str, tuple[str, str]] = {}
    c = Counter()
    for inst, key, fp, ok, preview in evs:
        c["reads"] += 1
        prov = task_cache.get((inst, key))
        if prov is None and scope == "global":
            prov = dom_cache.get(key)
        if prov is not None:
            p_inst, p_fp = prov
            kind = ("same_instance" if p_inst == inst else
                    "other_instance_same_repo" if repo_of(p_inst) == repo_of(inst) else
                    "other_instance_other_repo")
            c[f"hits:{kind}"] += 1
            c["hits"] += 1
            if kind != "same_instance":
                c[f"cmd:{preview}"] += 1
            if p_fp != fp:
                c[f"unsafe:{kind}"] += 1
                c["unsafe"] += 1
            continue
        if ok:
            task_cache[(inst, key)] = (inst, fp)
            dom_cache.setdefault(key, (inst, fp))
    return dict(c)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    evs = load_raw()
    res = {pol: run(evs, pol) for pol in ("same_task", "global")}
    loader = load_swe_bench_lite()
    for pol in ("same_task", "global"):
        s = replay(loader, pol)
        assert (s.read_calls, s.hits, s.mismatch_hits) == (
            res[pol]["reads"], res[pol]["hits"], res[pol]["unsafe"]), pol
        res[pol]["replay_crosscheck"] = {"read_calls": s.read_calls, "hits": s.hits,
                                         "mismatch_hits": s.mismatch_hits, "verified_hits": s.verified_hits}
    insts = sorted({e[0] for e in evs})
    res["instances"] = len(insts)
    res["repos"] = len({repo_of(i) for i in insts})
    res["repos_with_2_instances"] = sorted(r for r, n in Counter(repo_of(i) for i in insts).items() if n > 1)
    res["trace_files"] = [str(Path("results/raw") / p.relative_to(RAW)) for p in SWE_LITE_TRACE_PATHS]
    (OUT / "row2_swe_scope.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
