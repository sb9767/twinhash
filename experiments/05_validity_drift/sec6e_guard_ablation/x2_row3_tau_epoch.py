#!/usr/bin/env python3
"""X2 row 3: tau-bench state epoch — reads repeated across an intervening write.

Read-only. Source = the four vendor transcripts in
third_party/tau-bench/historical_trajectories/*.json, parsed here directly;
tool calls are paired with outputs by pair_tau_calls() (positional pairing, imported
read-only from common.tool_reuse_replay) and classified with the same TAU_READ_TOOLS /
TAU_NOOP_TOOLS sets (every other tool = write, conservatively).

Key = (tool, canonical JSON args) inside ONE trajectory.
Output identity = BLAKE2b-128 of the whitespace-normalized output (load_tau convention).

(A) pairwise: for every read R that repeats the
    key of an earlier read P in the same trajectory (P = most recent such read), R is
    "write-separated" if at least one write happened between P and R. Count those and how
    many carry a DIFFERENT recorded output than P.
(B) cache view (what a same-trajectory argument-only cache would serve): provider = first
    successful read of the key (never refreshed by a hit, as in replay()). Without epochs
    every repeat is a hit; with epochs a write moves later reads to a new key.
    stale serve = hit whose recorded output differs from the served (provider) output.
(C) full-stream replay, same_task and global policies, with epochs (as designed) vs. a
    variant where writes do not advance the epoch (cross-trajectory sharing then also
    reaches post-write reads). Implemented by a local copy of replay()'s key rule; the
    with-epoch numbers are asserted equal to replay(load_tau(), policy).
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED  # noqa: E402

from common.tool_reuse_replay import (  # noqa: E402
    TAU_DIR, TAU_NOOP_TOOLS, TAU_READ_TOOLS, canonical_json, load_tau, pair_tau_calls, replay,
)

OUT = PROCESSED / "sec6e_guard_ablation" / "evidence"


def fp_of(text: str) -> str:
    return hashlib.blake2b(" ".join(text.split()).encode("utf-8"), digest_size=16).hexdigest()


def load_trajs():
    trajs = []
    for path in sorted(TAU_DIR.glob("*.json")):
        domain = "airline" if "airline" in path.name else "retail"
        for idx, traj in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            evs = []
            for call, output in pair_tau_calls(traj["traj"]):
                name = call["function"]["name"]
                if name in TAU_NOOP_TOOLS:
                    continue
                try:
                    args = json.loads(call["function"]["arguments"])
                except (json.JSONDecodeError, TypeError):
                    args = call["function"]["arguments"]
                evs.append({
                    "tool": name, "args": canonical_json(args), "fp": fp_of(output),
                    "read": name in TAU_READ_TOOLS, "ok": not output.lstrip().lower().startswith("error"),
                    "out": output,
                })
            trajs.append((f"{path.stem}::{idx}", domain, evs))
    return trajs


def pairwise(trajs):
    c = Counter(); by_tool = Counter(); by_tool_diff = Counter(); examples = []
    trajs_with_stale = set()
    for scope, _dom, evs in trajs:
        last_read: dict[tuple, int] = {}
        writes_before: list[int] = []   # prefix count of writes
        nw = 0
        for i, e in enumerate(evs):
            writes_before.append(nw)
            if not e["read"]:
                nw += 1
                continue
            k = (e["tool"], e["args"])
            if k in last_read:
                j = last_read[k]
                sep = nw - writes_before[j] > 0   # a write between P (j) and R (i)
                diff = evs[j]["fp"] != e["fp"]
                c["repeats"] += 1
                c["repeats_ws" if sep else "repeats_nows"] += 1
                if diff:
                    c["diff_ws" if sep else "diff_nows"] += 1
                if sep:
                    by_tool[e["tool"]] += 1
                    if diff:
                        by_tool_diff[e["tool"]] += 1
                        trajs_with_stale.add(scope)
                        if len(examples) < 6:
                            wnames = [x["tool"] for x in evs[j + 1:i] if not x["read"]]
                            examples.append({"traj": scope, "tool": e["tool"], "args": e["args"][:80],
                                             "writes_between": wnames,
                                             "before": evs[j]["out"][:160], "after": e["out"][:160]})
            last_read[k] = i
    c["trajectories_with_write_separated_diff"] = len(trajs_with_stale)
    return dict(c), dict(by_tool), dict(by_tool_diff), examples


def cache_view(trajs):
    """Same-trajectory argument-only cache, with and without epochs."""
    res = {}
    for use_epoch in (False, True):
        c = Counter()
        for _scope, _dom, evs in trajs:
            epoch = 0
            cache: dict[tuple, tuple[str, int]] = {}
            for e in evs:
                if not e["read"]:
                    epoch += 1
                    continue
                c["reads"] += 1
                k = (e["tool"], e["args"], epoch if use_epoch else 0)
                if k in cache:
                    pfp, pep = cache[k]
                    c["hits"] += 1
                    crossed = epoch != pep
                    c["hits_across_write" if crossed else "hits_same_epoch"] += 1
                    if pfp != e["fp"]:
                        c["stale_serves"] += 1
                        c["stale_across_write" if crossed else "stale_same_epoch"] += 1
                    continue
                if e["ok"]:
                    cache[k] = (e["fp"], epoch)
        res["with_epoch" if use_epoch else "no_epoch"] = dict(c)
    return res


def stream_replay(events, policy: str, use_epoch: bool):
    """replay()'s key rule; use_epoch=False lets writes pass without bumping the epoch."""
    epoch = defaultdict(int)
    cache: dict[tuple, str] = {}
    c = Counter()
    for ev in events:
        if ev.is_write:
            if use_epoch:
                epoch[ev.task_scope] += 1
            c["writes"] += 1
            continue
        if not ev.is_read:
            continue
        c["reads"] += 1
        e = epoch[ev.task_scope]
        keys = [("task", ev.task_scope, ev.tool, ev.input_key, e)]
        if policy == "global" and e == 0:
            keys.append(("domain", ev.share_domain, ev.tool, ev.input_key, 0))
        fp = next((cache[k] for k in keys if k in cache), None)
        if fp is not None:
            c["hits"] += 1
            if fp != ev.output_fp:
                c["mismatch"] += 1
            else:
                c["verified"] += 1
            continue
        if ev.success:
            for k in keys:
                cache[k] = ev.output_fp
    return dict(c)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trajs = load_trajs()
    pw, by_tool, by_tool_diff, examples = pairwise(trajs)
    cv = cache_view(trajs)
    tau = load_tau()
    full = {}
    for pol in ("same_task", "global"):
        for ue in (True, False):
            full[f"{pol}_{'epoch' if ue else 'no_epoch'}"] = stream_replay(tau, pol, ue)
        s = replay(tau, pol)
        w = full[f"{pol}_epoch"]
        assert (s.read_calls, s.hits, s.mismatch_hits) == (w["reads"], w["hits"], w.get("mismatch", 0)), pol
    res = {
        "trajectories": len(trajs),
        "files": [p.name for p in sorted(TAU_DIR.glob("*.json"))],
        "tool_calls_non_think": sum(len(e) for _, _, e in trajs),
        "reads": sum(1 for _, _, ev in trajs for e in ev if e["read"]),
        "writes": sum(1 for _, _, ev in trajs for e in ev if not e["read"]),
        "A_pairwise": pw, "A_write_separated_by_tool": by_tool, "A_write_separated_diff_by_tool": by_tool_diff,
        "A_examples": examples,
        "B_cache_view_same_trajectory": cv,
        "C_full_stream_replay": full,
    }
    (OUT / "row3_tau_epoch.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "A_examples"}, ensure_ascii=False, indent=1))
    for ex in examples:
        print(json.dumps(ex, ensure_ascii=False))


if __name__ == "__main__":
    main()
