#!/usr/bin/env python3
"""Per-tool split of the tau-bench shared-database drift result (HPCA'27 #1288, Fig. 15 cells).

Re-runs exactly the replay behind Fig. 15's tau cells -- scenario S1 (sessions in sequence on one
shared, persistent database), session set 2pt, seeds 0-4 -- for two policies:
  - P1: the per-agent key (run_x1_drift_injection.TwinHash("P1"), via X.run_spec), and
  - ST-full[record]: per-resource state epochs (st_tau_replay.STPolicy("full", "record"), via
    st_tau_replay.st_run_spec),
and counts reads, served hits and stale hits per tool by wrapping each policy's on_read/_serve.
X1 and st_tau_replay are imported read-only; nothing in them changes. The per-domain totals must equal
st_summary.csv (checked below).

Usage: ${PYTHON:-python} experiments/05_validity_drift/fig15_drift/drift_pertool_tau.py
Output: PROCESSED/fig15_drift/tau_pertool.csv
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sec6e_validity" / "tau_db"))

from oit import state_epoch as ST  # noqa: E402
import run_x1_drift_injection as X  # noqa: E402
import st_tau_replay as STR  # noqa: E402

OUT = PROCESSED / "fig15_drift" / "tau_pertool.csv"
SUMMARY = PROCESSED / "sec6e_validity" / "tau_db" / "st_summary.csv"


def wrap(policy, acc: dict, label: str) -> None:
    orig_on_read, orig_serve = policy.on_read, policy._serve

    def on_read(ctx):
        acc[(label, ctx.tool)]["reads"] += 1
        orig_on_read(ctx)

    def _serve(ctx, rec, ch):
        stale = orig_serve(ctx, rec, ch)
        acc[(label, ctx.tool)]["served"] += 1
        acc[(label, ctx.tool)]["stale"] += int(bool(stale))
        return stale

    policy.on_read, policy._serve = on_read, _serve


def main() -> None:
    rows = []
    for dom in X.DOMAINS:
        sessions = X.one_per_task(X.load_sessions(dom))          # the "2pt" session set
        acc: dict = defaultdict(lambda: {"reads": 0, "served": 0, "stale": 0})
        for seed in X.SEEDS:
            spec = X.RunSpec(dom, "S1", seed)
            p1 = X.TwinHash("P1")
            wrap(p1, acc, "P1")
            X.run_spec(spec, sessions, policies=[p1])
            internal_clocks, full_clocks = ST.StateEpochs(), ST.StateEpochs()
            full = STR.STPolicy("full", "record", full_clocks, dom)
            wrap(full, acc, "ST-full")
            STR.st_run_spec(spec, sessions, [full], internal_clocks, full_clocks)
        tools = sorted({t for (_, t) in acc})
        for tool in tools:
            a, b = acc[("P1", tool)], acc[("ST-full", tool)]
            assert a["reads"] == b["reads"], (dom, tool, a, b)
            rows.append(dict(domain=dom, tool=tool, seeds=len(X.SEEDS), reads=a["reads"],
                             p1_served=a["served"], p1_stale=a["stale"],
                             full_served=b["served"], full_stale=b["stale"]))
        # totals must match the published summary (means over seeds x number of seeds)
        with open(SUMMARY) as fh:
            summ = [r for r in csv.DictReader(fh) if r["domain"] == dom and r["scenario"] == "S1"
                    and r["session_set"] == "2pt" and r["K"] == "1"]
        p1s = [r for r in summ if r["policy"] == "P1"][0]
        fs = [r for r in summ if r["policy"] == "ST-full" and r["variant"] == "record"][0]
        n = len(X.SEEDS)
        tot = lambda lab, k: sum(v[k] for (l, _), v in acc.items() if l == lab)  # noqa: E731
        assert abs(tot("P1", "stale") - n * float(p1s["stale_mean"])) < 0.5, dom
        assert abs(tot("P1", "served") - n * float(p1s["served_mean"])) < 0.5, dom
        assert abs(tot("ST-full", "served") - n * float(fs["served_mean"])) < 0.5, dom
        assert tot("ST-full", "stale") == 0, dom
        print(f"{dom}: totals match st_summary (P1 stale {tot('P1', 'stale')}, served {tot('P1', 'served')}; "
              f"ST-full served {tot('ST-full', 'served')}, stale 0)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['domain']:8s} {r['tool']:32s} reads {r['reads']:5d}  P1 served {r['p1_served']:5d} stale {r['p1_stale']:4d}"
              f"  | full served {r['full_served']:5d} stale {r['full_stale']}")
    print(OUT)


if __name__ == "__main__":
    main()
