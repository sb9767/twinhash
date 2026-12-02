#!/usr/bin/env python3
"""ST-probe: web search reuse with a pull validator checked on every read (offline re-score of Part A).

The search tool's output depends on two pieces of state:
  (1) which article the search resolves to (search index; no push signal), and
  (2) that article's revision (push-able as a revision signal, or pulled via prop=info lastrevid).
ST-rev covers only (2) for the article learned at the first execution, so a search that later
resolves to a different article keeps the old key (the residual stale serves of Part A).

ST-probe covers both. Before every lookup it issues one probe that returns the article the search
resolves to *now* and that article's current revision (MediaWiki: generator=search&gsrlimit=1&
prop=info -> pageid, title, lastrevid; one request). The read scope is the page scope of the
probed article, and a revision different from the last one seen bumps that scope. The token is
therefore H(scope name, clock), so a different article or a new revision gives a new key.
List results ('no page') are fully determined by the search response itself, so a probe would
cost as much as the tool: they are volatile (never cached).

Replay semantics are identical to st_web_partA.py (same streams, same truth, same rev_at):
Read.page of a read is the article the search resolves to at that read's time, i.e. exactly what
the probe returns. July reads whose article could not be reconstructed carry page='?<term>' (a
scope that is never bumped), as in Part A.

Outputs WORK/probe_policies.csv (ST-probe next to the Part A ST-rev rows).
Read-only with respect to all Part A inputs and outputs.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oit.state_epoch import GLOBAL  # noqa: E402
from st_web_common import WORK, page_scope, stage  # noqa: E402
from st_web_policies import Policy, Read, STRev, DAY  # noqa: E402
import st_web_partA as A  # noqa: E402


class STProbe(Policy):
    def __init__(self):
        super().__init__("ST-probe")
        self.last_rev: dict[str, object] = {}

    def on_read(self, r: Read, rev_at) -> None:
        if r.page is None:                      # list result: probe == tool, never cached
            self._count(r, reads=1, execs=1)
            return
        self._count(r, probes=1)
        if r.page == GLOBAL:
            scope = GLOBAL
        else:
            scope = page_scope(r.page)
            cur = rev_at(r.page, r.t)           # the probe's lastrevid for the resolved article
            if scope in self.last_rev and self.last_rev[scope] != cur:
                self.clocks.bump(scope)
                self._count(r, bumps=1)
            self.last_rev[scope] = cur
        self._serve_or_exec(r, self._key(r.q, self.clocks.epoch([scope])))

    def summary(self, phase: str = "_total") -> dict:
        s = super().summary(phase)
        s["probes"] = self.c[phase]["probes"]
        return s


def main() -> None:
    out_dir = WORK
    calls = A.read_jsonl(stage("july_calls.jsonl"))
    rq = {r["term"]: r for r in A.read_jsonl(stage("requery_pass1.jsonl"))}
    rq2 = {r["term"]: r for r in A.read_jsonl(stage("requery_pass2.jsonl"))} \
        if stage("requery_pass2.jsonl").exists() else {}
    revs = A.Revs(out_dir / "revisions.json")
    import json
    diag = json.loads((out_dir / "diagnose.json").read_text(encoding="utf-8")) \
        if (out_dir / "diagnose.json").exists() else {}
    rows = A.compare_terms(calls, rq, rq2, revs, diag)
    streams = A.build_streams(calls, rows, rq, revs)

    def rev_at(title, t):
        if title in (None, "*") or title.startswith("?"):
            return None
        return revs.rev_at(title, t)

    res = []
    stale_detail = []
    for system, reads in streams.items():
        pols = [STRev(DAY, "ttl:1d"), STRev(None, "volatile"), STProbe()]
        for p in pols:
            for r in reads:
                before = p.c["_total"]["stale"]
                p.on_read(r, rev_at)
                if p.c["_total"]["stale"] > before:
                    stale_detail.append({"system": system, "policy": p.name, "phase": r.phase, "term": r.q})
            for ph in ("july", "now", "_total"):
                s = p.summary(ph)
                s.setdefault("probes", 0)
                res.append({"system": system, **s})

    fields = ["system", "policy", "phase", "reads", "hits", "hit_rate", "stale", "stale_rate",
              "stale_per_1k_reads", "execs", "rev_checks", "probes", "bumps"]
    with open(out_dir / "probe_policies.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    with open(out_dir / "probe_stale_detail.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["system", "policy", "phase", "term"])
        w.writeheader()
        w.writerows(stale_detail)
    for row in res:
        if row["phase"] in ("now", "_total"):
            print(f'{row["system"]:7s} {row["policy"]:22s} {row["phase"]:6s} reads={row["reads"]:4d} '
                  f'hits={row["hits"]:4d} hit={row["hit_rate"]:.3f} stale={row["stale"]} probes={row.get("probes", 0)}')


if __name__ == "__main__":
    main()
