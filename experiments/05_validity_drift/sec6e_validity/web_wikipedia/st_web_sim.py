#!/usr/bin/env python3
"""ST-web Part B: calibrated modeling sweep of reuse validity on a synthetic live-web timeline.

Calibration (B.1): every page a query resolves to (re-query, requery_pass1.jsonl) gets its
empirical edit rate = revisions in the last 365 days / 365 (revisions.json). Queries whose page is
unknown (16 AB-MCTS keys without recovered text) get the median rate.

Streams (B.2): the real LATS and AB-MCTS HotpotQA tool-call streams of the July capture
(july_calls.jsonl), one session per question, calls at their real offsets inside the session
(repeat structure preserved; AB-MCTS calls that errored in July are kept as reads). A long-running
service is emulated by replaying the 10-session stream R times back to back with a gap G between
consecutive sessions (G in {1 min, 1 h, 1 d, 1 w}); the timeline starts at a random offset in
[0, 30 d) so TTL boundaries are not aligned with sessions.

Truth: page p is edited as a Poisson process with rate alpha * rate_p (alpha in {0.1, 1, 10, 100}).
A page result's canonical output is a function of (query, revision count of p). A list result
('No search results found.') has no page; its output changes as a per-query Poisson process with
rate alpha * LIST_RATE (calibrated from Part A, see --list-rate). Nondeterminism: nu is the
probability that two executions against the same revision disagree (what an audit or a repeated
call measures); each execution independently returns a unique variant with probability
eps = 1 - sqrt(1 - nu). Every read carries the output a fresh execution would return (common random
numbers across policies); a served hit is stale when it differs.

Resolution drift (extra knob, not in the original spec): Part A found that most real changes
were the query -> article mapping of the search changing (no page revision involved). rho is that
rate per page-type query, calibrated from Part A (resolution changes among page queries over the
July -> now interval); rho in {0, calibrated}, also scaled by alpha. After its k-th resolution
change a query resolves to a new article (same edit rate as its original page).

Policies: st_web_policies.py (all keys/epochs through oit/state_epoch.py). Revision checks are the
signal cost (one per read of a page-scoped query whose scope is known).

Run (~3-6 min): ${PYTHON:-python} st_web_sim.py [--seeds 10] [--passes 3] [--workers 16]
Outputs: partB_runs.csv (per seed), partB_sweep.csv (mean/sd over seeds), partB_headline.csv,
         calibration.json
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from st_web_common import OUT, WORK, stage, read_jsonl, write_csv, write_json, mean_sd, poisson_times  # noqa: E402
from st_web_policies import Read, build_policies, HOUR, DAY, WEEK  # noqa: E402

MINUTE = 60.0
ALPHAS = [0.1, 1.0, 10.0, 100.0]
NUS = [0.0, 0.01, 0.05]
GAPS = [(MINUTE, "1min"), (HOUR, "1h"), (DAY, "1d"), (WEEK, "1w")]
TTLS = [(10 * MINUTE, "10min"), (HOUR, "1h"), (DAY, "1d"), (WEEK, "1w"), (30 * DAY, "30d")]
AUDITS = [(0.1, 0.02)]


def load_inputs(list_rate_override):
    calls = read_jsonl(stage("july_calls.jsonl"))
    rq = {r["term"]: r for r in read_jsonl(stage("requery_pass1.jsonl"))}
    revs = json.loads(stage("revisions.json").read_text(encoding="utf-8"))
    days = 365.0
    rate = {t: len(p["window"]) / days for t, p in revs["pages"].items() if not p.get("missing")}
    page_rates = [rate[r["doc_title"]] for r in rq.values() if r.get("doc_title") in rate]
    uniq_pages = sorted({r["doc_title"] for r in rq.values() if r.get("doc_title") in rate})
    per_page = [rate[p] for p in uniq_pages]
    med = statistics.median(per_page)
    calib = {
        "pages": len(uniq_pages), "window_days": days, "window": [revs["window_start"], revs["window_end"]],
        "edits_per_day": {"median": med, "mean": statistics.mean(per_page),
                          "p10": _pct(per_page, 10), "p25": _pct(per_page, 25), "p75": _pct(per_page, 75),
                          "p90": _pct(per_page, 90), "max": max(per_page), "min": min(per_page)},
        "pages_with_zero_edits_365d": sum(1 for x in per_page if x == 0),
        "mean_days_between_edits_median_page": (1 / med) if med > 0 else None,
        "query_weighted_rate_mean": statistics.mean(page_rates) if page_rates else None,
        "per_page": {p: rate[p] for p in uniq_pages},
    }
    # Part A calibrations (partA_terms.csv): list-result changes and query -> article resolution drift
    list_rate, rho = list_rate_override, 0.0
    pa = OUT / "partA_terms.csv"
    rows = [r for r in csv.DictReader(pa.open(encoding="utf-8")) if not r["excluded"]] if pa.exists() else []
    if list_rate is None:
        list_rate = 0.0
        lst = [r for r in rows if r["july_kind_eff"] == "list" or r["now_kind"] == "list"]
        if lst:
            ch = sum(r["changed"] == "True" for r in lst)
            dt_days = statistics.mean((float(r["t_now"]) - float(r["t_july_first"])) / DAY for r in lst)
            frac = ch / len(lst)
            list_rate = -math.log(1 - frac) / dt_days if 0 < frac < 1 else (0.0 if frac == 0 else 1.0)
            calib["list_calibration"] = {"list_queries": len(lst), "changed": ch, "mean_interval_days": dt_days}
    calib["list_rate_per_day"] = list_rate
    pg = [r for r in rows if r["category"] in
          ("changed&edited", "changed&not_edited", "unchanged&edited", "unchanged&not_edited")]
    if pg:
        nres = sum(r["resolution_changed"] == "True" for r in pg)
        dt_days = statistics.mean((float(r["t_now"]) - float(r["t_july_first"])) / DAY for r in pg)
        rho = -math.log(1 - nres / len(pg)) / dt_days if nres < len(pg) else 0.0
        calib["resolution_drift"] = {"page_queries": len(pg), "resolution_changes": nres,
                                     "mean_interval_days": dt_days, "rho_per_day": rho}

    streams = {}
    for system in ("lats", "abmcts"):
        cs = sorted((c for c in calls if c["system"] == system and c["term"] != ""), key=lambda c: c["t_start"])
        sess = defaultdict(list)
        for c in cs:
            sess[c["session"]].append(c)
        order = sorted(sess, key=lambda s: min(c["t_start"] for c in sess[s]))
        sessions = []
        for s in order:
            t0 = min(c["t_start"] for c in sess[s])
            items = []
            for c in sorted(sess[s], key=lambda c: c["t_start"]):
                if c["term_known"]:
                    q = c["term"]
                    n = rq.get(q)
                    if n is None or n.get("error"):
                        page = "unk:" + q
                    else:
                        page = n.get("doc_title")  # None -> list result
                else:
                    q = "key:" + c["input_key_digest"]
                    page = "unk:" + q
                items.append((c["t_start"] - t0, q, page))
            sessions.append(items)
        streams[system] = sessions
    for sessions in streams.values():
        for items in sessions:
            for _, q, page in items:
                if page is not None and page not in rate:
                    rate[page] = med
    return streams, rate, list_rate, rho, calib


def _pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def build_reads(sessions, gap, passes, alpha, nu, rho, rate, list_rate, seed):
    rng = random.Random(seed)
    t = rng.uniform(0, 30 * DAY)
    timeline = []
    for _ in range(passes):
        for items in sessions:
            dur = max(x[0] for x in items)
            for off, q, page in items:
                timeline.append((t + off, q, page))
            t += dur + gap
    t_end = t
    t_start = timeline[0][0]
    pages = {p for _, _, p in timeline if p is not None}
    edits = {p: poisson_times(rng, alpha * rate[p] / DAY, t_start - 1.0, t_end) for p in sorted(pages)}
    lists = {q for _, q, p in timeline if p is None}
    lchg = {q: poisson_times(rng, alpha * list_rate / DAY, t_start - 1.0, t_end) for q in sorted(lists)}
    pq = sorted({(q, p) for _, q, p in timeline if p is not None})
    res = {q: poisson_times(rng, alpha * rho / DAY, t_start - 1.0, t_end) for q, _ in pq}
    for q, p in pq:  # edit processes of the articles a drifting query moves to
        for k in range(1, len(res[q]) + 1):
            edits[f"{p}#res:{q}:{k}"] = poisson_times(rng, alpha * rate[p] / DAY, t_start - 1.0, t_end)
    eps = 1.0 - math.sqrt(1.0 - nu)
    reads = []
    for i, (tt, q, page) in enumerate(sorted(timeline, key=lambda x: x[0])):
        if page is not None:
            k = bisect.bisect_right(res[q], tt)
            page_eff = page if k == 0 else f"{page}#res:{q}:{k}"
            base = f"{q}|{page_eff}|{bisect.bisect_right(edits[page_eff], tt)}"
        else:
            page_eff = None
            base = f"{q}|list|{bisect.bisect_right(lchg[q], tt)}"
        truth = f"var:{i}" if (eps > 0 and rng.random() < eps) else base
        reads.append(Read(t=tt, q=q, page=page_eff, truth=truth, phase="sim", u_audit=rng.random()))
    return reads, edits


def run_one(args):
    system, sessions, gap, gap_lab, passes, alpha, nu, rho, rho_lab, rate, list_rate, seed = args
    reads, edits = build_reads(sessions, gap, passes, alpha, nu, rho, rate, list_rate,
                               f"st_web_sim:{system}:{gap_lab}:{alpha}:{nu}:{rho_lab}:{seed}")

    def rev_at(title, t):
        ev = edits.get(title)
        return 0 if ev is None else bisect.bisect_right(ev, t)

    out = []
    for p in build_policies(TTLS, audits=AUDITS):
        for r in reads:
            p.on_read(r, rev_at)
        s = p.summary("sim")
        s.update(system=system, gap=gap_lab, alpha=alpha, nu=nu, rho=rho_lab, seed=seed, passes=passes)
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--list-rate", type=float, default=None, help="list-result changes per day (default: Part A)")
    a = ap.parse_args()
    t0 = time.time()
    streams, rate, list_rate, rho_cal, calib = load_inputs(a.list_rate)
    write_json(OUT / "calibration.json", calib)
    jobs = []
    for system, sessions in streams.items():
        for gap, gl in GAPS:
            for alpha in ALPHAS:
                for nu in NUS:
                    for rho, rl in ((0.0, "0"), (rho_cal, "cal")):
                        for seed in range(a.seeds):
                            jobs.append((system, sessions, gap, gl, a.passes, alpha, nu, rho, rl, rate, list_rate, seed))
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(run_one, jobs, chunksize=4):
            rows.extend(res)
    write_csv(WORK / "partB_runs.csv", rows,
              ["system", "gap", "alpha", "nu", "rho", "seed", "passes", "policy", "reads", "hits", "hit_rate", "stale",
               "stale_rate", "stale_per_1k_reads", "execs", "rev_checks", "bumps", "audits", "audit_detections",
               "demoted_classes"])
    agg = defaultdict(list)
    for r in rows:
        agg[(r["system"], r["gap"], r["alpha"], r["nu"], r["rho"], r["policy"])].append(r)
    sweep = []
    for (system, gap, alpha, nu, rho, pol), rs in agg.items():
        row = {"system": system, "gap": gap, "alpha": alpha, "nu": nu, "rho": rho, "policy": pol, "seeds": len(rs),
               "reads": rs[0]["reads"]}
        for k in ("hit_rate", "stale_rate", "stale_per_1k_reads", "rev_checks", "audits"):
            m, sd = mean_sd([float(x[k]) for x in rs])
            row[k + "_mean"], row[k + "_sd"] = round(m, 5), round(sd, 5)
        row["rev_checks_per_read"] = round(row["rev_checks_mean"] / row["reads"], 4)
        row["demoted_runs"] = sum(1 for x in rs if x["demoted_classes"])
        sweep.append(row)
    sweep.sort(key=lambda r: (r["system"], r["rho"], [g for _, g in GAPS].index(r["gap"]), r["alpha"], r["nu"], r["policy"]))
    write_csv(OUT / "partB_sweep.csv", sweep)
    head = [r for r in sweep if r["gap"] in ("1min", "1d") and r["alpha"] in (1.0, 100.0) and r["nu"] in (0.0, 0.05)
            and r["rho"] == "0"] + [r for r in sweep if r["gap"] == "1d" and r["alpha"] == 1.0 and r["nu"] == 0.0
                                    and r["rho"] == "cal"]
    write_csv(OUT / "partB_headline.csv", head)
    print(json.dumps({"jobs": len(jobs), "rows": len(rows), "elapsed_s": round(time.time() - t0, 1),
                      "list_rate_per_day": list_rate, "rho_cal_per_day": rho_cal,
                      "calibration": {k: v for k, v in calib.items() if k != "per_page"}}, indent=1))


if __name__ == "__main__":
    main()
