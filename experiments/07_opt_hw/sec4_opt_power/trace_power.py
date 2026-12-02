#!/usr/bin/env python3
"""OPT power on recorded agent traces (LATS, Qwen3-14B live runs), from the per-request
energy model in ../results/opt_energy_model.json (mapped netlist, VCS toggles, PrimeTime PX).

For every run the object events of the trace are turned into OPT requests, applied one by one
to the Python copy of the table (../opt_model.py, same semantics as the RTL), and each request is
charged the energy of its outcome:

  reuse hit   (T0 response hit or T3 tool hit)  LOOKUP, REF_INC at the start of the call,
                                                REF_DEC when the call ends (reader holds the entry)
  miss        (first production)                FILL_START + FILL_COMMIT when the output exists;
                                                a fingerprint already in the table gives
                                                FILL_START_DUP and no commit (one copy per content)

Objects are LLM responses on the T0 path (proxy_log.jsonl, aligned 1:1 with the llm events) and
reuse-eligible tool outputs (T3). KV segments are not in these traces (bounded separately below).

Two pacings of the same request sequence:
  recorded   requests at their trace times; the OPT clock runs for the whole run
             (P = P_idle + E_requests / T_run)
  b2b        the same sequence one request per cycle (upper bound for this request mix)

Follow-up energies (a request right after a request to the same object) are applied only where
the two requests are issued in consecutive cycles: LOOKUP->REF_INC of one call in both pacings,
and any adjacent same-object pair in b2b.  '--plain' rows charge every request its plain energy
(upper bound).

Writes out/trace_runs.csv, out/trace_summary.csv, and stim/<run>_b2b.{ops,json} (the b2b stream
as a tb_opt_power.sv stimulus with predicted responses, for gate-level confirmation).

usage: python3 trace_power.py
"""
import csv
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, str(Path(HERE).resolve().parents[1]))  # experiments/
from common.paths import RAW, PROCESSED, TEMP  # noqa: E402
from opt.model.opt_model import OptModel, Stream  # noqa: E402
from opt.power.opt_power_calc import estimate, load_model  # noqa: E402

RUNS_ROOT = str(RAW / 'e9_t0_matrix')
WORKLOADS = ('lats_hotpotqa', 'lats_math', 'lats_humaneval')
REPS = (1, 2, 3, 4, 5)
CLOCKS = (444.44, 200.0)
OUT = str(PROCESSED / 'sec4_opt_power')
STIM = str(TEMP / 'sec4_opt_power_stim')
DRAIN = 4

FOLLOW = {('LOOKUP', 'REF_INC'): 'REF_INC_after_LOOKUP',
          ('REF_INC', 'REF_DEC'): 'REF_DEC_after_REF_INC',
          ('LOOKUP', 'LOOKUP'): 'LOOKUP_HIT_after_LOOKUP'}


def fp_of(tag):
    return int.from_bytes(hashlib.blake2b(tag.encode(), digest_size=16).digest(), 'big')


def truthy(v):
    return v in (True, 'True', 'true', 1)


def load_events(run_dir):
    """Time-ordered object events: dict(t0, t1, kind, key, hit, content, size)."""
    ev = [json.loads(l) for l in open(os.path.join(run_dir, 'results.events.jsonl')) if l.strip()]
    px = [json.loads(l) for l in open(os.path.join(run_dir, 'proxy_log.jsonl')) if l.strip()]
    px = [p for p in px if p.get('path') == '/v1/chat/completions']
    llm = sorted((e for e in ev if e.get('kind') == 'llm'), key=lambda e: float(e['start_offset_s']))
    assert len(llm) == len(px), (run_dir, len(llm), len(px))
    out = []
    for e, p in zip(llm, px):
        if not p.get('cacheable'):
            continue
        out.append(dict(t0=float(e['start_offset_s']), t1=float(e['end_offset_s']), kind='llm',
                        key='llm:' + p['key_sha256'], hit=p.get('cache_result') == 'hit',
                        content='llm:' + str(e.get('response_digest')), size=int(e.get('response_bytes') or 0)))
    tools = [e for e in ev if e.get('kind') == 'tool']
    elig = [e for e in tools if truthy(e.get('p_object_eligible'))]
    if elig:                      # MATH, HumanEval: the tool event carries the memo fields
        for e in elig:
            out.append(dict(t0=float(e['start_offset_s']), t1=float(e['end_offset_s']), kind='tool',
                            key='tool:' + str(e.get('p_object_digest')), hit=truthy(e.get('p_object_reused')),
                            content='tool:' + str(e.get('output_digest')), size=int(e.get('output_bytes') or 0)))
    else:                         # HotpotQA: memo fields on 'object' events, outputs on 'search' tool events
        objs = sorted((e for e in ev if e.get('kind') == 'object' and truthy(e.get('p_object_eligible'))),
                      key=lambda e: float(e['start_offset_s']))
        search = sorted((e for e in tools if e.get('name') == 'search'), key=lambda e: float(e['start_offset_s']))
        assert len(objs) == len(search), (run_dir, len(objs), len(search))
        for o, s in zip(objs, search):
            assert abs(float(o['start_offset_s']) - float(s['start_offset_s'])) < 1.0, run_dir
            out.append(dict(t0=float(o['start_offset_s']), t1=float(o['end_offset_s']), kind='tool',
                            key='tool:' + str(o.get('p_object_digest')), hit=truthy(o.get('p_object_reused')),
                            content='tool:' + str(s.get('output_digest')), size=int(s.get('output_bytes') or 0)))
    t_begin = min(float(e['start_offset_s']) for e in ev)
    t_end = max(float(e.get('end_offset_s') or e['start_offset_s']) for e in ev)
    out.sort(key=lambda d: d['t0'])
    return out, t_end - t_begin


def build_requests(events):
    """[(time, call_id, op, fp, size)] in issue order.  Requests of one call that share a time
    are issued in consecutive cycles."""
    reqs = []
    fp_by_key = {}
    commit_t = {}          # key -> time the first producer commits its output
    for cid, d in enumerate(events):
        if d['hit'] and d['key'] in fp_by_key:
            fp = fp_by_key[d['key']]
            # A hit that arrives while the producer is still running waits for its commit
            # (Algorithm 1: wait for the owner's commit), so it reads the table after that.
            tl = max(d['t0'], commit_t[d['key']])
            reqs.append((tl, cid, 'LOOKUP', fp, d['size']))
            reqs.append((tl, cid, 'REF_INC', fp, d['size']))
            reqs.append((max(d['t1'], tl), cid, 'REF_DEC', fp, d['size']))
        else:
            fp = fp_of(d['content'])
            if d['key'] not in fp_by_key:
                fp_by_key[d['key']] = fp
                commit_t[d['key']] = d['t1']
            reqs.append((d['t1'], cid, 'FILL_START', fp, d['size']))
            reqs.append((d['t1'], cid, 'FILL_COMMIT', fp, d['size']))
    reqs.sort(key=lambda r: r[0])      # stable: keeps the order inside one call
    return reqs


class Addr:
    def __init__(self):
        self.next = 1 << 30

    def take(self, size):
        a = self.next
        self.next = (self.next + max(4096, (size + 4095) // 4096 * 4096)) % (1 << 48)
        return a


def run_trace(reqs, stim_path, header=''):
    """Applies the requests to a fresh table, writing them as one back-to-back stimulus window.
    Returns per-request (op, fp, outcome, time, cid) and the window metadata."""
    model = OptModel()
    st = Stream(stim_path, model, header=header)
    addr = Addr()
    placed = {}
    res = []
    st.idle(8)
    st.start()
    no_commit = set()      # FILL_START found the content already there, or no free/evictable way
    recompute = set()      # reuse hit whose entry the table no longer holds: the call recomputes

    def issue(t, cid, op, fp, tier=0, a=0, sz=0):
        r, wrote, outcome = st.cmd(op, fp, tier, a, sz)
        res.append((op, fp, outcome, t, cid))
        return outcome

    for (t, cid, op, fp, size) in reqs:
        if op == 'FILL_START':
            placed[(cid, fp)] = addr.take(size)
            if not issue(t, cid, op, fp, 0, placed[(cid, fp)], size).endswith(('_FREE', '_VICTIM')):
                no_commit.add((cid, fp))
        elif op == 'FILL_COMMIT':
            if (cid, fp) not in no_commit:
                issue(t, cid, op, fp, 0, placed[(cid, fp)], size)
        elif op == 'LOOKUP':
            if issue(t, cid, op, fp) == 'LOOKUP_MISS':
                recompute.add((cid, fp))
        elif op == 'REF_INC':
            if (cid, fp) not in recompute:
                issue(t, cid, op, fp)
        elif op == 'REF_DEC':
            if (cid, fp) in recompute:      # produce again, then place the output
                placed[(cid, fp)] = addr.take(size)
                if issue(t, cid, 'FILL_START', fp, 0, placed[(cid, fp)], size).endswith(('_FREE', '_VICTIM')):
                    issue(t, cid, 'FILL_COMMIT', fp, 0, placed[(cid, fp)], size)
            else:
                issue(t, cid, op, fp)
        else:
            raise ValueError(op)
    st.idle(DRAIN)
    st.end()
    st.close()
    return res, st.window


def count(res, pacing, plain=False):
    """Energy kinds per request for one pacing."""
    counts = {}
    prev = None
    for i, (op, fp, outcome, t, cid) in enumerate(res):
        kind = outcome
        if not plain and prev is not None and prev[1] == fp:
            pop, pfp, pout, pt, pcid = prev
            consecutive = (pacing == 'b2b') or (pcid == cid and pt == t)
            f = FOLLOW.get((pop, op))
            ok = outcome in ('REF_INC', 'REF_DEC', 'LOOKUP_HIT') and pout in ('REF_INC', 'LOOKUP_HIT', 'LOOKUP_MISS')
            if consecutive and f and ok:
                kind = f
        counts[kind] = counts.get(kind, 0) + 1
        prev = (op, fp, outcome, t, cid)
    return counts


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(STIM, exist_ok=True)
    model = load_model()
    rows = []
    for wl in WORKLOADS:
        for rep in REPS:
            run = os.path.join(RUNS_ROOT, wl, 'joint_r%d' % rep)
            events, dur = load_events(run)
            reqs = build_requests(events)
            name = '%s_r%d' % (wl, rep)
            res, win = run_trace(reqs, os.path.join(STIM, name + '_b2b.ops'),
                                 header='trace %s (e9_t0_matrix/%s/joint_r%d), all requests back to back' % (name, wl, rep))
            n = len(res)
            outcomes = {}
            for r in res:
                outcomes[r[2]] = outcomes.get(r[2], 0) + 1
            meta = dict(scenario=name + '_b2b', source='e9_t0_matrix/%s/joint_r%d' % (wl, rep), **win,
                        followup_counts={k: v for k, v in count(res, 'b2b').items() if k.endswith(('LOOKUP', 'REF_INC'))})
            json.dump(meta, open(os.path.join(STIM, name + '_b2b.json'), 'w'), indent=1, sort_keys=True)
            calls = len(events)
            hits = sum(1 for e in events if e['hit'])
            for pacing in ('recorded', 'b2b'):
                for plain in (False, True):
                    c = count(res, pacing, plain)
                    for clk in CLOCKS:
                        if pacing == 'recorded':
                            r = estimate(c, seconds=dur, clock_mhz=clk, model=model)
                        else:
                            r = estimate(c, cycles=n, clock_mhz=clk, model=model)
                        rows.append(dict(workload=wl, rep=rep, calls=calls, reuse_hits=hits,
                                         requests=n, seconds=round(r['seconds'], 6), pacing=pacing,
                                         energies='plain' if plain else 'with follow-ups', clock_mhz=clk,
                                         requests_per_s=round(n / r['seconds'], 3),
                                         busy_cycle_fraction=r['requests_per_cycle'],
                                         idle_mw=round(r['idle_power_mw'], 4),
                                         request_mw=r['request_power_mw'],
                                         avg_mw=round(r['avg_power_mw'], 4),
                                         avg_mw_lo=round(r['avg_power_range_mw'][0], 4),
                                         avg_mw_hi=round(r['avg_power_range_mw'][1], 4),
                                         pj_per_request=round(r['energy_per_request_pj'], 2),
                                         outcomes=json.dumps(outcomes, sort_keys=True)))
            print('%-18s calls %5d hits %4d requests %5d run %7.1f s  outcomes %s'
                  % (name, calls, hits, n, dur, ' '.join('%s=%d' % kv for kv in sorted(outcomes.items()))))
    keys = list(rows[0])
    with open(os.path.join(OUT, 'trace_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # summary: mean and sd over the five reps
    summ = []
    groups = {}
    for r in rows:
        groups.setdefault((r['workload'], r['pacing'], r['energies'], r['clock_mhz']), []).append(r)
    for (wl, pacing, en, clk), rs in sorted(groups.items()):
        def ms(k):
            v = [float(x[k]) for x in rs]
            return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)
        a, sa = ms('avg_mw')
        q, sq = ms('request_mw')
        e, se = ms('pj_per_request')
        rps, _ = ms('requests_per_s')
        summ.append(dict(workload=wl, pacing=pacing, energies=en, clock_mhz=clk, runs=len(rs),
                         requests_per_s=round(rps, 3), avg_mw=round(a, 4), avg_mw_sd=round(sa, 4),
                         request_mw=q, request_mw_sd=sq, pj_per_request=round(e, 2), pj_sd=round(se, 2),
                         avg_mw_lo=round(min(float(x['avg_mw_lo']) for x in rs), 4),
                         avg_mw_hi=round(max(float(x['avg_mw_hi']) for x in rs), 4)))
    with open(os.path.join(OUT, 'trace_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    for s in summ:
        print('%-15s %-8s %-15s %6.1f MHz  %6.1f req/s  avg %8.4f mW (sd %.4f)  requests %.3g mW  %6.1f pJ/req'
              % (s['workload'], s['pacing'], s['energies'], s['clock_mhz'], s['requests_per_s'],
                 s['avg_mw'], s['avg_mw_sd'], s['request_mw'], s['pj_per_request']))


if __name__ == '__main__':
    main()
