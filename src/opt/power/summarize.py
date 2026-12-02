#!/usr/bin/env python3
"""Turn the per-scenario PrimeTime PX reports into a per-request energy table.

For a scenario window of C cycles holding R requests (clock period T):
    E_window  = P_window * C * T
    e_request = (E_window - C * E_idle_cycle) / R
E_idle_cycle = P_idle * T.  With no requests the only activity is the clock,
and flop clock-pin energy depends on the values the flops hold, so the idle
power moves with the table state.  The reference is the mean of 'idle' (right
after the table fills) and 'idle_busy' (after mixed traffic); both are kept
as the range.

The pair scenarios give the energy of a request that directly follows a
request to the same object (same row read again, almost the same write data).
The check scenarios are predicted from their outcome counts and compared with
their measured window energy: 'mixed' (bursts), 'sparse' (isolated requests),
'chain' (LOOKUP, REF_INC, REF_DEC of one object back to back).

Writes <results>/opt_energy_model.json (read by opt_power_calc.py) and
<results>/summary.md.

usage: summarize.py --out out --stim stim --clk-ps 2250 [--results results] scenario ...
"""
import argparse
import json
import os
import re

GROUPS = ('clock_network', 'register', 'combinational', 'memory')
IDLES = ('idle', 'idle_busy')
CHECKS = ('mixed', 'sparse', 'chain')

# Request outcome -> scenario that measures it.  Outcomes without their own
# scenario borrow the closest one (listed in BORROWED).
OUTCOME_SCENARIO = {
    'LOOKUP_HIT': 'lookup_hit',
    'LOOKUP_MISS': 'lookup_miss',
    'INSERT_FREE': 'insert_free',
    'INSERT_VICTIM': 'insert_victim',
    'INSERT_FAIL': 'insert_fail',
    'FILL_START_FREE': 'fill_start_free',
    'FILL_START_VICTIM': 'insert_victim',
    'FILL_START_FAIL': 'insert_fail',
    'FILL_COMMIT': 'fill_commit',
    'PROMOTE': 'promote',
    'DEMOTE': 'demote',
    'EVICT': 'evict',
    'REF_INC': 'ref_inc',
    'REF_DEC': 'ref_dec',
    'VER_BUMP': 'ver_bump',
    'ERR': 'err',
    'INSERT_DUP': 'lookup_hit',
    'FILL_START_DUP': 'lookup_hit',
}
BORROWED = {
    'FILL_START_VICTIM': 'same as INSERT_VICTIM (only the state bits differ)',
    'FILL_START_FAIL': 'same as INSERT_FAIL (no write)',
    'INSERT_DUP': 'taken as LOOKUP_HIT (hit, error, no write)',
    'FILL_START_DUP': 'taken as LOOKUP_HIT (hit, error, no write)',
}
# Pair scenario -> (first request outcome, name of the follow-up energy).
PAIRS = {
    'pair_lookup_refinc': ('LOOKUP_HIT', 'REF_INC_after_LOOKUP'),
    'pair_refinc_refdec': ('REF_INC', 'REF_DEC_after_REF_INC'),
    'pair_lookup_lookup': ('LOOKUP_HIT', 'LOOKUP_HIT_after_LOOKUP'),
}


def parse_power(path):
    txt = open(path).read()
    p = {}
    for key, label in (('total', 'Total Power'), ('internal', 'Cell Internal Power'),
                       ('switching', 'Net Switching Power'), ('leakage', 'Cell Leakage Power')):
        p[key] = float(re.search(label + r'\s*=\s*([-\d.eE+]+)', txt).group(1))
    for g in GROUPS:
        m = re.search(r'^' + g + r'\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)',
                      txt, re.M)
        p[g] = float(m.group(4))
    return p


def parse_sim(path):
    txt = open(path).read()
    if not re.search(r'^PASS:', txt, re.M):
        raise SystemExit('simulation did not pass: ' + path)
    m = re.search(r'^WINDOW: cycles=(\d+) requests=(\d+) clk_ps=(\d+)', txt, re.M)
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='out')
    ap.add_argument('--stim', default='stim')
    ap.add_argument('--clk-ps', type=int, default=2250)
    ap.add_argument('--results', default='results')
    ap.add_argument('scenarios', nargs='+')
    a = ap.parse_args()
    t_ns = a.clk_ps / 1000.0
    pj = t_ns * 1e3            # W * ns = nJ; times 1e3 gives pJ per cycle

    data = {}
    for s in a.scenarios:
        cycles, reqs, clk_ps = parse_sim(os.path.join(a.out, s, 'sim.log'))
        if clk_ps != a.clk_ps:
            raise SystemExit('%s ran with clk_ps=%d' % (s, clk_ps))
        meta = json.load(open(os.path.join(a.stim, s + '.json')))
        if meta['cycles'] != cycles or meta['requests'] != reqs:
            raise SystemExit('%s: window differs from the stimulus' % s)
        data[s] = dict(cycles=cycles, requests=reqs, meta=meta,
                       power=parse_power(os.path.join(a.out, s, 'power.rpt')))
    if not all(s in data for s in IDLES):
        raise SystemExit('scenarios %s are required' % ', '.join(IDLES))
    idle = {k: sum(data[s]['power'][k] for s in IDLES) / len(IDLES)
            for k in data[IDLES[0]]['power']}
    idle_range = [min(data[s]['power']['total'] for s in IDLES),
                  max(data[s]['power']['total'] for s in IDLES)]
    e_idle = idle['total'] * pj
    e_idle_grp = {g: idle[g] * pj for g in GROUPS}

    def window_pj(s):
        return data[s]['power']['total'] * pj * data[s]['cycles']

    def extra_pj(s):
        """Window energy above the idle reference."""
        return window_pj(s) - e_idle * data[s]['cycles']

    per = {}
    for s, d in data.items():
        if s.startswith('idle') or s in CHECKS or s in PAIRS or d['requests'] == 0:
            continue
        c, r, p = d['cycles'], d['requests'], d['power']
        per[s] = dict(e_req=extra_pj(s) / r, requests=r, writes=d['meta']['writes'],
                      groups={g: (p[g] * pj - e_idle_grp[g]) * c / r for g in GROUPS})
    outcomes = {o: round(per[s]['e_req'], 2) for o, s in OUTCOME_SCENARIO.items() if s in per}

    followups = {}
    for s, (first, name) in PAIRS.items():
        if s in data and first in outcomes:
            n_pairs = data[s]['requests'] // 2
            followups[name] = round((extra_pj(s) - n_pairs * outcomes[first]) / n_pairs, 2)

    checks = {}
    for s in CHECKS:
        if s not in data:
            continue
        d = data[s]
        measured = window_pj(s)
        predicted = e_idle * d['cycles'] + sum(n * outcomes[o]
                                               for o, n in d['meta']['outcomes'].items())
        c = dict(cycles=d['cycles'], requests=d['requests'], measured_pj=round(measured, 1),
                 predicted_pj=round(predicted, 1),
                 error_pct=round(100.0 * (predicted - measured) / measured, 2),
                 avg_power_mw=round(d['power']['total'] * 1e3, 3),
                 energy_per_request_pj=round(extra_pj(s) / d['requests'], 1))
        if s == 'chain' and {'REF_INC_after_LOOKUP', 'REF_DEC_after_REF_INC'} <= set(followups):
            triples = d['requests'] // 3
            p2 = e_idle * d['cycles'] + triples * (outcomes['LOOKUP_HIT']
                                                   + followups['REF_INC_after_LOOKUP']
                                                   + followups['REF_DEC_after_REF_INC'])
            c['predicted_with_followups_pj'] = round(p2, 1)
            c['error_with_followups_pct'] = round(100.0 * (p2 - measured) / measured, 2)
        checks[s] = c

    f_mhz = 1e6 / a.clk_ps
    idle_states = {s: round(data[s]['power']['total'] * 1e3, 4) for s in IDLES}
    model = {
        'description': 'opt_placement_table energy model: mapped netlist (TT 0.8 V 25 C, '
                       '2.25 ns run) simulated with VCS, toggles (SAIF) into PrimeTime PX',
        'clock_mhz': round(f_mhz, 2),
        'clock_period_ns': t_ns,
        'idle_power_mw': round(idle['total'] * 1e3, 4),
        'idle_power_range_mw': [round(v * 1e3, 4) for v in idle_range],
        'idle_power_states_mw': idle_states,
        'leakage_power_mw': round(idle['leakage'] * 1e3, 4),
        'idle_energy_per_cycle_pj': round(e_idle, 3),
        'idle_dynamic_energy_per_cycle_pj': round((idle['total'] - idle['leakage']) * pj, 3),
        'request_energy_pj': outcomes,
        'followup_energy_pj': followups,
        'borrowed': BORROWED,
        'formula': 'P_avg[mW] = idle_power_mw + sum_k(N_k * request_energy_pj[k]) * 1e-9 / T[s]',
        'checks': checks,
    }
    os.makedirs(a.results, exist_ok=True)
    with open(os.path.join(a.results, 'opt_energy_model.json'), 'w') as f:
        json.dump(model, f, indent=1)

    L = []
    L.append('Clock %.2f ns (%.1f MHz).  Idle: %.3f mW = %.2f pJ/cycle (range %.3f-%.3f mW: %s), '
             'leakage %.3f mW.' % (t_ns, f_mhz, idle['total'] * 1e3, e_idle,
                                    idle_range[0] * 1e3, idle_range[1] * 1e3,
                                    ', '.join('%s %.3f' % kv for kv in idle_states.items()),
                                    idle['leakage'] * 1e3))
    L.append('')
    L.append('| Scenario | Requests | SRAM writes | Energy/request (pJ) | SRAM | Logic | '
             'Flop clock | Power at 1 request/cycle (mW) |')
    L.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for s in a.scenarios:
        if s in per:
            q = per[s]
            logic = q['groups']['register'] + q['groups']['combinational']
            L.append('| %s | %d | %d | %.1f | %.1f | %.1f | %.1f | %.1f |'
                     % (s, q['requests'], q['writes'], q['e_req'], q['groups']['memory'],
                        logic, q['groups']['clock_network'], (e_idle + q['e_req']) / t_ns))
    if followups:
        L.append('')
        L.append('| Follow-up on the same object | Energy (pJ) |')
        L.append('|---|---:|')
        for k, v in followups.items():
            L.append('| %s | %.1f |' % (k, v))
    if checks:
        L.append('')
        L.append('| Check | Requests | Cycles | Measured (nJ) | Predicted (nJ) | Error | '
                 'Average power (mW) |')
        L.append('|---|---:|---:|---:|---:|---:|---:|')
        for s, c in checks.items():
            L.append('| %s | %d | %d | %.1f | %.1f | %+.2f%% | %.3f |'
                     % (s, c['requests'], c['cycles'], c['measured_pj'] / 1e3,
                        c['predicted_pj'] / 1e3, c['error_pct'], c['avg_power_mw']))
            if 'predicted_with_followups_pj' in c:
                L.append('| %s, follow-up energies | | | | %.1f | %+.2f%% | |'
                         % (s, c['predicted_with_followups_pj'] / 1e3,
                            c['error_with_followups_pct']))
    text = '\n'.join(L) + '\n'
    with open(os.path.join(a.results, 'summary.md'), 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
