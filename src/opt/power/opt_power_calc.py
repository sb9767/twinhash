#!/usr/bin/env python3
"""OPT power from request counts, using results/opt_energy_model.json.

Only the Python standard library and the model file are needed, so the two
files can be copied to a machine without the EDA tools.

    P_avg = P_idle + sum_k(N_k * e_k) / T

P_idle is the power with the clock running and no requests (it varies a few
percent with the values the flops hold; the range is reported).  e_k is the
energy one request of kind k adds on top of that.  Kinds are request
outcomes, e.g. LOOKUP_HIT, LOOKUP_MISS, INSERT_VICTIM, REF_INC; see
'request_energy_pj' in the model.  A request that directly follows a request
to the same object costs less (same row read again, almost the same write
data); count those under 'followup_energy_pj' kinds, e.g.
REF_INC_after_LOOKUP, and not under their plain kind.

usage:
  opt_power_calc.py --seconds 2.5 LOOKUP_HIT=1200000 LOOKUP_MISS=300000 ...
  opt_power_calc.py --cycles 1000000000 --counts counts.json
  opt_power_calc.py --list
Options: --model <json> (default: results/opt_energy_model.json next to this
script), --clock-mhz <f> (run the same netlist slower; idle clock energy per
cycle and request energies stay, leakage stays per second), --json.
"""
import argparse
import json
import os
import sys

# Plain operation names map to one outcome; the choice is printed.
ALIASES = {
    'LOOKUP': 'LOOKUP_HIT',
    'INSERT': 'INSERT_VICTIM',
    'FILL_START': 'FILL_START_VICTIM',
}


def load_model(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'results', 'opt_energy_model.json')
    with open(path) as f:
        return json.load(f)


def estimate(counts, seconds=None, cycles=None, clock_mhz=None, model=None):
    """counts: {kind: number of requests}.  Give seconds or cycles."""
    m = model or load_model()
    f_mhz = clock_mhz or m['clock_mhz']
    if f_mhz > m['clock_mhz'] + 1e-6:
        raise ValueError('the netlist meets timing at %.1f MHz at most' % m['clock_mhz'])
    if (seconds is None) == (cycles is None):
        raise ValueError('give exactly one of seconds or cycles')
    if seconds is None:
        seconds = cycles / (f_mhz * 1e6)
    cycles = seconds * f_mhz * 1e6

    table = dict(m['request_energy_pj'])
    table.update(m.get('followup_energy_pj', {}))
    notes = []
    req_pj = {}
    for kind, n in counts.items():
        k = kind
        if k not in table and k in ALIASES:
            notes.append('%s counted as %s' % (kind, ALIASES[k]))
            k = ALIASES[k]
        if k not in table:
            raise KeyError('unknown request kind %r (see --list)' % kind)
        req_pj[kind] = n * table[k]
    n_req = sum(counts.values())
    if n_req > cycles:
        notes.append('more requests than cycles: the OPT takes at most one request per cycle')

    # Idle clock energy is per cycle and leakage is per second, so only the
    # former follows the clock.
    leak_mw = m['leakage_power_mw']
    clk_ratio = f_mhz / m['clock_mhz']
    idle_mw = leak_mw + (m['idle_power_mw'] - leak_mw) * clk_ratio
    lo, hi = m['idle_power_range_mw']
    idle_lo = leak_mw + (lo - leak_mw) * clk_ratio
    idle_hi = leak_mw + (hi - leak_mw) * clk_ratio
    e_req_j = sum(req_pj.values()) * 1e-12
    dyn_mw = e_req_j / seconds * 1e3
    return {
        'clock_mhz': f_mhz,
        'seconds': seconds,
        'cycles': cycles,
        'requests': n_req,
        'requests_per_cycle': n_req / cycles if cycles else 0.0,
        'idle_power_mw': idle_mw,
        'request_power_mw': dyn_mw,
        'avg_power_mw': idle_mw + dyn_mw,
        'avg_power_range_mw': [idle_lo + dyn_mw, idle_hi + dyn_mw],
        'request_energy_j': e_req_j,
        'total_energy_j': idle_mw * 1e-3 * seconds + e_req_j,
        'energy_per_request_pj': (sum(req_pj.values()) / n_req) if n_req else 0.0,
        'request_energy_pj_by_kind': req_pj,
        'notes': notes,
    }


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument('--model')
    ap.add_argument('--seconds', type=float)
    ap.add_argument('--cycles', type=float)
    ap.add_argument('--clock-mhz', type=float)
    ap.add_argument('--counts', help='JSON file {kind: count}')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('pairs', nargs='*', help='KIND=COUNT')
    a = ap.parse_args()
    m = load_model(a.model)

    if a.list:
        print('clock %.2f MHz, idle %.3f mW (range %.3f-%.3f), leakage %.3f mW'
              % (m['clock_mhz'], m['idle_power_mw'], *m['idle_power_range_mw'],
                 m['leakage_power_mw']))
        for k, v in m['request_energy_pj'].items():
            print('  %-26s %7.1f pJ' % (k, v))
        for k, v in m.get('followup_energy_pj', {}).items():
            print('  %-26s %7.1f pJ  (follows a request to the same object)' % (k, v))
        for k, v in ALIASES.items():
            print('  %-26s -> %s' % (k, v))
        return

    counts = {}
    if a.counts:
        with open(a.counts) as f:
            counts.update({k: float(v) for k, v in json.load(f).items()})
    for p in a.pairs:
        k, _, v = p.partition('=')
        counts[k] = counts.get(k, 0) + float(v)
    r = estimate(counts, seconds=a.seconds, cycles=a.cycles, clock_mhz=a.clock_mhz, model=m)
    if a.json:
        json.dump(r, sys.stdout, indent=1)
        print()
        return
    print('clock %.2f MHz, %.6g s (%.6g cycles), %.6g requests (%.3g per cycle)'
          % (r['clock_mhz'], r['seconds'], r['cycles'], r['requests'], r['requests_per_cycle']))
    print('average power  %.3f mW  (range %.3f-%.3f)' % (r['avg_power_mw'], *r['avg_power_range_mw']))
    print('  idle (clock, leakage)  %.3f mW' % r['idle_power_mw'])
    print('  requests               %.3f mW, %.1f pJ per request on average'
          % (r['request_power_mw'], r['energy_per_request_pj']))
    print('total energy   %.6g J' % r['total_energy_j'])
    for n in r['notes']:
        print('note: ' + n)


if __name__ == '__main__':
    main()
