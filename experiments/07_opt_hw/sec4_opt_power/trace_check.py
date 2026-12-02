#!/usr/bin/env python3
"""Gate-level check of the trace streams (run on the machine with VCS and PrimeTime;
not part of the offline regeneration).

Compares the measured window energy of each <run>_b2b scenario (netlist simulation + SAIF +
PrimeTime PX, same flow as src/opt/power/Makefile) with the energy-model prediction
  E = cycles * E_idle_cycle + sum_k N_k * e_k
where N_k counts each request under its outcome, or under its follow-up kind when it directly
follows a request to the same object (the trace windows issue one request per cycle).

From src/opt/power/:
  cp stim/idle.* stim/idle_busy.* <this dir>/stim/ && touch <this dir>/stim/.done
  make STIM=<this dir>/stim OUT=<this dir>/out_gl \
       SCENARIOS="idle idle_busy lats_hotpotqa_r1_b2b lats_math_r1_b2b lats_humaneval_r1_b2b" pt
  python3 trace_check.py --out out_gl --stim stim \
       lats_hotpotqa_r1_b2b lats_math_r1_b2b lats_humaneval_r1_b2b
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, str(Path(HERE).resolve().parents[1]))  # experiments/
from common.paths import ROOT  # noqa: E402,F401  (imported for side effect: puts src/ on sys.path)
from opt.power.summarize import parse_power, parse_sim  # noqa: E402
from opt.power.opt_power_calc import load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--stim', required=True)
    ap.add_argument('--clk-ps', type=int, default=2250)
    ap.add_argument('scenarios', nargs='+')
    a = ap.parse_args()
    m = load_model()
    table = dict(m['request_energy_pj'])
    table.update(m['followup_energy_pj'])
    pj_per_cycle_per_w = a.clk_ps / 1000.0 * 1e3
    idle_w = [parse_power(os.path.join(a.out, s, 'power.rpt'))['total'] for s in ('idle', 'idle_busy')]
    e_idle = sum(idle_w) / 2 * pj_per_cycle_per_w
    print('%-24s %8s %8s %12s %12s %8s' % ('scenario', 'cycles', 'requests', 'measured nJ', 'predicted nJ', 'error'))
    for s in a.scenarios:
        cycles, reqs, _ = parse_sim(os.path.join(a.out, s, 'sim.log'))
        meta = json.load(open(os.path.join(a.stim, s + '.json')))
        assert (cycles, reqs) == (meta['cycles'], meta['requests']), s
        measured = parse_power(os.path.join(a.out, s, 'power.rpt'))['total'] * pj_per_cycle_per_w * cycles
        counts = dict(meta['outcomes'])
        for k, n in meta.get('followup_counts', {}).items():   # move follow-ups out of their plain kind
            plain = {'REF_INC_after_LOOKUP': 'REF_INC', 'REF_DEC_after_REF_INC': 'REF_DEC',
                     'LOOKUP_HIT_after_LOOKUP': 'LOOKUP_HIT'}[k]
            counts[plain] -= n
            counts[k] = n
        predicted = cycles * e_idle + sum(n * table[k] for k, n in counts.items())
        print('%-24s %8d %8d %12.1f %12.1f %+7.2f%%'
              % (s, cycles, reqs, measured / 1e3, predicted / 1e3, 100 * (predicted - measured) / measured))


if __name__ == '__main__':
    main()
