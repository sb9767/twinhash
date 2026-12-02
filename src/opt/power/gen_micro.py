#!/usr/bin/env python3
"""Build the per-operation power scenarios for tb_opt_power.sv.

Each scenario first brings the table into a known state (warm-up, not
measured), then issues one kind of request back to back, one per cycle,
inside the S..E window.  The window also holds a few idle cycles at the end
so the last write-behind commit is counted.  'idle' measures the cost of a
cycle with no request.  'mixed' (bursts), 'sparse' (isolated requests) and
'chain' (LOOKUP, REF_INC, REF_DEC of one object back to back) check that
"idle + sum of per-request energies" predicts a measured window.

Fingerprints are random 128-bit values (hash-like, as BLAKE2b tags are);
the set index is fp[7:0].  Unused request fields are driven as 0.

usage: gen_micro.py [--out stim] [--n 4096] [--seed 1] [scenario ...]
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "model"))
from opt_model import OptModel, Stream, SETS, WAYS, ST_INVALID, ST_RESIDENT  # noqa: E402

DRAIN = 4   # idle cycles inside the window after the last request
GAP = 8     # idle cycles between warm-up and the window


def fields(rng):
    """tier, 4 KiB-aligned 48-bit address, 4 KiB..4 MiB size."""
    return rng.randrange(4), rng.getrandbits(36) << 12, rng.randrange(16, 16384) << 8


def new_fp(rng, s=None):
    if s is None:
        s = rng.randrange(SETS)
    return (rng.getrandbits(120) << 8) | s


def warm(st, rng, per_set, op='INSERT'):
    """Adds per_set new entries to every set, sets interleaved."""
    fps = []
    for _ in range(per_set):
        order = list(range(SETS))
        rng.shuffle(order)
        for s in order:
            fp = new_fp(rng, s)
            st.cmd(op, fp, *fields(rng))
            fps.append(fp)
    return fps


def live_entry(model, rng, pred, tries=64):
    """A random live entry satisfying pred(entry), or None."""
    for _ in range(tries):
        e = model.entries[rng.randrange(SETS)][rng.randrange(WAYS)]
        if e[0] != ST_INVALID and pred(e):
            return e
    return None


def window(st, body):
    st.idle(GAP)
    st.start()
    body()
    st.idle(DRAIN)
    st.end()


def sc_idle(st, m, rng, n):
    warm(st, rng, WAYS)
    window(st, lambda: st.idle(n))


def sc_lookup_hit(st, m, rng, n):
    fps = warm(st, rng, WAYS)
    window(st, lambda: [st.cmd('LOOKUP', rng.choice(fps)) for _ in range(n)])


def sc_lookup_miss(st, m, rng, n):
    warm(st, rng, WAYS)
    window(st, lambda: [st.cmd('LOOKUP', new_fp(rng)) for _ in range(n)])


def _alloc_free(op):
    def sc(st, m, rng, n):
        warm(st, rng, WAYS // 2)

        def body():
            for _ in range(WAYS // 2):
                order = list(range(SETS))
                rng.shuffle(order)
                for s in order:
                    st.cmd(op, new_fp(rng, s), *fields(rng))
        window(st, body)
    return sc


def sc_fill_commit(st, m, rng, n):
    warm(st, rng, WAYS // 2)
    filling = warm(st, rng, WAYS // 2, op='FILL_START')
    rng.shuffle(filling)
    window(st, lambda: [st.cmd('FILL_COMMIT', fp, *fields(rng)) for fp in filling])


def sc_insert_victim(st, m, rng, n):
    warm(st, rng, WAYS)
    window(st, lambda: [st.cmd('INSERT', new_fp(rng), *fields(rng)) for _ in range(n)])


def sc_insert_fail(st, m, rng, n):
    fps = warm(st, rng, WAYS)
    for fp in fps:
        st.cmd('REF_INC', fp)
    window(st, lambda: [st.cmd('INSERT', new_fp(rng), *fields(rng)) for _ in range(n)])


def _retier(op):
    def sc(st, m, rng, n):
        fps = warm(st, rng, WAYS)

        def body():
            for _ in range(n):
                tier, addr, _ = fields(rng)
                st.cmd(op, rng.choice(fps), tier, addr)
        window(st, body)
    return sc


def sc_evict(st, m, rng, n):
    fps = warm(st, rng, WAYS)
    rng.shuffle(fps)
    window(st, lambda: [st.cmd('EVICT', fp) for fp in fps])


def sc_ref_inc(st, m, rng, n):
    fps = warm(st, rng, WAYS)
    window(st, lambda: [st.cmd('REF_INC', rng.choice(fps)) for _ in range(n)])


def sc_ref_dec(st, m, rng, n):
    fps = warm(st, rng, WAYS)
    held = []
    for _ in range(2):
        for fp in fps:
            st.cmd('REF_INC', fp)
            held.append(fp)
    rng.shuffle(held)
    window(st, lambda: [st.cmd('REF_DEC', fp) for fp in held[:n]])


def sc_ver_bump(st, m, rng, n):
    fps = warm(st, rng, WAYS)
    window(st, lambda: [st.cmd('VER_BUMP', rng.choice(fps)) for _ in range(n)])


def sc_err(st, m, rng, n):
    warm(st, rng, WAYS)
    window(st, lambda: [st.cmd('REF_INC', new_fp(rng)) for _ in range(n)])


def mixed_op(st, m, rng):
    """Issues one request drawn from a mix of every operation and outcome."""
    x = rng.random()
    if x < 0.30:
        e = live_entry(m, rng, lambda e: True)
        st.cmd('LOOKUP', e[1] if e else new_fp(rng))
    elif x < 0.40:
        st.cmd('LOOKUP', new_fp(rng))
    elif x < 0.50:
        st.cmd('INSERT', new_fp(rng), *fields(rng))
    elif x < 0.60:
        st.cmd('FILL_START', new_fp(rng), *fields(rng))
    elif x < 0.68:
        e = live_entry(m, rng, lambda e: e[0] != ST_RESIDENT)
        st.cmd('FILL_COMMIT', e[1] if e else new_fp(rng), *fields(rng))
    elif x < 0.78:
        e = live_entry(m, rng, lambda e: True)
        st.cmd('REF_INC', e[1] if e else new_fp(rng))
    elif x < 0.88:
        e = live_entry(m, rng, lambda e: e[5] > 0)
        st.cmd('REF_DEC', e[1] if e else new_fp(rng))
    elif x < 0.92:
        e = live_entry(m, rng, lambda e: e[0] == ST_RESIDENT)
        tier, addr, _ = fields(rng)
        st.cmd('PROMOTE' if rng.random() < 0.5 else 'DEMOTE',
               e[1] if e else new_fp(rng), tier, addr)
    elif x < 0.96:
        e = live_entry(m, rng, lambda e: e[5] == 0)
        st.cmd('EVICT', e[1] if e else new_fp(rng))
    else:
        e = live_entry(m, rng, lambda e: True)
        st.cmd('VER_BUMP', e[1] if e else new_fp(rng))


def warm_mixed(st, rng):
    fps = warm(st, rng, WAYS)
    for fp in fps[::4]:
        st.cmd('REF_INC', fp)


def sc_mixed(st, m, rng, n):
    """Check: bursts (mean 8 requests) separated by gaps (mean 8 cycles)."""
    warm_mixed(st, rng)

    def body():
        done = 0
        while done < n:
            burst = min(n - done, 1 + int(rng.expovariate(1 / 7.0)))
            for _ in range(burst):
                mixed_op(st, m, rng)
            done += burst
            if done < n:
                st.idle(1 + int(rng.expovariate(1 / 7.0)))
    window(st, body)


def sc_sparse(st, m, rng, n):
    """Check: isolated requests, 20-100 idle cycles apart."""
    warm_mixed(st, rng)

    def body():
        for i in range(n // 4):
            mixed_op(st, m, rng)
            if i + 1 < n // 4:
                st.idle(rng.randint(20, 100))
    window(st, body)


def sc_idle_busy(st, m, rng, n):
    """Idle after mixed traffic, so the registers hold typical data.  Flop
    clock-pin energy depends on the stored values, so this is the idle
    reference; 'idle' (right after the fills) is kept for comparison."""
    warm_mixed(st, rng)
    for _ in range(n):
        mixed_op(st, m, rng)
    window(st, lambda: st.idle(n))


def _pair(first, second):
    """Pairs (first X, second X) on one random object X, pairs back to back:
    measures the second request when it follows a request to the same object."""
    def sc(st, m, rng, n):
        fps = warm(st, rng, WAYS)
        for fp in fps:
            st.cmd('REF_INC', fp)
        rng.shuffle(fps)

        def body():
            for fp in fps[:n // 2]:
                st.cmd(first, fp)
                st.cmd(second, fp)
        window(st, body)
    return sc


def sc_chain(st, m, rng, n):
    """Check: LOOKUP, REF_INC, REF_DEC of one object back to back, so the
    write-behind forwarding paths are used."""
    warm(st, rng, WAYS)

    def body():
        for _ in range(n // 3):
            fp = live_entry(m, rng, lambda e: e[0] == ST_RESIDENT)[1]
            st.cmd('LOOKUP', fp)
            st.cmd('REF_INC', fp)
            st.cmd('REF_DEC', fp)
    window(st, body)


SCENARIOS = {
    'idle': sc_idle,
    'lookup_hit': sc_lookup_hit,
    'lookup_miss': sc_lookup_miss,
    'insert_free': _alloc_free('INSERT'),
    'fill_start_free': _alloc_free('FILL_START'),
    'fill_commit': sc_fill_commit,
    'insert_victim': sc_insert_victim,
    'insert_fail': sc_insert_fail,
    'promote': _retier('PROMOTE'),
    'demote': _retier('DEMOTE'),
    'evict': sc_evict,
    'ref_inc': sc_ref_inc,
    'ref_dec': sc_ref_dec,
    'ver_bump': sc_ver_bump,
    'err': sc_err,
    'mixed': sc_mixed,
    'sparse': sc_sparse,
    'chain': sc_chain,
    'idle_busy': sc_idle_busy,
    'pair_lookup_refinc': _pair('LOOKUP', 'REF_INC'),
    'pair_refinc_refdec': _pair('REF_INC', 'REF_DEC'),
    'pair_lookup_lookup': _pair('LOOKUP', 'LOOKUP'),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', default='stim')
    ap.add_argument('--n', type=int, default=4096, help='measured requests per scenario')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('scenarios', nargs='*', default=list(SCENARIOS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for idx, name in enumerate(args.scenarios):
        rng = random.Random(args.seed * 1000 + list(SCENARIOS).index(name))
        model = OptModel()
        path = os.path.join(args.out, name + '.ops')
        st = Stream(path, model, header='scenario %s, seed %d, n %d' % (name, args.seed, args.n))
        SCENARIOS[name](st, model, rng, args.n)
        st.close()
        with open(os.path.join(args.out, name + '.json'), 'w') as f:
            json.dump(dict(scenario=name, seed=args.seed, **st.window), f, indent=1, sort_keys=True)
        w = st.window
        print('%-16s cycles=%-6d requests=%-6d writes=%-6d %s'
              % (name, w['cycles'], w['requests'], w['writes'],
                 ' '.join('%s=%d' % kv for kv in sorted(w['outcomes'].items()))))


if __name__ == '__main__':
    main()
