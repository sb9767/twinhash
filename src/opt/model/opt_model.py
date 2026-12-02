"""Python copy of the opt_placement_table request semantics, plus a writer for
the stimulus files read by tb_opt_power.sv.

The model applies one request at a time, like the sequential golden model in
tb/tb_opt_placement_table_rand.sv, and predicts the packed response of every
request.  The testbench compares each response, so a stimulus file only passes
if the netlist really went through the paths the file was built for.
"""

OPS = {
    'LOOKUP': 0, 'FILL_START': 1, 'FILL_COMMIT': 2, 'INSERT': 3, 'PROMOTE': 4,
    'DEMOTE': 5, 'EVICT': 6, 'REF_INC': 7, 'REF_DEC': 8, 'VER_BUMP': 9,
}
OP_NAMES = {v: k for k, v in OPS.items()}

ST_INVALID, ST_FILLING, ST_RESIDENT = 0, 1, 2
WAYS, SETS = 8, 256
REF_MAX = (1 << 16) - 1
VER_MASK = (1 << 8) - 1

# Packed response, MSB first; same order as rsp_t in the testbenches.
RSP_FIELDS = (
    ('op', 4), ('hit', 1), ('err', 1), ('state', 2), ('tier', 3), ('addr', 64),
    ('size', 40), ('refcnt', 16), ('version', 8), ('alloc_fail', 1),
    ('victim_valid', 1), ('victim_fp', 128), ('victim_tier', 3),
    ('victim_addr', 64), ('victim_size', 40),
)
RSP_W = sum(w for _, w in RSP_FIELDS)  # 376
RSP_HEX = RSP_W // 4


def pack_rsp(r):
    v = 0
    for name, width in RSP_FIELDS:
        v = (v << width) | (r.get(name, 0) & ((1 << width) - 1))
    return v


def plru_pick(tree):
    way, node = 0, 0
    for _ in range(3):
        bit = (tree >> node) & 1
        way = ((way << 1) | bit) & 7
        node = 2 * node + 1 + bit
    return way


def plru_touch(tree, way):
    node = 0
    for level in (2, 1, 0):
        bit = (way >> level) & 1
        if bit:
            tree &= ~(1 << node)
        else:
            tree |= 1 << node
        node = 2 * node + 1 + bit
    return tree


class OptModel:
    """Table state: entries[set][way] = [state, fp, tier, addr, size, ref, ver]."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.entries = [[[ST_INVALID, 0, 0, 0, 0, 0, 0] for _ in range(WAYS)]
                        for _ in range(SETS)]
        self.plru = [0] * SETS

    def lookup(self, fp):
        """Returns the matching entry (a live list) or None."""
        hit = None
        for e in self.entries[fp & 0xFF]:
            if e[0] != ST_INVALID and e[1] == fp:
                hit = e
        return hit

    def execute(self, op, fp, tier, addr, size):
        """Applies one request.  Returns (response dict, wrote, outcome)."""
        s = fp & 0xFF
        row = self.entries[s]
        hit_way = None
        for w in range(WAYS):
            if row[w][0] != ST_INVALID and row[w][1] == fp:
                hit_way = w          # last matching way, as in the RTL
        free = [w for w in range(WAYS) if row[w][0] == ST_INVALID]
        evictable = [w for w in range(WAYS)
                     if row[w][0] == ST_RESIDENT and row[w][5] == 0]

        r = {'op': op, 'hit': int(hit_way is not None)}
        if hit_way is not None:
            e = row[hit_way]
            r.update(state=e[0], tier=e[2], addr=e[3], size=e[4],
                     refcnt=e[5], version=e[6])
        wrote = False
        name = OP_NAMES[op]

        if name == 'LOOKUP':
            outcome = 'LOOKUP_HIT' if hit_way is not None else 'LOOKUP_MISS'
            if hit_way is not None:
                self.plru[s] = plru_touch(self.plru[s], hit_way)

        elif name in ('INSERT', 'FILL_START'):
            if hit_way is not None:
                r['err'] = 1
                outcome = name + '_DUP'
            elif not free and not evictable:
                r['alloc_fail'] = 1
                outcome = name + '_FAIL'
            else:
                if free:
                    target = free[0]
                    outcome = name + '_FREE'
                else:
                    target = plru_pick(self.plru[s])
                    if target not in evictable:
                        target = evictable[0]
                    v = row[target]
                    r.update(victim_valid=1, victim_fp=v[1], victim_tier=v[2],
                             victim_addr=v[3], victim_size=v[4])
                    outcome = name + '_VICTIM'
                state = ST_RESIDENT if name == 'INSERT' else ST_FILLING
                row[target] = [state, fp, tier, addr, size, 0, 0]
                self.plru[s] = plru_touch(self.plru[s], target)
                wrote = True

        elif name == 'FILL_COMMIT':
            if hit_way is None or row[hit_way][0] != ST_FILLING:
                r['err'] = 1
                outcome = 'ERR'
            else:
                e = row[hit_way]
                e[0], e[2], e[3], e[4] = ST_RESIDENT, tier, addr, size
                wrote = True
                outcome = name

        elif name in ('PROMOTE', 'DEMOTE'):
            if hit_way is None or row[hit_way][0] != ST_RESIDENT:
                r['err'] = 1
                outcome = 'ERR'
            else:
                e = row[hit_way]
                e[2], e[3] = tier, addr
                if name == 'PROMOTE':
                    self.plru[s] = plru_touch(self.plru[s], hit_way)
                wrote = True
                outcome = name

        elif name == 'EVICT':
            if hit_way is None or row[hit_way][5] != 0:
                r['err'] = 1
                outcome = 'ERR'
            else:
                row[hit_way][0] = ST_INVALID
                wrote = True
                outcome = name

        elif name == 'REF_INC':
            if hit_way is None or row[hit_way][5] == REF_MAX:
                r['err'] = 1
                outcome = 'ERR'
            else:
                row[hit_way][5] += 1
                wrote = True
                outcome = name

        elif name == 'REF_DEC':
            if hit_way is None or row[hit_way][5] == 0:
                r['err'] = 1
                outcome = 'ERR'
            else:
                row[hit_way][5] -= 1
                wrote = True
                outcome = name

        else:  # VER_BUMP
            if hit_way is None:
                r['err'] = 1
                outcome = 'ERR'
            else:
                row[hit_way][6] = (row[hit_way][6] + 1) & VER_MASK
                wrote = True
                outcome = name

        return r, wrote, outcome


class Stream:
    """Writes a tb_opt_power.sv stimulus file and tracks what the window holds.

    Records: 'C op fp tier addr size rsp' (one request), 'I n' (n idle cycles),
    'S'/'E' (start/end of the measured window).  Fields are hex except op and
    tier.
    """

    def __init__(self, path, model, header=''):
        self.f = open(path, 'w')
        self.model = model
        self.in_window = False
        self.window = {'cycles': 0, 'requests': 0, 'writes': 0,
                       'same_set_d1': 0, 'outcomes': {}}
        self.prev_set = None
        if header:
            for line in header.splitlines():
                self.f.write('# ' + line + '\n')

    def cmd(self, op, fp, tier=0, addr=0, size=0):
        if isinstance(op, str):
            op = OPS[op]
        r, wrote, outcome = self.model.execute(op, fp, tier, addr, size)
        self.f.write('C %d %032x %d %016x %010x %0*x\n'
                     % (op, fp, tier, addr, size, RSP_HEX, pack_rsp(r)))
        s = fp & 0xFF
        if self.in_window:
            w = self.window
            w['cycles'] += 1
            w['requests'] += 1
            w['writes'] += int(wrote)
            w['same_set_d1'] += int(s == self.prev_set)
            w['outcomes'][outcome] = w['outcomes'].get(outcome, 0) + 1
        self.prev_set = s
        return r, wrote, outcome

    def idle(self, n):
        if n <= 0:
            return
        self.f.write('I %d\n' % n)
        if self.in_window:
            self.window['cycles'] += n
        self.prev_set = None

    def start(self):
        assert not self.in_window
        self.f.write('S\n')
        self.in_window = True

    def end(self):
        assert self.in_window
        self.f.write('E\n')
        self.in_window = False

    def close(self):
        self.f.close()
