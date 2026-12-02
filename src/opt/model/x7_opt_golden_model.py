#!/usr/bin/env python3
"""x7: Python golden model of the OPT (Object Placement Table) RTL.

Independent re-implementation of the semantics described in the RTL header
comments and `always_comb` block of opt_placement_table.sv (read-only
reference for this file -- nothing here imports or executes that RTL, which
is at src/opt/rtl/opt_placement_table.sv). Data structures
(list-of-entries per set, an integer tree-PLRU state per set) are chosen for
clarity, not to mirror the RTL's always_comb/always_ff split.

Fixed configuration (matches the RTL's `p_macro_configuration_check` assertion
-- this implementation is bound to the same 2048-entry / 8-way / 256-set
macro, so the constants below are not re-parameterized):
  FP_W=128, ENTRIES=2048, WAYS=8, ADDR_W=64, SIZE_W=40, REF_W=16, VER_W=8
  SETS = ENTRIES / WAYS = 256, SET_W = 8, WAY_W = 3, PLRU_W = WAYS-1 = 7

Set index = the LOW 8 bits of the 128-bit fingerprint (`cmd_fp[7:0]`, i.e.
the last 2 hex digits of a 32-hex-digit blake2b-128 digest) -- not a
re-hash. Confirmed against tb_opt_placement_table.sv's FP_A/FP_B/FP_MISS
constants (all end in ...3c -> set 0x3c) and FP_C (...7d -> set 0x7d).

Response latency/pipelining is NOT modeled here: the RTL exposes exactly
1-cycle command->response latency and, by construction (SRAM write/read
forwarding on same-row collisions), presents perfect program-order
sequential consistency to back-to-back accepted commands -- i.e. op i's
response reflects all effects of ops 0..i-1 exactly as if processed one at a
time. `OptPlacementTableModel.step()` therefore just processes ops strictly
in issue order against canonical state and returns the response that the
RTL will produce exactly 1 cycle after op i is accepted. This is only valid
when ops are fed back-to-back with no bubbles, which is what x7_tb_driver.sv
does (and is also the throughput scenario the paper needs).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

FP_W, ENTRIES, WAYS, ADDR_W, SIZE_W, REF_W, VER_W = 128, 2048, 8, 64, 40, 16, 8
SETS = ENTRIES // WAYS          # 256
SET_W = 8                       # $clog2(256)
WAY_W = 3                       # $clog2(8)
PLRU_W = WAYS - 1                # 7

FP_MASK = (1 << FP_W) - 1
ADDR_MASK = (1 << ADDR_W) - 1
SIZE_MASK = (1 << SIZE_W) - 1
REF_MASK = (1 << REF_W) - 1
VER_MASK = (1 << VER_W) - 1
TIER_MASK = 0x7
PLRU_MASK = (1 << PLRU_W) - 1
SET_MASK = (1 << SET_W) - 1

OP_LOOKUP, OP_FILL_START, OP_FILL_COMMIT, OP_INSERT, OP_PROMOTE, OP_DEMOTE, \
    OP_EVICT, OP_REF_INC, OP_REF_DEC, OP_VER_BUMP = range(10)

OP_NAMES = {
    OP_LOOKUP: "LOOKUP", OP_FILL_START: "FILL_START", OP_FILL_COMMIT: "FILL_COMMIT",
    OP_INSERT: "INSERT", OP_PROMOTE: "PROMOTE", OP_DEMOTE: "DEMOTE",
    OP_EVICT: "EVICT", OP_REF_INC: "REF_INC", OP_REF_DEC: "REF_DEC",
    OP_VER_BUMP: "VER_BUMP",
}
NAME_TO_OP = {v: k for k, v in OP_NAMES.items()}

ST_INVALID, ST_FILLING, ST_RESIDENT = 0, 1, 2
ST_NAMES = {ST_INVALID: "INVALID", ST_FILLING: "FILLING", ST_RESIDENT: "RESIDENT"}

# Response field order shared by every producer/consumer of the response
# stream (golden model output, RTL dump parser, comparator, CSV columns).
RSP_FIELDS = (
    "op", "hit", "err", "state", "tier", "addr", "size", "refcnt", "version",
    "alloc_fail", "victim_valid", "victim_fp", "victim_tier", "victim_addr",
    "victim_size",
)


def plru_pick(tree: int) -> int:
    """Transliteration of opt_placement_table.sv::plru_pick (WAY_W=3 tree walk)."""
    way = 0
    node = 0
    for _level in range(WAY_W):
        bit = (tree >> node) & 1
        way = ((way & ((1 << (WAY_W - 1)) - 1)) << 1) | bit
        node = 2 * node + 1 + bit
    return way


def plru_touch(tree: int, way: int) -> int:
    """Transliteration of opt_placement_table.sv::plru_touch: walk the same
    path `way` would be picked from (root-first) and point every node away
    from the accessed leaf (touched[node] = ~way[level])."""
    touched = tree
    node = 0
    for level in range(WAY_W - 1, -1, -1):
        bit = (way >> level) & 1
        if bit:
            touched &= ~(1 << node)
        else:
            touched |= (1 << node)
        node = 2 * node + 1 + bit
    return touched & PLRU_MASK


@dataclass
class _Entry:
    state: int = ST_INVALID
    fp: int = 0
    tier: int = 0
    addr: int = 0
    size: int = 0
    ref: int = 0
    ver: int = 0


@dataclass
class Response:
    op: int
    hit: bool = False
    err: bool = False
    state: int = ST_INVALID
    tier: int = 0
    addr: int = 0
    size: int = 0
    refcnt: int = 0
    version: int = 0
    alloc_fail: bool = False
    victim_valid: bool = False
    victim_fp: int = 0
    victim_tier: int = 0
    victim_addr: int = 0
    victim_size: int = 0

    def as_tuple(self):
        return tuple(getattr(self, f) for f in RSP_FIELDS)


class OptPlacementTableModel:
    """Sequential golden model: one step() call per accepted command, in
    issue order. Mirrors the RTL's per-set/per-way state and tree-PLRU
    exactly; does not model the RF2 macro/forwarding pipeline itself since
    it is not externally observable (see module docstring)."""

    def __init__(self) -> None:
        self.sets: list[list[_Entry]] = [[_Entry() for _ in range(WAYS)] for _ in range(SETS)]
        self.plru: list[int] = [0] * SETS

    def set_index(self, fp: int) -> int:
        return fp & SET_MASK

    def peek(self, fp: int) -> Optional[_Entry]:
        """Non-mutating lookup helper for instrumentation/consistency code
        (NOT used by step() itself, which recomputes hit/way locally so that
        step() alone is a complete, self-contained transliteration)."""
        ways = self.sets[self.set_index(fp)]
        for w in range(WAYS):
            e = ways[w]
            if e.state != ST_INVALID and e.fp == fp:
                return e
        return None

    def step(self, op: int, fp: int, tier: int, addr: int, size: int) -> Response:
        op &= 0xF
        fp &= FP_MASK
        tier &= TIER_MASK
        addr &= ADDR_MASK
        size &= SIZE_MASK
        set_idx = self.set_index(fp)
        ways = self.sets[set_idx]

        # hit_any/hit_way: ascending scan, last match wins (highest index) --
        # ties should never occur for a well-formed directory (at most one
        # resident/filling way per fp per set), but this matches the RTL's
        # literal overwrite-in-a-loop behavior if it ever did.
        hit_any = False
        hit_way = 0
        for w in range(WAYS):
            e = ways[w]
            if e.state != ST_INVALID and e.fp == fp:
                hit_any = True
                hit_way = w

        # free_any/free_way: descending scan, last match wins (lowest index).
        free_any = False
        free_way = 0
        for w in range(WAYS - 1, -1, -1):
            if ways[w].state == ST_INVALID:
                free_any = True
                free_way = w

        evictable = [ways[w].state == ST_RESIDENT and ways[w].ref == 0 for w in range(WAYS)]
        victim_any = any(evictable)
        victim_way = plru_pick(self.plru[set_idx])
        if not evictable[victim_way]:
            for w in range(WAYS - 1, -1, -1):
                if evictable[w]:
                    victim_way = w

        do_alloc = (op in (OP_INSERT, OP_FILL_START)) and not hit_any
        alloc_via_victim = do_alloc and not free_any and victim_any
        target_way = hit_way
        if do_alloc:
            target_way = free_way if free_any else victim_way

        rsp = Response(op=op, hit=hit_any)
        if hit_any:
            e = ways[hit_way]
            rsp.state, rsp.tier, rsp.addr = e.state, e.tier, e.addr
            rsp.size, rsp.refcnt, rsp.version = e.size, e.ref, e.ver

        write_way: Optional[int] = None
        write_vals: Optional[tuple] = None
        plru_touch_way: Optional[int] = None

        if op == OP_LOOKUP:
            if hit_any:
                plru_touch_way = hit_way

        elif op in (OP_FILL_START, OP_INSERT):
            if hit_any:
                rsp.err = True
            elif not free_any and not victim_any:
                rsp.alloc_fail = True
            else:
                if alloc_via_victim:
                    v = ways[target_way]
                    rsp.victim_valid = True
                    rsp.victim_fp, rsp.victim_tier = v.fp, v.tier
                    rsp.victim_addr, rsp.victim_size = v.addr, v.size
                new_state = ST_RESIDENT if op == OP_INSERT else ST_FILLING
                write_way = target_way
                write_vals = (new_state, fp, tier, addr, size, 0, 0)
                plru_touch_way = target_way

        elif op == OP_FILL_COMMIT:
            if not hit_any or ways[hit_way].state != ST_FILLING:
                rsp.err = True
            else:
                e = ways[hit_way]
                write_way = hit_way
                write_vals = (ST_RESIDENT, e.fp, tier, addr, size, e.ref, e.ver)

        elif op in (OP_PROMOTE, OP_DEMOTE):
            if not hit_any or ways[hit_way].state != ST_RESIDENT:
                rsp.err = True
            else:
                e = ways[hit_way]
                write_way = hit_way
                write_vals = (e.state, e.fp, tier, addr, e.size, e.ref, e.ver)
                if op == OP_PROMOTE:
                    plru_touch_way = hit_way

        elif op == OP_EVICT:
            if not hit_any or ways[hit_way].ref != 0:
                rsp.err = True
            else:
                e = ways[hit_way]
                write_way = hit_way
                write_vals = (ST_INVALID, e.fp, e.tier, e.addr, e.size, e.ref, e.ver)

        elif op == OP_REF_INC:
            if not hit_any or ways[hit_way].ref == REF_MASK:
                rsp.err = True
            else:
                e = ways[hit_way]
                write_way = hit_way
                write_vals = (e.state, e.fp, e.tier, e.addr, e.size, e.ref + 1, e.ver)

        elif op == OP_REF_DEC:
            if not hit_any or ways[hit_way].ref == 0:
                rsp.err = True
            else:
                e = ways[hit_way]
                write_way = hit_way
                write_vals = (e.state, e.fp, e.tier, e.addr, e.size, e.ref - 1, e.ver)

        elif op == OP_VER_BUMP:
            if not hit_any:
                rsp.err = True
            else:
                e = ways[hit_way]
                write_way = hit_way
                write_vals = (e.state, e.fp, e.tier, e.addr, e.size, e.ref, (e.ver + 1) & VER_MASK)

        else:
            rsp.err = True  # unsupported opcode (4'ha..4'hf): default case in the RTL

        if write_way is not None:
            e = ways[write_way]
            e.state, e.fp, e.tier, e.addr, e.size, e.ref, e.ver = write_vals
        if plru_touch_way is not None:
            self.plru[set_idx] = plru_touch(self.plru[set_idx], plru_touch_way)

        return rsp


# ---------------------------------------------------------------------------
# Shared op-file text format: one op per line, whitespace-separated hex
# fields, consumed by x7_tb_driver.sv via $fscanf("%h %h %h %h %h") and by
# the golden model runner below.
#   <op:1 hex digit> <fp:32 hex digits> <tier:1 hex digit> <addr:16 hex digits> <size:10 hex digits>
# ---------------------------------------------------------------------------

def format_op_line(op: int, fp: int, tier: int, addr: int, size: int) -> str:
    return f"{op:01x} {fp & FP_MASK:032x} {tier & TIER_MASK:01x} {addr & ADDR_MASK:016x} {size & SIZE_MASK:010x}"


def parse_op_line(line: str) -> tuple[int, int, int, int, int]:
    op_s, fp_s, tier_s, addr_s, size_s = line.split()
    return int(op_s, 16), int(fp_s, 16), int(tier_s, 16), int(addr_s, 16), int(size_s, 16)


def iter_op_file(path):
    with open(path, "r", encoding="ascii") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            yield parse_op_line(line)


def run_golden_on_file(path) -> list[Response]:
    model = OptPlacementTableModel()
    out = []
    for op, fp, tier, addr, size in iter_op_file(path):
        out.append(model.step(op, fp, tier, addr, size))
    return out


if __name__ == "__main__":
    import sys

    # Self-test using the exact same scenario as the existing regression
    # (src/opt/tb/tb_opt_placement_table.sv) transliterated
    # into (op, fp, tier, addr, size) tuples, run back-to-back (no bubbles,
    # unlike the real tb which bubbles between ops) purely to sanity-check
    # the golden model's op-by-op semantics against known-good expected
    # fields before it is ever compared to the RTL.
    FP_A = 0x1111_2222_3333_4444_5555_6666_7777_003c
    FP_B = 0xaaaa_bbbb_cccc_dddd_eeee_ffff_0000_113c
    FP_C = 0x0123_4567_89ab_cdef_0123_4567_89ab_cd7d
    FP_MISS = 0xdead_beef_cafe_f00d_0123_4567_89ab_cd3c

    m = OptPlacementTableModel()
    checks = 0

    def expect(cond, msg):
        global checks
        assert cond, msg
        checks += 1

    r = m.step(OP_INSERT, FP_A, 2, 0x1000, 0x080); expect(not r.hit and not r.err, "insert A")
    r = m.step(OP_LOOKUP, FP_A, 0, 0, 0)
    expect(r.hit and r.state == ST_RESIDENT and r.tier == 2 and r.addr == 0x1000 and r.size == 0x080, "lookup A")
    r = m.step(OP_REF_INC, FP_A, 0, 0, 0); expect(r.hit and not r.err, "ref_inc A")
    r = m.step(OP_LOOKUP, FP_A, 0, 0, 0); expect(r.refcnt == 1, "refcnt==1")
    r = m.step(OP_EVICT, FP_A, 0, 0, 0); expect(r.hit and r.err, "evict while referenced errors")
    r = m.step(OP_REF_DEC, FP_A, 0, 0, 0); expect(not r.err, "ref_dec ok")
    r = m.step(OP_REF_DEC, FP_A, 0, 0, 0); expect(r.err, "ref_dec at zero errors")
    r = m.step(OP_EVICT, FP_A, 0, 0, 0); expect(not r.err, "evict ok now")
    r = m.step(OP_LOOKUP, FP_A, 0, 0, 0); expect(not r.hit, "A gone")

    r = m.step(OP_FILL_COMMIT, FP_MISS, 4, 0x4000, 0x200); expect(r.err and not r.hit, "commit w/o start")
    r = m.step(OP_FILL_START, FP_B, 5, 0x2000, 0x100); expect(not r.hit and not r.err, "fill_start B")
    r = m.step(OP_LOOKUP, FP_B, 0, 0, 0); expect(r.hit and r.state == ST_FILLING, "B filling")
    r = m.step(OP_PROMOTE, FP_B, 1, 0x5000, 0); expect(r.err, "promote while filling errors")
    r = m.step(OP_FILL_COMMIT, FP_B, 6, 0x3000, 0x180); expect(not r.err, "commit B")
    r = m.step(OP_LOOKUP, FP_B, 0, 0, 0); expect(r.state == ST_RESIDENT and r.tier == 6, "B resident")
    r = m.step(OP_INSERT, FP_B, 2, 0x9000, 0x040); expect(r.hit and r.err, "duplicate insert errors")
    r = m.step(0xF, FP_B, 0, 0, 0); expect(r.hit and r.err and r.tier == 6, "unsupported op still snapshots")

    m2 = OptPlacementTableModel()
    for i in range(2048):
        fp = (i << 8) | (i % 256)
        rr = m2.step(OP_INSERT, fp, 0, 0, 0)
        assert not rr.err and not rr.alloc_fail, f"fill capacity insert {i} failed unexpectedly"
    # Set 5 is now full (8 RESIDENT, ref=0) but every way is still evictable,
    # so a 9th distinct fp must victimize (PLRU), not alloc_fail.
    rr = m2.step(OP_INSERT, (99999 << 8) | 5, 0, 0, 0)
    assert rr.victim_valid and not rr.alloc_fail, "full-but-evictable set must victimize, not alloc_fail"
    # Now pin every way of set 5 (ref>0) so nothing is evictable -> genuine alloc_fail.
    # (the original fill loop used fp=(i<<8)|(i%256), so set 5's 8 original
    # occupants are the i's with i%256==5, i.e. i in {5,261,...,1797}.)
    set5_fps = [(i << 8) | 5 for i in range(5, 2048, 256)] + [(99999 << 8) | 5]
    # After the victimizing insert above, one of the original 8 was evicted and
    # replaced by (99999<<8)|5; re-derive the live set from LOOKUPs instead of
    # assuming which one PLRU picked.
    live = [fp for fp in set5_fps if m2.step(OP_LOOKUP, fp, 0, 0, 0).hit]
    assert len(live) == 8, f"expected 8 live entries in set 5, got {len(live)}"
    for fp in live:
        rr = m2.step(OP_REF_INC, fp, 0, 0, 0)
        assert not rr.err, "ref_inc on live entry should not error"
    rr = m2.step(OP_INSERT, (123456 << 8) | 5, 0, 0, 0)
    assert rr.alloc_fail and not rr.err, "full set with no evictable way must alloc_fail"

    print(f"PASS: x7_opt_golden_model self-test ({checks} checks + 2048-entry capacity fill)", file=sys.stderr)
