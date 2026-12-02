#!/usr/bin/env python3
"""x7: random stress op stream for the OPT RTL-vs-golden-model equivalence
check (step 2 of the task). Not derived from any trace -- pure synthetic
coverage of every opcode, set conflicts, full sets, every error path, and
back-to-back same-row/same-set collisions.

Design: the generator drives the SAME OptPlacementTableModel used as the
golden-model oracle (x7_opt_golden_model.py) while it writes the stream, so
op targets are chosen by introspecting the model's actual current state
(which sets are full, which fps are RESIDENT/FILLING, whose refcount is
nonzero, ...) instead of a separately-maintained approximate shadow that
could drift from ground truth. This also means the golden-model response for
every generated op is produced for free, in lockstep, with no risk of the
op file and the expected-response file ever disagreeing about what the
model *meant* to test.

Two output files per run (paired line-for-line):
  <out>.ops    -- x7_opt_golden_model.format_op_line() text, fed to the RTL
  <out>.expected -- golden-model Response fields, one CSV row per op

~32 "hot" set indices receive half of all randomly-targeted traffic so that
8-way-full sets, PLRU victim selection, and alloc_fail are reached often
(not just in the dedicated scenarios below) with an otherwise uniform
256-set spread for the other half.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import ROOT  # noqa: E402,F401  (imported for side effect: puts src/ on sys.path)
from opt.model.x7_opt_golden_model import (  # noqa: E402
    OP_LOOKUP, OP_FILL_START, OP_FILL_COMMIT, OP_INSERT, OP_PROMOTE, OP_DEMOTE,
    OP_EVICT, OP_REF_INC, OP_REF_DEC, OP_VER_BUMP, OP_NAMES,
    ST_INVALID, ST_FILLING, ST_RESIDENT,
    FP_MASK, ADDR_MASK, SIZE_MASK, REF_MASK, VER_MASK,
    OptPlacementTableModel, RSP_FIELDS, format_op_line,
)

SEED = 0x7A57  # fixed for reproducibility
MAIN_RANDOM_OPS = 100_000
HOT_SET_COUNT = 32


class StreamWriter:
    def __init__(self, ops_path: Path, expected_path: Path):
        self.ops_fh = open(ops_path, "w", encoding="ascii")
        self.exp_fh = open(expected_path, "w", newline="", encoding="ascii")
        self.exp_w = csv.writer(self.exp_fh)
        self.exp_w.writerow(RSP_FIELDS)
        self.n = 0
        self.op_hist = {name: 0 for name in OP_NAMES.values()}
        self.op_hist["INVALID_OPCODE"] = 0
        self.err_count = 0
        self.hit_count = 0
        self.alloc_fail_count = 0
        self.victim_count = 0

    def emit(self, model: OptPlacementTableModel, op: int, fp: int, tier: int, addr: int, size: int):
        r = model.step(op, fp, tier, addr, size)
        self.ops_fh.write(format_op_line(op, fp, tier, addr, size) + "\n")
        self.exp_w.writerow([int(getattr(r, f)) for f in RSP_FIELDS])
        self.n += 1
        self.op_hist[OP_NAMES.get(op, "INVALID_OPCODE")] += 1
        self.err_count += int(r.err)
        self.hit_count += int(r.hit)
        self.alloc_fail_count += int(r.alloc_fail)
        self.victim_count += int(r.victim_valid)
        return r

    def close(self):
        self.ops_fh.close()
        self.exp_fh.close()


def rand_fp(rng: random.Random, set_idx: int) -> int:
    return (rng.getrandbits(120) << 8) | set_idx


def pick_set(rng: random.Random, hot_sets: list[int]) -> int:
    return rng.choice(hot_sets) if rng.random() < 0.5 else rng.randrange(256)


def existing_fp(model: OptPlacementTableModel, set_idx: int, state: int | None = None,
                 ref_nonzero: bool | None = None):
    out = []
    for e in model.sets[set_idx]:
        if e.state == ST_INVALID:
            continue
        if state is not None and e.state != state:
            continue
        if ref_nonzero is True and e.ref == 0:
            continue
        if ref_nonzero is False and e.ref != 0:
            continue
        out.append(e.fp)
    return out


def collision_pair(w: StreamWriter, model: OptPlacementTableModel, rng: random.Random,
                    set_idx: int, prev_fp: int):
    """Immediately follow the op just emitted with a second op on the same
    set (same cycle-adjacency in the eventual back-to-back RTL drive): 50%
    same-row (identical fp, exercising RF2 write/read forwarding), 50%
    same-set-different-row (a different fp hashing to the same set -- the
    legal dual-port case the existing regression calls out)."""
    if rng.random() < 0.5:
        fp2 = prev_fp
    else:
        fp2 = rand_fp(rng, set_idx)
    op2 = rng.choice([OP_LOOKUP, OP_REF_INC, OP_REF_DEC, OP_EVICT, OP_VER_BUMP,
                       OP_INSERT, OP_FILL_START, OP_PROMOTE, OP_DEMOTE])
    w.emit(model, op2, fp2, rng.randrange(8), rng.getrandbits(48), rng.getrandbits(20))


def random_op(w: StreamWriter, model: OptPlacementTableModel, rng: random.Random, hot_sets: list[int]) -> int:
    """Choose and emit one op based on the model's current state. Returns the
    set index touched, so the caller can optionally chain a collision_pair."""
    set_idx = pick_set(rng, hot_sets)
    resident = existing_fp(model, set_idx, state=ST_RESIDENT)
    filling = existing_fp(model, set_idx, state=ST_FILLING)
    any_existing = resident + filling

    roll = rng.random()
    tier, addr, size = rng.randrange(8), rng.getrandbits(48), rng.getrandbits(20)

    if roll < 0.22:
        # allocate: INSERT/FILL_START, usually a fresh fp (miss path -> real
        # allocation, possibly forcing PLRU eviction if the set is full), but
        # sometimes deliberately re-target an existing fp for the hit/err path.
        op = OP_INSERT if rng.random() < 0.6 else OP_FILL_START
        fp = rng.choice(any_existing) if any_existing and rng.random() < 0.15 else rand_fp(rng, set_idx)
    elif roll < 0.30 and filling:
        # FILL_COMMIT: usually the correct FILLING target, sometimes a
        # RESIDENT one (wrong-state error) or a fresh miss (no-hit error).
        if rng.random() < 0.75:
            fp = rng.choice(filling)
        elif resident and rng.random() < 0.5:
            fp = rng.choice(resident)
        else:
            fp = rand_fp(rng, set_idx)
        op = OP_FILL_COMMIT
    elif roll < 0.30:
        op = OP_FILL_COMMIT
        fp = rng.choice(resident) if resident and rng.random() < 0.5 else rand_fp(rng, set_idx)
    elif roll < 0.45:
        op = OP_LOOKUP
        fp = rng.choice(any_existing) if any_existing and rng.random() < 0.7 else rand_fp(rng, set_idx)
    elif roll < 0.55 and resident:
        op = rng.choice([OP_PROMOTE, OP_DEMOTE])
        fp = rng.choice(resident) if rng.random() < 0.85 else rand_fp(rng, set_idx)
    elif roll < 0.68:
        op = OP_EVICT
        # ~35% of the time deliberately target a referenced entry (error path).
        refd = existing_fp(model, set_idx, ref_nonzero=True)
        free_ = existing_fp(model, set_idx, ref_nonzero=False)
        if refd and rng.random() < 0.35:
            fp = rng.choice(refd)
        elif free_:
            fp = rng.choice(free_)
        elif any_existing:
            fp = rng.choice(any_existing)
        else:
            fp = rand_fp(rng, set_idx)
    elif roll < 0.85:
        op = rng.choice([OP_REF_INC, OP_REF_DEC])
        fp = rng.choice(any_existing) if any_existing and rng.random() < 0.85 else rand_fp(rng, set_idx)
    elif roll < 0.95:
        op = OP_VER_BUMP
        fp = rng.choice(any_existing) if any_existing and rng.random() < 0.85 else rand_fp(rng, set_idx)
    else:
        op = rng.randrange(0xA, 0x10)  # unsupported opcode -> always err
        fp = rng.choice(any_existing) if any_existing and rng.random() < 0.5 else rand_fp(rng, set_idx)

    w.emit(model, op, fp, tier, addr, size)
    return set_idx, fp


def scenario_alloc_fail_no_evictable(w: StreamWriter, model: OptPlacementTableModel, rng: random.Random):
    """Fill one set to 8/8 RESIDENT, pin every way with REF_INC (ref>0 => not
    evictable), then attempt a 9th allocation: free_any=False AND
    victim_any=False => rsp_alloc_fail=1, no write, no victim reported. Then
    release the refs so this set can still participate in normal traffic."""
    set_idx = 7  # arbitrary fixed set, disjoint from the hot-set list below
    fps = [rand_fp(rng, set_idx) for _ in range(8)]
    for fp in fps:
        r = w.emit(model, OP_INSERT, fp, rng.randrange(8), rng.getrandbits(48), rng.getrandbits(20))
        assert not r.err and not r.alloc_fail
    for fp in fps:
        r = w.emit(model, OP_REF_INC, fp, 0, 0, 0)
        assert not r.err
    r = w.emit(model, OP_INSERT, rand_fp(rng, set_idx), 1, 0x1234, 0x10)
    assert r.alloc_fail and not r.err and not r.victim_valid
    for fp in fps:
        r = w.emit(model, OP_REF_DEC, fp, 0, 0, 0)
        assert not r.err


def scenario_ref_overflow(w: StreamWriter, model: OptPlacementTableModel, rng: random.Random):
    """Exhaustively drive one entry's refcount from 0 to REF_MASK (0xFFFF)
    and confirm the RTL's overflow guard (ref=='1 -> err, no increment) on
    the next REF_INC; then drain back to 0 (also exhaustive) to confirm the
    entry becomes evictable again."""
    set_idx = 11
    fp = rand_fp(rng, set_idx)
    r = w.emit(model, OP_INSERT, fp, 3, 0xABCD, 0x100)
    assert not r.err
    for _ in range(REF_MASK):
        r = w.emit(model, OP_REF_INC, fp, 0, 0, 0)
        assert not r.err
    r = w.emit(model, OP_REF_INC, fp, 0, 0, 0)
    assert r.err and r.refcnt == REF_MASK, "ref_inc at max must error without wrapping"
    for _ in range(REF_MASK):
        r = w.emit(model, OP_REF_DEC, fp, 0, 0, 0)
        assert not r.err
    r = w.emit(model, OP_REF_DEC, fp, 0, 0, 0)
    assert r.err and r.refcnt == 0, "ref_dec at zero must error without wrapping"
    r = w.emit(model, OP_EVICT, fp, 0, 0, 0)
    assert not r.err


def scenario_version_wrap(w: StreamWriter, model: OptPlacementTableModel, rng: random.Random):
    """VER_BUMP has no overflow guard in the RTL -- confirm it silently wraps
    0xFF -> 0x00 (unlike REF_INC/DEC, which do guard)."""
    set_idx = 19
    fp = rand_fp(rng, set_idx)
    r = w.emit(model, OP_FILL_START, fp, 2, 0x10, 0x20)
    assert not r.err
    r = w.emit(model, OP_FILL_COMMIT, fp, 2, 0x10, 0x20)
    assert not r.err
    for i in range(VER_MASK):
        r = w.emit(model, OP_VER_BUMP, fp, 0, 0, 0)
        assert not r.err
    r = w.emit(model, OP_VER_BUMP, fp, 0, 0, 0)  # 256th bump: 0xFF -> 0x00
    assert not r.err
    r = w.emit(model, OP_LOOKUP, fp, 0, 0, 0)
    assert r.version == 0, f"expected version wraparound to 0, got {r.version}"


def scenario_same_row_forwarding(w: StreamWriter, model: OptPlacementTableModel, rng: random.Random):
    """A short, explicit back-to-back same-row sequence mirroring the
    existing regression's INSERT->LOOKUP / REF_INC->LOOKUP RAW-hazard checks,
    plus a same-set-different-row pair, all issued with zero bubbles."""
    set_idx = 0x3C  # same set as tb_opt_placement_table.sv's FP_A/FP_B/FP_MISS
    fp_a = rand_fp(rng, set_idx)
    fp_b = rand_fp(rng, set_idx)
    w.emit(model, OP_INSERT, fp_a, 2, 0x1000, 0x80)
    w.emit(model, OP_LOOKUP, fp_a, 0, 0, 0)          # same row
    w.emit(model, OP_REF_INC, fp_a, 0, 0, 0)
    w.emit(model, OP_LOOKUP, fp_a, 0, 0, 0)          # same row
    w.emit(model, OP_INSERT, fp_b, 3, 0x2000, 0x40)  # same set, different row
    w.emit(model, OP_LOOKUP, fp_a, 0, 0, 0)          # different row again
    w.emit(model, OP_REF_DEC, fp_a, 0, 0, 0)
    w.emit(model, OP_EVICT, fp_a, 0, 0, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", required=True, type=Path)
    ap.add_argument("--n", type=int, default=MAIN_RANDOM_OPS)
    args = ap.parse_args()

    rng = random.Random(SEED)
    model = OptPlacementTableModel()
    w = StreamWriter(args.out_prefix.with_suffix(".ops"), args.out_prefix.with_suffix(".expected.csv"))

    scenario_alloc_fail_no_evictable(w, model, rng)
    scenario_version_wrap(w, model, rng)
    scenario_same_row_forwarding(w, model, rng)
    scenario_ref_overflow(w, model, rng)  # 2*65536 + a few ops -- run once, it's exhaustive by construction
    n_dedicated = w.n
    print(f"  dedicated deterministic scenarios: {n_dedicated} ops", file=sys.stderr)

    # The dedicated scenarios above are additive, not counted against --n:
    # args.n is exactly how many *diverse random* ops follow, so the
    # ref-overflow probe's bulk REF_INC/REF_DEC repetition can never crowd
    # out op-type/collision coverage.
    hot_sets = [rng.randrange(256) for _ in range(HOT_SET_COUNT)]
    since_collision = 0
    target = n_dedicated + args.n
    while w.n < target:
        set_idx, fp = random_op(w, model, rng, hot_sets)
        since_collision += 1
        if since_collision >= 15:
            collision_pair(w, model, rng, set_idx, fp)
            since_collision = 0

    w.close()

    print(f"x7_random_stress: wrote {w.n} ops -> {args.out_prefix}.ops / .expected.csv", file=sys.stderr)
    print(f"  op histogram: {w.op_hist}", file=sys.stderr)
    print(f"  hits={w.hit_count} errs={w.err_count} alloc_fail={w.alloc_fail_count} victim={w.victim_count}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
