#!/usr/bin/env python3
"""x7 step 2 (trace-derived half): turn real agent traces into OPT op streams
by instrumenting experiments/common/placement_sim.py's TieredStore -- the
exact class that produces the paper's Fig. 14 "identity-only vs
identity+placement under capacity pressure" numbers -- plus the tau-bench /
AgentBench loaders in experiments/common/tool_reuse_replay.py.

Neither file is modified; both are imported read-only. TieredStore is driven
through its own public insert()/find() (never overridden or reimplemented --
"instrumentation" here means snapshotting store.lru before/after each call
and diffing, not re-deriving the eviction policy). The small orchestration
loop below (epoch bookkeeping, task/domain key legality, identity dict) is a
deliberately faithful re-implementation of run_b1_placement_sim.simulate()'s
control flow -- unavoidable since instrumentation hooks have to sit at each
of *its* decision points -- cross-checked against simulate()'s own reads/
identity_hits/evicted_identity_hits counters at the end of derive() (see
--audit) to catch any drift from the original semantics.

Mapping from a software residency decision to OPT ops (op codes/semantics
from x7_opt_golden_model.py, itself transliterated from the RTL header):

  Every read event                  -> OP_LOOKUP first, always (a real OPT
                                        would always be consulted). The
                                        (hit, tier) recorded for this op is
                                        run_b1_placement_sim's OWN answer
                                        (store.find() outcome), captured
                                        *before* any of this event's own
                                        mutations -- this is the "simulator's
                                        residency answer" step 4 compares
                                        the RTL/golden model against.
  True resident hit (store.find()
    succeeds)                       -> (LOOKUP already emitted) + OP_PROMOTE
                                        iff the hit tier wasn't already tier 0
                                        (matches the RTL: a same-tier LOOKUP
                                        hit alone already updates PLRU, no
                                        separate PROMOTE needed).
  Identity known for the first time
    ever (hit_key was None in BOTH
    the task-scope and, at epoch 0,
    the domain-shared key)          -> OP_FILL_START + OP_FILL_COMMIT (models
                                        an external DMA landing genuinely new
                                        bytes -- the RTL's FILLING->RESIDENT
                                        path).
  Identity already known (evicted-
    identity hit, or same key now
    mapping to different content)   -> OP_INSERT (single-phase refill/replace
                                        of previously-known metadata).
  A materialization/promotion that
    forces another object down a
    tier (TieredStore's internal
    LRU cascade)                    -> OP_DEMOTE for that other object.
  A cascade that pushes an object
    past the bottom tier            -> OP_EVICT for that object.
  Cross-task reuse of the same
    resident content (a task other
    than the one that placed it
    hits it for the first time)     -> OP_REF_INC for that task's share;
                                        released (OP_REF_DEC) the next time
                                        that task writes (epoch bump) or at
                                        end of stream.

Tiering for "capacity pressure": DRAM/CXL/NVMe capacities are all finite
(TIER_SHARE below), sized as a common fraction (`--frac`, matching the
0.001..2.0 sweep shared by run_b1_placement_sim/m3/e7's Fig. 13-style
capacity curves) of the workload's unique-content footprint, so genuine
promotion/demotion/bottom-tier-eviction all occur (a single unbounded tier,
as in run_b1_placement_sim's own F3 sweep, would never exercise PROMOTE/
DEMOTE at all).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, TEMP  # noqa: E402
# TieredStore/unique_footprint: the Fig. 14 placement functional model.
from common.placement_sim import TieredStore, unique_footprint  # noqa: E402
from common.tool_reuse_replay import key_digest, load_tau, load_agentbench  # noqa: E402

from opt.model.x7_opt_golden_model import (  # noqa: E402
    OP_LOOKUP, OP_FILL_START, OP_FILL_COMMIT, OP_INSERT, OP_PROMOTE, OP_DEMOTE,
    OP_EVICT, OP_REF_INC, OP_REF_DEC, OP_NAMES,
    OptPlacementTableModel, RSP_FIELDS, format_op_line,
)
TIER_NAMES = ("DRAM", "CXL", "NVMe")
TIER_SHARE = (0.10, 0.30, 1.00)  # fraction of (footprint*frac) capacity, per tier, ascending
FRACS = (0.01, 0.05, 0.25)       # capacity-pressure points, drawn from the b1/m3/e7 9-point sweep


def make_tiers(events, frac: float):
    fp_bytes = unique_footprint(events)
    return [(name, max(1, int(fp_bytes * frac * share))) for name, share in zip(TIER_NAMES, TIER_SHARE)], fp_bytes


def fp_int(fp_hex: str) -> int:
    return int(fp_hex, 16)


def synth_addr(fp: int, tier: int) -> int:
    """Purely synthetic, deterministic data field -- the RTL/golden model
    never branch on addr, they just store-and-echo it."""
    return ((fp >> 8) ^ (tier * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)


class Emitter:
    def __init__(self, ops_path: Path, rsp_path: Path, meta_path: Path):
        self.ops_fh = open(ops_path, "w", encoding="ascii")
        self.rsp_fh = open(rsp_path, "w", newline="", encoding="ascii")
        self.rsp_w = csv.writer(self.rsp_fh)
        self.rsp_w.writerow(RSP_FIELDS)
        self.meta_fh = open(meta_path, "w", newline="", encoding="ascii")
        self.meta_w = csv.writer(self.meta_fh)
        self.meta_w.writerow(["op_index", "fp", "sw_hit", "sw_tier", "golden_hit", "golden_tier", "golden_state"])
        self.n = 0
        self.hist = defaultdict(int)
        self.err_count = 0
        self.victim_count = 0
        self.alloc_fail_count = 0

    def emit(self, model: OptPlacementTableModel, op: int, fp: int, tier: int, addr: int, size: int,
              sw_hit=None, sw_tier=None):
        r = model.step(op, fp, tier, addr, size)
        self.ops_fh.write(format_op_line(op, fp, tier, addr, size) + "\n")
        self.rsp_w.writerow([int(getattr(r, f)) for f in RSP_FIELDS])
        idx = self.n
        self.n += 1
        self.hist[op] += 1
        self.err_count += int(r.err)
        self.victim_count += int(r.victim_valid)
        self.alloc_fail_count += int(r.alloc_fail)
        if op == OP_LOOKUP:
            self.meta_w.writerow([idx, f"{fp:032x}", int(bool(sw_hit)),
                                    sw_tier if sw_tier is not None else -1,
                                    int(r.hit), r.tier if r.hit else -1, r.state])
        return r

    def close(self):
        self.ops_fh.close()
        self.rsp_fh.close()
        self.meta_fh.close()


def derive(events, tiers, emitter: Emitter) -> dict:
    """Faithful re-walk of run_b1_placement_sim.simulate()'s control flow
    (epoch/identity/key-legality), instrumented at each residency decision.
    Returns audit counters comparable to simulate()'s own stats dict."""
    model = OptPlacementTableModel()
    store = TieredStore(tiers)
    identity: dict[str, str] = {}
    epoch: dict[str, int] = defaultdict(int)
    owner_task: dict[str, str] = {}
    sharer_of_fp: dict[str, set] = defaultdict(set)
    sharer_fps_of_task: dict[str, set] = defaultdict(set)

    audit = dict(reads=0, identity_hits=0, resident_hits=0, evicted_identity_hits=0, mismatch_hits=0)

    def levels_snapshot():
        return [set(level.keys()) for level in store.lru]

    def peek_level(fp_hex):
        """Non-mutating content residency check (store.find() would itself
        promote-to-tier-0 as a side effect, which we only want to do once we
        have decided this really is a hit)."""
        return next((L for L, tbl in enumerate(store.lru) if fp_hex in tbl), None)

    def handle_cascades(before, after, exclude_fp_hex):
        if before is None:
            return
        before_all = set().union(*before) if before else set()
        after_all = set().union(*after) if after else set()
        moved = set()
        for lvl_after, keys_after in enumerate(after):
            for k in sorted(keys_after):
                if k == exclude_fp_hex:
                    continue
                lvl_before = next((L for L, s in enumerate(before) if k in s), None)
                if lvl_before is not None and lvl_before != lvl_after:
                    moved.add(k)
                    fp = fp_int(k)
                    op = OP_DEMOTE if lvl_after > lvl_before else OP_PROMOTE
                    emitter.emit(model, op, fp, lvl_after, synth_addr(fp, lvl_after), 0)
        for k in sorted(before_all - after_all):
            if k == exclude_fp_hex or k in moved:
                continue
            fp = fp_int(k)
            emitter.emit(model, OP_EVICT, fp, 0, 0, 0)
            owner_task.pop(k, None)
            for t in sharer_of_fp.pop(k, ()):
                sharer_fps_of_task[t].discard(k)

    def release_task_shares(task_scope):
        # sorted(): iterating a set directly depends on PYTHONHASHSEED
        # (randomized per process), which would make the emitted op order --
        # and hence op_index-to-event correspondence -- non-reproducible
        # across runs whenever a task shares more than one fp at once. Found
        # by diffing two back-to-back runs of this script (see the x7 final
        # report for the reproduction story).
        for k in sorted(sharer_fps_of_task.get(task_scope, ())):
            emitter.emit(model, OP_REF_DEC, fp_int(k), 0, 0, 0)
            sharer_of_fp[k].discard(task_scope)
        sharer_fps_of_task[task_scope].clear()

    for ev in events:
        if ev.is_write:
            epoch[ev.task_scope] += 1
            release_task_shares(ev.task_scope)
            continue
        if not ev.is_read:
            continue
        audit["reads"] += 1
        e = epoch[ev.task_scope]
        keys = [key_digest(("task", ev.task_scope, ev.tool, ev.input_key, e))]
        if e == 0:
            keys.append(key_digest(("domain", ev.share_domain, ev.tool, ev.input_key, 0)))
        hit_key = next((k for k in keys if k in identity), None)

        fp_hex = ev.output_fp
        fp = fp_int(fp_hex)

        # audit counters mirror run_b1_placement_sim.simulate()'s own
        # identity-key-based stats exactly (for direct cross-checking against
        # its reported numbers -- see --audit); they are intentionally kept
        # separate from the op-emission decision below.
        if hit_key is not None:
            if identity[hit_key] != fp_hex:
                audit["mismatch_hits"] += 1
            else:
                audit["identity_hits"] += 1
                if peek_level(fp_hex) is not None:
                    audit["resident_hits"] += 1
                else:
                    audit["evicted_identity_hits"] += 1

        # Op emission is driven by ACTUAL CONTENT residency (peek_level),
        # not by the identity dict: the OPT is a fingerprint-keyed directory,
        # so if this content is already resident -- even reached via a task/
        # tool/input identity that has never been seen before -- it is a real
        # hardware hit, exactly like TieredStore.insert()'s own _remove()-
        # then-reinsert treats "same content, new input" as a move, not a
        # fresh placement (see its docstring). Skipping this check and always
        # trusting the identity-key classification was tried first and
        # produced hundreds of spurious duplicate-FILL/INSERT "errors" per
        # stream -- confirmed (by tracing individual fingerprints through the
        # golden-model response log) to be exactly this scenario, not a
        # golden-model or RTL bug.
        pre_level = peek_level(fp_hex)
        # Matches simulate()'s own unconditional overwrite in its final
        # fallthrough block; harmless (a no-op value-wise) for the normal
        # resident-hit case, which simulate() reaches via an early `continue`
        # instead but ends up with the same identity dict contents either way.
        identity_already_correct = hit_key is not None and identity[hit_key] == fp_hex

        if pre_level is not None:
            before = levels_snapshot()
            level, _nbytes = store.find(fp_hex)
            after = levels_snapshot()
            emitter.emit(model, OP_LOOKUP, fp, 0, 0, 0, sw_hit=True, sw_tier=level)
            if level != 0:
                emitter.emit(model, OP_PROMOTE, fp, 0, synth_addr(fp, 0), 0)
            handle_cascades(before, after, exclude_fp_hex=fp_hex)
            if ev.task_scope != owner_task.get(fp_hex) and ev.task_scope not in sharer_of_fp[fp_hex]:
                emitter.emit(model, OP_REF_INC, fp, 0, 0, 0)
                sharer_of_fp[fp_hex].add(ev.task_scope)
                sharer_fps_of_task[ev.task_scope].add(fp_hex)
            if ev.success and not identity_already_correct:
                for key in keys:
                    identity[key] = fp_hex
            continue

        emitter.emit(model, OP_LOOKUP, fp, 0, 0, 0, sw_hit=False, sw_tier=None)

        if not ev.success:
            continue

        first_ever = hit_key is None
        before = levels_snapshot()
        store.insert(fp_hex, ev.output_bytes)
        after = levels_snapshot()
        if first_ever:
            emitter.emit(model, OP_FILL_START, fp, 0, synth_addr(fp, 0), ev.output_bytes)
            emitter.emit(model, OP_FILL_COMMIT, fp, 0, synth_addr(fp, 0), ev.output_bytes)
        else:
            emitter.emit(model, OP_INSERT, fp, 0, synth_addr(fp, 0), ev.output_bytes)
        handle_cascades(before, after, exclude_fp_hex=fp_hex)
        owner_task[fp_hex] = ev.task_scope
        for key in keys:
            identity[key] = fp_hex

    for t in list(sharer_fps_of_task.keys()):
        release_task_shares(t)

    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=TEMP / "x7_rtl_streams")
    ap.add_argument("--summary-csv", type=Path,
                     default=PROCESSED / "sec4_opt_rtl_check" / "trace_streams_summary.csv")
    ap.add_argument("--audit", action="store_true",
                     help="also cross-check derive()'s reads/identity_hits/resident_hits/"
                          "evicted_identity_hits/mismatch_hits against run_b1_placement_sim."
                          "simulate() called directly on the same (events, tiers) -- confirms "
                          "the instrumentation didn't drift from the original semantics.")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    workloads = {"tau": load_tau(), "agentbench_lats_14b": load_agentbench()}
    summary_rows = []

    for wname, events in workloads.items():
        for frac in FRACS:
            tiers, footprint = make_tiers(events, frac)
            tag = f"trace_{wname}_frac{str(frac).replace('.', '')}"
            emitter = Emitter(
                args.out_dir / f"{tag}.ops",
                args.out_dir / f"{tag}.golden_rsp.csv",
                args.out_dir / f"{tag}.lookup_meta.csv",
            )
            audit = derive(events, tiers, emitter)
            emitter.close()

            if args.audit:
                from run_b1_placement_sim import simulate as _orig_simulate
                ref = _orig_simulate(events, tiers)
                keys = ("reads", "identity_hits", "resident_hits", "evicted_identity_hits", "mismatch_hits")
                ok = all(ref[k] == audit[k] for k in keys)
                print(f"  --audit {tag}: {'MATCH' if ok else 'MISMATCH'} vs simulate() "
                      f"{ {k: ref[k] for k in keys} }", file=sys.stderr)
                assert ok, f"derive() drifted from simulate() semantics for {tag}"

            row = {
                "workload": wname, "frac": frac, "footprint_bytes": footprint,
                "tier_caps": "/".join(str(c) for _, c in tiers),
                "total_ops": emitter.n, "reads": audit["reads"],
                "identity_hits": audit["identity_hits"], "resident_hits": audit["resident_hits"],
                "evicted_identity_hits": audit["evicted_identity_hits"], "mismatch_hits": audit["mismatch_hits"],
                "golden_err_count": emitter.err_count,
                "victim_valid_count": emitter.victim_count,
                "alloc_fail_count": emitter.alloc_fail_count,
            }
            for op_code, op_name in OP_NAMES.items():
                row[f"n_{op_name}"] = emitter.hist.get(op_code, 0)
            summary_rows.append(row)
            print(f"{tag}: {emitter.n} ops, reads={audit['reads']}, "
                  f"resident_hits={audit['resident_hits']}, evicted_identity_hits={audit['evicted_identity_hits']}, "
                  f"golden_err={emitter.err_count}", file=sys.stderr)

    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_csv, "w", newline="", encoding="ascii") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"wrote summary -> {args.summary_csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
