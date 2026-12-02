#!/usr/bin/env python3
"""ST (HPCA'27 #1288): reproduces the X1 drift scenarios with reuse validity decided by the UNIFIED
state epoch (oit/state_epoch.py) ALONE, with no per-source validators (no separate version dicts as in P2/P4):

    key         = H(tool, tool_version, normalized_args, state_epoch)
    state_epoch = H(epoch components of the scopes the call reads)

It checks that unifying on this one key gives the same result (is reuse safe on a shared database
with an external writer?). oit/state_epoch.py is imported read-only.

Scenarios and harness are exactly those of run_x1_drift_injection.py (X1, imported read-only): the
same LiveDB instrumentation (TrackedTable, read-set/write-set), the same tau-bench trajectory
loading, the same scheduling (interleave) and external-writer injection (plan_mutation/
external_mutate). X1's Policy decides validity with its own version dicts (pv_true/pv_tw/tv_true/
tv_tw); the policies here (ST-*) decide with state_epoch.StateEpochs alone: on_read mixes the state
epoch into the cache key of (tool, args) itself (make_key), and every write event calls
StateEpochs.bump(scope). Policy.on_read has no write hook, so instead of wrapping X1's run_spec()
this file has its own st_run_spec(): it calls X1's LiveDB.execute/commit_write/external_mutate/
end_session (all public methods) in the same order and only adds StateEpochs.bump() alongside
(the scheduling and injection RNGs use the same seed strings as X1, so for the same seed the two
functions produce a byte-identical call sequence).

Scopes: record granularity (default) "db:tau-<domain>/<table>/<record_key>": point/prefix accesses
get the record scope, a scan that ran to the end gets the table scope (same split as X1's
rec.points/rec.scans). Table granularity "db:tau-<domain>/<table>": the whole accessed table. GLOBAL
granularity: every read sees only "*" (not in X1; a control showing the cost of the "safe default").
All three derive from one StateEpochs instance (through the ancestors hierarchy one record write
automatically raises the table and GLOBAL subtrees too); not keeping a version dict per policy, as
X1 does, is the point of this unified module.

Clock-source policies (all with no session scope and no epoch-0 special case; sharing is legal
exactly when the epochs are equal):
  ST-none      never bump. The epoch is constant, so this equals arg-only (no invalidation); the
               control for X1 P0.
  ST-internal  bump on every write through TwinHash from any session (the write's record scope); the
               external writer is not seen. Must be equivalent to X1 P2 (source='tw') (regression target).
  ST-full      ST-internal + a bump on every external-writer mutation (change signal). Must be
               equivalent to X1 P4 (source='true') (regression target).
  ST-ttl       ST-none + a TTL virtual clock (the time component of state_epoch.epoch(), period sweep
               in call counts). The mechanism differs from P5 (session epoch + sliding TTL): the
               period is a tumbling window, not sliding from insert time, so equivalence is not
               claimed and it is reported separately.
  P1           the per-agent key; X1 rerun unchanged, reported only as the reference baseline
               (X.TwinHash, unmodified).

Session sets: S0 = all (1,980, file order). 2pt = X1's one_per_task, one per (model, task_id), so 2
sessions per task (2 models). 1pt = one session per task: for each task_id one of the two models'
sessions is picked by a uniform draw seeded with seed (no model is fixed, which avoids a model bias).

Reproduce:
  ${PYTHON:-python} st_tau_replay.py
  ${PYTHON:-python} -m pytest test_st_tau_replay.py -q -p no:cacheprovider
Output: PROCESSED/sec6e_validity/tau_db/ (st_runs.csv, st_summary.csv, st_regression.csv; run.log is stdout redirected)
"""
from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # experiments/
from common.paths import PROCESSED  # noqa: E402

OUT = PROCESSED / "sec6e_validity" / "tau_db"
sys.path.insert(0, str(HERE))

from oit import state_epoch as ST  # noqa: E402  (read-only import; a bug here is not fixed in this module)
import run_x1_drift_injection as X  # noqa: E402  (read-only; reuses its scenarios/harness)

DOMAINS = X.DOMAINS
SEEDS = X.SEEDS
K_LIST = X.K_LIST
LAMBDAS = X.LAMBDAS
TTL_PERIODS = X.TTLS                # same call-count periods as X1 P5 (10, 50, 250), for direct comparison
GRANULARITIES = ("record", "table", "global")
TOOL_VERSION = "1"                  # constant: this replay does not model tool version changes (neither does X1)

# Scope of reads unrelated to the DB (e.g. list_all_airports: points/scans/tables are all empty
# tuples). The "const:" kind is never bumped, so the epoch stays constant for the whole run; this is
# equivalent to X1 Versioned._valid() treating an empty read-set as vacuously valid (falling back to
# GLOBAL when record_scopes is empty would make ST-internal/full invalidate on any write anywhere and
# diverge from X1, so a dedicated sentinel avoids that fallback).
NO_STATE_SCOPE = "const:no-state"


# ----------------------------------------------------------------------------- scopes

def record_scope(domain: str, table: str, key) -> str:
    return f"db:tau-{domain}/{table}/{key}"


def table_scope(domain: str, table: str) -> str:
    return f"db:tau-{domain}/{table}"


def read_scopes(domain: str, rec: "X.ExecRecord", gran: str) -> list:
    """The read-set of rec (ExecRecord) as a scope list per granularity. Same split as X1 Versioned._valid():
    record granularity gives point/prefix accesses (rec.points) the record scope and a scan that ran
    to the end (rec.scans) the table scope; table granularity gives every accessed table (rec.tables);
    global granularity is always GLOBAL alone."""
    if gran == "global":
        return [ST.GLOBAL]
    if gran == "table":
        scopes = [table_scope(domain, t) for t in rec.tables]
    else:  # "record" (default)
        scopes = [record_scope(domain, t, k) for (t, k) in rec.points]
        scopes += [table_scope(domain, t) for t in rec.scans]
    return scopes if scopes else [NO_STATE_SCOPE]


# ----------------------------------------------------------------------------- ST policies

class STEntry:
    __slots__ = ("rec",)

    def __init__(self, rec):
        self.rec = rec


class STPolicy(X.Policy):
    """ST-{none,internal,full,ttl} x {record,table,global}[,T=<period>]. Uses a single key:
    key = make_key(tool, TOOL_VERSION, normalized args, state_epoch), with no session scope and no
    epoch-0 special case: when the epoch differs, the cache slot of the (tool, args) pair is simply a
    different key and misses naturally, so X1 Versioned's "compare with the stored version, then
    delete" logic is not needed (the point of the unified key structure)."""

    def __init__(self, clock_source: str, gran: str, clocks: ST.StateEpochs, domain: str,
                 ttl_s: float | None = None):
        param = gran if ttl_s is None else f"{gran},T={int(ttl_s)}"
        super().__init__(param)
        self.family = f"ST-{clock_source}"
        self.clock_source, self.gran, self.clocks, self.domain, self.ttl_s = (
            clock_source, gran, clocks, domain, ttl_s)
        self.cache: dict = {}

    def on_read(self, ctx: "X.ReadCtx") -> None:
        scopes = read_scopes(self.domain, ctx.rec, self.gran)
        token = self.clocks.epoch(scopes, now=ctx.t, ttl_s=self.ttl_s)
        self.c["token_computations"] += 1
        key = ST.make_key(ctx.tool, TOOL_VERSION, ctx.input_key, token)
        ent = self.cache.get(key)
        if ent is not None:
            self._serve(ctx, ent.rec, self._candidate(ctx, ent.rec))
            return
        if ctx.ok:
            self.cache[key] = STEntry(ctx.rec)


def build_st_policies(domain: str, internal_clocks: ST.StateEpochs, full_clocks: ST.StateEpochs,
                       none_clocks: ST.StateEpochs) -> list:
    pols = []
    for gran in GRANULARITIES:
        pols.append(STPolicy("none", gran, none_clocks, domain))
    for gran in GRANULARITIES:
        pols.append(STPolicy("internal", gran, internal_clocks, domain))
    for gran in GRANULARITIES:
        pols.append(STPolicy("full", gran, full_clocks, domain))
    for gran in GRANULARITIES:
        for T in TTL_PERIODS:
            pols.append(STPolicy("ttl", gran, none_clocks, domain, ttl_s=float(T)))
    return pols


def reference_policies() -> list:
    """The reference baseline built from X1's own classes (unmodified): P1 + P2/P4 record and table
    (regression targets)."""
    return [X.TwinHash("P1"),
            X.Versioned("P2", "tw", "record"), X.Versioned("P2", "tw", "table"),
            X.Versioned("P4", "true", "record"), X.Versioned("P4", "true", "table")]


# ----------------------------------------------------------------------------- session sets

def one_true_per_task(domain: str, seed: int) -> list:
    """The one-session-per-task set. X1's one_per_task keeps one per (model, task_id), i.e. 2 sessions
    per task_id (one per model); here one of the two is picked per task_id by a uniform draw seeded
    with seed (no model is fixed)."""
    full = X.one_per_task(X.load_sessions(domain))
    by_task: dict = defaultdict(list)
    for s in full:
        by_task[s.task_id].append(s)
    rng = random.Random(f"st:{seed}:one_true_per_task:{domain}")
    return [rng.choice(by_task[tid]) for tid in sorted(by_task, key=str)]


# ----------------------------------------------------------------------------- ST harness
# Same scheduling and injection as X1 run_spec() (same seed strings, so the same call sequence), but
# every write event also calls StateEpochs.bump(). Uses only LiveDB's public methods (execute/
# commit_write/external_mutate/end_session/make_record) and does not modify X1 at all.

def st_run_spec(spec: "X.RunSpec", sessions: list, policies: list,
                 internal_clocks: ST.StateEpochs, full_clocks: ST.StateEpochs) -> dict:
    db = X.LiveDB(spec.domain, reset_sessions=spec.reset)
    order = list(sessions)
    if spec.shuffle:
        random.Random(f"x1:{spec.seed}:order").shuffle(order)
    sched = X.interleave(order, spec.K, random.Random(f"x1:{spec.seed}:mix:{spec.K}"))
    rng_when = random.Random(f"x1:{spec.seed}:drift_when")
    rng_what = random.Random(f"x1:{spec.seed}:drift_what:{spec.drift}")
    ws: dict = defaultdict(dict)             # sid -> working set (for S3 injection, same update rule as X1)
    hot: dict = defaultdict(set)             # sid -> dates seen (targeted flights)
    sc: Counter = Counter()
    muts = defaultdict(lambda: SimpleNamespace(stale_by=set()))   # read by X.Policy._serve (statistic unused)
    mid_box = [0]

    def bump_both(table: str, key) -> None:
        s = record_scope(spec.domain, table, key)
        internal_clocks.bump(s)
        full_clocks.bump(s)

    def inject(sid: str, t: int) -> None:
        """Same logic as X1 run_spec.inject() (same rng_what consumption order) + only ST-full bumps on
        the external change signal."""
        w = ws.get(sid)
        if not w:
            sc["drift_skip_empty_ws"] += 1
            return
        keys = list(w)
        for _ in range(20):
            pk = keys[rng_what.randrange(len(keys))]
            if spec.drift == "untargeted":
                tk = list(db.raw[pk[0]])
                pk = (pk[0], tk[rng_what.randrange(len(tk))])
            rec = db.raw[pk[0]].get(pk[1])
            if rec is None:
                continue
            params = X.plan_mutation(rng_what, spec.domain, pk[0], rec,
                                     hot[sid] if spec.drift == "targeted" else set())
            if params is None:
                continue
            mid_box[0] += 1
            res = db.external_mutate(pk, params, mid_box[0])
            if res is None:
                continue
            sc["drift_injected"] += 1
            full_clocks.bump(record_scope(spec.domain, pk[0], pk[1]))
            return
        sc["drift_noop"] += 1

    for t, (sess, j, last) in enumerate(sched):
        call = sess.calls[j]
        sid = sess.sid
        if spec.lam > 0.0:
            sc["drift_draws"] += 1
            if rng_when.random() < spec.lam:
                inject(sid, t)
        out, acc = db.execute(call.tool, copy.deepcopy(call.kwargs), write_mode=not call.is_read)
        fp = X.output_fp(out)
        sc["bytes_total"] += len(out.encode("utf-8"))
        if acc.changed:
            db.commit_write(acc.changed, ("S", sid))
            for pk in acc.changed:
                bump_both(pk[0], pk[1])
        if call.is_read:
            ok = not X.is_error(out)
            nb = len(out.encode("utf-8"))
            rec = db.make_record(t, sid, sess.group, fp, nb, acc)
            ctx = X.ReadCtx(t, sid, sess.group, call.tool, call.input_key, fp, ok, nb, rec, 0, db, muts)
            for p in policies:
                p.on_read(ctx)
            sc["read_calls"] += 1
            if spec.lam > 0.0:                 # working set/hot-date update, same rule as X1
                w = ws[sid]
                for pk in acc.direct:
                    if pk[1] in db.raw[pk[0]]:
                        w[pk] = None
                for tname in rec.scans:
                    for k in db.raw[tname]:
                        if isinstance(k, str) and k in out:
                            w[(tname, k)] = None
                for pk in acc.prefix:
                    if isinstance(pk[1], str) and pk[1] in out:
                        w[pk] = None
                if spec.domain == "airline":
                    hot[sid].update(X.DATE_RE.findall(call.input_key))
                    hot[sid].update(X.DATE_RE.findall(out))
        else:
            sc["write_calls"] += 1
        if last:
            dirty_pks = list(db.dirty) if spec.reset else []   # captured before end_session clears it
            db.end_session(sid)
            for pk in dirty_pks:
                bump_both(pk[0], pk[1])
            ws.pop(sid, None)
            hot.pop(sid, None)
    for p in policies:
        p.finish()
    reads = sc["read_calls"]
    meta = {"domain": spec.domain, "scenario": spec.scenario, "K": spec.K, "lam": spec.lam,
            "drift": spec.drift, "reset": int(spec.reset), "seed": spec.seed}
    policy_rows = []
    for p in policies:
        row = dict(meta, **X.policy_row(p, reads, sc["bytes_total"]))
        row["bumps"] = p.clocks.bumps
        row["token_computations"] = p.c["token_computations"]
        policy_rows.append(row)
    return {"policy_rows": policy_rows, "drift_injected": sc["drift_injected"], "reads": reads}


def reference_run(spec: "X.RunSpec", sessions: list) -> dict:
    """Calls X1's run_spec() unmodified: the P1/P2/P4 reference baseline (same seed, same call sequence)."""
    res = X.run_spec(spec, sessions, policies=reference_policies())
    meta = {"session_set": None}  # the caller overwrites this
    rows = {}
    for r in res["policy_rows"]:
        row = dict(r)
        row["bumps"], row["token_computations"] = "", ""   # reference policies use no clock; only matches the schema
        rows[r["label"]] = row
    return rows


# ----------------------------------------------------------------------------- regression comparison

REGRESSION_PAIRS = (
    ("ST-internal[record]", "P2[record]"),
    ("ST-full[record]", "P4[record]"),
    ("ST-internal[table]", "P2[table]"),
    ("ST-full[table]", "P4[table]"),
)


def check_regression(spec: "X.RunSpec", pool_name: str, ref: dict, st: dict) -> list:
    """ST-internal[record] vs P2[record], ST-full[record] vs P4[record] (required) + table granularity
    (for reference): compares reads/served (hit)/stale counts. Scheduling and injection are determined
    by the same seed (st_run_spec and X.run_spec both use 'x1:{seed}:...' seed strings), so both see
    exactly the same call sequence.

    With reset_sessions=False (S1/S2/S3p) they must be exactly equal (exact=True expected). With
    reset_sessions=True (S0/S3), X1's P2/P4 restore pv_tw/pv_true at session end to the value seen
    before the reset (mostly 0). That is non-monotonic behaviour a monotonically increasing StateEpochs
    cannot reproduce: a cache entry stored with that value can become valid again across "the session
    writes, then the session-end reset" (fair sharing from X1's view, since the content really was
    restored). A StateEpochs bump never returns to an earlier value, so it does not accept such an
    accidental re-match; as a result ST serves only a **subset** of P2/P4's hits as hits (if ST hits on
    the same call sequence, neither clock had any event in that interval, so the reference hits too;
    the reference can hit where ST misses, never the reverse). Reset scenarios are therefore judged as
    conservative (served_st<=served_ref AND stale_st<=stale_ref) rather than exact; ST producing more
    stale serves than the reference does not happen, in theory or in measurement."""
    rows = []
    meta = {"domain": spec.domain, "scenario": spec.scenario, "K": spec.K, "lam": spec.lam,
            "drift": spec.drift, "seed": spec.seed, "session_set": pool_name, "reset": int(spec.reset)}
    for st_label, ref_label in REGRESSION_PAIRS:
        s, r = st.get(st_label), ref.get(ref_label)
        if s is None or r is None:
            continue
        sd, sv, rd, rv = int(s["reads"]), int(s["served"]), int(r["reads"]), int(r["served"])
        ss, rs = int(s["stale"]), int(r["stale"])
        exact = sd == rd and sv == rv and ss == rs
        conservative = sd == rd and sv <= rv and ss <= rs   # the relation expected in reset scenarios
        rows.append(dict(meta, st_label=st_label, ref_label=ref_label,
                          reads_st=sd, reads_ref=rd, served_st=sv, served_ref=rv,
                          stale_st=ss, stale_ref=rs, exact=exact, conservative=conservative,
                          match=exact if not spec.reset else conservative))
    return rows


# ----------------------------------------------------------------------------- run plan

def plan_specs(seeds: Iterable[int]) -> list:
    """List of (spec, session_set). session_set: all = S0 (all 1,980); 2pt = X1's sub (2 sessions per
    task, shared by S1/S2/S3/S3p); 1pt = 1 session per task (S1 only, to compare the two session sets)."""
    specs = []
    for dom in DOMAINS:
        specs.append((X.RunSpec(dom, "S0", 0, reset=True, shuffle=False), "all"))
        for seed in seeds:
            specs.append((X.RunSpec(dom, "S1", seed), "2pt"))
            specs.append((X.RunSpec(dom, "S1", seed), "1pt"))
            specs += [(X.RunSpec(dom, "S2", seed, K=k), "2pt") for k in K_LIST]
            for scen, reset in (("S3", True), ("S3p", False)):
                for lam in LAMBDAS:
                    for drift in (("none",) if lam == 0.0 else ("targeted", "untargeted")):
                        specs.append((X.RunSpec(dom, scen, seed, lam=lam, drift=drift, reset=reset), "2pt"))
    return specs


def get_pool(dom: str, name: str, seed: int, pools: dict, max_sessions: int) -> list:
    if name == "1pt":
        s = one_true_per_task(dom, seed)
        return s[:max_sessions] if max_sessions else s
    return pools[(dom, name)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--scenarios", default="S0,S1,S2,S3,S3p")
    ap.add_argument("--max-sessions", type=int, default=0, help="for smoke tests: keep only the first N sessions of the set")
    args = ap.parse_args()
    scenarios = set(args.scenarios.split(","))
    seeds = range(args.seeds)

    pools = {}
    for dom in DOMAINS:
        full = list(X.load_sessions(dom))
        twopt = X.one_per_task(full)
        if args.max_sessions:
            full, twopt = full[: args.max_sessions], twopt[: args.max_sessions]
        pools[(dom, "all")], pools[(dom, "2pt")] = full, twopt
        print(f"[load] {dom}: all={len(full)} sessions 2pt={len(twopt)} sessions", flush=True)

    specs = [(spec, pool) for spec, pool in plan_specs(seeds) if spec.scenario in scenarios]
    all_rows: list = []
    mismatches: list = []
    t0 = time.perf_counter()
    for i, (spec, pool_name) in enumerate(specs, 1):
        sessions = get_pool(spec.domain, pool_name, spec.seed, pools, args.max_sessions)
        ref = reference_run(spec, sessions)
        internal_clocks, full_clocks, none_clocks = ST.StateEpochs(), ST.StateEpochs(), ST.StateEpochs()
        st_pols = build_st_policies(spec.domain, internal_clocks, full_clocks, none_clocks)
        st_res = st_run_spec(spec, sessions, st_pols, internal_clocks, full_clocks)
        st_by_label = {}
        for row in st_res["policy_rows"]:
            row["session_set"] = pool_name
            all_rows.append(row)
            st_by_label[row["label"]] = row
        for label, row in ref.items():
            row = dict(row)
            row["session_set"] = pool_name
            all_rows.append(row)
        mismatches += check_regression(spec, pool_name, ref, st_by_label)
        if i % 20 == 0 or i == len(specs):
            p1 = ref.get("P1", {})
            print(f"[{i}/{len(specs)} {time.perf_counter() - t0:6.1f}s] {spec.domain:7s} {spec.scenario:4s}/{pool_name:4s} "
                  f"seed={spec.seed} K={spec.K} lam={spec.lam} {spec.drift:10s} reads={p1.get('reads','?')}", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    X.write_csv(out / "st_runs.csv", all_rows)
    X.write_csv(out / "st_summary.csv",
                X.aggregate(all_rows, keys=X.GROUP_KEYS + ("session_set",),
                            metrics=X.AGG_METRICS + ("bumps", "token_computations")))
    X.write_csv(out / "st_regression.csv", mismatches)
    noreset = [m for m in mismatches if not m["reset"]]
    reset = [m for m in mismatches if m["reset"]]
    n_bad_noreset = sum(1 for m in noreset if not m["exact"])
    n_bad_reset = sum(1 for m in reset if not m["conservative"])
    print(f"regression: {len(mismatches)} checks (record+table x internal/full)")
    print(f"  reset=False (S1/S2/S3p): {len(noreset)} checks, {n_bad_noreset} NOT exact-equal (want 0)")
    print(f"  reset=True  (S0/S3):     {len(reset)} checks, {n_bad_reset} NOT conservative-subset (want 0); "
          f"{sum(1 for m in reset if not m['exact'])} not exact-equal (expected >0 — see docstring: "
          "non-monotonic reset-to-sentinel sharing that StateEpochs cannot reproduce)")
    print(f"saved -> {out}  ({time.perf_counter() - t0:.1f}s)")
    if n_bad_noreset or n_bad_reset:
        sys.exit(1)


if __name__ == "__main__":
    main()
