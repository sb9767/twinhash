#!/usr/bin/env python3
"""ST-env (HPCA'27 #1288): checks whether the environment identity in oit/state_epoch.py
(StateEpochs(snapshot=, instance=)) reduces the over-conservatism ST (st_tau_replay.py) showed in the
S0/S3 scenarios (a new DB per session). oit/state_epoch.py, st_tau_replay.py and
run_x1_drift_injection.py are imported read-only, and scenarios and harness are reused from them.

Background: st_tau_replay.py used a single StateEpochs (no snapshot) across a whole scenario. In the
persistent scenarios (S1/S2/S3p, the DB is never reset) this gave exactly X1 P2/P4's result, but in
the reset scenarios (S0: a new DB per session; S3: reset + external writer) it invalidated far more
often than X1, because a monotonic clock can never return to an earlier value even when the records
a session wrote are restored at its end (S0 record hit 59.2% vs. the per-agent rule P1 79.4% and X1
P2/P4 86.7%; see REGRESSION_PAIRS/check_regression in st_tau_replay.py).

Meaning of StateEpochs(snapshot=, instance=) (state_epoch.py docstring/_self_test): a read scope no
write has touched in this instance gets a snapshot-level component ("snap", snapshot, scope), so
instances made from the same snapshot share untouched state. Once touched, the scope's component
becomes instance-local ("inst", snapshot, instance, epochs) and never mixes with another instance. A
reset is a new instance (new StateEpochs, same snapshot, new instance id).

How this file models the environment per scenario:

  Persistent scenarios (S1 both session sets, S2 K=2/4/8, S3p): session end never resets the DB, so
    one shared instance ("live") is enough: two StateEpochs(snapshot="tau-<domain>@initial",
    instance="live"), one internal and one that also sees external changes, are passed to
    st_tau_replay.st_run_spec() as is (that function is not modified). With one never-reset instance
    (a scope changes from untouched to touched exactly once and never returns), the snap/inst
    notation does not change the epoch's **equivalence classes** at all (proof:
    test_persistent_*_matches_plain_clocks_exactly in this file's tests; check_persistent_equality
    below also compares with the st_runs.csv st_tau_replay.py already produced). So persistent
    scenarios must exactly match the earlier st_tau run, and they do.

  Reset scenarios (S0, S3 targeted/untargeted lambda sweep): snapshot = the domain's initial DB
    ("tau-<domain>@initial"). Each session uses two layers of instances:

      self_clocks[sid]  a StateEpochs(snapshot=.., instance=sid) used by that session only. Bumped
                        only by that session's writes through TwinHash. When the session ends (reset)
                        it is simply no longer referenced; that is what "discarding the instance"
                        means. The next session always gets a **new** instance, so it inherits
                        nothing the previous session wrote. This is equivalent to X1 P2 (pv_tw)
                        returning to 0 globally at each session end: in reset scenarios sessions run
                        one at a time (S0/S3 both K=1), so "this session resets its own dirty state
                        as it ends" is exactly "no write trace before the next session starts".
      world_clocks      one for the whole scenario run, bumped only on external-writer mutations
                        (external_mutate); it stays forever regardless of session resets. Equivalent
                        to X1's world_pv: a session's own writes are not kept, but external mutations
                        accumulate across session boundaries. It implements, as one shared ledger,
                        the practical effect of "the external writer mutates the active session's
                        instance": the active session sees it at once on a re-read and no later
                        session ever forgets it. If world_clocks were recreated per session like
                        self_clocks, the record of external mutations would vanish and ST-env-full
                        would treat as valid again what P4 keeps invalid, producing stale serves;
                        so world_clocks is never reset.

    ST-env-internal's epoch uses self_clocks[sid] alone (it cannot see external mutations; the
    equivalence condition of X1 P2, so stale serves under external drift are expected). ST-env-full's
    epoch combines self_clocks[sid] and world_clocks with CombinedClocks: a touch on either side
    invalidates (the equivalence condition of X1 P4; expected stale = 0).

    Note: the recovered ST-env-internal/full differ in mechanism from X1 Versioned (P2/P4, one slot
    per (tool,args) + a validity check at read time, deleted if invalid). The state-epoch key
    structure (key = H(tool, args, state_epoch)) is a multi-version cache that never deletes slots, so
    an entry under a **different** key, created when another session touched a scope and restored it,
    may still be alive and may be reused more than in P2/P4 (never stale on the given schedule; only
    the absolute size of served can differ). So reset scenarios claim neither "exactly equal" nor
    "subset" as st_tau_replay.py's REGRESSION_PAIRS does; they report the measurements and assert only
    the key safety property (stale = 0).

Policies: ST-env-internal / ST-env-full, with the same record (default)/table/global granularities as
st_tau_replay.py. P1 is rerun for reference (reference_policies as is); X1 P2/P4 values are read from
the existing PROCESSED/sec6e_validity/tau_db/st_runs.csv (not rerun: st_tau_replay.py computed them
and this file only verifies the ST side).

Reproduce:
  ${PYTHON:-python} st_tau_env_replay.py
  ${PYTHON:-python} -m pytest test_st_tau_env_replay.py -q -p no:cacheprovider
Output: PROCESSED/sec6e_validity/tau_db/env/ (env_runs.csv, env_summary.csv, env_persistent_equality.csv,
      env_key_checks.csv; run.log is stdout redirected)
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # experiments/
from common.paths import PROCESSED  # noqa: E402

OUT = PROCESSED / "sec6e_validity" / "tau_db" / "env"
OLD_ST_DIR = PROCESSED / "sec6e_validity" / "tau_db"       # st_tau_replay's own earlier run (READ ONLY)
OLD_RUNS_CSV = OLD_ST_DIR / "st_runs.csv"
sys.path.insert(0, str(HERE))

from oit import state_epoch as ST  # noqa: E402  (read-only import)
import run_x1_drift_injection as X  # noqa: E402  (read-only; reuses its scenarios/harness)
import st_tau_replay as S  # noqa: E402  (read-only; reuses its scenarios/harness/policies)

RESET_SCENARIOS = ("S0", "S3")
PERSISTENT_SCENARIOS = ("S1", "S2", "S3p")


def snapshot_name(domain: str) -> str:
    """The single point that makes the reset and persistent paths use the same snapshot name."""
    return f"tau-{domain}@initial"


# ----------------------------------------------------------------------------- combined clock (ST-env-full)

class CombinedClocks:
    """Read-time facade for ST-env-full only: a touch on either self (the one-session instance) or world
    (external mutations only, permanent) must invalidate, so it takes the epoch of each StateEpochs and
    applies blake2b128 on top; a change on either side changes the result (each is a safe epoch by
    itself, so the combination is safe too). STPolicy.on_read (read-only) only calls
    `self.clocks.epoch(...)`, so plugging this facade in place of StateEpochs combines the two clocks
    without changing STPolicy."""
    __slots__ = ("session_clocks", "world_clocks")

    def __init__(self, session_clocks: ST.StateEpochs, world_clocks: ST.StateEpochs):
        self.session_clocks = session_clocks
        self.world_clocks = world_clocks

    def epoch(self, read_scopes, now=None, ttl_s=None) -> str:
        a = self.session_clocks.epoch(read_scopes, now=now, ttl_s=ttl_s)
        b = self.world_clocks.epoch(read_scopes, now=now, ttl_s=ttl_s)
        return ST.blake2b128(["combined", a, b])


# ----------------------------------------------------------------------------- policy construction

def _make_policy(clock_source: str, gran: str, clocks: ST.StateEpochs, domain: str) -> "S.STPolicy":
    p = S.STPolicy(clock_source, gran, clocks, domain)
    p.family = f"ST-env-{clock_source}"   # distinguishes the label from the earlier st_tau_replay ST-*
    return p


def build_env_policies(domain: str) -> list:
    """For the reset harness: internal/full x record/table/global = 6. clocks is a placeholder:
    st_env_run_spec_reset() swaps it per read for the current session instance (internal) or
    CombinedClocks (full) (reassigning .clocks is enough; STPolicy reads self.clocks each time)."""
    placeholder = ST.StateEpochs(snapshot=snapshot_name(domain), instance="__unused__")
    pols = [_make_policy("internal", g, placeholder, domain) for g in S.GRANULARITIES]
    pols += [_make_policy("full", g, placeholder, domain) for g in S.GRANULARITIES]
    return pols


def build_env_policies_persistent(domain: str, internal_clocks: ST.StateEpochs,
                                   full_clocks: ST.StateEpochs) -> list:
    """For the persistent harness: the clock is fixed for the whole scenario (one "live" instance), so
    nothing is swapped per read; passed to st_tau_replay.st_run_spec(), which bumps and serves by itself."""
    pols = [_make_policy("internal", g, internal_clocks, domain) for g in S.GRANULARITIES]
    pols += [_make_policy("full", g, full_clocks, domain) for g in S.GRANULARITIES]
    return pols


# ----------------------------------------------------------------------------- reset harness (S0/S3)
# Scheduling and drift injection are identical to st_tau_replay.st_run_spec() (the same "x1:{seed}:..."
# seed strings give the same call sequence, so reads/drift_injected must match st_tau_replay and X1 byte
# for byte). Only the clock placement differs; clock bumps never touch the random module, so they cannot
# affect the schedule.

def st_env_run_spec_reset(spec: "X.RunSpec", sessions: list, policies: list) -> dict:
    domain = spec.domain
    snap = snapshot_name(domain)
    db = X.LiveDB(domain, reset_sessions=spec.reset)
    order = list(sessions)
    if spec.shuffle:
        random.Random(f"x1:{spec.seed}:order").shuffle(order)
    sched = X.interleave(order, spec.K, random.Random(f"x1:{spec.seed}:mix:{spec.K}"))
    rng_when = random.Random(f"x1:{spec.seed}:drift_when")
    rng_what = random.Random(f"x1:{spec.seed}:drift_what:{spec.drift}")

    self_clocks: dict[str, ST.StateEpochs] = {}     # sid -> that one session's instance (discarded at its end)
    world_clocks = ST.StateEpochs(snapshot=snap, instance="world")   # external mutations only, permanent
    self_bump_total = 0

    ws: dict = defaultdict(dict)             # sid -> working set (for S3 injection, same update rule as X1)
    hot: dict = defaultdict(set)             # sid -> dates seen (targeted flights)
    sc: Counter = Counter()
    muts = defaultdict(lambda: SimpleNamespace(stale_by=set()))   # read by X.Policy._serve (statistic unused)
    mid_box = [0]

    internal_pols = [p for p in policies if p.clock_source == "internal"]
    full_pols = [p for p in policies if p.clock_source == "full"]

    def inject(sid: str, t: int) -> None:
        """Same logic as st_tau_replay.st_run_spec.inject() (same rng_what consumption order). The one
        difference: the bump target is the permanent world_clocks, not this session's instance."""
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
            params = X.plan_mutation(rng_what, domain, pk[0], rec,
                                     hot[sid] if spec.drift == "targeted" else set())
            if params is None:
                continue
            mid_box[0] += 1
            res = db.external_mutate(pk, params, mid_box[0])
            if res is None:
                continue
            sc["drift_injected"] += 1
            world_clocks.bump(S.record_scope(domain, pk[0], pk[1]))
            return
        sc["drift_noop"] += 1

    for t, (sess, j, last) in enumerate(sched):
        call = sess.calls[j]
        sid = sess.sid
        sc_i = self_clocks.setdefault(sid, ST.StateEpochs(snapshot=snap, instance=sid))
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
                sc_i.bump(S.record_scope(domain, pk[0], pk[1]))
                self_bump_total += 1
        if call.is_read:
            ok = not X.is_error(out)
            nb = len(out.encode("utf-8"))
            rec = db.make_record(t, sid, sess.group, fp, nb, acc)
            ctx = X.ReadCtx(t, sid, sess.group, call.tool, call.input_key, fp, ok, nb, rec, 0, db, muts)
            for p in internal_pols:
                p.clocks = sc_i
                p.on_read(ctx)
            if full_pols:
                combined = CombinedClocks(sc_i, world_clocks)
                for p in full_pols:
                    p.clocks = combined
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
                if domain == "airline":
                    hot[sid].update(X.DATE_RE.findall(call.input_key))
                    hot[sid].update(X.DATE_RE.findall(out))
        else:
            sc["write_calls"] += 1
        if last:
            db.end_session(sid)                # restores the DB content (same as X1)
            self_clocks.pop(sid, None)          # "discards the instance": the next session always gets a new one
            ws.pop(sid, None)
            hot.pop(sid, None)
    for p in policies:
        p.finish()
    reads = sc["read_calls"]
    meta = {"domain": domain, "scenario": spec.scenario, "K": spec.K, "lam": spec.lam,
            "drift": spec.drift, "reset": int(spec.reset), "seed": spec.seed}
    policy_rows = []
    for p in policies:
        row = dict(meta, **X.policy_row(p, reads, sc["bytes_total"]))
        row["bumps"] = self_bump_total + (world_clocks.bumps if p.clock_source == "full" else 0)
        row["token_computations"] = p.c["token_computations"]
        policy_rows.append(row)
    return {"policy_rows": policy_rows, "drift_injected": sc["drift_injected"], "reads": reads,
            "world_bumps": world_clocks.bumps, "self_bump_total": self_bump_total}


# ----------------------------------------------------------------------------- comparison with the earlier st_tau run

def load_old_runs() -> dict:
    """PROCESSED/sec6e_validity/tau_db/st_runs.csv (read-only data) -> lookup dict. Both the persistent
    scenarios' "must be exactly equal" assertion and the S0/S3 report's P1/P2/P4 reference values read it (no rerun)."""
    rows = X.read_csv(OLD_RUNS_CSV)
    return {(r["domain"], r["scenario"], r["K"], r["lam"], r["drift"], r["seed"], r["session_set"], r["label"]): r
            for r in rows}


def check_persistent_equality(spec: "X.RunSpec", pool_name: str, rows: list, old_lookup: dict) -> list:
    """In the persistent scenarios (S1/S2/S3p), each ST-env-{internal,full}[gran] must match the earlier
    st_tau_replay run's ST-{internal,full}[gran] exactly on (reads,served,stale); asserted."""
    out = []
    for row in rows:
        old_label = row["label"].replace("ST-env-", "ST-", 1)
        key = (spec.domain, spec.scenario, str(spec.K), str(spec.lam), spec.drift, str(spec.seed),
               pool_name, old_label)
        old = old_lookup.get(key)
        if old is None:
            continue
        sd, sv, ss = int(row["reads"]), int(row["served"]), int(row["stale"])
        rd, rv, rs = int(old["reads"]), int(old["served"]), int(old["stale"])
        out.append({"domain": spec.domain, "scenario": spec.scenario, "K": spec.K, "lam": spec.lam,
                    "drift": spec.drift, "seed": spec.seed, "session_set": pool_name,
                    "label": row["label"], "old_label": old_label,
                    "reads_env": sd, "reads_old": rd, "served_env": sv, "served_old": rv,
                    "stale_env": ss, "stale_old": rs, "exact": (sd, sv, ss) == (rd, rv, rs)})
    return out


def _sum_rows(rows: list, scenario: str, label: str) -> dict:
    """From rows (our new results or old_lookup.values(), both lists of dicts with the same schema), selects
    by (scenario,label) and sums reads/served/stale. The only aggregation point shared by the S0/S3 report and key-check."""
    rs = [r for r in rows if r["scenario"] == scenario and r["label"] == label]
    reads = sum(int(r["reads"]) for r in rs)
    served = sum(int(r["served"]) for r in rs)
    stale = sum(int(r["stale"]) for r in rs)
    return {"reads": reads, "served": served, "hit_rate_pct": round(100.0 * served / reads, 4) if reads else 0.0,
            "stale": stale}


def build_key_checks(all_rows: list, old_lookup: dict, scenarios: set) -> list:
    """S0/S3 key pass/fail criteria: S0 has ST-env record stale==0 & hit >= P1 (around 79.4%); S3 has
    ST-env-full[*] stale==0 (stale serves from ST-env-internal under external drift are expected)."""
    old_rows = list(old_lookup.values())
    checks = []
    if "S0" in scenarios:
        for label in ("ST-env-internal[record]", "ST-env-full[record]"):
            n = _sum_rows(all_rows, "S0", label)
            checks.append({"scenario": "S0", "metric": label, **n,
                           "pass_stale_zero": n["stale"] == 0})
        p1 = _sum_rows(old_rows, "S0", "P1")
        p2 = _sum_rows(old_rows, "S0", "P2[record]")
        p4 = _sum_rows(old_rows, "S0", "P4[record]")
        st_old = _sum_rows(old_rows, "S0", "ST-internal[record]")
        for name, n in (("ref P1", p1), ("ref X1-P2[record]", p2), ("ref X1-P4[record]", p4),
                        ("ref old-ST-internal[record] (pre-env)", st_old)):
            checks.append({"scenario": "S0", "metric": name, **n, "pass_stale_zero": ""})
        env_int = _sum_rows(all_rows, "S0", "ST-env-internal[record]")
        checks.append({"scenario": "S0", "metric": "ST-env-internal[record] hit >= P1", **env_int,
                       "pass_stale_zero": env_int["hit_rate_pct"] >= p1["hit_rate_pct"]})
    if "S3" in scenarios:
        for label in ("ST-env-internal[record]", "ST-env-full[record]", "ST-env-full[table]",
                      "ST-env-full[global]"):
            n = _sum_rows(all_rows, "S3", label)
            checks.append({"scenario": "S3", "metric": label, **n,
                           "pass_stale_zero": (n["stale"] == 0) if "full" in label else ""})
        p2 = _sum_rows(old_rows, "S3", "P2[record]")
        p4 = _sum_rows(old_rows, "S3", "P4[record]")
        st_old_i = _sum_rows(old_rows, "S3", "ST-internal[record]")
        st_old_f = _sum_rows(old_rows, "S3", "ST-full[record]")
        for name, n in (("ref X1-P2[record]", p2), ("ref X1-P4[record]", p4),
                        ("ref old-ST-internal[record] (pre-env)", st_old_i),
                        ("ref old-ST-full[record] (pre-env)", st_old_f)):
            checks.append({"scenario": "S3", "metric": name, **n, "pass_stale_zero": ""})
    return checks


# ----------------------------------------------------------------------------- run plan and main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seeds", type=int, default=len(X.SEEDS))
    ap.add_argument("--scenarios", default="S0,S1,S2,S3,S3p")
    ap.add_argument("--max-sessions", type=int, default=0, help="for smoke tests: keep only the first N sessions of the set")
    args = ap.parse_args()
    scenarios = set(args.scenarios.split(","))
    seeds = range(args.seeds)

    pools = {}
    for dom in X.DOMAINS:
        full = list(X.load_sessions(dom))
        twopt = X.one_per_task(full)
        if args.max_sessions:
            full, twopt = full[: args.max_sessions], twopt[: args.max_sessions]
        pools[(dom, "all")], pools[(dom, "2pt")] = full, twopt
        print(f"[load] {dom}: all={len(full)} sessions 2pt={len(twopt)} sessions", flush=True)

    old_lookup = load_old_runs()
    specs = [(spec, pool) for spec, pool in S.plan_specs(seeds) if spec.scenario in scenarios]

    all_rows: list = []
    eq_mismatches: list = []
    t0 = time.perf_counter()
    for i, (spec, pool_name) in enumerate(specs, 1):
        sessions = S.get_pool(spec.domain, pool_name, spec.seed, pools, args.max_sessions)
        if spec.scenario in PERSISTENT_SCENARIOS:
            snap = snapshot_name(spec.domain)
            internal_live = ST.StateEpochs(snapshot=snap, instance="live")
            full_live = ST.StateEpochs(snapshot=snap, instance="live")
            pols = build_env_policies_persistent(spec.domain, internal_live, full_live)
            res = S.st_run_spec(spec, sessions, pols, internal_live, full_live)
            rows = res["policy_rows"]
        else:  # S0, S3
            pols = build_env_policies(spec.domain)
            res = st_env_run_spec_reset(spec, sessions, pols)
            rows = res["policy_rows"]
        for row in rows:
            row = dict(row)
            row["session_set"] = pool_name
            all_rows.append(row)
        if spec.scenario in PERSISTENT_SCENARIOS:
            eq_mismatches += check_persistent_equality(spec, pool_name, rows, old_lookup)
        if i % 20 == 0 or i == len(specs):
            print(f"[{i}/{len(specs)} {time.perf_counter() - t0:6.1f}s] {spec.domain:7s} {spec.scenario:4s}/{pool_name:4s} "
                  f"seed={spec.seed} K={spec.K} lam={spec.lam} {spec.drift:10s} reads={res['reads']}", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    X.write_csv(out / "env_runs.csv", all_rows)
    X.write_csv(out / "env_summary.csv",
                X.aggregate(all_rows, keys=X.GROUP_KEYS + ("session_set",),
                            metrics=X.AGG_METRICS + ("bumps", "token_computations")))
    X.write_csv(out / "env_persistent_equality.csv", eq_mismatches)
    key_rows = build_key_checks(all_rows, old_lookup, scenarios)
    X.write_csv(out / "env_key_checks.csv", key_rows)

    n_eq_bad = sum(1 for m in eq_mismatches if not m["exact"])
    print(f"persistent equality (S1/S2/S3p vs {OLD_RUNS_CSV.name}): {len(eq_mismatches)} checks, "
          f"{n_eq_bad} NOT exact-equal (want 0)")
    for kr in key_rows:
        tag = "" if kr["pass_stale_zero"] == "" else ("PASS" if kr["pass_stale_zero"] else "FAIL")
        print(f"  [{kr['scenario']}] {kr['metric']:45s} reads={kr['reads']:7d} served={kr['served']:7d} "
              f"hit%={kr['hit_rate_pct']:7.4f} stale={kr['stale']:5d} {tag}")
    print(f"saved -> {out}  ({time.perf_counter() - t0:.1f}s)")
    n_bad_key = sum(1 for kr in key_rows if kr["pass_stale_zero"] is False)
    if n_eq_bad or n_bad_key:
        sys.exit(1)


if __name__ == "__main__":
    main()
