#!/usr/bin/env python3
"""ST (unified state epoch) harness tests. Run with pytest or `python test_st_tau_replay.py`.

Checks: determinism; ST-none equals P0 (arg-only) exactly regardless of granularity; GLOBAL
granularity is as conservative as or more conservative than record/table (fewer hits); DB-unrelated
reads (empty read-set) never go stale, even under ST-full; TTL really causes expiry. And this file's
key required property, REGRESSION:

  In reset_sessions=False scenarios (S1/S2/S3p), ST-internal[record] must equal X1 P2[record] and
  ST-full[record] must equal X1 P4[record], exactly, down to the (reads, served, stale) counts (exact).

  In reset_sessions=True scenarios (S0/S3) they may differ: at session end X1's P2/P4 restore
  pv_tw/pv_true to the value seen before the reset (mostly 0, or the version of an external mutation if
  there was one), a non-monotonic trick. StateEpochs.bump() only increases, so it cannot express this
  restoration. As a result ST serves only a **subset** of the hits P2/P4 serve (conservative), never
  more and never staler. test_reset_sentinel_gap_is_understood pins this exact mechanism with a
  minimal reproduction.
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_x1_drift_injection as X  # noqa: E402
from oit import state_epoch as ST  # noqa: E402
import st_tau_replay as S  # noqa: E402


def sub(domain: str, n: int | None = None) -> list:
    s = X.one_per_task(X.load_sessions(domain))
    return s[:n] if n else s


def fresh_clocks():
    return ST.StateEpochs(), ST.StateEpochs(), ST.StateEpochs()


def run_both(spec: X.RunSpec, sessions: list) -> tuple[dict, dict]:
    """(ref_by_label, st_by_label): runs the reference (X1's own classes) and ST (state epoch) engines
    on the same spec/sessions."""
    ref = {r["label"]: r for r in X.run_spec(spec, sessions, policies=S.reference_policies())["policy_rows"]}
    ic, fc, nc = fresh_clocks()
    pols = S.build_st_policies(spec.domain, ic, fc, nc)
    st = {r["label"]: r for r in S.st_run_spec(spec, sessions, pols, ic, fc)["policy_rows"]}
    return ref, st


def assert_exact(ref: dict, st: dict, pairs=S.REGRESSION_PAIRS) -> None:
    for st_label, ref_label in pairs:
        s, r = st[st_label], ref[ref_label]
        assert (s["reads"], s["served"], s["stale"]) == (r["reads"], r["served"], r["stale"]), \
            (st_label, ref_label, s["reads"], s["served"], s["stale"], r["reads"], r["served"], r["stale"])


def assert_conservative(ref: dict, st: dict, pairs=S.REGRESSION_PAIRS) -> None:
    for st_label, ref_label in pairs:
        s, r = st[st_label], ref[ref_label]
        assert s["reads"] == r["reads"], (st_label, "reads must match — same schedule")
        assert s["served"] <= r["served"], (st_label, ref_label, "ST must not out-hit the reference")
        assert s["stale"] <= r["stale"], (st_label, ref_label, "ST must not be more stale than the reference")


# ----------------------------------------------------------------------------- determinism

def test_deterministic_for_fixed_seed():
    for spec, dom in (
        (X.RunSpec("retail", "S2", 3, K=4), "retail"),
        (X.RunSpec("airline", "S3", 2, lam=0.1, drift="targeted", reset=True), "airline"),
        (X.RunSpec("retail", "S3", 1, lam=0.2, drift="untargeted", reset=True), "retail"),
    ):
        sessions = sub(dom, 60)
        ic1, fc1, nc1 = fresh_clocks()
        a = S.st_run_spec(spec, sessions, S.build_st_policies(dom, ic1, fc1, nc1), ic1, fc1)
        ic2, fc2, nc2 = fresh_clocks()
        b = S.st_run_spec(spec, sessions, S.build_st_policies(dom, ic2, fc2, nc2), ic2, fc2)
        keep = ("label", "reads", "served", "stale", "bumps", "token_computations")
        da = [{k: r[k] for k in keep} for r in a["policy_rows"]]
        db_ = [{k: r[k] for k in keep} for r in b["policy_rows"]]
        assert da == db_


def test_deterministic_across_hash_seeds():
    """Results must not depend on set iteration order (PYTHONHASHSEED): compares two separate processes."""
    code = (
        "import sys, json; sys.path.insert(0, %r); sys.path.insert(0, %r); import run_x1_drift_injection as X, "
        "st_tau_replay as S; from oit import state_epoch as ST; "
        "s = X.one_per_task(X.load_sessions('retail'))[:60]; "
        "spec = X.RunSpec('retail', 'S3', 4, lam=0.2, drift='targeted', reset=True); "
        "ic, fc, nc = ST.StateEpochs(), ST.StateEpochs(), ST.StateEpochs(); "
        "r = S.st_run_spec(spec, s, S.build_st_policies('retail', ic, fc, nc), ic, fc); "
        "print(json.dumps([[p['label'], p['served'], p['stale'], p['bumps']] for p in r['policy_rows']]))"
        % (str(HERE), str(HERE.parents[3] / "src"))
    )
    outs = []
    for hs in ("1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        outs.append(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                   check=True).stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]


# ----------------------------------------------------------------------------- ST-none == P0

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_st_none_matches_p0_global_exactly_and_conservative_elsewhere(domain):
    """ST-none: with no bumps at all the epoch is constant. At global granularity the scope name is always
    "*", so the key really is a constant over (tool,args) and it equals P0 (arg-only) exactly. At
    record/table granularity the scope NAME (which record/table was touched) enters the key even with a
    count of 0, so in the very rare case where the same (tool,args) produces a different read-set SHAPE
    because the state changed (e.g. find_user_id_by_*: previously found by a prefix scan, then the record
    changed, so this time it is not found and the whole table is scanned), ST-none can be slightly more
    conservative than P0 (serves as many or fewer, and never wrongly reuses the opposite result of a full
    scan, so it always errs on the safe side)."""
    spec = X.RunSpec(domain, "S1", 0)
    sessions = sub(domain, 60)
    ref = {r["label"]: r for r in X.run_spec(spec, sessions, policies=[X.ArgOnly()])["policy_rows"]}
    ic, fc, nc = fresh_clocks()
    st = {r["label"]: r for r in S.st_run_spec(spec, sessions, S.build_st_policies(domain, ic, fc, nc),
                                               ic, fc)["policy_rows"]}
    p0 = ref["P0"]
    r = st["ST-none[global]"]
    assert (r["reads"], r["served"], r["stale"]) == (p0["reads"], p0["served"], p0["stale"])
    for gran in S.GRANULARITIES:
        r = st[f"ST-none[{gran}]"]
        assert r["reads"] == p0["reads"] and r["bumps"] == 0
        assert r["served"] <= p0["served"] and r["stale"] <= p0["stale"], gran


# ----------------------------------------------------------------------------- required regression

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_regression_exact_s1_2pt(domain):
    for seed in (0, 1, 2):
        ref, st = run_both(X.RunSpec(domain, "S1", seed), sub(domain, 70))
        assert_exact(ref, st)


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_regression_exact_s1_1pt(domain):
    """The one-session-per-task set: for each task_id, a session list with one of the two models chosen by seed."""
    for seed in (0, 1, 2):
        sessions = S.one_true_per_task(domain, seed)[:70]
        ref, st = run_both(X.RunSpec(domain, "S1", seed), sessions)
        assert_exact(ref, st)


@pytest.mark.parametrize("domain", X.DOMAINS)
@pytest.mark.parametrize("K", X.K_LIST)
def test_regression_exact_s2(domain, K):
    ref, st = run_both(X.RunSpec(domain, "S2", 1, K=K), sub(domain, 70))
    assert_exact(ref, st)


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_regression_exact_s3p(domain):
    """S3p: persistent DB + external writer (reset=False): exact expected, for the same reason as S1/S2."""
    for lam, drift in ((0.0, "none"), (0.1, "targeted"), (0.1, "untargeted")):
        ref, st = run_both(X.RunSpec(domain, "S3p", 0, lam=lam, drift=drift, reset=False), sub(domain, 70))
        assert_exact(ref, st)


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_regression_conservative_s0(domain):
    ref, st = run_both(X.RunSpec(domain, "S0", 0, reset=True, shuffle=False), sub(domain, 70))
    assert_conservative(ref, st)


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_regression_conservative_s3(domain):
    """S3: not persistent (reset at session end) + external writer: conservative expected (see the docstring above)."""
    for lam, drift in ((0.0, "none"), (0.1, "targeted"), (0.1, "untargeted")):
        ref, st = run_both(X.RunSpec(domain, "S3", 0, lam=lam, drift=drift, reset=True), sub(domain, 70))
        assert_conservative(ref, st)


def test_reset_sentinel_gap_is_understood():
    """Pins, with a minimal reproduction, the exact mechanism behind conservative-only (possibly not exact):
    when session A writes record X and ends (reset) and the record is restored, X1 P2's "pre-reset version
    (0)" matches the cache entry stored before session A again and serves a hit (fair, since the content
    really was restored). StateEpochs cannot undo a bump, so ST-internal misses here and recomputes. This
    miss is safe (the fp from re-executing on the spot equals the cached fp anyway: both are fresh).
    """
    domain = "airline"
    db = X.LiveDB(domain, reset_sessions=True)
    rid = next(iter(db.raw["reservations"]))
    res = db.raw["reservations"][rid]
    uid = res["user_id"]
    pid = next(iter(db.raw["users"][uid]["payment_methods"]))
    nonfree = res["nonfree_baggages"]

    def make_session(sid: str) -> X.Session:
        read = X.Call("get_reservation_details", {"reservation_id": rid},
                      X.canonical_json({"reservation_id": rid}), "", X.output_fp(""), True)
        # total_baggages+1 (same nonfree_baggages, so no gift_card charge): a write that surely changes the content.
        write = X.Call("update_reservation_baggages",
                      {"reservation_id": rid, "total_baggages": res["total_baggages"] + 1,
                       "nonfree_baggages": nonfree, "payment_id": pid},
                      X.canonical_json({}), "", X.output_fp(""), False)
        return X.Session(sid, f"g::{sid}", "synthetic", sid, 0, (read, write))

    sess_a = make_session("a")   # reads (no cache), writes and ends -> restored by the reset
    sess_b = X.Session("b", "g::b", "synthetic", "b", 0,
                       (X.Call("get_reservation_details", {"reservation_id": rid},
                               X.canonical_json({"reservation_id": rid}), "", X.output_fp(""), True),))
    sessions = [sess_a, sess_b]
    spec = X.RunSpec(domain, "S0", 0, reset=True, shuffle=False)

    ref = {r["label"]: r for r in X.run_spec(spec, sessions, policies=[X.Versioned("P2", "tw", "record")])
           ["policy_rows"]}
    ic, fc, nc = fresh_clocks()
    stp = S.STPolicy("internal", "record", ic, domain)
    S.st_run_spec(spec, sessions, [stp], ic, fc)

    # 2 reads (session A's first read = always a miss, session B's read = the candidate): X1 P2 matches session
    # A's (pre-reset) cache entry and hits; ST-internal misses because the bump remains.
    assert ref["P2[record]"]["reads"] == 2
    assert ref["P2[record]"]["served"] == 1, "X1 P2 must reuse across the write+reset round trip"
    assert ref["P2[record]"]["stale"] == 0, "the reused content is genuinely unchanged -> fresh"
    assert stp.c["served"] == 0, "StateEpochs cannot un-bump -> ST-internal safely misses instead"
    assert stp.c["stale"] == 0


# ----------------------------------------------------------------------------- granularity monotonicity

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_granularity_monotonic_conservatism(domain):
    """For the same clock source, record granularity must have as many or more hits than table, and table than
    global (a coarser scope invalidates more often)."""
    spec = X.RunSpec(domain, "S1", 0)
    sessions = sub(domain, 80)
    ic, fc, nc = fresh_clocks()
    st = {r["label"]: r for r in S.st_run_spec(spec, sessions, S.build_st_policies(domain, ic, fc, nc),
                                               ic, fc)["policy_rows"]}
    for src in ("internal", "full"):
        rec, tab, glob = (st[f"ST-{src}[{g}]"]["served"] for g in ("record", "table", "global"))
        assert rec >= tab >= glob, (src, rec, tab, glob)


# ----------------------------------------------------------------------------- DB-unrelated reads

def test_db_independent_read_never_stale_under_st_full():
    """A call with a completely empty read-set, like list_all_airports, goes to the NO_STATE_SCOPE sentinel and
    must never be invalidated by any later write, even under ST-full (equivalent to X1 Versioned's vacuous
    validity)."""
    domain = "airline"
    db = X.LiveDB(domain, reset_sessions=False)
    ic, fc, nc = fresh_clocks()
    stp = S.STPolicy("full", "record", fc, domain)

    def read_once(t):
        out, acc = db.execute("list_all_airports", {}, write_mode=False)
        fp = X.output_fp(out)
        rec = db.make_record(t, "s", "g", fp, len(out), acc)
        ctx = X.ReadCtx(t, "s", "g", "list_all_airports", "{}", fp, True, len(out), rec, 0, db, {})
        n = stp.c["served"]
        stp.on_read(ctx)
        return stp.c["served"] > n, stp.c["stale"]

    served, stale = read_once(0)
    assert not served and stale == 0            # the first call is a miss (insert)
    # performs several real writes on another record
    rid = next(iter(db.raw["reservations"]))
    for i in range(5):
        out, acc = db.execute("update_reservation_baggages",
                              {"reservation_id": rid, "total_baggages": i, "nonfree_baggages": 0,
                               "payment_id": "x"}, write_mode=True)
        if acc.changed:
            db.commit_write(acc.changed, ("S", "other"))
            for pk in acc.changed:
                fc.bump(S.record_scope(domain, pk[0], pk[1]))
    served, stale = read_once(10)
    assert served and stale == 0, "DB-independent read must stay a fresh hit forever"


# ----------------------------------------------------------------------------- TTL

def test_ttl_expires_and_reinserts():
    domain = "retail"
    sessions = sub(domain, 40)
    spec = X.RunSpec(domain, "S1", 0)
    ic, fc, nc = fresh_clocks()
    pols = S.build_st_policies(domain, ic, fc, nc)
    res = S.st_run_spec(spec, sessions, pols, ic, fc)
    by = {r["label"]: r for r in res["policy_rows"]}
    none_hit = by["ST-none[record]"]["hit_rate_pct"]
    for T in S.TTL_PERIODS:
        ttl_hit = by[f"ST-ttl[record,T={T}]"]["hit_rate_pct"]
        assert ttl_hit <= none_hit + 1e-9, T          # TTL must have as many or fewer hits than ST-none
    # a smaller period (T=10) must have as many or fewer hits (expires more often)
    hits = [by[f"ST-ttl[record,T={T}]"]["hit_rate_pct"] for T in sorted(S.TTL_PERIODS)]
    assert hits == sorted(hits)


# ----------------------------------------------------------------------------- soundness (ledger)

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_no_writes_no_drift_zero_stale(domain):
    reads_only_full = [X.Session(s.sid, s.group, s.model, s.task_id, s.trial,
                                 tuple(c for c in s.calls if c.is_read)) for s in sub(domain, 40)]
    spec = X.RunSpec(domain, "S1", 0)
    ic, fc, nc = fresh_clocks()
    pols = S.build_st_policies(domain, ic, fc, nc)
    res = S.st_run_spec(spec, reads_only_full, pols, ic, fc)
    for r in res["policy_rows"]:
        assert r["stale"] == 0, r["label"]
    assert ic.bumps == 0 and fc.bumps == 0


def test_write_then_reread_same_session_never_stale_st_internal():
    domain = "retail"
    db = X.LiveDB(domain, reset_sessions=False)
    oid = next(o for o, r in db.raw["orders"].items() if r["status"] == "pending")
    make_call = lambda tool, **kw: X.Call(tool, kw, X.canonical_json(kw), "", X.output_fp(""),  # noqa: E731
                                          tool in X.TAU_READ_TOOLS)
    sess = X.Session("s1", "g::s1", "synthetic", "s1", 0, (
        make_call("get_order_details", order_id=oid),
        make_call("cancel_pending_order", order_id=oid, reason="ordered by mistake"),
        make_call("get_order_details", order_id=oid),
        make_call("get_order_details", order_id=oid),
    ))
    spec = X.RunSpec(domain, "S1", 0, shuffle=False)
    ic, fc, nc = fresh_clocks()
    stp = S.STPolicy("internal", "record", ic, domain)
    S.st_run_spec(spec, [sess], [stp], ic, fc)
    assert stp.c["stale"] == 0
    assert stp.c["served"] == 1        # the first re-read after a write misses; the next one is a fresh hit


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
