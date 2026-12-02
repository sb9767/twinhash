#!/usr/bin/env python3
"""ST-env (environment identity) harness tests. Run with pytest or `python test_st_tau_env_replay.py`.

Checks:
  1. CombinedClocks: a change on only self or only world changes the combined epoch.
  2. Persistent scenarios (S1 both session sets, S2 K=2/4/8, S3p): the env instance ("live") equals the
     earlier st_tau_replay's plain StateEpochs() exactly, down to (reads,served,stale) (direct evidence
     of the equivalence-class preservation the module docstring describes), and it is also compared
     with a row of the stored PROCESSED/sec6e_validity/tau_db/st_runs.csv.
  3. Reset scenarios (S0/S3): a new instance serves as much as or more than the earlier ST-internal/full
     (one monotonic clock shared over the run) (same reads, served >=) with stale still 0 (S0); under
     external drift only ST-env-full keeps stale 0 and ST-env-internal may go stale (S3).
  4. Minimal reset-sentinel reproduction: a new instance exactly recovers the "reuse the earlier
     ST-internal cannot get" that test_st_tau_replay.test_reset_sentinel_gap_is_understood pins.
  5. Determinism and ledger (integrity) checks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_x1_drift_injection as X  # noqa: E402
from oit import state_epoch as ST  # noqa: E402
import st_tau_replay as S  # noqa: E402
import st_tau_env_replay as E  # noqa: E402


def sub(domain: str, n: int | None = None) -> list:
    s = X.one_per_task(X.load_sessions(domain))
    return s[:n] if n else s


def run_old_persistent(spec: X.RunSpec, sessions: list) -> dict:
    """The earlier st_tau_replay engine: two plain (snapshot-less) StateEpochs shared over the whole scenario."""
    ic, fc = ST.StateEpochs(), ST.StateEpochs()
    pols = S.build_st_policies(spec.domain, ic, fc, ST.StateEpochs())
    return {r["label"]: r for r in S.st_run_spec(spec, sessions, pols, ic, fc)["policy_rows"]}


def run_env_persistent(spec: X.RunSpec, sessions: list) -> dict:
    snap = E.snapshot_name(spec.domain)
    ic, fc = ST.StateEpochs(snapshot=snap, instance="live"), ST.StateEpochs(snapshot=snap, instance="live")
    pols = E.build_env_policies_persistent(spec.domain, ic, fc)
    return {r["label"]: r for r in S.st_run_spec(spec, sessions, pols, ic, fc)["policy_rows"]}


def assert_persistent_exact(old: dict, env: dict) -> None:
    for gran in S.GRANULARITIES:
        for src in ("internal", "full"):
            o, e = old[f"ST-{src}[{gran}]"], env[f"ST-env-{src}[{gran}]"]
            assert (e["reads"], e["served"], e["stale"]) == (o["reads"], o["served"], o["stale"]), \
                (src, gran, e["reads"], e["served"], e["stale"], o["reads"], o["served"], o["stale"])


# ----------------------------------------------------------------------------- CombinedClocks unit

def test_combined_clocks_changes_iff_either_side_changes():
    snap = E.snapshot_name("retail")
    a = ST.StateEpochs(snapshot=snap, instance="a")
    w = ST.StateEpochs(snapshot=snap, instance="world")
    scope = "db:tau-retail/orders/o1"
    c = E.CombinedClocks(a, w)
    t0 = c.epoch([scope])
    assert c.epoch([scope]) == t0                   # unchanged if nothing changes
    a.bump(scope)
    t1 = c.epoch([scope])
    assert t1 != t0                                  # invalidated when only self changes
    w.bump(scope)
    t2 = c.epoch([scope])
    assert t2 != t1                                  # invalidated when only world changes
    assert c.epoch([scope]) == t2                    # unchanged again if nothing else changes


def test_snapshot_name_format():
    assert E.snapshot_name("retail") == "tau-retail@initial"
    assert E.snapshot_name("airline") == "tau-airline@initial"


# ----------------------------------------------------------------------------- persistent scenarios == earlier run

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_persistent_s1_matches_plain_clocks_exactly(domain):
    for seed in (0, 1):
        spec = X.RunSpec(domain, "S1", seed)
        sessions = sub(domain, 70)
        assert_persistent_exact(run_old_persistent(spec, sessions), run_env_persistent(spec, sessions))


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_persistent_s1_1pt_matches_plain_clocks_exactly(domain):
    """Is the equivalence class preserved on the one-session-per-task set too (reuses st_tau_replay's 1pt rule)?"""
    spec = X.RunSpec(domain, "S1", 0)
    sessions = S.one_true_per_task(domain, 0)[:70]
    assert_persistent_exact(run_old_persistent(spec, sessions), run_env_persistent(spec, sessions))


@pytest.mark.parametrize("domain", X.DOMAINS)
@pytest.mark.parametrize("K", X.K_LIST)
def test_persistent_s2_matches_plain_clocks_exactly(domain, K):
    spec = X.RunSpec(domain, "S2", 1, K=K)
    sessions = sub(domain, 70)
    assert_persistent_exact(run_old_persistent(spec, sessions), run_env_persistent(spec, sessions))


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_persistent_s3p_matches_plain_clocks_exactly(domain):
    for lam, drift in ((0.0, "none"), (0.1, "targeted"), (0.1, "untargeted")):
        spec = X.RunSpec(domain, "S3p", 0, lam=lam, drift=drift, reset=False)
        sessions = sub(domain, 70)
        assert_persistent_exact(run_old_persistent(spec, sessions), run_env_persistent(spec, sessions))


def test_persistent_s1_matches_frozen_st_runs_csv():
    """The value computed now must also exactly equal the row in the stored
    PROCESSED/sec6e_validity/tau_db/st_runs.csv (read-only): compared directly with the same spec plan_specs()
    builds (airline, S1, seed=0, 2pt, all 100 sessions)."""
    old_lookup = E.load_old_runs()
    spec = X.RunSpec("airline", "S1", 0)
    sessions = X.one_per_task(X.load_sessions("airline"))
    env = run_env_persistent(spec, sessions)
    for label, row in env.items():
        old_label = label.replace("ST-env-", "ST-", 1)
        key = ("airline", "S1", str(spec.K), str(spec.lam), spec.drift, str(spec.seed), "2pt", old_label)
        old = old_lookup.get(key)
        assert old is not None, key
        assert (int(row["reads"]), int(row["served"]), int(row["stale"])) == \
               (int(old["reads"]), int(old["served"]), int(old["stale"])), label


# ----------------------------------------------------------------------------- reset: recovery + safety

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_s0_env_recovers_at_least_as_much_as_old_st_and_stays_stale_free(domain):
    spec = X.RunSpec(domain, "S0", 0, reset=True, shuffle=False)
    sessions = sub(domain, 70)

    old = run_old_persistent(spec, sessions)   # only the scenario is S0; the engine is reused (called with reset=True)
    env = {r["label"]: r for r in E.st_env_run_spec_reset(spec, sessions, E.build_env_policies(domain))
           ["policy_rows"]}

    for src in ("internal", "full"):
        o = old[f"ST-{src}[record]"]
        e = env[f"ST-env-{src}[record]"]
        assert e["reads"] == o["reads"], "the schedule must be the same"
        assert int(e["stale"]) == 0
        assert int(e["served"]) >= int(o["served"]), \
            (src, "a new instance must not serve less than the earlier single monotonic clock", e["served"], o["served"])


def test_s3_full_zero_stale_under_targeted_drift_internal_can_be_stale():
    domain = "airline"
    spec = X.RunSpec(domain, "S3", 2, lam=0.2, drift="targeted", reset=True)
    sessions = sub(domain, 80)
    res = E.st_env_run_spec_reset(spec, sessions, E.build_env_policies(domain))
    by = {r["label"]: r for r in res["policy_rows"]}
    assert res["world_bumps"] > 0, "with this seed/lam an external mutation must occur at least once for the test to be valid"
    for gran in S.GRANULARITIES:
        assert int(by[f"ST-env-full[{gran}]"]["stale"]) == 0, gran
    assert int(by["ST-env-internal[record]"]["stale"]) > 0, \
        "external drift must be invisible to internal, which sees only self_clocks (stale serves are expected)"


def test_s3_untargeted_drift_full_still_zero_stale():
    domain = "retail"
    spec = X.RunSpec(domain, "S3", 3, lam=0.2, drift="untargeted", reset=True)
    sessions = sub(domain, 80)
    res = E.st_env_run_spec_reset(spec, sessions, E.build_env_policies(domain))
    by = {r["label"]: r for r in res["policy_rows"]}
    for gran in S.GRANULARITIES:
        assert int(by[f"ST-env-full[{gran}]"]["stale"]) == 0, gran


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_world_untouched_when_lambda_zero_internal_equals_full(domain):
    spec = X.RunSpec(domain, "S0", 0, reset=True, shuffle=False)
    sessions = sub(domain, 60)
    res = E.st_env_run_spec_reset(spec, sessions, E.build_env_policies(domain))
    assert res["world_bumps"] == 0
    by = {r["label"]: r for r in res["policy_rows"]}
    for gran in S.GRANULARITIES:
        i, f = by[f"ST-env-internal[{gran}]"], by[f"ST-env-full[{gran}]"]
        assert (i["reads"], i["served"], i["stale"]) == (f["reads"], f["served"], f["stale"]), gran


def test_new_instance_recovers_reset_sentinel_hit_old_st_internal_missed():
    """The same minimal reproduction as test_st_tau_replay.test_reset_sentinel_gap_is_understood(): session A
    writes a record and ends (reset), restoring it, and session B reads that record. The earlier
    st_tau_replay ST-internal (one monotonic clock shared over the run, already pinned in that test file)
    misses here, the "known gap". ST-env-internal must hit, since B gets an entirely new instance and reuses
    the cache from before session A as is (the purpose of this whole file)."""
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
        write = X.Call("update_reservation_baggages",
                      {"reservation_id": rid, "total_baggages": res["total_baggages"] + 1,
                       "nonfree_baggages": nonfree, "payment_id": pid},
                      X.canonical_json({}), "", X.output_fp(""), False)
        return X.Session(sid, f"g::{sid}", "synthetic", sid, 0, (read, write))

    sess_a = make_session("a")   # reads (no cache), writes and ends -> restored by the reset
    sess_b = X.Session("b", "g::b", "synthetic", "b", 0,
                       (X.Call("get_reservation_details", {"reservation_id": rid},
                               X.canonical_json({"reservation_id": rid}), "", X.output_fp(""), True),))
    spec = X.RunSpec(domain, "S0", 0, reset=True, shuffle=False)

    # earlier engine: the known gap (for reference; the same relation test_st_tau_replay.py already pins)
    old = run_old_persistent(spec, [sess_a, sess_b])
    assert int(old["ST-internal[record]"]["served"]) == 0

    res_env = E.st_env_run_spec_reset(spec, [sess_a, sess_b], E.build_env_policies(domain))
    by = {r["label"]: r for r in res_env["policy_rows"]}
    assert by["ST-env-internal[record]"]["reads"] == 2
    assert int(by["ST-env-internal[record]"]["served"]) == 1, "a new instance must recover this reuse"
    assert int(by["ST-env-internal[record]"]["stale"]) == 0


# ----------------------------------------------------------------------------- determinism

def test_deterministic_for_fixed_seed_reset():
    spec = X.RunSpec("retail", "S3", 1, lam=0.1, drift="untargeted", reset=True)
    sessions = sub("retail", 60)
    a = E.st_env_run_spec_reset(spec, sessions, E.build_env_policies("retail"))
    b = E.st_env_run_spec_reset(spec, sessions, E.build_env_policies("retail"))
    keep = ("label", "reads", "served", "stale")
    da = [{k: r[k] for k in keep} for r in a["policy_rows"]]
    db_ = [{k: r[k] for k in keep} for r in b["policy_rows"]]
    assert da == db_
    assert a["world_bumps"] == b["world_bumps"]


def test_deterministic_persistent():
    spec = X.RunSpec("retail", "S2", 2, K=4)
    sessions = sub("retail", 60)
    a = run_env_persistent(spec, sessions)
    b = run_env_persistent(spec, sessions)
    for label in a:
        assert (a[label]["reads"], a[label]["served"], a[label]["stale"]) == \
               (b[label]["reads"], b[label]["served"], b[label]["stale"])


# ----------------------------------------------------------------------------- ledger (integrity)

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_no_writes_no_drift_zero_stale_and_zero_bumps_reset(domain):
    reads_only = [X.Session(s.sid, s.group, s.model, s.task_id, s.trial,
                            tuple(c for c in s.calls if c.is_read)) for s in sub(domain, 40)]
    spec = X.RunSpec(domain, "S0", 0, reset=True, shuffle=False)
    res = E.st_env_run_spec_reset(spec, reads_only, E.build_env_policies(domain))
    for r in res["policy_rows"]:
        assert r["stale"] == 0, r["label"]
    assert res["self_bump_total"] == 0 and res["world_bumps"] == 0


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_granularity_monotonic_conservatism_reset(domain):
    """Record granularity must have as many or more hits than table, and table than global."""
    spec = X.RunSpec(domain, "S0", 0, reset=True, shuffle=False)
    sessions = sub(domain, 80)
    by = {r["label"]: r for r in E.st_env_run_spec_reset(spec, sessions, E.build_env_policies(domain))
          ["policy_rows"]}
    for src in ("internal", "full"):
        rec, tab, glob = (int(by[f"ST-env-{src}[{g}]"]["served"]) for g in ("record", "table", "global"))
        assert rec >= tab >= glob, (src, rec, tab, glob)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
