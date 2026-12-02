#!/usr/bin/env python3
"""X1 drift-injection harness tests. Run with pytest or `python test_x1_drift_injection.py`.

Checks: determinism (same seed gives the same result, independent of PYTHONHASHSEED); with no writes
and no drift, P0-P4 have stale 0; under S3 targeted lambda>0, P0/P1 have stale>0 and P4 has stale 0;
read-set tracking catches the main record (spot check per tool); a re-read after a write in the same
session is never served stale under P1; instrumentation does not change tool output; read tools do not
change the DB; the S0 rerun of P1 matches the replay() numbers.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_x1_drift_injection as X  # noqa: E402

SEED_POLICY_KEYS = ("label", "reads", "served", "stale", "extra_exec", "validator_checks", "det_delay_mean",
                    "xs_exposed", "stale_primary_other_session", "stale_primary_external")


def sub(domain: str, n: int | None = None) -> list:
    s = X.one_per_task(X.load_sessions(domain))
    return s[:n] if n else s


def rows_by_label(res: dict) -> dict:
    return {r["label"]: r for r in res["policy_rows"]}


def digest(res: dict) -> list:
    rows = [{k: r[k] for k in SEED_POLICY_KEYS} for r in res["policy_rows"]]
    scen = {k: v for k, v in res["scen_row"].items() if k != "runtime_ms"}
    return [rows, scen, res["mut_rows"]]


def make_call(tool: str, **kwargs) -> X.Call:
    return X.Call(tool, kwargs, X.canonical_json(kwargs), "", X.output_fp(""), tool in X.TAU_READ_TOOLS)


def make_session(sid: str, calls: list) -> X.Session:
    return X.Session(sid, f"g::{sid}", "synthetic", sid, 0, tuple(calls))


# ----------------------------------------------------------------------------- determinism

def test_deterministic_for_fixed_seed():
    for spec, dom in (
        (X.RunSpec("retail", "S2", 3, K=4), "retail"),
        (X.RunSpec("airline", "S3", 2, lam=0.1, drift="targeted", reset=True), "airline"),
        (X.RunSpec("retail", "S3", 1, lam=0.2, drift="untargeted", reset=True), "retail"),
    ):
        a = digest(X.run_spec(spec, sub(dom)))
        b = digest(X.run_spec(spec, sub(dom)))
        assert a == b


def test_deterministic_across_hash_seeds():
    """Results must not depend on set iteration order (PYTHONHASHSEED): compares two separate processes."""
    code = (
        "import sys, json; sys.path.insert(0, %r); import run_x1_drift_injection as X; "
        "s = X.one_per_task(X.load_sessions('retail'))[:80]; "
        "r = X.run_spec(X.RunSpec('retail', 'S3', 4, lam=0.2, drift='targeted', reset=True), s); "
        "print(json.dumps([[p['label'], p['served'], p['stale'], p['extra_exec']] for p in r['policy_rows']] "
        "+ [r['scen_row']['drift_injected'], r['scen_row']['drift_effective']]))" % str(HERE)
    )
    outs = []
    for hs in ("1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        outs.append(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                   check=True).stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]


# ----------------------------------------------------------------------------- no writes and no drift means stale 0

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_no_writes_no_drift_zero_stale(domain):
    reads_only = [make_session(s.sid, [c for c in s.calls if c.is_read]) for s in sub(domain)]
    for spec in (X.RunSpec(domain, "S1", 0), X.RunSpec(domain, "S2", 1, K=8)):
        res = X.run_spec(spec, reads_only)
        assert res["scen_row"]["write_calls"] == 0
        for r in res["policy_rows"]:
            assert r["stale"] == 0, r["label"]
        assert rows_by_label(res)["P1"]["served"] > 0


# ----------------------------------------------------------------------------- S3 drift

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_s3_targeted_drift_p0_p1_stale_p4_clean(domain):
    res = X.run_spec(X.RunSpec(domain, "S3", 0, lam=0.2, drift="targeted", reset=True), sub(domain))
    rows = rows_by_label(res)
    assert res["scen_row"]["drift_injected"] > 0
    assert rows["P0"]["stale"] > 0
    assert rows["P1"]["stale"] > 0
    assert rows["P4[record]"]["stale"] == 0
    assert rows["P4[table]"]["stale"] == 0
    # isolated session with only an external writer: every P1 stale serve comes from the external change
    assert rows["P1"]["stale_primary_external"] == rows["P1"]["stale"]
    for r in res["policy_rows"]:
        assert r["stale_unexplained"] == 0, r["label"]


def test_s3_lambda_zero_equals_s0sub():
    for dom in X.DOMAINS:
        a = X.run_spec(X.RunSpec(dom, "S3", 1, reset=True), sub(dom))
        b = X.run_spec(X.RunSpec(dom, "S0sub", 1, reset=True), sub(dom))
        strip = lambda rows: [{k: v for k, v in r.items() if k != "scenario"} for r in rows]  # noqa: E731
        assert strip(a["policy_rows"]) == strip(b["policy_rows"])


# ----------------------------------------------------------------------------- read-set tracking

def _exec(db: X.LiveDB, tool: str, **kw):
    out, acc = db.execute(tool, kw, write_mode=tool not in X.TAU_READ_TOOLS)
    return out, acc


def test_readset_retail_primary_records():
    db = X.LiveDB("retail", reset_sessions=False)
    raw = db.raw
    oid = next(iter(raw["orders"]))
    uid = raw["orders"][oid]["user_id"]
    pid = next(iter(raw["products"]))
    u = raw["users"][uid]
    out, acc = _exec(db, "get_order_details", order_id=oid)
    assert ("orders", oid) in acc.direct and oid in out
    out, acc = _exec(db, "get_user_details", user_id=uid)
    assert ("users", uid) in acc.direct
    out, acc = _exec(db, "get_product_details", product_id=pid)
    assert ("products", pid) in acc.direct
    out, acc = _exec(db, "find_user_id_by_email", email=u["email"])
    assert out == uid and ("users", uid) in acc.prefix and not acc.full        # a scan that stops early = prefix
    out, acc = _exec(db, "find_user_id_by_name_zip", first_name=u["name"]["first_name"],
                     last_name=u["name"]["last_name"], zip=u["address"]["zip"])
    assert out == uid and ("users", uid) in acc.prefix
    out, acc = _exec(db, "find_user_id_by_email", email="nobody@nowhere.example")
    assert X.is_error(out) and acc.full == ("users",)                           # not found means a full scan
    out, acc = _exec(db, "list_all_product_types")
    assert acc.full == ("products",)
    out, acc = _exec(db, "get_order_details", order_id="#W0000000")
    assert X.is_error(out) and ("orders", "#W0000000") in acc.direct            # a lookup of a missing key is in the read-set too


def test_readset_airline_primary_records():
    db = X.LiveDB("airline", reset_sessions=False)
    raw = db.raw
    rid = next(iter(raw["reservations"]))
    uid = raw["reservations"][rid]["user_id"]
    out, acc = _exec(db, "get_reservation_details", reservation_id=rid)
    assert ("reservations", rid) in acc.direct and rid in out
    out, acc = _exec(db, "get_user_details", user_id=uid)
    assert ("users", uid) in acc.direct
    fl = raw["flights"]["HAT001"]
    date = next(d for d, v in fl["dates"].items() if v["status"] == "available")
    out, acc = _exec(db, "search_direct_flight", origin=fl["origin"], destination=fl["destination"], date=date)
    assert acc.full == ("flights",) and "HAT001" in out
    out, acc = _exec(db, "search_onestop_flight", origin="JFK", destination="SEA", date="2024-05-20")
    assert acc.full == ("flights",)
    out, acc = _exec(db, "list_all_airports")
    assert not acc.direct and not acc.full                                      # DB-unrelated read


def test_writeset_nested_order_only_and_insert():
    db = X.LiveDB("retail", reset_sessions=False)
    uid = next(iter(db.raw["users"]))
    addr = dict(db.raw["users"][uid]["address"])
    # re-setting the same address: same value, but the key order changes and get_user_details' output bytes change, so it must count as a write
    before, _ = _exec(db, "get_user_details", user_id=uid)
    out, acc = _exec(db, "modify_user_address", user_id=uid, **{k: addr[k] for k in
                     ("address1", "address2", "city", "state", "country", "zip")})
    after, _ = _exec(db, "get_user_details", user_id=uid)
    assert (before != after) == (("users", uid) in acc.changed)
    # cancelling a pending order paid by gift card: both the order and the user's balance (nested field) are in the write-set
    oid = next(o for o, r in db.raw["orders"].items()
               if r["status"] == "pending" and "gift_card" in r["payment_history"][0]["payment_method_id"])
    owner = db.raw["orders"][oid]["user_id"]
    out, acc = _exec(db, "cancel_pending_order", order_id=oid, reason="no longer needed")
    assert not X.is_error(out)
    assert ("orders", oid) in acc.changed and ("users", owner) in acc.changed
    # creating an airline reservation: a new key inserted + an append to the user's reservation list
    adb = X.LiveDB("airline", reset_sessions=False)
    uid = next(u for u, r in adb.raw["users"].items()
               if any(pm["source"] == "credit_card" for pm in r["payment_methods"].values()))
    pm = next(p for p, v in adb.raw["users"][uid]["payment_methods"].items() if v["source"] == "credit_card")
    fl = adb.raw["flights"]["HAT001"]
    date = next(d for d, v in fl["dates"].items() if v["status"] == "available")
    price = fl["dates"][date]["prices"]["economy"]
    out, acc = _exec(adb, "book_reservation", user_id=uid, origin=fl["origin"], destination=fl["destination"],
                     flight_type="one_way", cabin="economy", flights=[{"flight_number": "HAT001", "date": date}],
                     passengers=[{"first_name": "A", "last_name": "B", "dob": "1990-01-01"}],
                     payment_methods=[{"payment_id": pm, "amount": price}], total_baggages=0, nonfree_baggages=0,
                     insurance="no")
    assert not X.is_error(out), out
    assert ("reservations", "HATHAT") in acc.changed and ("users", uid) in acc.changed


# ----------------------------------------------------------------------------- re-read after a write

def test_p1_write_then_reread_same_session_never_stale():
    db = X.LiveDB("retail", reset_sessions=False)
    oid = next(o for o, r in db.raw["orders"].items() if r["status"] == "pending")
    sess = make_session("s1", [
        make_call("get_order_details", order_id=oid),
        make_call("cancel_pending_order", order_id=oid, reason="ordered by mistake"),
        make_call("get_order_details", order_id=oid),
        make_call("get_order_details", order_id=oid),
    ])
    rows = rows_by_label(X.run_spec(X.RunSpec("retail", "S1", 0, shuffle=False), [sess]))
    assert rows["P1"]["stale"] == 0 and rows["P1"]["served"] == 1      # the first re-read after a write misses; the next one is a fresh hit
    assert rows["P0"]["stale"] == 2                                     # arg-only serves the pre-cancel content (control)
    assert rows["P4[record]"]["stale"] == 0 and rows["P2[record]"]["stale"] == 0


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_p1_real_traces_no_self_only_stale(domain):
    for spec in (X.RunSpec(domain, "S1", 0), X.RunSpec(domain, "S2", 2, K=4),
                 X.RunSpec(domain, "S3p", 0, lam=0.1, drift="targeted")):
        rows = rows_by_label(X.run_spec(spec, sub(domain)))
        assert rows["P1"]["stale_self_only"] == 0
        assert rows["P1"]["stale_primary_self"] == 0


# ----------------------------------------------------------------------------- soundness

@pytest.mark.parametrize("domain", X.DOMAINS)
def test_p2_p4_sound_without_external_writer(domain):
    for spec in (X.RunSpec(domain, "S1", 1), X.RunSpec(domain, "S2", 0, K=8)):
        res = X.run_spec(spec, sub(domain))
        rows = rows_by_label(res)
        for lab in ("P2[record]", "P2[table]", "P4[record]", "P4[table]"):
            assert rows[lab]["stale"] == 0, lab
        for r in res["policy_rows"]:
            assert r["stale_unexplained"] == 0, r["label"]
        assert rows["P1"]["stale"] > 0                                  # on a shared DB the per-agent key goes stale
        assert res["scen_row"]["read_mutation_violations"] == 0


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_instrumentation_is_transparent(domain):
    """The instrumented DB and a plain dict DB must give byte-identical output for the same call sequence (S1 order, persistent DB)."""
    db = X.LiveDB(domain, reset_sessions=False)
    plain = copy.deepcopy(X.pristine_data(domain))
    reg = X.tool_registry(domain)
    n = 0
    for s in sub(domain):
        for c in s.calls:
            a, acc = db.execute(c.tool, copy.deepcopy(c.kwargs), write_mode=not c.is_read)
            if acc.changed:
                db.commit_write(acc.changed, ("S", s.sid))
            b = X.invoke_tool(reg, plain, c.tool, copy.deepcopy(c.kwargs))
            assert a == b, (s.sid, c.tool)
            n += 1
    assert n > 400
    assert json.dumps(db.raw) == json.dumps(plain)


@pytest.mark.parametrize("domain", X.DOMAINS)
def test_read_tools_do_not_mutate_db(domain):
    db = X.LiveDB(domain, reset_sessions=False)
    checked = 0
    for s in sub(domain, 25):
        for c in s.calls:
            before = json.dumps(db.raw) if c.is_read else None
            out, acc = db.execute(c.tool, copy.deepcopy(c.kwargs), write_mode=not c.is_read)
            if c.is_read:
                assert json.dumps(db.raw) == before, c.tool
                assert not acc.changed
                checked += 1
            elif acc.changed:
                db.commit_write(acc.changed, ("S", s.sid))
    assert checked > 50


def test_mutations_change_record_output():
    import random
    rng = random.Random(0)
    for dom in X.DOMAINS:
        db = X.LiveDB(dom, reset_sessions=False)
        for table in db.raw:
            keys = list(db.raw[table])
            done = 0
            for k in keys[:40]:
                rec = copy.deepcopy(db.raw[table][k])
                params = X.plan_mutation(rng, dom, table, rec, set())
                if params is None:
                    continue
                before = X.record_image(rec)
                X.apply_mutation(rec, params)
                assert X.record_image(rec) != before, (dom, table, params)
                done += 1
            assert done >= 20, (dom, table)


def test_s0_reexecution_matches_paper_replay():
    """P1 in S0 (a new DB per session, all 1,980 trajectories, file order) must match the hit count of replay() 'global' over the recorded outputs."""
    ev = X.load_tau()
    for dom in X.DOMAINS:
        s = X.replay([e for e in ev if e.share_domain == f"tau::{dom}"], "global")
        rows = rows_by_label(X.run_spec(X.RunSpec(dom, "S0", 0, reset=True, shuffle=False), list(X.load_sessions(dom))))
        assert rows["P1"]["reads"] == s.read_calls
        assert rows["P1"]["served"] == s.verified_hits
        assert rows["P1"]["stale"] == 0
        for lab in ("P2[record]", "P2[table]", "P4[record]", "P4[table]"):
            assert rows[lab]["stale"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))  # does not touch the repository root .pytest_cache
