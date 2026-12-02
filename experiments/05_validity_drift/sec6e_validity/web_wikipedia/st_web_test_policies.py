#!/usr/bin/env python3
"""Unit checks for st_web_policies.py (run: python st_web_test_policies.py)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from st_web_policies import Read, STNone, STTTL, STRev, N_MIN, wilson_lower  # noqa: E402


def rev_step(change_at: float):
    return lambda title, t: (1 if (title == "P" and t >= change_at) else 0)


def run(p, reads, rev_at):
    for r in reads:
        p.on_read(r, rev_at)
    return p.summary()


def test_none_serves_stale():
    s = run(STNone(), [Read(0, "q", "P", "A"), Read(10, "q", "P", "B")], rev_step(5))
    assert (s["hits"], s["stale"]) == (1, 1), s


def test_ttl_windows():
    s = run(STTTL(60, "60s"), [Read(0, "q", "P", "A"), Read(30, "q", "P", "A"), Read(61, "q", "P", "B")], rev_step(50))
    assert (s["hits"], s["stale"], s["execs"]) == (1, 0, 2), s


def test_rev_catches_edit_and_counts_checks():
    reads = [Read(0, "q", "P", "A"), Read(10, "q", "P", "A"), Read(60, "q", "P", "B"), Read(70, "q", "P", "B")]
    s = run(STRev(None, "volatile"), reads, rev_step(50))
    assert (s["hits"], s["stale"], s["rev_checks"], s["bumps"]) == (2, 0, 3, 1), s


def test_rev_misses_unsignalled_change():
    # output changes without a revision (resolution change): the page clock cannot see it
    s = run(STRev(None, "volatile"), [Read(0, "q", "P", "A"), Read(10, "q", "P", "B")], rev_step(1e9))
    assert (s["hits"], s["stale"]) == (1, 1), s


def test_list_volatile_and_site_ttl():
    reads = [Read(0, "l", None, "L"), Read(30, "l", None, "L")]
    assert run(STRev(None, "volatile"), reads, rev_step(1e9))["hits"] == 0
    s = run(STRev(60, "ttl:60s"), reads, rev_step(1e9))
    assert s["hits"] == 1, s
    # a page bump invalidates site-scoped list entries through the hierarchy (state_epoch semantics)
    reads = [Read(0, "l", None, "L"), Read(1, "q", "P", "A"), Read(10, "q", "P", "A2"), Read(20, "l", None, "L")]
    s = run(STRev(60, "ttl:60s"), reads, rev_step(5))
    assert (s["hits"], s["bumps"]) == (0, 1), s


def test_unknown_page_is_global():
    reads = [Read(0, "k", "*", "X"), Read(1, "q", "P", "A"), Read(10, "q", "P", "A2"), Read(20, "k", "*", "X")]
    s = run(STRev(None, "volatile"), reads, rev_step(5))
    assert s["hits"] == 0 and s["rev_checks"] == 1, s  # GLOBAL entry invalidated by the page bump
    s = run(STRev(None, "volatile"), [Read(0, "k", "*", "X"), Read(20, "k", "*", "X")], rev_step(5))
    assert s["hits"] == 1 and s["rev_checks"] == 0, s


def test_audit_detects_and_demotes():
    p = STRev(None, "volatile", audit_p=1.0, theta=0.0, name="a")
    reads = [Read(0, "q", "P", "A", u_audit=0.0), Read(1, "q", "P", "B", u_audit=0.0), Read(2, "q", "P", "B", u_audit=0.0)]
    s = run(p, reads, rev_step(1e9))
    assert (s["hits"], s["stale"], s["audits"], s["audit_detections"]) == (2, 1, 2, 1), s
    p = STRev(None, "volatile", audit_p=1.0, theta=0.0, name="a")
    reads = []
    for i in range(N_MIN + 5):
        reads += [Read(10 * i, f"q{i}", "P", "A"), Read(10 * i + 1, f"q{i}", "P", "A" if i else "B", u_audit=0.0)]
    s = run(p, reads, rev_step(1e9))
    assert "page" in p.demoted and s["hits"] == N_MIN, s  # demoted after N_MIN audits (Wilson LB > 0)
    p = STRev(None, "volatile", audit_p=1.0, theta=0.02, name="a")
    s = run(p, reads, rev_step(1e9))
    assert not p.demoted and s["hits"] == N_MIN + 5, s  # 1/25 mismatches: LB < 2%, keep serving


def test_execution_observes_revision():
    # q2 first executes after the edit: its execution is a change signal for q1's entry on the page
    reads = [Read(0, "q1", "P", "A1"), Read(60, "q2", "P", "B2"), Read(70, "q1", "P", "B1")]
    s = run(STRev(None, "volatile"), reads, rev_step(50))
    assert (s["hits"], s["stale"], s["bumps"]) == (0, 0, 1), s


def test_wilson():
    assert abs(wilson_lower(1, 20) - 0.0089) < 1e-3 and wilson_lower(0, 50) == 0.0
    assert wilson_lower(5, 50) > 0.02 > wilson_lower(1, 25)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
