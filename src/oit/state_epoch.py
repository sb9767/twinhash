#!/usr/bin/env python3
"""Per-resource state epochs for TwinHash reuse validity.

One key structure for every tool, whatever its backend:

    key         = H(tool, tool_version, normalized_args, state_epoch)
    state_epoch = H(epoch components of every scope the call reads)

This module's state epoch directly implements the paper's per-resource state
epoch. It stays on the input side of the two-sided identity, so the output
fingerprint and the OPT are unchanged.

Scopes are hierarchical names ``kind:a/b/c``. Examples::

    "db:tau-retail/users/u123"                 a database record
    "sql:dbbench-17/orders/42", "sql:dbbench-17/orders"   a row, a table
    "fs:django-10914/testbed/django/db"        a directory subtree
    "web:en.wikipedia.org/wiki/Paris"          a web page

Every hierarchy hangs under the root GLOBAL ("*").

Epochs advance through ONE operation, ``bump(scope)``, fed by three sources:

    1. internal writes observed by TwinHash (any agent or session)
    2. external change signals (CDC/binlog, file watch, git commit, ETag, page revision)
    3. time: a TTL is a virtual clock  time:<period> = floor(now / period)

Correctness for hierarchical scopes. A write at scope w must invalidate every
cached read whose read scope r overlaps w (r is an ancestor of w, equal to w,
or a descendant of w):

    r ancestor-or-equal of w : covered by subtree[r]  (bump(w) increments subtree
                               of w and of every ancestor of w)
    r descendant of w        : covered by own[a] for every ancestor a of r
                               (bump(w) increments own[w])

so  epoch(r) = H(subtree[r], own[a] for every proper ancestor a of r).
Writes to disjoint subtrees leave the epoch unchanged.

Safe defaults:
    unknown read scope  -> GLOBAL (any write anywhere invalidates the entry)
    unknown write scope -> GLOBAL (invalidates every entry)
    volatile source (no change signal and no TTL allowed) -> never cacheable

The module is policy-agnostic: a replay decides which events call ``bump``
(e.g. "internal writes only" versus "internal writes + external signals").
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import Iterable, Optional, Sequence

GLOBAL = "*"


def ancestors(scope: str) -> list[str]:
    """Return [GLOBAL, 'kind:', 'kind:a', 'kind:a/b', ..., scope] (root first).

    GLOBAL itself returns [GLOBAL]. A scope without ':' is treated as kind-only.
    """
    if scope in (GLOBAL, "", None):
        return [GLOBAL]
    kind, _, path = scope.partition(":")
    chain = [GLOBAL, kind + ":"]
    if path:
        parts = [p for p in path.split("/") if p != ""]
        for i in range(1, len(parts) + 1):
            chain.append(kind + ":" + "/".join(parts[:i]))
    # de-duplicate while keeping order (e.g. scope == 'kind:')
    seen, out = set(), []
    for s in chain:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def canonical_scope(scope: Optional[str]) -> str:
    """Normalize a scope name; None or '' become GLOBAL."""
    if not scope:
        return GLOBAL
    return ancestors(scope)[-1]


def blake2b128(obj) -> str:
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.blake2b(data.encode("utf-8"), digest_size=16).hexdigest()


class StateEpochs:
    """Logical epochs per scope. Shared by every agent/session that uses one environment.

    Optional environment identity (snapshot, instance):
        An environment instance (a session sandbox, or one shared live database)
        is created from a snapshot (initial DB, repo image, ...). When a snapshot
        is given, a read scope that no write has touched in this instance gets a
        snapshot-level component ("snap", snapshot, scope), so instances created
        from the same snapshot share reuse for untouched state. Once touched, the
        scope's component becomes instance-local ("inst", snapshot, instance, epochs),
        so it is never shared with another instance even if epoch counts coincide.
        A reset creates a new instance (new StateEpochs with a new instance id).
        Without a snapshot the epoch is exactly the plain epoch digest (unchanged
        behaviour).
    """

    def __init__(self, snapshot: Optional[str] = None, instance: Optional[str] = None) -> None:
        self.subtree: dict[str, int] = defaultdict(int)
        self.own: dict[str, int] = defaultdict(int)
        self.bumps = 0
        self.snapshot = snapshot
        self.instance = instance if instance is not None else "live"

    def bump(self, scope: Optional[str]) -> None:
        """Record one write (internal) or one change signal (external) at ``scope``."""
        s = canonical_scope(scope)
        chain = ancestors(s)
        for a in chain:
            self.subtree[a] += 1
        self.own[s] += 1
        self.bumps += 1

    def bump_many(self, scopes: Iterable[Optional[str]]) -> None:
        for s in set(canonical_scope(x) for x in scopes):
            self.bump(s)

    def components(self, read_scope: Optional[str]) -> list:
        r = canonical_scope(read_scope)
        chain = ancestors(r)
        comps = [["sub", r, self.subtree[r]]]
        for a in chain[:-1]:  # proper ancestors, GLOBAL included
            comps.append(["own", a, self.own[a]])
        return comps

    def epoch(
        self,
        read_scopes: Sequence[Optional[str]],
        now: Optional[float] = None,
        ttl_s: Optional[float] = None,
    ) -> str:
        """State epoch for a read of ``read_scopes``; optional TTL clock."""
        scopes = sorted(set(canonical_scope(s) for s in (read_scopes or [GLOBAL])))
        comps = []
        for s in scopes:
            cs = self.components(s)
            if self.snapshot is None:
                comps.extend(cs)
            elif all(c[2] == 0 for c in cs):
                comps.append(["snap", self.snapshot, s])
            else:
                comps.append(["inst", self.snapshot, self.instance, cs])
        if ttl_s is not None:
            if now is None:
                raise ValueError("ttl_s requires now")
            comps.append(["time", float(ttl_s), math.floor(float(now) / float(ttl_s))])
        return blake2b128(comps)


def make_key(tool: str, tool_version: str, normalized_args, state_epoch: str) -> str:
    """Input-side key of the two-sided identity (BLAKE2b-128)."""
    return blake2b128(["key", tool, tool_version, normalized_args, state_epoch])


def _self_test() -> None:
    c = StateEpochs()
    row1 = "db:shop/users/u1"
    row2 = "db:shop/users/u2"
    table = "db:shop/users"
    other = "db:shop/orders/o9"

    t_row1 = c.epoch([row1])
    t_row2 = c.epoch([row2])
    t_table = c.epoch([table])
    t_other = c.epoch([other])
    t_glob = c.epoch([GLOBAL])

    c.bump(row1)  # row write
    assert c.epoch([row1]) != t_row1, "row write must invalidate the row reader"
    assert c.epoch([table]) != t_table, "row write must invalidate the table reader"
    assert c.epoch([GLOBAL]) != t_glob, "row write must invalidate the global reader"
    assert c.epoch([row2]) == t_row2, "row write must not invalidate a sibling row"
    assert c.epoch([other]) == t_other, "row write must not invalidate another table"

    t_row2, t_other = c.epoch([row2]), c.epoch([other])
    c.bump(table)  # coarse (table-wide) write
    assert c.epoch([row2]) != t_row2, "table write must invalidate rows under it"
    assert c.epoch([other]) == t_other, "table write must not touch another table"

    t_other = c.epoch([other])
    c.bump(None)  # unknown write scope -> GLOBAL
    assert c.epoch([other]) != t_other, "unknown write must invalidate everything"

    # multiple scopes: order-independent
    assert c.epoch([row1, other]) == c.epoch([other, row1])

    # TTL clock
    a = c.epoch([row2], now=100.0, ttl_s=60.0)
    b = c.epoch([row2], now=119.0, ttl_s=60.0)
    d = c.epoch([row2], now=121.0, ttl_s=60.0)
    assert a == b and a != d, "TTL epoch must change only across period boundaries"

    # environment snapshots: two sandboxes created from the same snapshot
    a_env = StateEpochs(snapshot="tau-retail@v0", instance="s1")
    b_env = StateEpochs(snapshot="tau-retail@v0", instance="s2")
    assert a_env.epoch([row1]) == b_env.epoch([row1]), "untouched scopes share across instances"
    a_env.bump(row1)
    assert a_env.epoch([row1]) != b_env.epoch([row1]), "a written scope becomes instance-local"
    assert a_env.epoch([row2]) == b_env.epoch([row2]), "untouched sibling still shares"
    b_env.bump(row1)
    assert a_env.epoch([row1]) != b_env.epoch([row1]), "equal epoch counts in two instances must not collide"
    other_snap = StateEpochs(snapshot="tau-retail@v1", instance="s1")
    assert other_snap.epoch([row2]) != b_env.epoch([row2]), "different snapshots never share"
    plain = StateEpochs()
    assert plain.epoch([row2]) == StateEpochs().epoch([row2]), "no snapshot = plain behaviour"

    assert ancestors("fs:inst/testbed/a/b.py") == [
        GLOBAL, "fs:", "fs:inst", "fs:inst/testbed", "fs:inst/testbed/a", "fs:inst/testbed/a/b.py"]
    assert canonical_scope("") == GLOBAL
    print("state_epoch self-test: OK")


if __name__ == "__main__":
    _self_test()
