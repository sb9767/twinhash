#!/usr/bin/env python3
"""ST-web clock policies. Every validity decision goes through oit/state_epoch.py:

    key         = make_key(TOOL, TOOL_VERSION, {"q": query}, state_epoch)
    state_epoch = StateEpochs.epoch(read_scopes, now, ttl_s)

and every invalidation is StateEpochs.bump(scope) (change signal) or the TTL clock.

Policies
  ST-none            token of GLOBAL, never bumped -> argument-only reuse
  ST-ttl[P]          token of GLOBAL + TTL clock floor(now / P)
  ST-rev[list=ttl:L] page results read scope web:en.wikipedia.org/wiki/<Title>. Before a lookup of a
                     query whose scope is known, one revision check (the signal, e.g. prop=info
                     lastrevid) compares the page's current revision with the last one seen for that
                     scope; a difference -> bump(scope). List results ('No search results found.')
                     read the site scope web:en.wikipedia.org with a TTL clock of period L (the site
                     scope is also bumped, through the hierarchy, by every page bump).
  ST-rev[list=volatile]  list results are never cached.
  ST-rev+audit[p,theta]  ST-rev[list=volatile] + sampled audit: each served hit is re-executed off the
                     critical path with probability p (the hit is still served) and the fingerprints
                     compared. A mismatch is an external change signal: bump(scope) and store the fresh
                     output. Demotion: once a result class (page / list) has >= N_MIN audits and the
                     95% Wilson lower bound of its audited mismatch rate exceeds theta (the tolerated
                     stale rate), the class is demoted to volatile for the rest of the run.
  An execution also observes the page revision it read; if it differs from the last one seen for
  that scope, that is a change signal too (bump), so entries of other queries on the page die.

A read carries the output a fresh execution would return at that moment (truth). A hit is stale
when the served output differs from it. Counters are kept per phase (e.g. 'july' / 'now').
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oit.state_epoch import GLOBAL, StateEpochs, make_key  # noqa: E402  (the unified module, read-only)
from st_web_common import TOOL, TOOL_VERSION, SITE_SCOPE, page_scope  # noqa: E402

N_MIN = 10       # minimum audits of a class before a demotion decision
Z95 = 1.959964


def wilson_lower(m: int, n: int, z: float = Z95) -> float:
    """Lower end of the Wilson score interval of a binomial proportion m/n."""
    if n == 0:
        return 0.0
    p = m / n
    den = 1 + z * z / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den

HOUR, DAY, WEEK = 3600.0, 86400.0, 7 * 86400.0


@dataclass
class Read:
    t: float                 # seconds (absolute or synthetic timeline)
    q: str                   # normalized query (the tool argument)
    page: Optional[str]      # article this read resolves to (None: list result)
    truth: str               # output identity a fresh execution returns at t
    phase: str = "all"
    u_audit: float = 1.0     # common random number for audit sampling


RevAt = Callable[[str, float], object]  # (title, t) -> revision identifier current at t


class Policy:
    def __init__(self, name: str):
        self.name = name
        self.clocks = StateEpochs()
        self.cache: dict[str, str] = {}
        self.c: dict = defaultdict(lambda: defaultdict(int))

    # -- helpers -------------------------------------------------------------------------------
    def _key(self, q: str, token: str) -> str:
        return make_key(TOOL, TOOL_VERSION, {"q": q}, token)

    def _count(self, r: Read, **kv) -> None:
        for k, v in kv.items():
            self.c[r.phase][k] += v
            self.c["_total"][k] += v

    def _serve_or_exec(self, r: Read, key: str) -> Optional[str]:
        """Serve if cached (returns served identity) else execute and insert (returns None)."""
        self._count(r, reads=1)
        if key in self.cache:
            served = self.cache[key]
            stale = int(served != r.truth)
            self._count(r, hits=1, stale=stale)
            return served
        self._count(r, execs=1)
        self.cache[key] = r.truth
        return None

    def on_read(self, r: Read, rev_at: RevAt) -> None:
        raise NotImplementedError

    def summary(self, phase: str = "_total") -> dict:
        c = self.c[phase]
        reads, hits, stale = c["reads"], c["hits"], c["stale"]
        return {"policy": self.name, "phase": phase, "reads": reads, "hits": hits,
                "hit_rate": hits / reads if reads else float("nan"), "stale": stale,
                "stale_rate": stale / hits if hits else 0.0,
                "stale_per_1k_reads": 1000.0 * stale / reads if reads else float("nan"),
                "execs": c["execs"], "rev_checks": c["rev_checks"], "bumps": c["bumps"],
                "audits": c["audits"], "audit_detections": c["audit_detections"],
                "demoted_classes": ",".join(sorted(getattr(self, "demoted", set())))}


class STNone(Policy):
    def __init__(self):
        super().__init__("ST-none")

    def on_read(self, r: Read, rev_at: RevAt) -> None:
        self._serve_or_exec(r, self._key(r.q, self.clocks.epoch([GLOBAL])))


class STTTL(Policy):
    def __init__(self, period_s: float, label: str):
        super().__init__(f"ST-ttl[{label}]")
        self.period = period_s

    def on_read(self, r: Read, rev_at: RevAt) -> None:
        self._serve_or_exec(r, self._key(r.q, self.clocks.epoch([GLOBAL], now=r.t, ttl_s=self.period)))


class STRev(Policy):
    """Page results: page scope + revision-check signal. List results: site scope with TTL
    (list_ttl_s) or volatile (list_ttl_s=None)."""

    def __init__(self, list_ttl_s: Optional[float], label: str, audit_p: float = 0.0,
                 theta: Optional[float] = None, name: Optional[str] = None):
        super().__init__(name or f"ST-rev[list={label}]")
        self.list_ttl = list_ttl_s
        self.scope_of: dict[str, Optional[str]] = {}   # query -> read scope learned at execution
        self.title_of: dict[str, Optional[str]] = {}   # query -> article title (None: list)
        self.last_rev: dict[str, object] = {}          # scope -> last revision seen by a check/exec
        self.audit_p, self.theta = audit_p, theta
        self.cls_audits: dict[str, int] = defaultdict(int)
        self.cls_mm: dict[str, int] = defaultdict(int)
        self.demoted: set[str] = set()

    def _token(self, scope: str, t: float) -> str:
        if scope == SITE_SCOPE:
            return self.clocks.epoch([SITE_SCOPE], now=t, ttl_s=self.list_ttl)
        return self.clocks.epoch([scope])  # page scope, or GLOBAL for an unknown page

    def _learn(self, r: Read, rev_at: RevAt) -> Optional[str]:
        """Scope of the output just produced by an execution at r (None = volatile).
        r.page == '*' means the page is unknown -> GLOBAL (state_epoch's safe default: any bump
        anywhere invalidates the entry; no revision check is possible)."""
        if r.page is None:
            scope = SITE_SCOPE if self.list_ttl is not None else None
        elif r.page == GLOBAL:
            scope = GLOBAL
        else:
            scope = page_scope(r.page)
            cur = rev_at(r.page, r.t)                    # the execution observes the revision it read
            if scope in self.last_rev and self.last_rev[scope] != cur:
                self.clocks.bump(scope)                  # ... which is itself a change signal for the
                self._count(r, bumps=1)                  # entries of other queries on this page
            self.last_rev[scope] = cur
        self.scope_of[r.q] = scope
        self.title_of[r.q] = r.page
        return scope

    def on_read(self, r: Read, rev_at: RevAt) -> None:
        cls = "list" if (self.title_of.get(r.q, r.page) is None) else "page"
        known = r.q in self.scope_of
        scope = self.scope_of.get(r.q)
        if cls in self.demoted or (known and scope is None):
            # volatile: always execute, never cache
            self._count(r, reads=1, execs=1)
            self._learn(r, rev_at)
            return
        if known and scope not in (SITE_SCOPE, GLOBAL):
            title = self.title_of[r.q]
            cur = rev_at(title, r.t)
            self._count(r, rev_checks=1)
            if cur != self.last_rev.get(scope):
                self.clocks.bump(scope)
                self._count(r, bumps=1)
                self.last_rev[scope] = cur
        if known:
            key = self._key(r.q, self._token(scope, r.t))
            if key in self.cache:
                served = self._serve_or_exec(r, key)
                self._audit(r, scope, cls, served)
                return
        # miss: execute, learn the scope of this output, insert under the token of that scope
        self._count(r, reads=1, execs=1)
        scope = self._learn(r, rev_at)
        if scope is not None:
            self.cache[self._key(r.q, self._token(scope, r.t))] = r.truth

    def _audit(self, r: Read, scope: str, cls: str, served: str) -> None:
        if not self.audit_p or r.u_audit >= self.audit_p:
            return
        self._count(r, audits=1)
        self.cls_audits[cls] += 1
        if served != r.truth:
            self._count(r, audit_detections=1)
            self.cls_mm[cls] += 1
            self.clocks.bump(scope)                      # external change signal
            self._count(r, bumps=1)
            self.cache[self._key(r.q, self._token(scope, r.t))] = r.truth
        if (self.theta is not None and self.cls_audits[cls] >= N_MIN
                and wilson_lower(self.cls_mm[cls], self.cls_audits[cls]) > self.theta):
            self.demoted.add(cls)


def build_policies(ttls: list[tuple[float, str]], list_ttl: tuple[float, str] = (DAY, "ttl:1d"),
                   audits: list[tuple[float, Optional[float]]] = ((0.1, 0.02),)) -> list[Policy]:
    pols: list[Policy] = [STNone()]
    pols += [STTTL(p, lab) for p, lab in ttls]
    pols += [STRev(list_ttl[0], list_ttl[1]), STRev(None, "volatile")]
    for p, th in audits:
        th_lab = "none" if th is None else f"{th:g}"
        pols.append(STRev(None, "volatile", audit_p=p, theta=th,
                          name=f"ST-rev+audit[p={p:g},theta={th_lab}]"))
    return pols
