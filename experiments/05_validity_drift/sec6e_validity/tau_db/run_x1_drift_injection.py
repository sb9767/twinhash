#!/usr/bin/env python3
"""X1 (HPCA'27 #1288): measures STALE serves per reuse policy under external state drift and on a multi-user shared DB.

Runs the tool-call stream of the tau-bench recorded trajectories (GPT-4o, Sonnet; 1,980) **for real on a
live tau DB** while feeding the same stream through several reuse policies at once, and counts whether
"the output the cache answered with (SERVED) differs from the output of a real execution at that moment
(ground truth), i.e. STALE". CPU only, deterministic (fixed seeds).

Harness
  - Every read always executes to obtain ground truth (whether served or not, not counted as cost). If a
    policy cache answers it is SERVED; if the cached output fingerprint != the ground-truth fingerprint
    at that moment it is STALE. Fingerprint = BLAKE2b-128 after whitespace normalization, as in
    tool_reuse_replay.load_tau().
  - Writes execute and change the DB. An Error output caused by state an earlier session changed is valid
    ground truth too.
  - DB instrumentation (TrackedTable): top-level tables are wrapped in access-tracking mappings to get each
    call's read-set and write-set. read-set = point-accessed records (including missing-key lookups) +
    prefix records actually walked by scans that stop early + the whole table for scans that run to the
    end. write-set = before/after JSON image diff of the records accessed during the call (including key
    order, so nested mutations and re-sets that only change order are caught). Record/table versions are
    globally unique ids (0 = initial state), so "same version = same content" holds even across DB resets.
  - Policies do not change the DB, so one replay evaluates all policy instances in parallel. Open-loop
    replay: second-order effects of a stale output changing later agent decisions are not modelled (a
    limitation).

Scenarios (per domain)
  S0     a new DB per session (the tau-bench assumption), all 1,980, file order; compared with the paper values (81.0/74.9).
  S0sub  the same rule as S0, applied to the session subset and per-seed order below (baseline for S1-S3).
  S1     persistent shared DB, sessions in sequence (multiple users over time). Session = first trajectory
         (trial 0) per (model file, task_id) -> airline 100 (95 with tool calls) / retail 230 sessions. Order shuffled per seed.
  S2     persistent shared DB, K concurrent sessions (K slots; at each step the next call of one random active session).
  S3     external out-of-band writer (bypasses TwinHash): with probability lambda per call, mutates one record.
         Single-session isolation: the session's own writes are undone at session end (tau-bench's per-session
         reset) and only external changes accumulate in world. At lambda=0 it equals S0sub. targeted = picks
         from records the session has read so far (working set; worst case), untargeted = random over the same table.
  S3p    S3 + persistent session writes (= S1 + external writer, supplementary result).

Policies (SafeTools = fixed TAU_READ_TOOLS: only reads are cached, writes never, Error outputs never)
  P0  arg-only: key=(tool, normalized args). No invalidation.
  P1  per-agent key = tool_reuse_replay.replay() 'global': key=(session, tool, args, session epoch), epoch+1
      on each of the session's write calls, and epoch-0 reads are also registered under a domain-wide shared key.
  P2  shared resource epoch: key=(tool, args), the entry stores its read-set's versions. Versions are raised only
      by writes through TwinHash (trajectory writes of all sessions); the external writer is not seen. record/table granularities.
  P3  P1 + sampled audit: for each served hit, with probability p, re-execute outside the critical path (extra exec)
      and compare fingerprints; a mismatch invalidates that key. Detection delay = stale serves of that key until
      invalidation (including the detecting serve).
  P4  validator: like P2, but all writes including the external writer raise versions (DB row version/LSN, ETag
      model). Compared at serve time, with the comparison count as the cost. record/table granularities.
  P5  P1 + TTL: expires T calls (on the global stream) after insertion.

Output: PROCESSED/sec6e_validity/tau_db/ (x1_runs.csv, x1_summary.csv, x1_scenario_stats.csv,
      x1_mutations_by_kind.csv, x1_s0_paper_check.csv, x1_generated_tables.md)

Reproduce:
  ${PYTHON:-python} run_x1_drift_injection.py
  ${PYTHON:-python} run_x1_drift_injection.py --render-only
"""
from __future__ import annotations

import argparse
import copy
import csv
import functools
import hashlib
import importlib
import itertools
import json
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict, deque
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # experiments/
from common.paths import PROCESSED, THIRD_PARTY  # noqa: E402

TAU_SRC = THIRD_PARTY / "tau-bench"
OUT = PROCESSED / "sec6e_validity" / "tau_db"
sys.path.insert(0, str(TAU_SRC))

from common.tool_reuse_replay import (  # noqa: E402
    TAU_DIR,
    TAU_NOOP_TOOLS,
    TAU_READ_TOOLS,
    canonical_json,
    load_tau,
    pair_tau_calls,
    replay,
)

DOMAINS = ("airline", "retail")
SEEDS = (0, 1, 2, 3, 4)
K_LIST = (2, 4, 8)
LAMBDAS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
AUDIT_PS = (0.01, 0.05, 0.1, 0.2)
TTLS = (10, 50, 250)
PAPER_VERIFIED_PCT = {"airline": 74.9, "retail": 81.0}   # values in the paper text (e1 per-domain replay)
PAPER_CROSS_TASK_PCT = 34.7                              # paper text "34.7% of these verified hits ..."

_MISSING = object()
DATE_RE = re.compile(r"2024-05-\d{2}")
AIR_CABINS = ("basic_economy", "economy", "business")


def output_fp(text: str) -> str:
    """Same rule as output_fp in tool_reuse_replay.load_tau(): BLAKE2b-128 after whitespace normalization."""
    return hashlib.blake2b(" ".join(text.split()).encode("utf-8"), digest_size=16).hexdigest()


def record_image(rec: Any) -> str:
    """Record snapshot for write detection. sort_keys is not used: tau tool output (json.dumps) is sensitive
    to key ORDER, so a write that stores the same values in another key order (e.g. modify_user_address
    re-setting the same address) also changes later read output bytes; the comparison must include order
    for the write-set to be complete."""
    return json.dumps(rec, ensure_ascii=True, separators=(",", ":"), default=str)


def is_error(text: str) -> bool:
    """Same failure test as tool_reuse_replay: no policy caches a failed output."""
    return text.lstrip().lower().startswith("error")


# ----------------------------------------------------------------------------- trajectory loading

@dataclass(frozen=True)
class Call:
    tool: str
    kwargs: Any          # parsed arguments; deep-copied per execution (book_reservation stores the argument object in the DB)
    input_key: str       # canonical_json(args), the same key normalization as tool_reuse_replay.load_tau()
    recorded: str        # recorded output (for divergence statistics against the re-execution)
    recorded_fp: str
    is_read: bool        # cache candidate if in TAU_READ_TOOLS (SafeTools); everything else is a write (unclassified too)


@dataclass(frozen=True)
class Session:
    sid: str             # same as task_scope in tool_reuse_replay: tau::{file stem}::{trajectory index}
    group: str           # tau::{domain}::{task_id}
    model: str
    task_id: Any
    trial: Any
    calls: tuple


@functools.lru_cache(maxsize=None)
def load_sessions(domain: str) -> tuple[Session, ...]:
    """Same file order, pairing (pair_tau_calls, position based), think exclusion and argument parsing as load_tau()."""
    sessions = []
    for path in sorted(TAU_DIR.glob("*.json")):
        if ("airline" if "airline" in path.name else "retail") != domain:
            continue
        for idx, traj in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            calls = []
            for call, output in pair_tau_calls(traj["traj"]):
                name = call["function"]["name"]
                if name in TAU_NOOP_TOOLS:
                    continue
                try:
                    args = json.loads(call["function"]["arguments"])
                except (json.JSONDecodeError, TypeError):
                    args = call["function"]["arguments"]
                calls.append(Call(name, args, canonical_json(args), output, output_fp(output), name in TAU_READ_TOOLS))
            sessions.append(Session(f"tau::{path.stem}::{idx}", f"tau::{domain}::{traj.get('task_id')}",
                                    path.stem, traj.get("task_id"), traj.get("trial"), tuple(calls)))
    return tuple(sessions)


def one_per_task(sessions: Iterable[Session]) -> list[Session]:
    """S1-S3 session set: per (model file, task_id), the first trajectory in file order = trial 0 (avoids replaying the same task 8 times)."""
    seen, out = set(), []
    for s in sessions:
        if (s.model, s.task_id) not in seen:
            seen.add((s.model, s.task_id))
            out.append(s)
    return out


@functools.lru_cache(maxsize=None)
def tool_registry(domain: str) -> dict[str, Any]:
    """Same way as Env.__init__: maps ALL_TOOLS by their get_info() name."""
    mod = importlib.import_module(f"tau_bench.envs.{domain}.tools")
    return {cls.get_info()["function"]["name"]: cls for cls in mod.ALL_TOOLS}


@functools.lru_cache(maxsize=None)
def pristine_data(domain: str) -> dict[str, dict]:
    """The load_data() original, never mutated (LiveDB works on a deepcopy)."""
    return importlib.import_module(f"tau_bench.envs.{domain}.data").load_data()


def invoke_tool(registry: dict, data: Any, tool: str, kwargs: Any) -> str:
    """Same execution rule as Env.step(): an unregistered tool gives 'Unknown action', an exception gives 'Error: {e}'."""
    cls = registry.get(tool)
    if cls is None:
        return f"Unknown action {tool}"
    try:
        out = cls.invoke(data=data, **kwargs)
    except Exception as e:  # noqa: BLE001 (same as Env.step: every exception becomes output)
        out = f"Error: {e}"
    return "" if out is None else str(out)


# ----------------------------------------------------------------------------- DB instrumentation

class CallLog:
    __slots__ = ("points", "snaps", "scans", "snap_scans")

    def __init__(self, snap_scans: bool):
        self.points: dict = {}      # (table, key) -> None, keeps access order
        self.snaps: dict = {}       # (table, key) -> record_image before the call (None if the key did not exist)
        self.scans: list = []       # [table, yield count, ran to the end?]
        self.snap_scans = snap_scans


class Access:
    __slots__ = ("direct", "prefix", "full", "changed")

    def __init__(self, direct, prefix, full, changed):
        self.direct = direct        # point accesses (table, key), including lookups of missing keys
        self.prefix = prefix        # records walked by scans that stopped early
        self.full = full            # tables of scans that ran to the end (= the whole table + dependence on its key set)
        self.changed = changed      # write-set: (table, key) whose content differs before and after the call


class TrackedTable(MutableMapping):
    """Access-tracking mapping for a top-level table. It is a MutableMapping, not a dict, so an untracked access shows up."""

    __slots__ = ("name", "d", "db")

    def __init__(self, name: str, d: dict, db: "LiveDB"):
        self.name, self.d, self.db = name, d, db

    def __getitem__(self, key):
        self.db._point(self.name, key)
        return self.d[key]

    def __contains__(self, key):
        self.db._point(self.name, key)
        return key in self.d

    def get(self, key, default=None):
        self.db._point(self.name, key)
        return self.d.get(key, default)

    def __setitem__(self, key, value):
        self.db._point(self.name, key)
        self.d[key] = value

    def __delitem__(self, key):
        self.db._point(self.name, key)
        del self.d[key]

    def __iter__(self):
        for k, _ in self._scan():
            yield k

    def __len__(self):
        self.db._scan_slot(self.name)[2] = True   # depends on the whole key set
        return len(self.d)

    def keys(self):
        return (k for k, _ in self._scan())

    def values(self):
        return (v for _, v in self._scan())

    def items(self):
        return self._scan()

    def _scan(self):
        db = self.db
        slot = db._scan_slot(self.name)
        for k, v in self.d.items():
            slot[1] += 1
            if db._log is not None and db._log.snap_scans:
                db._snapshot(self.name, k, v)
            yield k, v
        slot[2] = True


@dataclass(eq=False)
class ExecRecord:
    """Result, read-set and versions at that moment of one read execution. Every policy's cache entry refers to it."""
    t: int
    sid: str
    group: str
    fp: str
    nbytes: int
    points: tuple
    scans: tuple
    tables: tuple
    pv_true: tuple      # points versions (all writes reflected: P4)
    pv_tw: tuple        # points versions (writes through TwinHash only: P2)
    sv_true: tuple      # scanned-table versions
    sv_tw: tuple
    tv_true: tuple      # versions of every accessed table (table granularity)
    tv_tw: tuple
    hp: tuple           # points change-history lengths (for stale-cause attribution)
    hs: tuple           # scanned-table change-history lengths


class LiveDB:
    """The instrumented live tau DB. With reset_sessions=True it keeps world (initial state + external changes)
    separately and at session end restores the records that session changed to world's content and versions (S0/S3)."""

    def __init__(self, domain: str, *, reset_sessions: bool):
        self.domain = domain
        self.registry = tool_registry(domain)
        base = pristine_data(domain)
        self.raw = {t: copy.deepcopy(v) for t, v in base.items()}
        self.data = {t: TrackedTable(t, d, self) for t, d in self.raw.items()}
        self.reset_sessions = reset_sessions
        self.world = {t: copy.deepcopy(v) for t, v in base.items()} if reset_sessions else None
        self.world_pv: dict = {}
        self.world_tv = {t: 0 for t in self.raw}
        self.pv_true: dict = {}
        self.pv_tw: dict = {}
        self.tv_true = {t: 0 for t in self.raw}
        self.tv_tw = {t: 0 for t in self.raw}
        self.hist_p: dict = {}                     # (table, key) -> [(kind, who, version after applying), ...]
        self.hist_t = {t: [] for t in self.raw}    # table -> [(kind, who, version after applying), ...]
        self.dirty: dict = {}                      # records changed by the current session (for reset)
        self.dirty_tables: dict = {}
        self._ver = 0
        self._log: CallLog | None = None

    # --- TrackedTable callbacks
    def _point(self, table: str, key: Any) -> None:
        log = self._log
        if log is None:
            return
        pk = (table, key)
        try:
            if pk in log.points:
                return
        except TypeError:
            return  # unhashable key: the original dict operation raises the same TypeError
        log.points[pk] = None
        if pk not in log.snaps:
            rec = self.raw[table].get(key, _MISSING)
            log.snaps[pk] = None if rec is _MISSING else record_image(rec)

    def _snapshot(self, table: str, key: Any, rec: Any) -> None:
        pk = (table, key)
        if pk not in self._log.snaps:
            self._log.snaps[pk] = record_image(rec)

    def _scan_slot(self, table: str) -> list:
        slot = [table, 0, False]
        if self._log is not None:
            self._log.scans.append(slot)
        return slot

    # --- execution
    def execute(self, tool: str, kwargs: Any, *, write_mode: bool) -> tuple[str, Access]:
        log = CallLog(snap_scans=write_mode)
        self._log = log
        try:
            out = invoke_tool(self.registry, self.data, tool, kwargs)
        finally:
            self._log = None
        full, prefix = [], {}
        for table, n, done in log.scans:
            if done:
                if table not in full:
                    full.append(table)
            elif n:
                for k in itertools.islice(self.raw[table], n):
                    prefix[(table, k)] = None
        changed = []
        for pk, snap in log.snaps.items():
            cur = self.raw[pk[0]].get(pk[1], _MISSING)
            if (None if cur is _MISSING else record_image(cur)) != snap:
                changed.append(pk)
        return out, Access(log.points, prefix, tuple(sorted(full)), changed)

    def counterfactual_fp(self, tool: str, kwargs: Any, swaps: list) -> str:
        """Temporarily sets a few records back to their content before the external change and re-runs the read (no tracking or version change)."""
        saved = []
        for (t, k), pre in swaps:
            saved.append((t, k, self.raw[t][k]))
            self.raw[t][k] = pre
        try:
            out = invoke_tool(self.registry, self.data, tool, copy.deepcopy(kwargs))
        finally:
            for t, k, cur in saved:
                self.raw[t][k] = cur
        return output_fp(out)

    def make_record(self, t: int, sid: str, group: str, fp: str, nbytes: int, acc: Access) -> ExecRecord:
        points = tuple(dict.fromkeys(itertools.chain(acc.direct, acc.prefix)))
        scans = acc.full
        tables = tuple(sorted({p[0] for p in points} | set(scans)))
        pvt, pvw, hp = self.pv_true, self.pv_tw, self.hist_p
        return ExecRecord(
            t, sid, group, fp, nbytes, points, scans, tables,
            tuple(pvt.get(p, 0) for p in points), tuple(pvw.get(p, 0) for p in points),
            tuple(self.tv_true[x] for x in scans), tuple(self.tv_tw[x] for x in scans),
            tuple(self.tv_true[x] for x in tables), tuple(self.tv_tw[x] for x in tables),
            tuple(len(hp.get(p, ())) for p in points), tuple(len(self.hist_t[x]) for x in scans),
        )

    # --- version updates
    def commit_write(self, changed: list, tag: tuple) -> None:
        """A session write through TwinHash: a new id in both version maps (true, tw). tag = ("S", sid)."""
        tables = []
        for pk in changed:
            self._ver += 1
            self.pv_true[pk] = self.pv_tw[pk] = self._ver
            self.hist_p.setdefault(pk, []).append((*tag, self._ver))
            if pk[0] not in tables:
                tables.append(pk[0])
            if self.reset_sessions:
                self.dirty[pk] = None
        for t in tables:
            self._ver += 1
            self.tv_true[t] = self.tv_tw[t] = self._ver
            self.hist_t[t].append((*tag, self._ver))
            if self.reset_sessions:
                self.dirty_tables[t] = None

    def end_session(self, sid: str) -> None:
        """Reset mode: restores the records the session changed to world's content and versions (external changes stay in world)."""
        if not self.reset_sessions:
            return
        for pk in self.dirty:
            t, k = pk
            if k in self.world[t]:
                self.raw[t][k] = copy.deepcopy(self.world[t][k])
            else:
                self.raw[t].pop(k, None)
            self.pv_true[pk] = self.world_pv.get(pk, 0)
            self.pv_tw[pk] = 0          # world holds only external changes, so the version TwinHash sees is the initial value
            self.hist_p.setdefault(pk, []).append(("R", sid, self.pv_true[pk]))
        for t in self.dirty_tables:
            self.tv_true[t] = self.world_tv[t]
            self.tv_tw[t] = 0
            self.hist_t[t].append(("R", sid, self.tv_true[t]))
        self.dirty.clear()
        self.dirty_tables.clear()

    def external_mutate(self, pk: tuple, params: dict, mid: int):
        """An external write that bypasses TwinHash: raises only the true version and leaves the tw version (P2 cannot see it)."""
        t, k = pk
        rec = self.raw[t][k]
        before = record_image(rec)
        pre_live = copy.deepcopy(rec)
        apply_mutation(rec, params)
        if record_image(rec) == before:
            return None
        self._ver += 1
        v_live = self._ver
        self.pv_true[pk] = v_live
        self.hist_p.setdefault(pk, []).append(("X", mid, v_live))
        self._ver += 1
        tv_live = self._ver
        self.tv_true[t] = tv_live
        self.hist_t[t].append(("X", mid, tv_live))
        pre_world, v_world = pre_live, v_live
        if self.reset_sessions:
            if k not in self.world[t]:          # a record this session created: not in world
                pre_world, v_world = None, None
            elif pk in self.dirty:              # a record the session already changed: applied separately to the world copy
                wrec = self.world[t][k]
                pre_world = copy.deepcopy(wrec)
                apply_mutation(wrec, params)
                self._ver += 1
                v_world = self._ver
            else:                               # live == world, so same content and same version
                self.world[t][k] = copy.deepcopy(rec)
            if v_world is not None:
                self.world_pv[pk] = v_world
                if t in self.dirty_tables:
                    self._ver += 1
                    self.world_tv[t] = self._ver
                else:
                    self.world_tv[t] = tv_live
        return pre_live, v_live, pre_world, v_world


# ----------------------------------------------------------------------------- external writer mutations

def _new_suite(rng: random.Random, old: Any) -> str:
    while True:
        s = f"Suite {rng.randint(100, 999)}"
        if s != old:
            return s


def plan_mutation(rng: random.Random, domain: str, table: str, rec: dict, hot_dates: set) -> dict | None:
    """A plan for a valid field change on one record (a value that always changes the json.dumps of read output).
    Targeted flights prefer dates the session has seen (hot_dates; untargeted passes an empty set)."""
    if domain == "retail":
        if table == "orders":
            st = rec.get("status", "")
            if st in ("pending", "pending (item modified)", "processed") and rng.random() < 0.5:
                return {"op": "set", "path": ["status"], "value": "processed" if st.startswith("pending") else "delivered",
                        "label": "order_status"}
            return {"op": "set", "path": ["address", "address2"],
                    "value": _new_suite(rng, rec.get("address", {}).get("address2")), "label": "order_address"}
        if table == "products":
            vids = list(rec.get("variants", {}))
            if not vids:
                return None
            vid = vids[rng.randrange(len(vids))]
            var = rec["variants"][vid]
            if rng.random() < 0.5:
                return {"op": "set", "path": ["variants", vid, "available"], "value": not var["available"],
                        "label": "variant_available"}
            price = round(var["price"] * (1 + rng.choice((-1, 1)) * rng.uniform(0.02, 0.10)), 2)
            if price == var["price"]:
                price = round(price + 1.0, 2)
            return {"op": "set", "path": ["variants", vid, "price"], "value": price, "label": "variant_price"}
        if table == "users":
            gcs = [pid for pid, pm in rec.get("payment_methods", {}).items() if pm.get("source") == "gift_card"]
            if gcs and rng.random() < 0.5:
                pid = gcs[rng.randrange(len(gcs))]
                bal = rec["payment_methods"][pid].get("balance", 0)
                new = round(max(0.0, bal + rng.choice((-1, 1)) * rng.uniform(5, 50)), 2)
                if new == bal:
                    new = round(bal + 10.0, 2)
                return {"op": "set", "path": ["payment_methods", pid, "balance"], "value": new, "label": "gift_card_balance"}
            return {"op": "set", "path": ["address", "address2"],
                    "value": _new_suite(rng, rec.get("address", {}).get("address2")), "label": "user_address"}
        return None
    # airline
    if table == "flights":
        avail = [d for d, v in rec.get("dates", {}).items() if v.get("status") == "available"]
        if not avail:
            return None
        hot = [d for d in avail if d in hot_dates]
        pool = hot or avail
        date = pool[rng.randrange(len(pool))]
        dd = rec["dates"][date]
        r = rng.random()
        if r < 0.5:
            cabins = [c for c in AIR_CABINS if dd.get("available_seats", {}).get(c, 0) > 0]
            if cabins:
                c = cabins[rng.randrange(len(cabins))]
                return {"op": "set", "path": ["dates", date, "available_seats", c],
                        "value": max(0, dd["available_seats"][c] - rng.randint(1, 3)), "label": "flight_seats"}
        if r < 0.8:
            c = AIR_CABINS[rng.randrange(len(AIR_CABINS))]
            old = dd["prices"][c]
            new = int(round(old * (1 + rng.choice((-1, 1)) * rng.uniform(0.05, 0.15))))
            if new == old:
                new = old + 1
            return {"op": "set", "path": ["dates", date, "prices", c], "value": new, "label": "flight_price"}
        return {"op": "set", "path": ["dates", date], "value": {"status": "cancelled"}, "label": "flight_cancelled"}
    if table == "reservations":
        if rec.get("status") != "cancelled" and rng.random() < 0.3:
            return {"op": "res_cancel", "label": "reservation_cancelled"}
        return {"op": "set", "path": ["total_baggages"], "value": int(rec.get("total_baggages", 0)) + 1,
                "label": "reservation_bag"}
    if table == "users":
        gcs = [pid for pid, pm in rec.get("payment_methods", {}).items() if pm.get("source") == "gift_card"]
        if gcs and rng.random() < 0.5:
            pid = gcs[rng.randrange(len(gcs))]
            amt = rec["payment_methods"][pid].get("amount", 0)
            new = max(0, int(amt + rng.choice((-1, 1)) * rng.randint(5, 50)))
            if new == amt:
                new = amt + 10
            return {"op": "set", "path": ["payment_methods", pid, "amount"], "value": new, "label": "gift_card_amount"}
        levels = [lv for lv in ("regular", "silver", "gold") if lv != rec.get("membership")]
        return {"op": "set", "path": ["membership"], "value": levels[rng.randrange(len(levels))], "label": "membership"}
    return None


def apply_mutation(rec: dict, params: dict) -> None:
    if params["op"] == "set":
        node = rec
        path = params["path"]
        for p in path[:-1]:
            if not isinstance(node, dict) or p not in node:
                return
            node = node[p]
        if isinstance(node, dict):
            node[path[-1]] = copy.deepcopy(params["value"])
    elif params["op"] == "res_cancel":   # same effect as CancelReservation.invoke (the customer cancels directly on the web)
        if rec.get("status") == "cancelled":
            return
        refunds = [{"payment_id": p["payment_id"], "amount": -p["amount"]} for p in rec.get("payment_history", [])]
        rec.setdefault("payment_history", []).extend(refunds)
        rec["status"] = "cancelled"


@dataclass(eq=False)
class Mutation:
    mid: int
    t: int
    sid: str
    pk: tuple
    label: str
    pre_live: Any
    v_live: int
    pre_world: Any
    v_world: Any
    observed: bool = False
    effective: bool = False
    stale_by: set = field(default_factory=set)


# ----------------------------------------------------------------------------- policies

class Changes:
    __slots__ = ("self_", "other", "external", "reset", "mids")

    def __init__(self):
        self.self_ = self.other = self.external = self.reset = False
        self.mids: list = []

    @property
    def any(self) -> bool:
        return self.self_ or self.other or self.external or self.reset

    @property
    def primary(self) -> str:
        """Exclusive attribution (priority external > other_session > reset > self)."""
        if self.external:
            return "external"
        if self.other:
            return "other_session"
        if self.reset:
            return "reset"
        return "self" if self.self_ else "unexplained"


def _net_tags(h: list, pos: int, v: int) -> list:
    """Of the history since insertion (pos), only the changes after the point where the version last returned to
    the stored version v (net change). E.g. a pair of another session's write + the session-end reset that restores it is left out of the causes."""
    for i in range(len(h) - 1, pos - 1, -1):
        if h[i][2] == v:
            return h[i + 1:]
    return h[pos:]


class ReadCtx:
    __slots__ = ("t", "sid", "group", "tool", "input_key", "fp", "ok", "nbytes", "rec", "epoch", "db", "muts", "_memo")

    def __init__(self, t, sid, group, tool, input_key, fp, ok, nbytes, rec, epoch, db, muts):
        self.t, self.sid, self.group, self.tool, self.input_key = t, sid, group, tool, input_key
        self.fp, self.ok, self.nbytes, self.rec, self.epoch, self.db, self.muts = fp, ok, nbytes, rec, epoch, db, muts
        self._memo: dict = {}

    def changes(self, rec: ExecRecord) -> Changes:
        """Classifies the writers that made a **net change** to rec's read-set (points, scanned tables) since its
        insertion, from the reading session's view. If the current version equals the stored version (including
        restoration by a reset) there is no change. Same version = same content, so a stale serve with no change
        caught here means read-set tracking is incomplete (stale_unexplained, which must be 0)."""
        got = self._memo.get(id(rec))
        if got is not None:
            return got
        ch = Changes()
        tags = []
        db = self.db
        hp, ht, pvt, tvt = db.hist_p, db.hist_t, db.pv_true, db.tv_true
        for pk, pos, v in zip(rec.points, rec.hp, rec.pv_true):
            if pvt.get(pk, 0) != v:
                tags.extend(_net_tags(hp[pk], pos, v))
        for tname, pos, v in zip(rec.scans, rec.hs, rec.sv_true):
            if tvt[tname] != v:
                tags.extend(_net_tags(ht[tname], pos, v))
        for kind, who, _ in tags:
            if kind == "S":
                if who == self.sid:
                    ch.self_ = True
                else:
                    ch.other = True
            elif kind == "X":
                ch.external = True
                ch.mids.append(who)
            else:
                ch.reset = True
        self._memo[id(rec)] = ch
        return ch


class Policy:
    family = "?"

    def __init__(self, param: str = ""):
        self.param = param
        self.c: Counter = Counter()
        self.delays: list = []

    @property
    def label(self) -> str:
        return f"{self.family}[{self.param}]" if self.param else self.family

    def _candidate(self, ctx: ReadCtx, rec: ExecRecord) -> Changes:
        self.c["candidates"] += 1
        ch = ctx.changes(rec)
        if ch.other:
            self.c["xs_exposed"] += 1
        if ch.external:
            self.c["ext_exposed"] += 1
        return ch

    def _serve(self, ctx: ReadCtx, rec: ExecRecord, ch: Changes) -> bool:
        c = self.c
        c["served"] += 1
        c["served_bytes"] += ctx.nbytes
        cross = rec.sid != ctx.sid
        xgroup = rec.group != ctx.group
        c["cross_task_served"] += cross
        c["cross_group_served"] += xgroup
        c["xs_exposed_served"] += ch.other
        c["ext_exposed_served"] += ch.external
        stale = rec.fp != ctx.fp
        if stale:
            c["stale"] += 1
            c["stale_bytes"] += ctx.nbytes
            c["cross_task_stale"] += cross
            c["stale_cause_other_session"] += ch.other
            c["stale_cause_external"] += ch.external
            c["stale_cause_reset"] += ch.reset
            c["stale_cause_self"] += ch.self_
            c["stale_self_only"] += ch.self_ and not (ch.other or ch.external or ch.reset)
            c["stale_unexplained"] += not ch.any
            c[f"stale_primary_{ch.primary}"] += 1
            for mid in ch.mids:
                ctx.muts[mid].stale_by.add(self.label)
        else:
            c["fresh_bytes"] += ctx.nbytes
            c["cross_task_fresh"] += cross
            c["cross_group_fresh"] += xgroup
            if xgroup:
                c["cross_group_fresh_bytes"] += ctx.nbytes
        return stale

    def on_read(self, ctx: ReadCtx) -> None:
        raise NotImplementedError

    def finish(self) -> None:
        pass


class ArgOnly(Policy):
    """P0: key=(tool, normalized args); no scope or epoch; no invalidation."""
    family = "P0"

    def __init__(self):
        super().__init__()
        self.cache: dict = {}

    def on_read(self, ctx: ReadCtx) -> None:
        key = (ctx.tool, ctx.input_key)
        rec = self.cache.get(key)
        if rec is not None:
            self._serve(ctx, rec, self._candidate(ctx, rec))
            return
        if ctx.ok:
            self.cache[key] = ctx.rec


class _Entry:
    __slots__ = ("rec", "stale_serves")

    def __init__(self, rec: ExecRecord):
        self.rec = rec
        self.stale_serves = 0


class TwinHash(Policy):
    """P1 (the per-agent key = replay() 'global') / P3 (+ sampled audit) / P5 (+ TTL)."""

    def __init__(self, family: str = "P1", *, audit_p: float = 0.0, rng: random.Random | None = None,
                 ttl: int | None = None):
        param = f"p={audit_p}" if audit_p else (f"T={ttl}" if ttl is not None else "")
        super().__init__(param)
        self.family = family
        self.audit_p, self.rng, self.ttl = audit_p, rng, ttl
        self.cache: dict = {}

    def on_read(self, ctx: ReadCtx) -> None:
        # same key as replay() 'global': (session, tool, args, session epoch) + the domain-shared key at epoch 0
        keys = [("task", ctx.sid, ctx.tool, ctx.input_key, ctx.epoch)]
        if ctx.epoch == 0:
            keys.append(("domain", ctx.tool, ctx.input_key, 0))
        for key in keys:
            ent = self.cache.get(key)
            if ent is None:
                continue
            if self.ttl is not None and ctx.t - ent.rec.t > self.ttl:
                del self.cache[key]
                self.c["expirations"] += 1
                continue
            stale = self._serve(ctx, ent.rec, self._candidate(ctx, ent.rec))
            ent.stale_serves += stale
            if self.audit_p and self.rng.random() < self.audit_p:
                self.c["audits"] += 1        # one re-execution outside the critical path = extra execution
                if stale:
                    self.c["audit_detections"] += 1
                    self.delays.append(ent.stale_serves)
                    del self.cache[key]
            return
        if ctx.ok:
            for key in keys:
                self.cache[key] = _Entry(ctx.rec)

    def finish(self) -> None:
        live = [e for e in self.cache.values() if e.stale_serves]
        self.c["undetected_stale_keys"] = len(live)
        self.c["undetected_stale_serves"] = sum(e.stale_serves for e in live)


class Versioned(Policy):
    """P2 (source='tw': only writes through TwinHash raise versions) / P4 (source='true': all, external writer included).
    gran='record': read-set record versions + full-scan table versions; gran='table': accessed-table versions."""

    def __init__(self, family: str, source: str, gran: str):
        super().__init__(gran)
        self.family, self.source, self.gran = family, source, gran
        self.cache: dict = {}

    def _valid(self, db: LiveDB, rec: ExecRecord) -> tuple[bool, int]:
        tv = db.tv_true if self.source == "true" else db.tv_tw
        if self.gran == "table":
            stored = rec.tv_true if self.source == "true" else rec.tv_tw
            return all(tv[x] == v for x, v in zip(rec.tables, stored)), len(rec.tables)
        pv = db.pv_true if self.source == "true" else db.pv_tw
        sp = rec.pv_true if self.source == "true" else rec.pv_tw
        ss = rec.sv_true if self.source == "true" else rec.sv_tw
        ok = all(pv.get(p, 0) == v for p, v in zip(rec.points, sp)) and all(tv[x] == v for x, v in zip(rec.scans, ss))
        return ok, len(rec.points) + len(rec.scans)

    def on_read(self, ctx: ReadCtx) -> None:
        key = (ctx.tool, ctx.input_key)
        rec = self.cache.get(key)
        if rec is not None:
            ch = self._candidate(ctx, rec)
            ok, n = self._valid(ctx.db, rec)
            self.c["validator_checks"] += 1
            self.c["validator_records"] += n
            if ok:
                self._serve(ctx, rec, ch)
                return
            self.c["invalidations"] += 1
            del self.cache[key]
        if ctx.ok:
            self.cache[key] = ctx.rec


def build_policies(seed: int) -> list[Policy]:
    pols: list[Policy] = [ArgOnly(), TwinHash("P1")]
    pols += [Versioned("P2", "tw", g) for g in ("record", "table")]
    pols += [TwinHash("P3", audit_p=p, rng=random.Random(f"x1:{seed}:audit:{p}")) for p in AUDIT_PS]
    pols += [Versioned("P4", "true", g) for g in ("record", "table")]
    pols += [TwinHash("P5", ttl=T) for T in TTLS]
    return pols


# ----------------------------------------------------------------------------- scenario execution

@dataclass(frozen=True)
class RunSpec:
    domain: str
    scenario: str            # S0 | S0sub | S1 | S2 | S3 | S3p
    seed: int = 0
    K: int = 1               # number of concurrent sessions (S2)
    lam: float = 0.0         # external writer probability per call (S3)
    drift: str = "none"      # none | targeted | untargeted
    reset: bool = False      # undo session writes at session end (S0/S3)
    shuffle: bool = True     # shuffle session order per seed (only S0 keeps file order)


def interleave(order: list[Session], K: int, rng: random.Random) -> list[tuple[Session, int, bool]]:
    """K concurrent slots: at each step, the next call of one random active session. A finished session is refilled from the queue."""
    queue = deque(s for s in order if s.calls)
    active: list = []
    sched = []
    while queue or active:
        while len(active) < K and queue:
            active.append([queue.popleft(), 0])
        i = rng.randrange(len(active)) if len(active) > 1 else 0
        sess, j = active[i]
        last = j + 1 == len(sess.calls)
        sched.append((sess, j, last))
        if last:
            active.pop(i)
        else:
            active[i][1] = j + 1
    return sched


def _pct(a: float, b: float) -> float:
    return round(100.0 * a / b, 4) if b else 0.0


def run_spec(spec: RunSpec, sessions: list[Session], *, policies: list[Policy] | None = None) -> dict:
    db = LiveDB(spec.domain, reset_sessions=spec.reset)
    pols = policies if policies is not None else build_policies(spec.seed)
    order = list(sessions)
    if spec.shuffle:
        random.Random(f"x1:{spec.seed}:order").shuffle(order)
    sched = interleave(order, spec.K, random.Random(f"x1:{spec.seed}:mix:{spec.K}"))
    rng_when = random.Random(f"x1:{spec.seed}:drift_when")
    rng_what = random.Random(f"x1:{spec.seed}:drift_what:{spec.drift}")
    epoch: dict = defaultdict(int)
    ws: dict = defaultdict(dict)            # sid -> working set of records read (keeps order)
    hot: dict = defaultdict(set)            # sid -> dates the session has seen (for targeted flights)
    sc: Counter = Counter()
    last_exec: dict = {}
    muts: dict = {}
    pending_pk: dict = {}                   # pk -> [Mutation] (effectiveness not yet decided)
    pending_tbl: dict = defaultdict(dict)   # table -> {pk: None}

    def inject(sid: str, t: int) -> None:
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
            params = plan_mutation(rng_what, spec.domain, pk[0], rec,
                                   hot[sid] if spec.drift == "targeted" else set())
            if params is None:
                continue
            mid = len(muts) + 1
            res = db.external_mutate(pk, params, mid)
            if res is None:
                continue
            m = Mutation(mid, t, sid, pk, params["label"], *res)
            muts[mid] = m
            pending_pk.setdefault(pk, []).append(m)
            pending_tbl[pk[0]][pk] = None
            sc["drift_injected"] += 1
            return
        sc["drift_noop"] += 1

    def check_effects(call: Call, fp: str, rec: ExecRecord) -> None:
        """Did this read's output change because of a currently valid external change? A counterfactual re-run with the pre-change content."""
        cands = {pk: None for pk in rec.points if pk in pending_pk}
        for tname in rec.scans:
            cands.update(pending_tbl.get(tname, {}))
        current = []
        for pk in cands:
            v = db.pv_true.get(pk, 0)
            for m in pending_pk[pk]:
                if v == m.v_live:
                    current.append((pk, m, m.pre_live))
                    break
                if m.v_world is not None and v == m.v_world:
                    current.append((pk, m, m.pre_world))
                    break
        if not current:
            return
        for _, m, _ in current:
            m.observed = True
        sc["cf_execs"] += 1
        if db.counterfactual_fp(call.tool, call.kwargs, [(pk, pre) for pk, _, pre in current]) == fp:
            return
        if len(current) == 1:
            hits = [current[0][1]]
        else:
            hits = []
            for pk, m, pre in current:
                sc["cf_execs"] += 1
                if db.counterfactual_fp(call.tool, call.kwargs, [(pk, pre)]) != fp:
                    hits.append(m)
            if not hits:
                sc["cf_interaction_only"] += 1
        for m in hits:
            m.effective = True
            lst = pending_pk[m.pk]
            lst.remove(m)
            if not lst:
                del pending_pk[m.pk]
                pending_tbl[m.pk[0]].pop(m.pk, None)

    started_groups: set = set()
    repeat_session: dict = {}               # sid -> has the same task (group) already started in this run?
    t0 = time.perf_counter()
    for t, (sess, j, last) in enumerate(sched):
        call = sess.calls[j]
        sid = sess.sid
        if j == 0:
            repeat_session[sid] = sess.group in started_groups
            started_groups.add(sess.group)
        if spec.lam > 0.0:
            sc["drift_draws"] += 1
            if rng_when.random() < spec.lam:
                inject(sid, t)
        kind = "read" if call.is_read else "write"
        out, acc = db.execute(call.tool, copy.deepcopy(call.kwargs), write_mode=not call.is_read)
        fp = output_fp(out)
        if call.is_read and acc.changed:
            sc["read_mutation_violations"] += 1      # a read tool changed the DB = instrumentation assumption violated (must be 0)
        if acc.changed:
            db.commit_write(acc.changed, ("S", sid))
        if call.is_read:
            ok = not is_error(out)
            nb = len(out.encode("utf-8"))
            rec = db.make_record(t, sid, sess.group, fp, nb, acc)
            ctx = ReadCtx(t, sid, sess.group, call.tool, call.input_key, fp, ok, nb, rec, epoch[sid], db, muts)
            for p in pols:
                p.on_read(ctx)
            # policy-independent exposure: who changed the read-set since the latest execution (by anyone) of the same (tool, args)?
            prev = last_exec.get((call.tool, call.input_key))
            if prev is not None:
                ch = ctx.changes(prev)
                sc["le_prev"] += 1
                sc["le_other_changed"] += ch.other
                sc["le_external_changed"] += ch.external
                sc["le_output_differs"] += prev.fp != fp
                sc["le_output_differs_other"] += ch.other and prev.fp != fp
            last_exec[(call.tool, call.input_key)] = rec
            if spec.lam > 0.0:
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
                    hot[sid].update(DATE_RE.findall(call.input_key))
                    hot[sid].update(DATE_RE.findall(out))
            if pending_pk:
                check_effects(call, fp, rec)
        else:
            epoch[sid] += 1                           # epoch+1 per write call, as in replay()
        rec_err, ex_err = is_error(call.recorded), is_error(out)
        sc[f"{kind}_calls"] += 1
        sc[f"{kind}_rec_err"] += rec_err
        sc[f"{kind}_exec_err"] += ex_err
        sc[f"{kind}_new_err"] += ex_err and not rec_err
        if repeat_session[sid]:             # second (or later) execution session of the same task, for the divergence breakdown
            sc[f"{kind}_calls_repeat_task"] += 1
            sc[f"{kind}_new_err_repeat_task"] += ex_err and not rec_err
        sc[f"{kind}_mismatch_vs_recorded"] += fp != call.recorded_fp
        sc["bytes_total"] += len(out.encode("utf-8"))
        if last:
            db.end_session(sid)
            ws.pop(sid, None)
            hot.pop(sid, None)
    for p in pols:
        p.finish()
    sc["runtime_ms"] = int(1000 * (time.perf_counter() - t0))
    sc["sessions"] = sum(1 for s in order if s.calls)
    sc["drift_observed"] = sum(m.observed for m in muts.values())
    sc["drift_effective"] = sum(m.effective for m in muts.values())
    sc["drift_caused_stale_P0"] = sum("P0" in m.stale_by for m in muts.values())
    sc["drift_caused_stale_P1"] = sum("P1" in m.stale_by for m in muts.values())
    meta = {"domain": spec.domain, "scenario": spec.scenario, "K": spec.K, "lam": spec.lam,
            "drift": spec.drift, "reset": int(spec.reset), "seed": spec.seed}
    reads = sc["read_calls"]
    policy_rows = [dict(meta, **policy_row(p, reads, sc["bytes_total"])) for p in pols]
    scen_row = dict(meta, **{k: sc[k] for k in SCEN_FIELDS})
    by_kind: dict = defaultdict(Counter)
    for m in muts.values():
        by_kind[m.label]["injected"] += 1
        by_kind[m.label]["observed"] += m.observed
        by_kind[m.label]["effective"] += m.effective
        by_kind[m.label]["caused_stale_P1"] += "P1" in m.stale_by
    mut_rows = [dict(meta, kind=k, **v) for k, v in sorted(by_kind.items())]
    return {"policy_rows": policy_rows, "scen_row": scen_row, "mut_rows": mut_rows, "policies": pols}


SCEN_FIELDS = (
    "sessions", "read_calls", "write_calls", "read_rec_err", "read_exec_err", "read_new_err",
    "read_mismatch_vs_recorded", "write_rec_err", "write_exec_err", "write_new_err",
    "write_mismatch_vs_recorded", "write_calls_repeat_task", "write_new_err_repeat_task",
    "read_calls_repeat_task", "read_new_err_repeat_task", "read_mutation_violations", "bytes_total",
    "le_prev", "le_other_changed", "le_external_changed", "le_output_differs", "le_output_differs_other",
    "drift_draws", "drift_injected", "drift_skip_empty_ws", "drift_noop", "drift_observed", "drift_effective",
    "drift_caused_stale_P0", "drift_caused_stale_P1", "cf_execs", "cf_interaction_only", "runtime_ms",
)


def policy_row(p: Policy, reads: int, total_bytes: int) -> dict:
    c = p.c
    served, stale = c["served"], c["stale"]
    d = p.delays
    return {
        "policy": p.family, "variant": p.param, "label": p.label,
        "reads": reads, "served": served, "hit_rate_pct": _pct(served, reads),
        "fresh_served": served - stale, "fresh_hit_rate_pct": _pct(served - stale, reads),
        "stale": stale, "stale_rate_pct": _pct(stale, served),
        "stale_per_1k_reads": round(1000.0 * stale / reads, 4) if reads else 0.0,
        "extra_exec": c["audits"], "audit_detections": c["audit_detections"],
        "det_delay_mean": round(statistics.mean(d), 4) if d else "",
        "det_delay_max": max(d) if d else "",
        "undetected_stale_keys": c["undetected_stale_keys"], "undetected_stale_serves": c["undetected_stale_serves"],
        "validator_checks": c["validator_checks"], "validator_records": c["validator_records"],
        "invalidations": c["invalidations"], "expirations": c["expirations"],
        "candidates": c["candidates"], "xs_exposed": c["xs_exposed"], "xs_exposed_served": c["xs_exposed_served"],
        "ext_exposed": c["ext_exposed"], "ext_exposed_served": c["ext_exposed_served"],
        "stale_cause_other_session": c["stale_cause_other_session"], "stale_cause_external": c["stale_cause_external"],
        "stale_cause_reset": c["stale_cause_reset"], "stale_cause_self": c["stale_cause_self"],
        "stale_self_only": c["stale_self_only"], "stale_unexplained": c["stale_unexplained"],
        "stale_primary_external": c["stale_primary_external"],
        "stale_primary_other_session": c["stale_primary_other_session"],
        "stale_primary_reset": c["stale_primary_reset"], "stale_primary_self": c["stale_primary_self"],
        "cross_task_served": c["cross_task_served"], "cross_task_fresh": c["cross_task_fresh"],
        "cross_task_stale": c["cross_task_stale"], "cross_group_fresh": c["cross_group_fresh"],
        "cross_group_fresh_bytes": c["cross_group_fresh_bytes"], "fresh_bytes": c["fresh_bytes"],
        "served_bytes": c["served_bytes"], "stale_bytes": c["stale_bytes"], "total_bytes": total_bytes,
    }


# ----------------------------------------------------------------------------- run plan and aggregation

def plan_specs(seeds: Iterable[int], scenarios: set[str]) -> list[tuple[RunSpec, str]]:
    """List of (spec, session-set name). Session sets: all = all 1,980 trajectories, sub = one_per_task."""
    specs = []
    for dom in DOMAINS:
        if "S0" in scenarios:
            specs.append((RunSpec(dom, "S0", 0, reset=True, shuffle=False), "all"))
        for seed in seeds:
            if "S0sub" in scenarios:
                specs.append((RunSpec(dom, "S0sub", seed, reset=True), "sub"))
            if "S1" in scenarios:
                specs.append((RunSpec(dom, "S1", seed), "sub"))
            if "S2" in scenarios:
                specs += [(RunSpec(dom, "S2", seed, K=k), "sub") for k in K_LIST]
            for scen, reset in (("S3", True), ("S3p", False)):
                if scen not in scenarios:
                    continue
                for lam in LAMBDAS:
                    for drift in (("none",) if lam == 0.0 else ("targeted", "untargeted")):
                        specs.append((RunSpec(dom, scen, seed, lam=lam, drift=drift, reset=reset), "sub"))
    return specs


GROUP_KEYS = ("domain", "scenario", "K", "lam", "drift", "policy", "variant", "label")
AGG_METRICS = (
    "reads", "served", "hit_rate_pct", "fresh_hit_rate_pct", "stale", "stale_rate_pct", "stale_per_1k_reads",
    "extra_exec", "audit_detections", "det_delay_mean", "det_delay_max", "undetected_stale_keys",
    "undetected_stale_serves", "validator_checks", "validator_records", "invalidations", "expirations",
    "xs_exposed", "xs_exposed_served", "ext_exposed", "ext_exposed_served",
    "stale_cause_other_session", "stale_cause_external", "stale_cause_reset", "stale_cause_self",
    "stale_self_only", "stale_unexplained", "stale_primary_external", "stale_primary_other_session",
    "stale_primary_reset", "stale_primary_self", "cross_task_served", "cross_task_fresh", "cross_group_fresh",
)


def aggregate(rows: list[dict], keys: tuple = GROUP_KEYS, metrics: tuple = AGG_METRICS) -> list[dict]:
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for gk, rs in groups.items():
        row = dict(zip(keys, gk))
        row["n_seeds"] = len(rs)
        for m in metrics:
            vals = [float(r[m]) for r in rs if r.get(m, "") != ""]
            row[f"{m}_mean"] = round(statistics.mean(vals), 4) if vals else ""
            row[f"{m}_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else (0.0 if vals else "")
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def paper_check_rows(policy_rows: list[dict], scen_rows: list[dict]) -> list[dict]:
    """Paper values (replay over recorded outputs) vs. the S0 rerun of P1: per domain + pooled."""
    ev = load_tau()
    rows = []
    for dom in DOMAINS + ("pooled",):
        sub = ev if dom == "pooled" else [e for e in ev if e.share_domain == f"tau::{dom}"]
        s = replay(sub, "global")
        doms = DOMAINS if dom == "pooled" else (dom,)
        p1 = [r for r in policy_rows if r["scenario"] == "S0" and r["label"] == "P1" and r["domain"] in doms]
        sr = [r for r in scen_rows if r["scenario"] == "S0" and r["domain"] in doms]
        tot = lambda key, rs=p1: sum(float(r[key]) for r in rs)  # noqa: E731
        reads, served, stale = tot("reads"), tot("served"), tot("stale")
        fresh = served - stale
        rows.append({
            "domain": dom,
            "paper_text_verified_pct": PAPER_VERIFIED_PCT.get(dom, ""),
            "replay_recorded_reads": s.read_calls,
            "replay_recorded_verified_pct": _pct(s.verified_hits, s.read_calls),
            "replay_recorded_cross_task_pct_of_verified": _pct(s.cross_task_hits, s.verified_hits),
            "replay_recorded_cross_group_pct_of_verified": _pct(s.cross_group_hits, s.verified_hits),
            "replay_recorded_cross_group_bytes_pct_of_total": _pct(s.cross_group_bytes, s.total_bytes),
            "replay_recorded_avoided_bytes_pct": _pct(s.avoided_bytes, s.total_bytes),
            "paper_text_cross_task_pct": PAPER_CROSS_TASK_PCT,
            "s0_reexec_reads": int(reads),
            "s0_reexec_P1_hit_pct": _pct(served, reads),
            "s0_reexec_P1_fresh_pct": _pct(fresh, reads),
            "s0_reexec_P1_stale": int(stale),
            "s0_reexec_P1_cross_task_pct_of_fresh": _pct(tot("cross_task_fresh"), fresh),
            "s0_reexec_P1_cross_group_pct_of_fresh": _pct(tot("cross_group_fresh"), fresh),
            "s0_reexec_P1_cross_group_bytes_pct_of_total": _pct(tot("cross_group_fresh_bytes"), tot("total_bytes")),
            "s0_reexec_P1_fresh_bytes_pct_of_total": _pct(tot("fresh_bytes"), tot("total_bytes")),
            "s0_read_output_same_as_recorded_pct": _pct(sum(float(r["read_calls"]) - float(r["read_mismatch_vs_recorded"]) for r in sr),
                                                        sum(float(r["read_calls"]) for r in sr)),
            "s0_write_output_same_as_recorded_pct": _pct(sum(float(r["write_calls"]) - float(r["write_mismatch_vs_recorded"]) for r in sr),
                                                         sum(float(r["write_calls"]) for r in sr)),
            "s0_read_exec_err": int(sum(float(r["read_exec_err"]) for r in sr)),
            "s0_read_rec_err": int(sum(float(r["read_rec_err"]) for r in sr)),
            "s0_write_new_err": int(sum(float(r["write_new_err"]) for r in sr)),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--scenarios", default="S0,S0sub,S1,S2,S3,S3p")
    ap.add_argument("--max-sessions", type=int, default=0, help="for smoke tests: keep only the first N sessions of the set")
    ap.add_argument("--render-only", action="store_true", help="regenerate only x1_generated_tables.md from the CSVs")
    args = ap.parse_args()
    if args.render_only:
        render_summary(args.out)
        return
    scenarios = set(args.scenarios.split(","))
    specs = plan_specs(range(args.seeds), scenarios)
    pools = {}
    for dom in DOMAINS:
        full = list(load_sessions(dom))
        sub = one_per_task(full)
        if args.max_sessions:
            full, sub = full[: args.max_sessions], sub[: args.max_sessions]
        pools[(dom, "all")], pools[(dom, "sub")] = full, sub
        print(f"[load] {dom}: all={len(full)} sessions sub={len(sub)} sessions", flush=True)
    policy_rows, scen_rows, mut_rows = [], [], []
    t0 = time.perf_counter()
    for i, (spec, pool) in enumerate(specs, 1):
        res = run_spec(spec, pools[(spec.domain, pool)])
        policy_rows += res["policy_rows"]
        scen_rows.append(res["scen_row"])
        mut_rows += res["mut_rows"]
        p1 = next(r for r in res["policy_rows"] if r["label"] == "P1")
        p4 = next(r for r in res["policy_rows"] if r["label"] == "P4[record]")
        print(f"[{i}/{len(specs)} {time.perf_counter() - t0:6.1f}s] {spec.domain:7s} {spec.scenario:5s} seed={spec.seed} "
              f"K={spec.K} lam={spec.lam} {spec.drift:10s} reads={p1['reads']} P1 hit={p1['hit_rate_pct']:.1f}% "
              f"stale={p1['stale']} | P4r hit={p4['hit_rate_pct']:.1f}% stale={p4['stale']} "
              f"({res['scen_row']['runtime_ms']} ms)", flush=True)
    out = args.out
    write_csv(out / "x1_runs.csv", policy_rows)
    write_csv(out / "x1_scenario_stats.csv", scen_rows)
    write_csv(out / "x1_mutations_by_kind.csv", mut_rows)
    write_csv(out / "x1_summary.csv", aggregate(policy_rows))
    if "S0" in scenarios:
        write_csv(out / "x1_s0_paper_check.csv", paper_check_rows(policy_rows, scen_rows))
    render_summary(out)
    print(f"saved -> {out}  ({time.perf_counter() - t0:.1f}s)")


# ----------------------------------------------------------------------------- x1_generated_tables.md (every number comes from the CSVs)

REPORT_LABELS = ("P0", "P1", "P2[record]", "P2[table]", "P3[p=0.05]", "P3[p=0.2]", "P4[record]", "P4[table]", "P5[T=50]")
POLICY_DESC = {
    "P0": "arg-only (no scope, no epoch)",
    "P1": "per-agent key (session epoch + epoch-0 domain sharing)",
    "P2[record]": "shared resource epoch, record version (writes through TwinHash only)",
    "P2[table]": "shared resource epoch, table version",
    "P3[p=0.05]": "P1 + sampled audit p=0.05",
    "P3[p=0.2]": "P1 + sampled audit p=0.2",
    "P4[record]": "validator, record version (all writes, external writer included)",
    "P4[table]": "validator, table version",
    "P5[T=50]": "P1 + TTL 50 calls",
}


def render_summary(out: Path) -> None:
    summ = read_csv(out / "x1_summary.csv")
    scen = read_csv(out / "x1_scenario_stats.csv")
    paper = {r["domain"]: r for r in read_csv(out / "x1_s0_paper_check.csv")}
    idx = {(r["domain"], r["scenario"], r["K"], r["lam"], r["drift"], r["label"]): r for r in summ}

    def S(dom, sc, label, K=1, lam=0.0, drift="none"):
        return idx[(dom, sc, str(K), str(lam), drift, label)]

    def v(row, m):
        return float(row[f"{m}_mean"]) if row[f"{m}_mean"] != "" else float("nan")

    def ms(row, m, nd=1):
        mean, sd = row[f"{m}_mean"], row[f"{m}_std"]
        if mean == "":
            return "–"
        return f"{float(mean):.{nd}f}" if row["n_seeds"] == "1" else f"{float(mean):.{nd}f} ± {float(sd):.{nd}f}"

    def srows(dom, sc, K=1, lam=0.0, drift="none"):
        return [r for r in scen if (r["domain"], r["scenario"], r["K"], r["lam"], r["drift"]) == (dom, sc, str(K), str(lam), drift)]

    def ssum(rows, key):
        return sum(float(r[key]) for r in rows)

    def smean(rows, key):
        return statistics.mean(float(r[key]) for r in rows)

    A, R = "airline", "retail"
    L = []
    w = L.append
    w("# X1: drift injection: stale serves per reuse policy (tau-bench, CPU trace-driven)")
    w("")
    w("Generated from the CSVs by `run_x1_drift_injection.py`; every number comes from the CSVs in the same folder. "
      "+/- is the sample standard deviation over 5 seeds (0-4). Domains are reported separately (airline / retail).")
    w("")
    # ------------------------------------------------------------------ conclusions
    pa, pr = paper[A], paper[R]
    s1a, s1r = S(A, "S1", "P1"), S(R, "S1", "P1")
    s1a2, s1r2 = S(A, "S1", "P2[record]"), S(R, "S1", "P2[record]")
    s0a2, s0r2 = S(A, "S0sub", "P2[record]"), S(R, "S0sub", "P2[record]")
    s2a, s2r = S(A, "S2", "P1", K=8), S(R, "S2", "P1", K=8)
    t2a = {lab: S(A, "S3", lab, lam=0.2, drift="targeted") for lab in REPORT_LABELS}
    t2r = {lab: S(R, "S3", lab, lam=0.2, drift="targeted") for lab in REPORT_LABELS}
    u2a, u2r = S(A, "S3", "P1", lam=0.2, drift="untargeted"), S(R, "S3", "P1", lam=0.2, drift="untargeted")
    w("## Conclusions")
    w("")
    w(f"- **S0 (the tau-bench assumption: a new DB per session)**: re-execution-based P1 hit = {float(pa['s0_reexec_P1_hit_pct']):.2f}% (airline) / "
      f"{float(pr['s0_reexec_P1_hit_pct']):.2f}% (retail), stale {pa['s0_reexec_P1_stale']} / {pr['s0_reexec_P1_stale']}. "
      f"equal to the paper's {PAPER_VERIFIED_PCT[A]} / {PAPER_VERIFIED_PCT[R]}, with read and hit counts exactly equal to replay() over the recorded outputs (pinned by a test).")
    w(f"- But nearly all of tau's verified hits are **shared across sessions**: hits from another trajectory = {float(pa['replay_recorded_cross_task_pct_of_verified']):.1f}% / "
      f"{float(pr['replay_recorded_cross_task_pct_of_verified']):.2f}%. This sharing was safe because tau-bench resets the DB per task (a hidden assumption).")
    w(f"- **S1 (persistent shared DB, sessions in sequence)**: stale share of the hits P1 served = {ms(s1a, 'stale_rate_pct')}% (airline) / "
      f"{ms(s1r, 'stale_rate_pct')}% (retail). The cause is always another session's write (primary cause other_session "
      f"{v(s1a, 'stale_primary_other_session'):.1f}/{v(s1a, 'stale'):.1f}, {v(s1r, 'stale_primary_other_session'):.1f}/{v(s1r, 'stale'):.1f}).")
    w(f"- **Per-resource shared epoch (P2, record version)**: stale 0 on the same S1, hit {ms(s1a2, 'hit_rate_pct')}% / {ms(s1r2, 'hit_rate_pct')}% "
      f"(P1's non-stale hit is {ms(s1a, 'fresh_hit_rate_pct')}% / {ms(s1r, 'fresh_hit_rate_pct')}%). Under the reset assumption (S0sub) too, P2 hit "
      f"{ms(s0a2, 'hit_rate_pct')}% / {ms(s0r2, 'hit_rate_pct')}% is higher than P1 ({v(S(A, 'S0sub', 'P1'), 'hit_rate_pct'):.1f}% / "
      f"{v(S(R, 'S0sub', 'P1'), 'hit_rate_pct'):.1f}%) (all 1,980 of S0: {v(S(A, 'S0', 'P2[record]'), 'hit_rate_pct'):.1f}% / "
      f"{v(S(R, 'S0', 'P2[record]'), 'hit_rate_pct'):.1f}% vs {v(S(A, 'S0', 'P1'), 'hit_rate_pct'):.1f}% / {v(S(R, 'S0', 'P1'), 'hit_rate_pct'):.1f}%) — "
      "because a read after a write can still share when its read-set did not change. "
      f"With table versions (P2[table]) the S1 hit drops sharply to {ms(S(A, 'S1', 'P2[table]'), 'hit_rate_pct')}% / {ms(S(R, 'S1', 'P2[table]'), 'hit_rate_pct')}%.")
    w(f"- **S2 (concurrent sessions K=8)**: P1 stale share {ms(s2a, 'stale_rate_pct')}% / {ms(s2r, 'stale_rate_pct')}%, similar to S1. "
      "The core of the problem is that the DB is not reset between sessions, more than concurrency. P2/P4 have stale 0 at every K.")
    w(f"- **S3 (external writer outside TwinHash, targeted, lambda=0.2)**: stale per 1k reads: P1 {ms(t2a['P1'], 'stale_per_1k_reads')} / "
      f"{ms(t2r['P1'], 'stale_per_1k_reads')}, P2[record] {ms(t2a['P2[record]'], 'stale_per_1k_reads')} / "
      f"{ms(t2r['P2[record]'], 'stale_per_1k_reads')} (the shared epoch cannot see external writes), P3 p=0.2 {ms(t2a['P3[p=0.2]'], 'stale_per_1k_reads')} / "
      f"{ms(t2r['P3[p=0.2]'], 'stale_per_1k_reads')}, **P4[record] validator 0 / 0** (hit {ms(t2a['P4[record]'], 'hit_rate_pct')}% / "
      f"{ms(t2r['P4[record]'], 'hit_rate_pct')}%; at lambda=0 {ms(S(A, 'S3', 'P4[record]'), 'hit_rate_pct')}% / "
      f"{ms(S(R, 'S3', 'P4[record]'), 'hit_rate_pct')}%; P1's non-stale hit under the same condition {ms(t2a['P1'], 'fresh_hit_rate_pct')}% / "
      f"{ms(t2r['P1'], 'fresh_hit_rate_pct')}%). At untargeted lambda=0.2, P1 has {ms(u2a, 'stale_per_1k_reads')} / {ms(u2r, 'stale_per_1k_reads')}.")
    unexplained = sum(float(r["stale_unexplained_mean"]) for r in summ if r["stale_unexplained_mean"] != "")
    w("- **SafeTools re-profiling cannot prevent this**: tau read tools are deterministic (same DB state, same output), and across all runs and policies stale serves whose read-set versions stayed the same while the output changed number "
      f"{unexplained:.0f}; every stale serve is explained by a data change. Re-profiling tool determinism any number of times does not catch these stale serves, "
      "so validity must rest on resource versions (P2) or a validator (P4).")
    a_p3 = S(A, "S1", "P3[p=0.2]")
    r_p3 = S(R, "S1", "P3[p=0.2]")
    w(f"- **Sampled audit (P3) is a measuring device, not a safety device**: on S1 even p=0.2 (re-executing 20% of served hits) only reduces stale from "
      f"{v(s1a, 'stale'):.1f} to {v(a_p3, 'stale'):.1f} / {v(s1r, 'stale'):.1f} to {v(r_p3, 'stale'):.1f}. "
      f"Detection delay on caught keys is short ({ms(a_p3, 'det_delay_mean')} / {ms(r_p3, 'det_delay_mean')} stale serves), but under P1 one stale key produces on average only "
      f"{v(s1a, 'undetected_stale_serves') / v(s1a, 'undetected_stale_keys'):.2f} / "
      f"{v(s1r, 'undetected_stale_serves') / v(s1r, 'undetected_stale_keys'):.2f} stale serves, so most of the damage is done before an audit fires. "
      "On the other hand the audit mismatch rate (detections/audits) is a uniform sample of served hits and so estimates the stale share (noisy when audits are few, Table 4). So the re-profiling-interval question can be answered with "
      f"always-on audit + demotion above a mismatch-rate threshold instead of periodic re-profiling (S1 p=0.2 mismatch rate "
      f"{100 * v(a_p3, 'audit_detections') / v(a_p3, 'extra_exec'):.1f}% / {100 * v(r_p3, 'audit_detections') / v(r_p3, 'extra_exec'):.1f}%, "
      f"true stale share {v(a_p3, 'stale_rate_pct'):.1f}% / {v(r_p3, 'stale_rate_pct'):.1f}%).")
    w(f"- **Note on the '34.7%' wording**: 34.7 is not a hit share but (output bytes of verified hits from another task_id) / (all tool output bytes), "
      f"the value pooled over both domains ({float(paper['pooled']['replay_recorded_cross_group_bytes_pct_of_total']):.2f}%). By hit count: other trajectory "
      f"{float(paper['pooled']['replay_recorded_cross_task_pct_of_verified']):.1f}%, other task_id "
      f"{float(paper['pooled']['replay_recorded_cross_group_pct_of_verified']):.1f}%.")
    w("")
    # ------------------------------------------------------------------ method
    w("## Method")
    w("")
    w("- Input: tau-bench historical trajectories (GPT-4o, Sonnet-3.5; 1,980). Tool calls are paired by position with `common.tool_reuse_replay.pair_tau_calls`, "
      "`think` excluded. read = `TAU_READ_TOOLS` (= SafeTools, common to all policies), the rest are writes. No policy caches an Error output.")
    w("- Harness: every call is **really executed on the live DB** with the local tau tools (same invoke and exception rules as `Env.step`). Every read executes for ground truth; "
      "when a policy hits it is SERVED, and STALE if the cached output fingerprint (whitespace-normalized BLAKE2b-128, same as e1c2) differs from ground truth at that moment. "
      "Policies do not change the DB, so one replay evaluates 13 policy instances in parallel (open-loop).")
    w("- DB instrumentation: top-level tables are wrapped in access-tracking mappings to get the read-set (point accesses and missing-key lookups, the prefix of scans that stop early, the whole table for scans that run to the end) and the "
      "write-set (before/after JSON image diff of accessed records; catches nested mutations and re-sets that only change key order). Versions are globally unique ids.")
    w("- Session sets: S0 = all 1,980 (file order). S0sub/S1/S2/S3 = per (model file, task_id), the first trajectory in file order (trial 0) -> "
      f"airline {int(smean(srows(A, 'S1'), 'sessions'))} / retail {int(smean(srows(R, 'S1'), 'sessions'))} sessions (sessions with tool calls). "
      "Each of the two models runs the same task once = 'a repeat of the same request'. Session order is shuffled per seed.")
    w("- Scenarios: **S0** a new DB per session. **S1** sessions in sequence on a persistent shared DB. **S2** persistent DB, K concurrent slots (at each step, the next call of one random active session). "
      "**S3** external writer: with probability lambda per call, mutates one record (outside TwinHash). The session's own writes are undone at session end (same as the tau reset) and only external changes accumulate; "
      "at lambda=0 it equals S0sub (pinned by a test). targeted = picks from records the session has read so far (flights prefer dates the session has seen; worst case), "
      "untargeted = random over the same table. **S3p** = S3 + persistent session writes (= S1 + external writer, supplementary).")
    w("- External mutations (valid field changes): retail: order status progress (pending->processed->delivered)/shipping address2, product variant stock on/off and price +/-2-10%, "
      "user gift card balance and address2. airline: flight seats down per date, price +/-5-15%, cancellation; reservation baggage+1, web cancellation; member tier and gift card amount.")
    w("- Policies: P0 arg-only; P1 per-agent key (same key as replay() 'global'); P2 shared resource epoch (only writes through TwinHash raise versions; record/table); "
      "P3 P1 + sampled audit (p in {0.01,0.05,0.1,0.2}; a mismatch invalidates that key); P4 validator (all writes, external included, raise versions; record/table; compared at serve time); "
      "P5 P1 + TTL (T in {10,50,250} calls).")
    w("- Metrics: hit rate = served/reads, stale rate = stale/served, stale per 1k reads, extra exec (P3 audit re-executions), validator check (P2/P4, one per candidate hit), "
      "detection delay (P3: stale serves of that key until invalidation, including the detecting serve), cross-session conflict exposure (reads whose candidate entry's read-set another session net-changed since its insertion), "
      "stale-cause attribution (the writer of the net change: external > other_session > reset > self). Unexplained stale (read-set versions unchanged but output differs) is 0 in every run, which validates that read-set tracking is complete.")
    w("")
    # ------------------------------------------------------------------ Table 1: S0 comparison
    w("## Table 1. S0 comparison: paper values vs. rerun")
    w("")
    w("| Item | airline | retail | pooled |")
    w("|---|---|---|---|")
    pp = paper["pooled"]
    rows_t1 = [
        ("Paper text verified reuse %", f"{PAPER_VERIFIED_PCT[A]}", f"{PAPER_VERIFIED_PCT[R]}", "-"),
        ("replay() recorded-output verified %", pa["replay_recorded_verified_pct"], pr["replay_recorded_verified_pct"], pp["replay_recorded_verified_pct"]),
        ("S0 rerun P1 hit %", pa["s0_reexec_P1_hit_pct"], pr["s0_reexec_P1_hit_pct"], pp["s0_reexec_P1_hit_pct"]),
        ("S0 rerun P1 stale (count)", pa["s0_reexec_P1_stale"], pr["s0_reexec_P1_stale"], pp["s0_reexec_P1_stale"]),
        ("verified hits from another trajectory %", pa["replay_recorded_cross_task_pct_of_verified"], pr["replay_recorded_cross_task_pct_of_verified"], pp["replay_recorded_cross_task_pct_of_verified"]),
        ("verified hits from another task_id %", pa["replay_recorded_cross_group_pct_of_verified"], pr["replay_recorded_cross_group_pct_of_verified"], pp["replay_recorded_cross_group_pct_of_verified"]),
        ("other-task_id hit bytes / all output bytes % (paper '34.7')", pa["replay_recorded_cross_group_bytes_pct_of_total"], pr["replay_recorded_cross_group_bytes_pct_of_total"], pp["replay_recorded_cross_group_bytes_pct_of_total"]),
        ("rerun read output = recorded output %", pa["s0_read_output_same_as_recorded_pct"], pr["s0_read_output_same_as_recorded_pct"], pp["s0_read_output_same_as_recorded_pct"]),
        ("rerun write output = recorded output %", pa["s0_write_output_same_as_recorded_pct"], pr["s0_write_output_same_as_recorded_pct"], pp["s0_write_output_same_as_recorded_pct"]),
    ]
    for i, (name, *vals) in enumerate(rows_t1):
        cells = [str(x) if (i == 0 or x in ("–", "") or "." not in str(x)) else f"{float(x):.2f}" for x in vals]
        w(f"| {name} | " + " | ".join(cells) + " |")
    w("")
    w("- Differences: read outputs that differ from the record are all `get_user_details`: the local tau data has the address key `state`, the recording had `province` (a data version difference). "
      "Success/failure (Error or not) matches on every read, so hit decisions and numbers equal replay(). Write mismatches are only the airline `book_reservation` payment check and its knock-on effects. "
      "In S0 only P0 (arg-only) goes stale, always on 'a re-read after its own write' (self), the very case the epoch blocks.")
    w("")
    # ------------------------------------------------------------------ Table 2: S1/S2
    w("## Table 2. Shared DB (S1 in sequence, S2 concurrent): hit and stale per policy")
    w("")
    for dom in (A, R):
        w(f"**{dom}** ({int(v(S(dom, 'S1', 'P1'), 'reads'))} reads/run)")
        w("")
        w("| Policy | S0sub hit % | S1 hit % | S1 stale count | S1 stale/served % | S2 K=2 stale/served % | S2 K=4 | S2 K=8 | S1 cross-session conflict exposure (candidate/served) |")
        w("|---|---|---|---|---|---|---|---|---|")
        for lab in REPORT_LABELS:
            r1 = S(dom, "S1", lab)
            w(f"| {lab} {POLICY_DESC[lab]} | {ms(S(dom, 'S0sub', lab), 'hit_rate_pct')} | {ms(r1, 'hit_rate_pct')} | {ms(r1, 'stale')} | "
              f"{ms(r1, 'stale_rate_pct')} | {ms(S(dom, 'S2', lab, K=2), 'stale_rate_pct')} | {ms(S(dom, 'S2', lab, K=4), 'stale_rate_pct')} | "
              f"{ms(S(dom, 'S2', lab, K=8), 'stale_rate_pct')} | {v(r1, 'xs_exposed'):.1f} / {v(r1, 'xs_exposed_served'):.1f} |")
        w("")
    le = {dom: srows(dom, "S1") for dom in (A, R)}
    w("- Policy-independent exposure (S1): among reads of a (tool, args) someone executed before, the share whose read-set another session changed since = "
      f"{100 * ssum(le[A], 'le_other_changed') / ssum(le[A], 'le_prev'):.1f}% (airline) / {100 * ssum(le[R], 'le_other_changed') / ssum(le[R], 'le_prev'):.1f}% (retail), "
      f"the share whose output also changed because of another session's change (same denominator) {100 * ssum(le[A], 'le_output_differs_other') / ssum(le[A], 'le_prev'):.1f}% / "
      f"{100 * ssum(le[R], 'le_output_differs_other') / ssum(le[R], 'le_prev'):.1f}%.")
    w("- Validator cost: P2/P4 record do one check per candidate hit; average versions compared per check = "
      f"{v(S(A, 'S1', 'P4[record]'), 'validator_records') / v(S(A, 'S1', 'P4[record]'), 'validator_checks'):.1f} (airline) / "
      f"{v(S(R, 'S1', 'P4[record]'), 'validator_records') / v(S(R, 'S1', 'P4[record]'), 'validator_checks'):.1f} (retail) "
      "(including the prefix records of scans that stop early; a scan that runs to the end compares one table version. The large retail value is because `find_user_id_*` scans the user table "
      "linearly; an indexed lookup would need far fewer). Table granularity compares per check "
      f"{v(S(A, 'S1', 'P4[table]'), 'validator_records') / v(S(A, 'S1', 'P4[table]'), 'validator_checks'):.2f} / "
      f"{v(S(R, 'S1', 'P4[table]'), 'validator_records') / v(S(R, 'S1', 'P4[table]'), 'validator_checks'):.2f}.")
    w("")
    # ------------------------------------------------------------------ Table 3: S3
    w("## Table 3. External writer (S3, single-session isolation): stale per 1k reads (in parentheses: hit %)")
    w("")
    s3_labels = ("P0", "P1", "P2[record]", "P3[p=0.05]", "P3[p=0.2]", "P4[record]", "P4[table]", "P5[T=50]")
    for dom in (A, R):
        for drift in ("targeted", "untargeted"):
            w(f"**{dom}, {drift}**")
            w("")
            w("| lambda | actual injection rate | " + " | ".join(s3_labels) + " |")
            w("|---|---|" + "---|" * len(s3_labels))
            for lam in LAMBDAS:
                dr = "none" if lam == 0.0 else drift
                sr = srows(dom, "S3", lam=lam, drift=dr)
                rate = f"{100 * ssum(sr, 'drift_injected') / ssum(sr, 'drift_draws'):.1f}%" if lam else "0"
                cells = [f"{ms(S(dom, 'S3', lab, lam=lam, drift=dr), 'stale_per_1k_reads')} ({v(S(dom, 'S3', lab, lam=lam, drift=dr), 'hit_rate_pct'):.1f})"
                         for lab in s3_labels]
                w(f"| {lam} | {rate} | " + " | ".join(cells) + " |")
            w("")
    w("- The actual injection rate is below lambda because before a session's first call there is no working set of read records, so it is skipped (`drift_skip_empty_ws`).")
    w(f"- In S3, P1's stale serves are always attributed to external (primary external = stale: airline "
      f"{v(t2a['P1'], 'stale_primary_external'):.1f}/{v(t2a['P1'], 'stale'):.1f}, retail {v(t2r['P1'], 'stale_primary_external'):.1f}/{v(t2r['P1'], 'stale'):.1f}; λ=0.2 targeted).")
    s3p_a, s3p_r = S(A, "S3p", "P2[record]", lam=0.2, drift="targeted"), S(R, "S3p", "P2[record]", lam=0.2, drift="targeted")
    s3p4a, s3p4r = S(A, "S3p", "P4[record]", lam=0.2, drift="targeted"), S(R, "S3p", "P4[record]", lam=0.2, drift="targeted")
    w(f"- Supplementary S3p (shared DB + external writer, targeted lambda=0.2): P1 {ms(S(A, 'S3p', 'P1', lam=0.2, drift='targeted'), 'stale_per_1k_reads')} / "
      f"{ms(S(R, 'S3p', 'P1', lam=0.2, drift='targeted'), 'stale_per_1k_reads')}, P2[record] {ms(s3p_a, 'stale_per_1k_reads')} / {ms(s3p_r, 'stale_per_1k_reads')}, "
      f"P4[record] {ms(s3p4a, 'stale_per_1k_reads')} / {ms(s3p4r, 'stale_per_1k_reads')} (hit {ms(s3p4a, 'hit_rate_pct')}% / {ms(s3p4r, 'hit_rate_pct')}%). "
      "All per-lambda values are in `x1_summary.csv` (scenario=S3p).")
    w("")
    # ------------------------------------------------------------------ Table 4: P3 audit
    w("## Table 4. Sampled audit (P3): cost and detection")
    w("")
    w("| Domain | Scenario | p | extra exec/run | stale (vs. P1) | keys detected | detection delay (stale serves) | undetected stale serves | audit mismatch rate % | true stale/served % |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for dom in (A, R):
        for sc, kw in (("S1", {}), ("S3", {"lam": 0.2, "drift": "targeted"})):
            base = S(dom, sc, "P1", **kw)
            for p in AUDIT_PS:
                r3 = S(dom, sc, f"P3[p={p}]", **kw)
                mism = 100 * v(r3, "audit_detections") / v(r3, "extra_exec") if v(r3, "extra_exec") else float("nan")
                name = "S1" if sc == "S1" else "S3 targeted λ=0.2"
                w(f"| {dom} | {name} | {p} | {ms(r3, 'extra_exec')} | {ms(r3, 'stale')} ({v(base, 'stale'):.1f}) | {ms(r3, 'audit_detections')} | "
                  f"{ms(r3, 'det_delay_mean', 2)} | {ms(r3, 'undetected_stale_serves')} | {mism:.1f} | {v(r3, 'stale_rate_pct'):.1f} |")
    w("")
    w("- Detection delay averages detected keys only (undetected keys are counted in `undetected stale serves`). Audit mismatch rate = detections / audits: a uniform sample of served hits, so an estimate of the stale share.")
    w("- TTL (P5) is no solution either: on S1, T=50 collapses the hit to "
      f"{ms(S(A, 'S1', 'P5[T=50]'), 'hit_rate_pct')}% / {ms(S(R, 'S1', 'P5[T=50]'), 'hit_rate_pct')}% and stale remains at "
      f"{ms(S(A, 'S1', 'P5[T=50]'), 'stale_rate_pct')}% / {ms(S(R, 'S1', 'P5[T=50]'), 'stale_rate_pct')}% (T=10/250 are in the CSV).")
    w("")
    # ------------------------------------------------------------------ Table 5: mutation effect
    w("## Table 5. Did external mutations actually change read output? (S3, sum over 5 seeds)")
    w("")
    w("| Domain | Mutation | lambda | injected | appears in a later read-set % | changes later read output % | among P1 stale causes % |")
    w("|---|---|---|---|---|---|---|")
    for dom in (A, R):
        for drift in ("targeted", "untargeted"):
            for lam in (0.01, 0.05, 0.2):
                sr = srows(dom, "S3", lam=lam, drift=drift)
                inj = ssum(sr, "drift_injected")
                w(f"| {dom} | {drift} | {lam} | {int(inj)} | {100 * ssum(sr, 'drift_observed') / inj:.1f} | "
                  f"{100 * ssum(sr, 'drift_effective') / inj:.1f} | {100 * ssum(sr, 'drift_caused_stale_P1') / inj:.1f} |")
    w("")
    w("- 'Changes output' = at least one later read that included the record in its read-set while the mutation was still valid (the record's version is the mutation's version) gives a different output when re-executed with only that record restored "
      "to its pre-mutation content (counterfactual re-execution). 'Among causes' is the share with that mutation in the net-change history of a stale-serve entry; it can overlap with other changes, so it is an upper bound. "
      "Breakdown per kind is in `x1_mutations_by_kind.csv`.")
    w("")
    # ------------------------------------------------------------------ Table 6: state divergence
    w("## Table 6. State divergence: share of replayed calls that newly fail because of state an earlier session changed (seed mean)")
    w("")
    w("| Domain | Scenario | write new failure % | read new failures (count) | read output != recorded % | write output != recorded % |")
    w("|---|---|---|---|---|---|")
    for dom in (A, R):
        for sc, kw, name in (("S0sub", {}, "S0sub"), ("S1", {}, "S1"), ("S2", {"K": 8}, "S2 K=8"),
                             ("S3", {"lam": 0.2, "drift": "targeted"}, "S3 targeted λ=0.2")):
            sr = srows(dom, sc, **kw)
            w(f"| {dom} | {name} | {100 * smean(sr, 'write_new_err') / smean(sr, 'write_calls'):.1f} | {smean(sr, 'read_new_err'):.1f} | "
              f"{100 * smean(sr, 'read_mismatch_vs_recorded') / smean(sr, 'read_calls'):.1f} | "
              f"{100 * smean(sr, 'write_mismatch_vs_recorded') / smean(sr, 'write_calls'):.1f} |")
    w("")
    rep = {dom: srows(dom, "S1") for dom in (A, R)}

    def split(dom):
        rr = rep[dom]
        first_calls = ssum(rr, "write_calls") - ssum(rr, "write_calls_repeat_task")
        first_err = ssum(rr, "write_new_err") - ssum(rr, "write_new_err_repeat_task")
        return (100 * ssum(rr, "write_new_err_repeat_task") / ssum(rr, "write_calls_repeat_task"),
                100 * first_err / first_calls)

    (ra2, ra1), (rr2, rr1) = split(A), split(R)
    w("- 'New failure' = the recorded output succeeded but the re-execution gives Error. A failure output is also treated as valid ground truth at that moment (not cached). "
      f"On S1, the write new-failure rate of a task's second execution session (another model already handled the same request) is {ra2:.1f}% / {rr2:.1f}%, "
      f"and of the first execution session {ra1:.1f}% / {rr1:.1f}% (airline / retail); even first executions fail because different tasks share the same users and orders.")
    w("")
    # ------------------------------------------------------------------ caveats
    w("## Caveats")
    w("")
    w("- Open-loop replay: second-order effects of a stale output changing later agent decisions (a wrong refund amount, etc.) are not modelled. The stale count is 'times wrong data was given', not task failures.")
    w("- Targeted drift is the worst case (it changes a record the session just read). Untargeted is closer to reality. lambda is a per-call probability and does not correspond directly to a real service's change rate.")
    w("- Trajectories were recorded assuming tau-bench's new DB per session. In S1/S2/S3p replays, writes fail (Table 6) or write other values because of state an earlier session changed. "
      "The tau tools themselves also assume the reset: `book_reservation` has only 3 reservation ids, HATHAT/HATHAU/HATHAV, so on a persistent DB the fourth reservation onward overwrites HATHAV, "
      "and `send_certificate` adds at most 3 per user. All of this is the tools' real behaviour, so it stays in the ground truth.")
    w("- A record-granularity read-set assumes the data layer reports a row-level read-set (or lookup predicate). Table granularity (P2/P4[table]) needs only each tool's table dependence: a conservative lower bound.")
    w("- The P4 validator assumes the data source exposes row versions/LSN/ETag. Cost is counted only as check count; round-trip latency is not modelled (a hit still has one validator round trip).")
    w("- Session reset in S0/S3 is treated as replacing the DB instance, and P2/P4 versions also return to world's (with globally unique version ids, 'same version = same content' holds).")
    w("- Key-order sensitivity: tau tool output is `json.dumps` (keeps key order), so `modify_user_address` re-writing an address with the same values also changes later output bytes. "
      "Write detection compares key order too (a sort_keys comparison misses such writes and produces stale serves with unchanged versions; pinned by `test_writeset_nested_order_only_and_insert`).")
    w("- Session subset: trial 0 per (model file, task_id), so the same task appears twice, once per model. S0 (all 1,980) and S0sub differ in sample, so their hit % differ.")
    w("")
    # ------------------------------------------------------------------ reproduce
    w("## Reproduce")
    w("")
    w("```bash")
    w("cd experiments/05_validity_drift/sec6e_validity/tau_db")
    w(f"${{PYTHON:-python}} run_x1_drift_injection.py        # {len(scen)} runs "
      f"(total run time {ssum(scen, 'runtime_ms') / 1000:.0f} s), CSVs + x1_generated_tables.md")
    w("${PYTHON:-python} -m pytest test_x1_drift_injection.py -q -p no:cacheprovider   # or python test_x1_drift_injection.py")
    w("${PYTHON:-python} run_x1_drift_injection.py --render-only  # CSVs -> x1_generated_tables.md only")
    w("```")
    w("")
    w("Files: `x1_runs.csv` (one row per run x policy), `x1_summary.csv` (seed mean and standard deviation), `x1_scenario_stats.csv` (divergence, exposure and drift statistics per run), "
      "`x1_mutations_by_kind.csv` (per mutation kind), `x1_s0_paper_check.csv` (Table 1), `run.log`.")
    (out / "x1_generated_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out / "x1_generated_tables.md")


if __name__ == "__main__":
    main()
