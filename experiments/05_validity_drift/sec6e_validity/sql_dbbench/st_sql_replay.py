#!/usr/bin/env python3
"""ST-SQL replay (HPCA'27 #1288): K concurrent sessions + an external writer on
real SQLite databases; every reuse decision goes through oit/state_epoch.py (imported only).

For each (dataset, bundle DB, K, external rate p_ext, seed) one real execution is replayed:
  * the bundle's tasks are dealt round-robin (after a seeded shuffle) to K sessions; each
    session is its own sqlite3 connection and runs its tasks' streams (st_sql_workload.py)
    in order; sessions interleave statement by statement (uniform random pick per tick);
  * after every tick, with probability p_ext, an EXTERNAL writer (own connection, NOT
    through TwinHash) makes one synthetic write on a random table of the DB: UPDATE a random
    row (a non-key column set to a value taken from another row; 10% of UPDATEs rename the
    key), INSERT a copy of a live row with a fresh key and one column from another row, or
    DELETE a random row (weights 2:1:1; a table keeps >= 3 rows).  The coin stream is shared
    across p_ext values, so a lower rate's external ticks are a subset of a higher rate's;
  * every read is executed for real; a served result is STALE if its canonical result set
    (st_sql_workload.canon_result) differs from the real result at that moment.

Every (policy, granularity) keeps its own StateEpochs + cache over the SAME execution:
  key = make_key("sql.execute", "sqlite-<ver>", {"db", "sql"}, clocks.epoch(read scopes))
  on a key hit the cached result is served (the cache is never refreshed by a hit);
  on a miss the real result is stored.  The cache is shared by all sessions (no session id
  in the key), so cross-session reuse happens whenever state allows it.
Policies (which events call bump):
  none      nothing (args-only reuse)
  internal  writes issued through TwinHash, by any session, bump their write scopes
  ttl       internal + a TTL virtual clock: now = tick, period = --ttl ticks
  full      internal + external change signals: the SQLite change-log triggers (the CDC /
            binlog stand-in) are drained before every tool call and every external row
            change bumps its scopes (synchronous delivery; no CDC lag is modelled)
Granularities: record (default rules, st_sql_workload docstring), table (every read/write at
table scope), global (every read/write at GLOBAL), rowset (UNSAFE ablation: a predicate read
is cached with the row scopes of the rows it matched at caching time and later validated
against exactly those rows' clocks; writes bump their exact changed rows from the change log,
INSERT included) -- the row-level read-set design the phantom argument rules out; rowset_ti
(UNSAFE ablation: the same, but INSERT signals at table scope as in the record rule, so the
stale serves left are update-into-predicate phantoms only).

Also per execution: an ORACLE reference (a read "hits" iff the same SQL ran before and its
previous result equals the current one: the ceiling for any safe exact-args cache), and an
audit of every internal write's static record-level scope against the engine's change log
(audit_write_scope_violations must be 0).

Outputs (PROCESSED/sec6e_validity/sql_dbbench/):  SOURCE.json, data_findings.json, workload.json,
grid_raw.csv (per seed), summary.csv (seeds summed), headline.csv (subset of summary.csv),
episodes.csv. TEMP/st_sql_work/ gets the large statements.csv and run.log.

Usage:  ${PYTHON:-python} st_sql_replay.py --workdir <scratch dir> [--workers 48]
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import random
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))  # experiments/
from common.paths import TEMP  # noqa: E402
import st_sql_workload as W  # noqa: E402
from oit.state_epoch import StateEpochs, make_key  # noqa: E402

POLICIES = ("none", "internal", "ttl", "full")
GRANS = ("record", "table", "global", "rowset", "rowset_ti")
TOOL = "sql.execute"
TOOL_VERSION = "sqlite-" + sqlite3.sqlite_version
ORIGINS = ("explore", "gold", "gold_recheck", "check")
RCLASSES = ("point", "predicate", "volatile")
AGENTBENCH_REPO = "THUDM/AgentBench"
AGENTBENCH_COMMIT = "d1e4a10db08c87075c78972e48ecc182be03e2d5"   # main HEAD on 2026-09-30

_BUNDLES: dict = {}


class Cfg:
    __slots__ = ("policy", "gran", "clocks", "cache", "c", "bumps_int", "bumps_ext")

    def __init__(self, policy: str, gran: str) -> None:
        self.policy, self.gran = policy, gran
        self.clocks = StateEpochs()
        self.cache: dict = {}
        self.c: Counter = Counter()
        self.bumps_int = 0
        self.bumps_ext = 0


def external_write(con: sqlite3.Connection, rng: random.Random, tables: list, n: int) -> str:
    """One synthetic write by a non-TwinHash client (DBBench has no DELETE; this adds them)."""
    tb = rng.choice(tables)
    qn = W.qi(tb.name)
    cols = list(tb.columns)
    nonkey = [c for c in cols if c != tb.key]
    rids = [r[0] for r in con.execute(f"SELECT rowid FROM {qn}")]
    op = rng.choices(("U", "I", "D"), weights=(2, 1, 1))[0]
    if not rids:
        op = "I"
    elif op == "D" and len(rids) <= 3:
        op = "U"

    def cell(col: str):
        return con.execute(f"SELECT {W.qi(col)} FROM {qn} WHERE rowid = ?", (rng.choice(rids),)).fetchone()[0]

    if op == "D":
        con.execute(f"DELETE FROM {qn} WHERE rowid = ?", (rng.choice(rids),))
    elif op == "U":
        rid = rng.choice(rids)
        if tb.key is not None and (not nonkey or rng.random() < 0.1):
            old = con.execute(f"SELECT {W.qi(tb.key)} FROM {qn} WHERE rowid = ?", (rid,)).fetchone()[0]
            col, val = tb.key, f"{old} (ext {n})"
        else:
            col = rng.choice(nonkey)
            val = cell(col)
        con.execute(f"UPDATE {qn} SET {W.qi(col)} = ? WHERE rowid = ?", (val, rid))
    else:
        if rids:
            row = list(con.execute(f"SELECT * FROM {qn} WHERE rowid = ?", (rng.choice(rids),)).fetchone())
            if nonkey:
                j = cols.index(rng.choice(nonkey))
                row[j] = cell(cols[j])
        else:
            row = list(rng.choice(tb.rows))
        if tb.key is not None:
            j = cols.index(tb.key)
            row[j] = f"{row[j]} (ext {n})"
        con.execute(f"INSERT INTO {qn} ({','.join(W.qi(c) for c in cols)}) "
                    f"VALUES ({','.join('?' * len(cols))})", row)
    return op


def run_episode(b: W.Bundle, K: int, p_ext: float, seed: int, ttl: float, workdir: str) -> dict:
    tag = f"{seed}|{b.db}|{K}"
    rng_assign, rng_sched = random.Random("assign|" + tag), random.Random("sched|" + tag)
    rng_coin, rng_ext = random.Random("coin|" + tag), random.Random("ext|" + tag)
    order = list(range(len(b.tasks)))
    rng_assign.shuffle(order)
    queues: list[list] = [[] for _ in range(K)]
    for j, ti in enumerate(order):
        queues[j % K].extend(b.tasks[ti]["stream"])

    path = os.path.join(workdir, f"{b.db}_K{K}_p{p_ext}_s{seed}_{os.getpid()}.sqlite")
    setup = W.open_writer(path, "setup")
    setup.execute("PRAGMA journal_mode=WAL")
    setup.execute("BEGIN")
    W.create_tables(setup, b.tables, cdc=True)
    setup.execute("COMMIT")
    setup.close()
    sess = [W.open_writer(path, f"s{i}") for i in range(K)]
    ext = W.open_writer(path, "ext")
    cdc = sqlite3.connect(path, isolation_level=None)

    known = {tb.name.lower() for tb in b.tables}
    keyed = {tb.name.lower() for tb in b.tables if tb.key}
    cfgs = [Cfg(p, g) for p in POLICIES for g in GRANS]
    static_scopes: dict = {}
    log_seq = 0

    def new_changes() -> list:
        nonlocal log_seq
        rows = cdc.execute(f"SELECT seq, writer, op, tbl, old_key, new_key FROM {W.CHANGELOG} "
                           "WHERE seq > ? ORDER BY seq", (log_seq,)).fetchall()
        if rows:
            log_seq = rows[-1][0]
        return rows

    ep: Counter = Counter()
    ext_ops: Counter = Counter()
    last_result: dict = {}
    pending_ext: list = []
    active = [i for i in range(K) if queues[i]]
    pos = [0] * K
    tick = 0
    while active:
        i = active[rng_sched.randrange(len(active))]
        sid, origin = queues[i][pos[i]]
        pos[i] += 1
        if pos[i] == len(queues[i]):
            active.remove(i)
        tick += 1
        if pending_ext:  # CDC drain before the tool call (ST-full only)
            for cfg in cfgs:
                if cfg.policy == "full":
                    before = cfg.clocks.bumps
                    cfg.clocks.bump_many(W.change_scopes(pending_ext, cfg.gran, b.db, keyed))
                    cfg.bumps_ext += cfg.clocks.bumps - before
            pending_ext = []
        st = b.stmts[sid]
        con = sess[i]
        rows = None
        if st.kind == "read":
            try:
                cur = con.execute(st.sql)
                rows = cur.fetchall()
            except sqlite3.Error:
                ep["exec_errors"] += 1
        if rows is not None:
            res = W.canon_result(cur.description, rows, st.ordered)
            cur.close()
            readset = None
            if st.readset_sql is not None and st.point_key is None:
                readset = sorted({r[0] for r in con.execute(st.readset_sql)}, key=repr)
            ep["reads"] += 1
            prev = last_result.get(st.sql)
            if prev is not None:
                ep["oracle_repeat"] += 1
                if prev == res:
                    ep["oracle_hit"] += 1
                    ep["oracle_hit|" + origin] += 1
            last_result[st.sql] = res
            args = {"db": b.db, "sql": st.sql.strip()}
            rc = st.rclass
            for cfg in cfgs:
                c = cfg.c
                c["reads"] += 1
                c["reads|" + origin] += 1
                c["reads|" + rc] += 1
                if st.volatile:
                    continue
                if cfg.gran in ("rowset", "rowset_ti") and readset is not None:
                    # Ablation: a predicate read's scopes are the rows it returned WHEN CACHED
                    # (a lookup cannot know the current matching rows without executing), so
                    # the entry is found by args and validated against that recorded row set.
                    ent = cfg.cache.get(("readset", st.sql))
                    if ent is not None:
                        tok = cfg.clocks.epoch(ent[0], now=float(tick), ttl_s=ttl) if cfg.policy == "ttl" \
                            else cfg.clocks.epoch(ent[0])
                        if make_key(TOOL, TOOL_VERSION, args, tok) == ent[1]:
                            c["served"] += 1
                            c["served|" + origin] += 1
                            c["served|" + rc] += 1
                            if ent[2] != res:
                                c["stale"] += 1
                                c["stale|" + origin] += 1
                                c["stale|" + rc] += 1
                            continue
                    scopes = W.read_scopes(st, cfg.gran, b.db, known, readset)
                    tok = cfg.clocks.epoch(scopes, now=float(tick), ttl_s=ttl) if cfg.policy == "ttl" \
                        else cfg.clocks.epoch(scopes)
                    cfg.cache[("readset", st.sql)] = (scopes, make_key(TOOL, TOOL_VERSION, args, tok), res)
                    continue
                sk = (sid, cfg.gran)
                if sk not in static_scopes:
                    static_scopes[sk] = W.read_scopes(st, cfg.gran, b.db, known)
                scopes = static_scopes[sk]
                if cfg.policy == "ttl":
                    tok = cfg.clocks.epoch(scopes, now=float(tick), ttl_s=ttl)
                else:
                    tok = cfg.clocks.epoch(scopes)
                key = make_key(TOOL, TOOL_VERSION, args, tok)
                hit = cfg.cache.get(key)
                if hit is None:
                    cfg.cache[key] = res
                else:
                    c["served"] += 1
                    c["served|" + origin] += 1
                    c["served|" + rc] += 1
                    if hit != res:
                        c["stale"] += 1
                        c["stale|" + origin] += 1
                        c["stale|" + rc] += 1
        elif st.kind == "write":
            try:
                con.execute(st.sql)
            except sqlite3.Error:
                ep["exec_errors"] += 1
            ch = new_changes()
            own = [(op, tbl, old, new) for _, w, op, tbl, old, new in ch if w == f"s{i}"]
            ep["foreign_changes_in_write"] += len(ch) - len(own)   # must stay 0
            ep["writes"] += 1
            ep["writes|" + st.verb] += 1
            ep["rows_changed_internal"] += len(own)
            if st.point_key is not None:
                bad = [x for x in own if x[1].lower() != st.point_table.lower() or x[2] != st.point_key
                       or (x[0] == "U" and x[3] != st.point_key)]
            else:
                wt = {t.lower() for t in st.tables_written}
                bad = [x for x in own if x[1].lower() not in wt]
            ep["audit_write_scope_violations"] += len(bad)
            for cfg in cfgs:
                if cfg.policy == "none":
                    continue
                before = cfg.clocks.bumps
                cfg.clocks.bump_many(W.write_scopes(st, cfg.gran, b.db, known, keyed, own))
                cfg.bumps_int += cfg.clocks.bumps - before
        elif st.kind != "read":
            ep["other_statements"] += 1
        if rng_coin.random() < p_ext:
            ext_ops[external_write(ext, rng_ext, b.tables, sum(ext_ops.values()))] += 1
            ch = new_changes()
            ep["ext_rows_changed"] += len(ch)
            pending_ext.extend((op, tbl, old, new) for _, _w, op, tbl, old, new in ch)
    ep["ticks"] = tick
    for con in sess + [ext, cdc]:
        con.close()
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(path + suffix):
            os.remove(path + suffix)
    return {
        "db": b.db, "K": K, "p_ext": p_ext, "seed": seed, "ep": dict(ep), "ext_ops": dict(ext_ops),
        "cfg": {f"{cfg.policy}|{cfg.gran}": {**cfg.c, "bumps": cfg.clocks.bumps, "bumps_int": cfg.bumps_int,
                                              "bumps_ext": cfg.bumps_ext} for cfg in cfgs},
    }


def _job(args) -> dict:
    ds, bi, K, p, seed, ttl, workdir = args
    r = run_episode(_BUNDLES[ds][bi], K, p, seed, ttl, workdir)
    r["dataset"] = ds
    return r


# ----------------------------------------------------------------------------- outputs

def _log(msg: str) -> None:
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (W.WORK_DIR / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_source_json() -> None:
    files = {}
    for fname in W.ALL_FILES:
        data = (W.RAW_DIR / fname).read_bytes()
        files[fname] = {
            "url": f"https://raw.githubusercontent.com/{AGENTBENCH_REPO}/{AGENTBENCH_COMMIT}/data/dbbench/{fname}",
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob_sha1": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
        }
    out = {"repo": f"https://github.com/{AGENTBENCH_REPO}", "commit": AGENTBENCH_COMMIT,
           "path": "data/dbbench", "downloaded": "2026-09-30", "files": files,
           "note": "git_blob_sha1 equals the blob sha the GitHub contents API lists for the file at this commit"}
    (W.OUT_DIR / "SOURCE.json").write_text(json.dumps(out, indent=1) + "\n")


def write_statements_csv(bundles_by_ds: dict) -> None:
    fields = ["dataset", "db", "sid", "kind", "verb", "class", "table", "point_key", "record_read_scope",
              "record_write_scope", "note", "sql"]
    with (W.WORK_DIR / "statements.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for ds, bundles in bundles_by_ds.items():
            for b in bundles:
                known = {tb.name.lower() for tb in b.tables}
                keyed = {tb.name.lower() for tb in b.tables if tb.key}
                for sid, st in enumerate(b.stmts):
                    w.writerow({
                        "dataset": ds, "db": b.db, "sid": sid, "kind": st.kind, "verb": st.verb,
                        "class": st.rclass, "table": (st.tables_read + st.tables_written + ("",))[0],
                        "point_key": st.point_key if st.point_key is not None else "",
                        "record_read_scope": " ".join(W.read_scopes(st, "record", b.db, known)) if st.kind == "read" else "",
                        "record_write_scope": " ".join(W.write_scopes(st, "record", b.db, known, keyed)) if st.kind == "write" else "",
                        "note": st.note, "sql": " ".join(st.sql.split()),
                    })


def _rate(a: float, b: float):
    return round(a / b, 6) if b else ""


def accumulate(r: dict, grid: dict, epis: dict) -> None:
    """grid: (ds, K, p, seed, policy, gran) -> counters;  epis: (ds, K, p, seed) -> counters."""
    base = (r["dataset"], r["K"], r["p_ext"], r["seed"])
    epis[base].update(r["ep"])
    epis[base].update({"ext_" + k: v for k, v in r["ext_ops"].items()})
    epis[base]["dbs"] += 1
    for pg, c in r["cfg"].items():
        p, g = pg.split("|")
        grid[base + (p, g)].update(c)


def aggregate(grid: dict, epis: dict, seeds: list) -> tuple[list, list, list]:
    breakdown = [f"{x}|{o}" for x in ("reads", "served", "stale") for o in ORIGINS + RCLASSES]
    raw_rows = []
    for k in sorted(grid, key=lambda k: (k[0], k[1], k[2], k[3], POLICIES.index(k[4]), GRANS.index(k[5]))):
        c = grid[k]
        row = dict(zip(("dataset", "K", "p_ext", "seed", "policy", "granularity"), k))
        row.update({"reads": c["reads"], "served": c["served"], "stale": c["stale"],
                    "hit_rate": _rate(c["served"], c["reads"]), "stale_rate_served": _rate(c["stale"], c["served"]),
                    "clock_bumps": c["bumps"], "bumps_internal": c["bumps_int"], "bumps_external": c["bumps_ext"]})
        row.update({x: c[x] for x in breakdown})
        raw_rows.append(row)
    ep_rows = []
    for k in sorted(epis):
        e = epis[k]
        ep_rows.append({**dict(zip(("dataset", "K", "p_ext", "seed"), k)), **dict(sorted(e.items()))})
    summ: dict = defaultdict(Counter)
    oracle: dict = defaultdict(Counter)
    for row in raw_rows:
        summ[(row["dataset"], row["K"], row["p_ext"], row["policy"], row["granularity"])].update(
            {x: row[x] for x in ("reads", "served", "stale", "clock_bumps", "bumps_internal", "bumps_external") + tuple(breakdown)})
    for k, e in epis.items():
        oracle[(k[0], k[1], k[2])].update(e)
    sum_rows = []
    for k in sorted(summ, key=lambda k: (k[0], k[1], k[2], POLICIES.index(k[3]), GRANS.index(k[4]))):
        c, o = summ[k], oracle[k[:3]]
        row = dict(zip(("dataset", "K", "p_ext", "policy", "granularity"), k))
        row.update({
            "seeds": len(seeds), "reads": c["reads"], "served": c["served"], "stale": c["stale"],
            "hit_rate": _rate(c["served"], c["reads"]), "stale_rate_served": _rate(c["stale"], c["served"]),
            "stale_per_1k_reads": round(1000 * c["stale"] / c["reads"], 3) if c["reads"] else "",
            "clock_bumps": c["clock_bumps"], "bumps_internal": c["bumps_internal"],
            "bumps_external": c["bumps_external"],
            "hit_rate_gold": _rate(c["served|gold"] + c["served|gold_recheck"], c["reads|gold"] + c["reads|gold_recheck"]),
            "hit_rate_explore": _rate(c["served|explore"], c["reads|explore"]),
            "hit_rate_check": _rate(c["served|check"], c["reads|check"]),
            "hit_rate_point": _rate(c["served|point"], c["reads|point"]),
            "hit_rate_predicate": _rate(c["served|predicate"], c["reads|predicate"]),
            "stale_point": c["stale|point"], "stale_predicate": c["stale|predicate"],
            "oracle_hit_rate": _rate(o["oracle_hit"], o["reads"]),
            "internal_writes": o["writes"], "external_writes": sum(o[x] for x in ("ext_U", "ext_I", "ext_D")),
            "audit_write_scope_violations": o["audit_write_scope_violations"],
            "exec_errors": o["exec_errors"],
        })
        sum_rows.append(row)
    return raw_rows, sum_rows, ep_rows


def _write_csv(name: str, rows: list) -> None:
    keys: list = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (W.OUT_DIR / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=0)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", default="dbo,std")
    ap.add_argument("--K", default="1,2,4,8")
    ap.add_argument("--pext", default="0,0.01,0.05,0.1,0.2,0.5")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--ttl", type=float, default=16.0, help="ST-ttl period in ticks (TwinHash tool calls)")
    ap.add_argument("--bundle-size", type=int, default=8)
    ap.add_argument("--limit-bundles", type=int, default=0, help="debug: first N bundles per dataset")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--workdir", default=str(TEMP), help="scratch directory for the live SQLite files")
    args = ap.parse_args()
    t0 = time.time()
    W.OUT_DIR.mkdir(parents=True, exist_ok=True)
    W.WORK_DIR.mkdir(parents=True, exist_ok=True)
    (W.WORK_DIR / "run.log").write_text("")
    datasets = args.datasets.split(",")
    Ks = [int(x) for x in args.K.split(",")]
    ps = [float(x) for x in args.pext.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    _log(f"python {sys.version.split()[0]}  sqlite {sqlite3.sqlite_version}  args {vars(args)}")

    write_source_json()
    (W.OUT_DIR / "data_findings.json").write_text(json.dumps(W.data_findings(), indent=1) + "\n")
    info = {}
    for ds in datasets:
        bundles, binfo = W.build_workload(ds, args.bundle_size)
        if args.limit_bundles:
            bundles = bundles[:args.limit_bundles]
        _BUNDLES[ds] = bundles
        info[ds] = {**binfo, **W.workload_stats(bundles)}
        _log(f"{ds}: {binfo['tasks_valid']}/{binfo['tasks_total']} tasks with executable gold SQL, "
             f"{binfo['tables']} tables ({binfo['tables_with_key']} with a candidate key), {len(bundles)} DBs")
    (W.OUT_DIR / "workload.json").write_text(json.dumps(info, indent=1) + "\n")
    write_statements_csv(_BUNDLES)

    workdir = tempfile.mkdtemp(prefix="st_sql_", dir=args.workdir)
    jobs = [(ds, bi, K, p, s, args.ttl, workdir) for ds in datasets for bi in range(len(_BUNDLES[ds]))
            for K in Ks for p in ps for s in seeds]
    _log(f"{len(jobs)} episodes on {args.workers} workers (workdir {workdir})")
    grid: dict = defaultdict(Counter)
    epis: dict = defaultdict(Counter)
    with get_context("fork").Pool(args.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=4), 1):
            accumulate(r, grid, epis)
            if n % max(1, len(jobs) // 10) == 0:
                _log(f"  {n}/{len(jobs)} episodes done")
    shutil.rmtree(workdir, ignore_errors=True)
    raw_rows, sum_rows, ep_rows = aggregate(grid, epis, seeds)
    _write_csv("grid_raw.csv", raw_rows)
    _write_csv("summary.csv", sum_rows)
    _write_csv("episodes.csv", ep_rows)
    head = [(p, g) for p, g in (("none", "record"), ("internal", "record"), ("ttl", "record"), ("full", "record"),
                                ("full", "table"), ("full", "global"), ("full", "rowset"), ("full", "rowset_ti"))]
    _write_csv("headline.csv", [
        {k: r[k] for k in ("dataset", "K", "p_ext", "policy", "granularity", "reads", "served", "stale", "hit_rate",
                           "stale_rate_served", "clock_bumps", "oracle_hit_rate")}
        for r in sum_rows if (r["policy"], r["granularity"]) in head and r["p_ext"] in (0.0, 0.1, 0.5)])
    tot = sum(epis.values(), Counter())
    _log(f"audit_write_scope_violations={tot['audit_write_scope_violations']} "
         f"foreign_changes_in_write={tot['foreign_changes_in_write']} exec_errors={tot['exec_errors']}")
    for row in sum_rows:
        if row["policy"] == "full" and not row["granularity"].startswith("rowset") and row["stale"]:
            _log(f"WARNING stale under ST-full: {row}")
    _log(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
