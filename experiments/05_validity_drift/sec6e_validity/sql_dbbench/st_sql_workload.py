#!/usr/bin/env python3
"""ST-SQL workload (HPCA'27 #1288): real SQL engine, shared tables, concurrent writers.

Addresses "shared SQL databases modified by concurrent users" with an agent-free validation
dataset (no LLM runs) built from the public AgentBench DBBench files.
Every validity decision goes through oit/state_epoch.py (imported, never modified):
key = make_key(tool, tool_version, normalized_args, StateEpochs.epoch(read scopes)).
This module builds the workload and the scope rules; st_sql_replay.py replays it.

Data (RAW/rev1/st_sql/raw/, provenance in PROCESSED/sec6e_validity/sql_dbbench/SOURCE.json):
  db_out_new.jsonl  4803 tasks (AgentBench "dbbench-env_train").  Gold SQL in sql.query for
                    SELECT, UPDATE and INSERT tasks (160 write tasks carry it in label[0]).
                    1001 distinct tables, most shared by 4-7 tasks -> primary workload "dbo".
  standard.jsonl    300 tasks (AgentBench "dbbench-std" test split).  Gold SELECT in
                    sql.query, gold INSERT/UPDATE in label[0]; ~one table per task ->
                    secondary workload "std".
  extend_std.json   1235 tasks, 1190 of them also in db_out_new -> not used.
  dev.jsonl         60 tasks -> not used.
  No file contains a DELETE (the external writer in st_sql_replay.py supplies DELETEs).

Loading follows AgentBench's own MySQL init (task.py::_build_init_sql): every column TEXT,
every value str(); here the engine is SQLite (sqlite3 module).  A gold statement enters the
workload only if it is a single statement that executes on its initial table.

Shared database.  Tasks whose tables are identical (name + columns + rows) share ONE live
table; tables are bundled M at a time (distinct names) into one SQLite database, so a
bundle is a multi-table shared database whose tasks are dealt to K sessions.

Per-task SQL stream (gold = real DBBench SQL; everything else is a synthetic, agent-like
read derived from it):
  SELECT task         [E, G, G]      E = SELECT * FROM t (table inspection), G = gold,
                                     second G = re-check before answering
  UPDATE/DELETE task  [E, P, G, P]   P = SELECT * FROM t WHERE <gold WHERE> (pre-check and
                                     verify read)
  INSERT task, or UPDATE without WHERE   [E, G, E]

Row identity.  DBBench tables declare no primary key.  Each table gets a candidate key:
the leftmost column whose initial values are all non-empty and distinct.  Row scopes are
named by key VALUE, "sql:<db>/<table>/<key value>", and the rules below stay correct
without the engine enforcing uniqueness (a row scope covers every row carrying that value).

Scope rules ("record" granularity, the default):
  read  with a top-level WHERE conjunct  key = literal  (single table, no join/subquery/
        compound)                                    -> row scope   (point read)
  any other read (predicate, range, aggregate, full scan) -> table scope of every table read
  UPDATE/DELETE with a top-level WHERE conjunct  key = literal, key not assigned by SET
                                                     -> row scope
  any other write, and every INSERT                  -> table scope
  unknown table or statement                         -> GLOBAL (state_epoch safe default)
Why predicate reads use the table scope (phantoms): a predicate read's result can change
because of rows it never returned -- an INSERT of a new matching row, or an UPDATE that moves
a row into the predicate.  A row-level read set (the rows the read matched) misses both; the
table scope covers them because every row or table bump increments subtree[table].  The
"rowset" and "rowset_ti" granularities are explicitly UNSAFE ablations of exactly that design
(rowset_ti keeps INSERT signals at table scope, so only update-into-predicate phantoms remain).

The literal of a point predicate is turned into the key text SQLite compares against
(TEXT affinity: SELECT CAST(<literal> AS TEXT)), so  key = 5  names the row scope '5'.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))  # experiments/
from common.paths import PROCESSED, RAW, TEMP  # noqa: E402
from oit.state_epoch import GLOBAL  # noqa: E402

OUT_DIR = PROCESSED / "sec6e_validity" / "sql_dbbench"
RAW_DIR = RAW / "rev1" / "st_sql" / "raw"
WORK_DIR = TEMP / "st_sql_work"
DATASETS = {"dbo": "db_out_new.jsonl", "std": "standard.jsonl"}
ALL_FILES = ("standard.jsonl", "dev.jsonl", "extend_std.json", "db_out_new.jsonl")
WRITE_TYPES = ("INSERT", "UPDATE", "DELETE")
CHANGELOG = "_st_changelog"
ROWSET_EMPTY = "%NOROWS"   # rowset ablation: a read that matched no row
NULL_KEY = "%NULL"         # row scope part for a NULL key value

VOLATILE_FUNCS = {"random", "randomblob", "changes", "total_changes", "last_insert_rowid",
                  "current_timestamp", "current_date", "current_time"}
DATETIME_FUNCS = {"date", "time", "datetime", "julianday", "unixepoch", "strftime", "timediff"}


# ----------------------------------------------------------------------------- data

@dataclass
class Task:
    dataset: str
    idx: int
    qtype: str
    table_name: str
    columns: tuple
    rows: tuple
    gold: Optional[str]
    gold_field: str
    table_hash: str


def _table_info(entry: dict) -> dict:
    t = entry["table"]
    return t.get("table_info") or t.get("descitable_info")


def _gold_sql(entry: dict) -> tuple[Optional[str], str]:
    s = entry.get("sql")
    if isinstance(s, dict) and isinstance(s.get("query"), str) and s["query"].strip():
        return s["query"], "sql.query"
    lab = entry.get("label")
    if entry["type"][0] in WRITE_TYPES and isinstance(lab, list) and lab and isinstance(lab[0], str):
        return lab[0], "label[0]"
    return None, ""


def load_raw(fname: str) -> list:
    path = RAW_DIR / fname
    if fname.endswith(".jsonl"):
        return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return json.load(path.open(encoding="utf-8"))


def load_tasks(dataset: str) -> list[Task]:
    tasks = []
    for i, e in enumerate(load_raw(DATASETS[dataset])):
        info = _table_info(e)
        cols = tuple(c["name"] for c in info["columns"])
        rows = tuple(tuple(str(v) for v in r) for r in info["rows"])
        name = e["table"]["table_name"]
        h = hashlib.blake2b(json.dumps([name, cols, rows], ensure_ascii=False).encode("utf-8"),
                            digest_size=8).hexdigest()
        gold, field_ = _gold_sql(e)
        tasks.append(Task(dataset, i, e["type"][0], name, cols, rows, gold, field_, h))
    return tasks


# ----------------------------------------------------------------------------- SQLite helpers

def qi(name: str) -> str:
    """Quote an SQLite identifier."""
    return '"' + name.replace('"', '""') + '"'


def ql(value: str) -> str:
    """Quote an SQLite string literal."""
    return "'" + value.replace("'", "''") + "'"


@dataclass
class TableSpec:
    name: str
    columns: tuple
    rows: tuple
    key: Optional[str]
    table_hash: str


def infer_key(columns: tuple, rows: tuple) -> Optional[str]:
    """Leftmost column whose initial values are all non-empty and distinct (candidate key)."""
    if not rows:
        return None
    for j, c in enumerate(columns):
        vals = [r[j] for r in rows]
        if all(v != "" for v in vals) and len(set(vals)) == len(vals):
            return c
    return None


def create_tables(con: sqlite3.Connection, tables: list[TableSpec], cdc: bool) -> None:
    """AgentBench-style tables (all TEXT); with cdc=True add the change log + triggers.

    The triggers stand in for CDC/binlog: every row change is logged with the writer id of
    the connection that made it (the per-connection SQL function st_writer()), the table,
    the op and the candidate-key value before and after the change.
    """
    for tb in tables:
        cols = ",".join(f"{qi(c)} TEXT" for c in tb.columns)
        con.execute(f"CREATE TABLE {qi(tb.name)} ({cols})")
        if tb.rows:
            ph = ",".join("?" * len(tb.columns))
            con.executemany(f"INSERT INTO {qi(tb.name)} VALUES ({ph})", tb.rows)
    if not cdc:
        return
    con.execute(f"CREATE TABLE {CHANGELOG} (seq INTEGER PRIMARY KEY AUTOINCREMENT, writer TEXT,"
                " tbl TEXT, op TEXT, rid INTEGER, old_key TEXT, new_key TEXT)")
    for n, tb in enumerate(tables):
        new_k = f"NEW.{qi(tb.key)}" if tb.key else "NULL"
        old_k = f"OLD.{qi(tb.key)}" if tb.key else "NULL"
        ins = f"INSERT INTO {CHANGELOG}(writer, tbl, op, rid, old_key, new_key) VALUES (st_writer(), {ql(tb.name)}, "
        con.execute(f"CREATE TRIGGER _st_ai_{n} AFTER INSERT ON {qi(tb.name)} BEGIN "
                    f"{ins}'I', NEW.rowid, NULL, {new_k}); END")
        con.execute(f"CREATE TRIGGER _st_au_{n} AFTER UPDATE ON {qi(tb.name)} BEGIN "
                    f"{ins}'U', NEW.rowid, {old_k}, {new_k}); END")
        con.execute(f"CREATE TRIGGER _st_ad_{n} AFTER DELETE ON {qi(tb.name)} BEGIN "
                    f"{ins}'D', OLD.rowid, {old_k}, NULL); END")


def open_writer(path: str, writer: str) -> sqlite3.Connection:
    """One session (or the external writer): own connection, autocommit, own writer id."""
    con = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    con.execute("PRAGMA synchronous=OFF")
    con.create_function("st_writer", 0, lambda: writer)
    return con


def canon_result(description, rows, ordered: bool) -> tuple:
    """Canonical result set: column names + rows (sorted unless the query has ORDER BY)."""
    cols = tuple(d[0] for d in description) if description else ()
    rs = [tuple(r) for r in rows]
    if not ordered:
        rs.sort(key=repr)
    return cols, tuple(rs)


# ----------------------------------------------------------------------------- SQL tokenizer

_TOKEN_RE = re.compile(
    r"(?P<ws>\s+)"
    r"|(?P<comment>--[^\n]*|/\*.*?(?:\*/|\Z))"
    r"|(?P<str>'(?:[^']|'')*')"
    r"|(?P<qid>\"(?:[^\"]|\"\")*\"|`(?:[^`]|``)*`|\[[^\]]*\])"
    r"|(?P<num>0[xX][0-9A-Fa-f]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<id>[A-Za-z_\u0080-\U0010FFFF][A-Za-z0-9_$\u0080-\U0010FFFF]*)"
    r"|(?P<op>->>|->|\|\||<=|>=|==|!=|<>|<<|>>|[-(),;.=<>+*/%&|~])"
    r"|(?P<param>[?:@$][A-Za-z0-9_]*)",
    re.S,
)


@dataclass(frozen=True)
class Tok:
    kind: str    # str | qid | num | id | op | param
    text: str
    value: str   # unquoted / unescaped for str and qid
    start: int
    end: int

    @property
    def up(self) -> str:
        return self.text.upper() if self.kind == "id" else ""


def tokenize(sql: str) -> list[Tok]:
    out, pos = [], 0
    while pos < len(sql):
        m = _TOKEN_RE.match(sql, pos)
        if not m:
            raise ValueError(f"untokenizable SQL at offset {pos}")
        kind, text = m.lastgroup, m.group()
        if kind not in ("ws", "comment"):
            if kind == "str":
                value = text[1:-1].replace("''", "'")
            elif kind == "qid":
                value = text[1:-1] if text[0] == "[" else text[1:-1].replace(text[0] * 2, text[0])
            else:
                value = text
            out.append(Tok(kind, text, value, m.start(), m.end()))
        pos = m.end()
    return out


def _depths(toks: list[Tok]) -> list[int]:
    """Paren depth of every token; a group's own '(' and ')' sit at the outer depth."""
    d, out = 0, []
    for t in toks:
        if t.text == ")":
            d -= 1
        out.append(d)
        if t.text == "(":
            d += 1
    return out


def _find_top(toks: list[Tok], depth: list[int], words: set, start: int = 0) -> int:
    for i in range(start, len(toks)):
        if depth[i] == 0 and (toks[i].up in words or (";" in words and toks[i].text == ";")):
            return i
    return len(toks)


def _split_and(toks: list[Tok]) -> Optional[list[list[Tok]]]:
    """Top-level AND conjuncts of a WHERE clause; None if the clause is a top-level OR.

    BETWEEN x AND y and CASE ... END are kept whole.
    """
    parts, cur, depth, case_depth, between = [], [], 0, 0, 0
    for t in toks:
        if t.text == "(":
            depth += 1
        elif t.text == ")":
            depth -= 1
        elif depth == 0 and t.kind == "id":
            u = t.up
            if u == "CASE":
                case_depth += 1
            elif u == "END" and case_depth:
                case_depth -= 1
            elif case_depth == 0:
                if u == "OR":
                    return None
                if u == "BETWEEN":
                    between += 1
                elif u == "AND":
                    if between:
                        between -= 1
                    else:
                        parts.append(cur)
                        cur = []
                        continue
        cur.append(t)
    parts.append(cur)
    return parts


def _strip_parens(ts: list[Tok]) -> list[Tok]:
    while len(ts) >= 2 and ts[0].text == "(" and ts[-1].text == ")":
        d = 0
        for i, t in enumerate(ts):
            d += (t.text == "(") - (t.text == ")")
            if d == 0 and i < len(ts) - 1:
                return ts  # the first '(' closes before the end: not one enclosing group
        ts = ts[1:-1]
    return ts


def _colref(ts: list[Tok], quals: set) -> Optional[str]:
    if len(ts) == 1 and ts[0].kind in ("id", "qid"):
        return ts[0].value.lower()
    if (len(ts) == 3 and ts[0].kind in ("id", "qid") and ts[1].text == "."
            and ts[2].kind in ("id", "qid") and ts[0].value.lower() in quals):
        return ts[2].value.lower()
    return None


def _literal(ts: list[Tok]) -> Optional[str]:
    if len(ts) == 1 and ts[0].kind in ("str", "num"):
        return ts[0].text
    if len(ts) == 2 and ts[0].text in ("-", "+") and ts[1].kind == "num":
        return ts[0].text + ts[1].text
    return None


def _key_literal(conj: list[Tok], key_lc: str, quals: set) -> Optional[str]:
    """Literal text if the conjunct is exactly  key = literal  (or  literal = key)."""
    conj = _strip_parens(conj)
    eq = [i for i, t in enumerate(_depths(conj)) if t == 0 and conj[i].text in ("=", "==")]
    if len(eq) != 1:
        return None
    lhs, rhs = conj[:eq[0]], conj[eq[0] + 1:]
    if _colref(lhs, quals) == key_lc and _literal(rhs) is not None:
        return _literal(rhs)
    if _colref(rhs, quals) == key_lc and _literal(lhs) is not None:
        return _literal(lhs)
    return None


# ----------------------------------------------------------------------------- statement analysis

@dataclass
class Stmt:
    sql: str
    kind: str                    # read | write | other
    verb: str                    # SELECT | INSERT | UPDATE | DELETE | OTHER
    tables_read: tuple = ()
    tables_written: tuple = ()
    set_cols: tuple = ()
    volatile: bool = False
    ordered: bool = False
    point_table: Optional[str] = None
    point_key: Optional[str] = None
    where_text: Optional[str] = None
    readset_sql: Optional[str] = None   # rowset ablation only
    note: str = ""

    @property
    def rclass(self) -> str:
        if self.kind == "read":
            return "volatile" if self.volatile else ("point" if self.point_key is not None else "predicate")
        return "row" if self.point_key is not None else "table"


def _authorize(con: sqlite3.Connection, sql: str) -> list:
    """Static access set from SQLite's own compiler (EXPLAIN: compiled, not executed)."""
    acts = []

    def cb(action, a1, a2, _db, src):
        acts.append((action, a1, a2, src))
        return sqlite3.SQLITE_OK

    con.set_authorizer(cb)
    try:
        con.execute("EXPLAIN " + sql).fetchall()
    finally:
        con.set_authorizer(None)
    return acts


def analyze(con: sqlite3.Connection, sql: str, keys: dict) -> Stmt:
    """Classify one statement.  ``keys``: lower-case table name -> key column (or None).

    ``con`` holds the bundle's schema and initial rows (no triggers); nothing is modified.
    """
    acts = _authorize(con, sql)
    reads, writes, set_cols, funcs, verbs, n_select = [], [], [], set(), set(), 0
    for action, a1, a2, src in acts:
        if src is not None:          # inside a trigger body
            continue
        if action == sqlite3.SQLITE_SELECT:
            n_select += 1
        elif action == sqlite3.SQLITE_READ:
            if a1:
                reads.append(a1)
        elif action == sqlite3.SQLITE_FUNCTION:
            funcs.add((a2 or "").lower())
        elif action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE):
            writes.append(a1)
            verbs.add({sqlite3.SQLITE_INSERT: "INSERT", sqlite3.SQLITE_UPDATE: "UPDATE",
                       sqlite3.SQLITE_DELETE: "DELETE"}[action])
            if action == sqlite3.SQLITE_UPDATE:
                set_cols.append((a2 or "").lower())
        elif action not in (sqlite3.SQLITE_TRANSACTION,):
            verbs.add("OTHER")
    if "OTHER" in verbs or len(verbs) > 1:
        kind, verb = "other", "OTHER"
    elif verbs:
        kind, verb = "write", verbs.pop()
    else:
        kind, verb = ("read", "SELECT") if n_select else ("other", "OTHER")
    st = Stmt(sql=sql, kind=kind, verb=verb, tables_read=tuple(sorted(set(reads))),
              tables_written=tuple(sorted(set(writes))), set_cols=tuple(sorted(set(set_cols))))
    try:
        toks = tokenize(sql)
    except ValueError:
        st.note = "untokenizable"
        return st
    depth = _depths(toks)
    lits = {t.value.lower() for t in toks if t.kind == "str"}
    zero_arg = any(toks[i].kind == "id" and toks[i].value.lower() in DATETIME_FUNCS
                   and toks[i + 1].text == "(" and toks[i + 2].text == ")" for i in range(len(toks) - 2))
    st.volatile = bool(funcs & VOLATILE_FUNCS) or bool(funcs & DATETIME_FUNCS and ("now" in lits or zero_arg))
    if not toks:
        return st
    first = toks[0].up

    if kind == "read":
        st.ordered = _find_top(toks, depth, {"ORDER"}) < len(toks)
        tabs = sorted({t.lower() for t in reads})
        if (first != "SELECT" or n_select != 1 or len(tabs) != 1
                or any(t.up in ("JOIN", "UNION", "INTERSECT", "EXCEPT") for t in toks)):
            st.note = "multi_table_or_subquery" if len(tabs) != 1 or n_select != 1 else "complex"
            return st
        table = [t for t in reads if t.lower() == tabs[0]][0]
        key = keys.get(tabs[0])
        i_from = _find_top(toks, depth, {"FROM"})
        ends = {"WHERE", "GROUP", "ORDER", "LIMIT", "HAVING", "WINDOW", ";"}
        i_fend = _find_top(toks, depth, ends, i_from + 1)
        from_toks = toks[i_from + 1:i_fend]
        if not from_toks or any(t.text == "," for t, d in zip(from_toks, depth[i_from + 1:i_fend]) if d == 0):
            st.note = "multi_table_or_subquery"
            return st
        quals = {tabs[0]}
        if len(from_toks) >= 2 and from_toks[-1].kind in ("id", "qid") and from_toks[-1].up not in ("INDEXED",):
            quals.add(from_toks[-1].value.lower())   # alias:  t AS a  /  t a
        from_text = sql[from_toks[0].start:from_toks[-1].end]
        where_text = None
        if i_fend < len(toks) and toks[i_fend].up == "WHERE":
            i_wend = _find_top(toks, depth, {"GROUP", "ORDER", "LIMIT", "HAVING", "WINDOW", ";"}, i_fend + 1)
            wt = toks[i_fend + 1:i_wend]
            if wt:
                where_text = sql[wt[0].start:wt[-1].end]
                if key is not None:
                    conj = _split_and(wt)
                    for c in conj or []:
                        lit = _key_literal(c, key.lower(), quals)
                        if lit is not None:
                            st.point_table, st.point_key = table, con.execute(
                                f"SELECT CAST({lit} AS TEXT)").fetchone()[0]
                            break
        if key is not None:
            st.readset_sql = f"SELECT {qi(key)} FROM {from_text}" + (f" WHERE {where_text}" if where_text else "")
        return st

    if kind == "write" and verb in ("UPDATE", "DELETE") and len({t.lower() for t in writes}) == 1:
        table = writes[0]
        key = keys.get(table.lower())
        if first != verb or (verb == "UPDATE" and len(toks) > 1 and toks[1].up == "OR"):
            st.note = "prefixed_write"
            return st
        i_set = _find_top(toks, depth, {"SET"}) if verb == "UPDATE" else 0
        i_where = _find_top(toks, depth, {"WHERE"}, i_set)
        if verb == "UPDATE" and _find_top(toks, depth, {"FROM"}, i_set) < i_where:
            st.note = "update_from"
            return st
        if i_where < len(toks):
            i_wend = _find_top(toks, depth, {"RETURNING", "ORDER", "LIMIT", ";"}, i_where + 1)
            wt = toks[i_where + 1:i_wend]
            if wt:
                st.where_text = sql[wt[0].start:wt[-1].end]
                if key is not None:
                    if verb == "UPDATE" and key.lower() in st.set_cols:
                        st.note = "sets_key"
                    else:
                        for c in _split_and(wt) or []:
                            lit = _key_literal(c, key.lower(), {table.lower()})
                            if lit is not None:
                                st.point_table, st.point_key = table, con.execute(
                                    f"SELECT CAST({lit} AS TEXT)").fetchone()[0]
                                break
    return st


# ----------------------------------------------------------------------------- scopes

def _enc(s: str) -> str:
    return s.replace("%", "%25").replace("/", "%2F")


def table_scope(db: str, table: str) -> str:
    return f"sql:{db}/{_enc(table.lower())}"


def row_scope(db: str, table: str, key: Optional[str]) -> str:
    """Row scope named by key value; '' collapses to the table scope (coarser, still safe).

    Stored keys are TEXT (TEXT affinity); a BLOB key (never a point-read target, since blob
    literals are not accepted as point literals) is named by its repr.
    """
    if key is None:
        return f"{table_scope(db, table)}/{NULL_KEY}"
    return f"{table_scope(db, table)}/{_enc(key if isinstance(key, str) else repr(key))}"


def _tables_or_global(db: str, tables, known: set) -> list:
    out = []
    for t in tables:
        if t.lower() not in known:
            return [GLOBAL]
        out.append(table_scope(db, t))
    return out or [GLOBAL]


def read_scopes(st: Stmt, gran: str, db: str, known: set, readset=None) -> list:
    if gran == "global":
        return [GLOBAL]
    if gran in ("record", "rowset", "rowset_ti") and st.point_key is not None:
        return [row_scope(db, st.point_table, st.point_key)]
    if gran in ("rowset", "rowset_ti") and readset is not None:
        return [row_scope(db, st.tables_read[0], k) for k in readset] or \
               [f"{table_scope(db, st.tables_read[0])}/{ROWSET_EMPTY}"]
    return _tables_or_global(db, st.tables_read, known)


def write_scopes(st: Stmt, gran: str, db: str, known: set, keyed: set, changes=()) -> list:
    """Scopes an internal (TwinHash-observed) write bumps.  ``changes``: its change-log rows."""
    if gran == "global":
        return [GLOBAL]
    if gran in ("rowset", "rowset_ti"):
        return change_scopes(changes, gran, db, keyed)
    if gran == "record" and st.point_key is not None:
        return [row_scope(db, st.point_table, st.point_key)]
    return _tables_or_global(db, st.tables_written, known)


def change_scopes(changes, gran: str, db: str, keyed: set) -> list:
    """Scopes for change-log events (op, tbl, old_key, new_key): the CDC/binlog signal path."""
    out = []
    for op, tbl, old, new in changes:
        if gran == "global":
            return [GLOBAL]
        if gran == "table" or tbl.lower() not in keyed or (op == "I" and gran in ("record", "rowset_ti")):
            out.append(table_scope(db, tbl))
        elif op == "I":
            out.append(row_scope(db, tbl, new))
        elif op == "D":
            out.append(row_scope(db, tbl, old))
        else:
            out.append(row_scope(db, tbl, old))
            out.append(row_scope(db, tbl, new))
    return out


# ----------------------------------------------------------------------------- workload

@dataclass
class Bundle:
    db: str
    tables: list
    stmts: list = field(default_factory=list)     # Stmt, index = sid
    tasks: list = field(default_factory=list)     # dict(idx, qtype, table, stream=[(sid, origin)])


def validate_gold(task: Task) -> str:
    """'ok' if the gold SQL is one statement that executes on the task's initial table."""
    if not task.gold or not task.gold.strip():
        return "no_gold_sql"
    con = sqlite3.connect(":memory:", isolation_level=None)
    try:
        create_tables(con, [TableSpec(task.table_name, task.columns, task.rows, None, task.table_hash)], cdc=False)
    except sqlite3.Error:
        return "table_load_error"
    try:
        con.execute(task.gold).fetchall()
    except sqlite3.ProgrammingError:
        return "multi_statement"
    except (sqlite3.Error, ValueError) as e:
        return "sqlite_error:" + str(e).split(":")[0][:40]
    finally:
        con.close()
    return "ok"


def make_bundles(tables: list[TableSpec], size: int) -> list[list[TableSpec]]:
    """Deterministic bundling (content-hash order) with distinct (case-insensitive) table names."""
    bundles: list[list[TableSpec]] = []
    for tb in sorted(tables, key=lambda t: t.table_hash):
        for b in bundles:
            if len(b) < size and tb.name.lower() not in {x.name.lower() for x in b}:
                b.append(tb)
                break
        else:
            bundles.append([tb])
    return bundles


def build_workload(dataset: str, bundle_size: int = 8) -> tuple[list[Bundle], dict]:
    tasks = load_tasks(dataset)
    status, errors = Counter(), Counter()
    valid = []
    for t in tasks:
        s = validate_gold(t)
        status[s.split(":")[0]] += 1
        if s.startswith("sqlite_error"):
            errors[s.split(":", 1)[1]] += 1
        if s == "ok":
            valid.append(t)
    by_table: dict[str, list[Task]] = defaultdict(list)
    for t in valid:
        by_table[t.table_hash].append(t)
    specs = {}
    for h, ts in by_table.items():
        t0 = ts[0]
        specs[h] = TableSpec(t0.table_name, t0.columns, t0.rows, infer_key(t0.columns, t0.rows), h)
    bundles = []
    stats = Counter()
    for bi, group in enumerate(make_bundles(list(specs.values()), bundle_size)):
        b = Bundle(db=f"{dataset}-b{bi:03d}", tables=group)
        con = sqlite3.connect(":memory:", isolation_level=None)
        create_tables(con, group, cdc=False)
        keys = {tb.name.lower(): tb.key for tb in group}
        sid_of: dict[str, int] = {}

        def add(sql: str) -> Optional[int]:
            if sql in sid_of:
                return sid_of[sql]
            st = analyze(con, sql, keys)
            if st.readset_sql is not None:
                try:
                    con.execute(st.readset_sql).fetchall()
                except sqlite3.Error:
                    st.readset_sql = None
            sid_of[sql] = len(b.stmts)
            b.stmts.append(st)
            return sid_of[sql]

        for tb in group:
            add(f"SELECT * FROM {qi(tb.name)}")
        for tb in group:
            for t in sorted(by_table[tb.table_hash], key=lambda x: x.idx):
                e = sid_of[f"SELECT * FROM {qi(tb.name)}"]
                g = add(t.gold)
                gst = b.stmts[g]
                if gst.kind == "read":
                    stream = [(e, "explore"), (g, "gold"), (g, "gold_recheck")]
                elif gst.kind == "write":
                    p = None
                    if gst.verb in ("UPDATE", "DELETE") and gst.where_text:
                        psql = f"SELECT * FROM {qi(gst.tables_written[0])} WHERE {gst.where_text}"
                        try:
                            con.execute(psql).fetchall()
                            p = add(psql)
                        except sqlite3.Error:
                            stats["check_read_invalid"] += 1
                    if p is not None:
                        stream = [(e, "explore"), (p, "check"), (g, "gold"), (p, "check")]
                    else:
                        stream = [(e, "explore"), (g, "gold"), (e, "check")]
                else:
                    stats["gold_other_kind_dropped"] += 1
                    continue
                b.tasks.append({"idx": t.idx, "qtype": t.qtype, "table": tb.name, "stream": stream})
        con.close()
        bundles.append(b)
    info = {
        "dataset": dataset, "file": DATASETS[dataset], "tasks_total": len(tasks),
        "gold_status": dict(status), "sqlite_error_top": dict(errors.most_common(12)),
        "tasks_valid": len(valid),
        "tables": len(specs), "tables_with_key": sum(1 for s in specs.values() if s.key),
        "tasks_per_table_hist": dict(sorted(Counter(len(v) for v in by_table.values()).items())),
        "bundles": len(bundles), "bundle_size": bundle_size,
        "tasks_in_workload": sum(len(b.tasks) for b in bundles), **{k: v for k, v in stats.items()},
    }
    return bundles, info


def workload_stats(bundles: list[Bundle]) -> dict:
    """Static statement mix of the workload (occurrences in task streams)."""
    occ = Counter()
    for b in bundles:
        for t in b.tasks:
            for sid, origin in t["stream"]:
                st = b.stmts[sid]
                occ[(origin, st.kind, st.verb, st.rclass)] += 1
    rows = [{"origin": o, "kind": k, "verb": v, "class": c, "occurrences": n}
            for (o, k, v, c), n in sorted(occ.items())]
    gold = Counter()
    for b in bundles:
        for t in b.tasks:
            sid = [s for s, o in t["stream"] if o == "gold"][0]
            st = b.stmts[sid]
            gold[f"{st.verb}:{st.rclass}"] += 1
            if st.note:
                gold[f"note:{st.note}"] += 1
    return {"stream_occurrences": rows, "gold_statement_classes": dict(sorted(gold.items()))}


def data_findings() -> dict:
    """Step 1: what the four DBBench files contain (gold SQL, write types, sharing)."""
    out = {}
    for fname in ALL_FILES:
        data = load_raw(fname)
        types = Counter(e["type"][0] for e in data)
        where = Counter()
        verbs = Counter()
        for e in data:
            g, f = _gold_sql(e)
            where[f"{e['type'][0]}:{f or 'none'}"] += 1
            if g:
                m = re.match(r"\s*`?\s*([A-Za-z]+)", g)
                verbs[m.group(1).upper() if m else "?"] += 1
        tabs = Counter()
        for e in data:
            info = _table_info(e)
            tabs[json.dumps([e["table"]["table_name"], info["columns"], info["rows"]], ensure_ascii=False)] += 1
        out[fname] = {
            "tasks": len(data), "types": dict(types.most_common()),
            "gold_sql_location_by_type": dict(sorted(where.items())),
            "gold_sql_first_word": dict(verbs.most_common()),
            "delete_statements": sum(1 for e in data if (_gold_sql(e)[0] or "").lstrip(" `\n").upper().startswith("DELETE")),
            "distinct_tables": len(tabs),
            "tables_shared_by_2plus_tasks": sum(1 for v in tabs.values() if v >= 2),
            "tasks_on_shared_tables": sum(v for v in tabs.values() if v >= 2),
            "max_tasks_per_table": max(tabs.values()),
        }
    std_keys = {(e["description"], e["table"]["table_name"]) for e in load_raw("db_out_new.jsonl")}
    out["overlap_with_db_out_new"] = {
        f: sum((e["description"], e["table"]["table_name"]) in std_keys for e in load_raw(f))
        for f in ("standard.jsonl", "dev.jsonl", "extend_std.json")}
    return out
