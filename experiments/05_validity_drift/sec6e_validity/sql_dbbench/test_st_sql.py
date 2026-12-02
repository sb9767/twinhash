#!/usr/bin/env python3
"""Tests for the ST-SQL workload/replay (st_sql_workload.py, st_sql_replay.py).

Run:  PYTHONDONTWRITEBYTECODE=1 python -m pytest -q test_st_sql.py
Checks: statement classification (point vs predicate, row vs table writes, conservative
fallbacks), scope naming, the phantom argument on StateEpochs (table scope invalidated by an
insert / an update into the predicate, a row-level read set is not), the change-log triggers
(writer ids, old/new keys), and on real DBBench bundles: ST-full never serves stale, ST-internal
never does without an external writer, ST-none does, the write-scope audit is clean, and the
replay is deterministic.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import st_sql_replay as R  # noqa: E402
import st_sql_workload as W  # noqa: E402
from oit.state_epoch import GLOBAL, StateEpochs  # noqa: E402

DB = "t-b000"
TB = W.TableSpec("Race Results", ("Name", "Team", "Laps"),
                 (("Ann", "A", "10"), ("Bob", "B", "12"), ("Cy", "A", "9")), "Name", "h0")


@pytest.fixture()
def con():
    c = sqlite3.connect(":memory:", isolation_level=None)
    W.create_tables(c, [TB], cdc=False)
    yield c
    c.close()


def cls(con, sql):
    st = W.analyze(con, sql, {"race results": "Name"})
    return st.rclass, st.point_key


@pytest.mark.parametrize("sql,expected", [
    ("SELECT * FROM `Race Results` WHERE Name = 'Ann'", ("point", "Ann")),
    ("SELECT Laps FROM \"Race Results\" WHERE `Name`='Ann' AND Laps BETWEEN 1 AND 20;", ("point", "Ann")),
    ("SELECT * FROM `Race Results` WHERE (Name = 'Ann')", ("point", "Ann")),
    ("SELECT r.Laps FROM `Race Results` AS r WHERE r.Name = 'Ann'", ("point", "Ann")),
    ("SELECT * FROM `Race Results` WHERE 'Ann' = Name", ("point", "Ann")),
    ("SELECT * FROM `Race Results` WHERE Name = 5", ("point", "5")),
    ("SELECT * FROM `Race Results` WHERE Name = 5.0", ("point", "5.0")),
    ("SELECT * FROM `Race Results` WHERE Name = 'Ann' OR Team = 'B'", ("predicate", None)),
    ("SELECT * FROM `Race Results` WHERE Name = \"Ann\"", ("predicate", None)),
    ("SELECT * FROM `Race Results` WHERE Name = 'Ann' AND Laps > (SELECT AVG(Laps) FROM `Race Results`)",
     ("predicate", None)),
    ("SELECT COUNT(*) FROM `Race Results` WHERE Team = 'A'", ("predicate", None)),
    ("SELECT * FROM `Race Results` a, `Race Results` b WHERE a.Name = 'Ann'", ("predicate", None)),
    ("SELECT * FROM `Race Results` WHERE Name LIKE 'Ann'", ("predicate", None)),
    ("SELECT random() FROM `Race Results` WHERE Name = 'Ann'", ("volatile", "Ann")),
    ("UPDATE `Race Results` SET Laps = '11' WHERE Name = 'Ann'", ("row", "Ann")),
    ("UPDATE `Race Results` SET Laps = '11' WHERE Name = 'Ann' AND Team = 'A'", ("row", "Ann")),
    ("UPDATE `Race Results` SET Name = 'Zed' WHERE Name = 'Ann'", ("table", None)),
    ("UPDATE `Race Results` SET Laps = '11' WHERE Team = 'A'", ("table", None)),
    ("UPDATE `Race Results` SET Laps = '11' WHERE Name = 'Ann' OR Team = 'A'", ("table", None)),
    ("DELETE FROM `Race Results` WHERE Name = 'Bob'", ("row", "Bob")),
    ("INSERT INTO `Race Results` VALUES ('Dee', 'C', '3')", ("table", None)),
])
def test_classification(con, sql, expected):
    assert cls(con, sql) == expected


def test_record_scopes(con):
    known, keyed = {"race results"}, {"race results"}
    pt = W.analyze(con, "SELECT * FROM `Race Results` WHERE Name = 'Ann'", {"race results": "Name"})
    pr = W.analyze(con, "SELECT * FROM `Race Results` WHERE Team = 'A'", {"race results": "Name"})
    ins = W.analyze(con, "INSERT INTO `Race Results` VALUES ('D', 'A', '1')", {"race results": "Name"})
    assert W.read_scopes(pt, "record", DB, known) == ["sql:t-b000/race results/Ann"]
    assert W.read_scopes(pr, "record", DB, known) == ["sql:t-b000/race results"]
    assert W.read_scopes(pt, "table", DB, known) == ["sql:t-b000/race results"]
    assert W.read_scopes(pt, "global", DB, known) == [GLOBAL]
    assert W.write_scopes(ins, "record", DB, known, keyed) == ["sql:t-b000/race results"]
    assert W.row_scope(DB, "a/b", "1-1/8") == "sql:t-b000/a%2Fb/1-1%2F8"
    # CDC events: row-level for U/D, table-level for I at record granularity
    ev = [("U", "Race Results", "Ann", "Ann"), ("I", "Race Results", None, "Dee"), ("D", "Race Results", "Bob", None)]
    assert W.change_scopes(ev, "record", DB, keyed) == [
        "sql:t-b000/race results/Ann", "sql:t-b000/race results/Ann", "sql:t-b000/race results",
        "sql:t-b000/race results/Bob"]
    assert W.change_scopes(ev, "rowset", DB, keyed)[2] == "sql:t-b000/race results/Dee"
    assert W.change_scopes(ev, "rowset_ti", DB, keyed)[2] == "sql:t-b000/race results"


def test_phantom_argument():
    """Predicate read at table scope is invalidated by phantoms; a row-level read set is not."""
    table = W.table_scope(DB, "Race Results")
    rows_matched = [W.row_scope(DB, "Race Results", k) for k in ("Ann", "Cy")]  # Team = 'A'
    c = StateEpochs()
    t_table, t_rows = c.epoch([table]), c.epoch(rows_matched)
    c.bump(W.row_scope(DB, "Race Results", "Dee"))   # INSERT of a new Team='A' row, row-level signal
    assert c.epoch([table]) != t_table
    assert c.epoch(rows_matched) == t_rows            # phantom insert missed
    t_table, t_rows = c.epoch([table]), c.epoch(rows_matched)
    c.bump(W.row_scope(DB, "Race Results", "Bob"))   # UPDATE moving Bob into Team='A'
    assert c.epoch([table]) != t_table
    assert c.epoch(rows_matched) == t_rows            # update-into-predicate missed
    t_other = c.epoch([W.row_scope(DB, "Race Results", "Ann")])
    c.bump(W.row_scope(DB, "Race Results", "Bob"))
    assert c.epoch([W.row_scope(DB, "Race Results", "Ann")]) == t_other   # sibling row untouched


def test_changelog_triggers(tmp_path):
    path = str(tmp_path / "x.sqlite")
    setup = W.open_writer(path, "setup")
    W.create_tables(setup, [TB], cdc=True)
    setup.close()
    s0, ext = W.open_writer(path, "s0"), W.open_writer(path, "ext")
    s0.execute("UPDATE `Race Results` SET Laps = '1' WHERE Name = 'Ann'")
    ext.execute("INSERT INTO `Race Results` VALUES ('Dee', 'A', '2')")
    ext.execute("UPDATE `Race Results` SET Name = 'Bo' WHERE Name = 'Bob'")
    ext.execute("DELETE FROM `Race Results` WHERE Name = 'Cy'")
    log = s0.execute(f"SELECT writer, tbl, op, old_key, new_key FROM {W.CHANGELOG} ORDER BY seq").fetchall()
    assert log == [("s0", "Race Results", "U", "Ann", "Ann"), ("ext", "Race Results", "I", None, "Dee"),
                   ("ext", "Race Results", "U", "Bob", "Bo"), ("ext", "Race Results", "D", "Cy", None)]


@pytest.fixture(scope="module")
def dbo_bundles():
    if not W.RAW_DIR.exists():
        pytest.skip("needs the raw records in results/raw/")
    bundles, _ = W.build_workload("dbo")
    return bundles[:4]


def _cfg(r, pol, gran):
    return r["cfg"][f"{pol}|{gran}"]


def test_episode_safety(dbo_bundles, tmp_path):
    for b in dbo_bundles:
        for K, p in ((1, 0.0), (4, 0.0), (8, 0.3)):
            r = R.run_episode(b, K, p, 0, 16.0, str(tmp_path))
            assert r["ep"].get("audit_write_scope_violations", 0) == 0
            assert r["ep"].get("foreign_changes_in_write", 0) == 0
            for g in ("record", "table", "global"):
                assert _cfg(r, "full", g).get("stale", 0) == 0, (b.db, K, p, g)
                if p == 0:
                    assert _cfg(r, "internal", g).get("stale", 0) == 0, (b.db, K, p, g)
            assert _cfg(r, "none", "record")["served"] >= _cfg(r, "full", "record").get("served", 0)
    total_none = sum(_cfg(R.run_episode(b, 4, 0.0, 0, 16.0, str(tmp_path)), "none", "record").get("stale", 0)
                     for b in dbo_bundles)
    assert total_none > 0, "args-only reuse must serve stale results in a shared DB"


def test_episode_deterministic(dbo_bundles, tmp_path):
    a = R.run_episode(dbo_bundles[0], 4, 0.2, 1, 16.0, str(tmp_path))
    b = R.run_episode(dbo_bundles[0], 4, 0.2, 1, 16.0, str(tmp_path))
    assert a["cfg"] == b["cfg"] and a["ep"] == b["ep"] and a["ext_ops"] == b["ext_ops"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
