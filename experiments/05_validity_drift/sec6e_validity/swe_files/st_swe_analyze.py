#!/usr/bin/env python3
"""ST-SWE analysis: replay fidelity, output nondeterminism, and state-epoch reuse validity on
real SWE-bench checkouts (inputs: run/st_swe_replay.py records under RAW/rev1/st_swe/runs).

Every reuse decision goes through the unified module oit/state_epoch.py (imported, unmodified):

    key   = make_key("bash", TOOL_VERSION, {"command": <exact text>}, epoch)
    epoch = StateEpochs.epoch(read scopes [, now, ttl_s])      one StateEpochs per environment
    write / change signal -> StateEpochs.bump(scope)

A read-only command (policy R's classifier) is served when its key is already cached. Only
successful executions (rc == 0, no exception) are inserted, as in the paper's replay(); commands
whose double execution ever differed in the p=0 run are never cacheable (profiling).

Policies (what calls bump(); granularity = the level scopes are recorded at):
  ST-none             no bumps
  ST-int-coarse       every mutating command bumps the repository scope   (TwinHash sees the call,
                      not which files it changed)
  ST-int-fine         every mutating command bumps the write scopes inferred from its text
                      (unknown -> repository scope)
  ST-full             bumps every change the in-container detector observed after each command and
                      after each external edit (stat walk of /testbed,/tmp,/root = file watch)
  ST-full-content     ST-full, but metadata-only changes (same bytes, new mtime) are not signals
  ST-full-git         change signal = `git status --porcelain` + content hashes of listed files
  ST-ttl10 / ST-ttl60 no bumps, time clock time:<T> on the recorded agent timeline
  R                   swe_safe_reuse.py's deployable rule, via common.tool_reuse_replay.replay()
  oracle-RO           serve a read-only command iff its last output equals the current one
  oracle-all (V)      the paper's oracle (every command a read, fingerprint-verified hits only)
Granularity: file (inferred path scopes), repo (every fs scope -> fs:<inst>/testbed, or fs:<inst>
outside the repo), global (every scope -> GLOBAL).

Stale serve = served output (+rc) differs from what the command printed at that moment in the
replay, excluding calls whose own double execution differed (nondeterministic).
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from st_swe_common import (  # noqa: E402
    OUT_DIR,
    REPO,
    RUNS_DIR,
    WORK_DIR,
    TOOL_VERSION,
    WATCH_ROOTS,
    blake16,
    infer_reads,
    infer_writes,
    list_instance_ids,
    load_instance,
    scope,
    under,
    watched,
)
from oit.state_epoch import GLOBAL, StateEpochs, make_key  # noqa: E402

from common.tool_reuse_replay import ToolEvent, replay  # noqa: E402

RUNS = RUNS_DIR
BASE_TAG = "p0.00_s0"
GRANS = ("file", "repo", "global")
ST_POLICIES = ("ST-none", "ST-int-coarse", "ST-int-fine", "ST-full", "ST-full-content", "ST-full-git",
               "ST-ttl10", "ST-ttl60")
SEES_EXTERNAL = {"ST-full", "ST-full-content", "ST-full-git"}
GRAN_FREE = {"ST-none", "ST-ttl10", "ST-ttl60"}


@dataclass
class Ev:
    kind: str                       # "cmd" | "inject"
    idx: int
    text: str = ""
    is_ro: bool = False
    fp: str = ""                    # output digest + rc + exception flag (what the agent observes)
    success: bool = False
    t: float = 0.0                  # measured exec time in this run (s)
    rec_t: float = 0.0              # recorded exec time in the agent's run (s)
    rec_start: float = 0.0          # recorded start offset (s) -> TTL clock
    nondet_run: bool = False        # this call's double execution differed
    reads: list = field(default_factory=list)       # absolute paths
    read_unknown: bool = False
    walk: list = field(default_factory=list)        # observed changes (detector)
    git: list = field(default_factory=list)
    head_changed: bool = False
    index_changed: bool = False
    inj_path: str = ""


def fp_of(rec: dict) -> str:
    return f"{rec['out_digest']}|{rec['rc']}|{1 if rec.get('exc') else 0}"


def load_run(tag: str, iid: str, inst) -> list[Ev] | None:
    path = RUNS / tag / f"{iid}.jsonl"
    meta = RUNS / tag / f"{iid}.meta.json"
    if not path.exists() or not meta.exists() or json.loads(meta.read_text()).get("status") != "ok":
        return None
    evs: list[Ev] = []
    read_cache: dict[str, tuple] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["type"] == "inject":
            s = r["snap"]
            evs.append(Ev("inject", r["idx"], walk=s["walk"], git=s["git"], head_changed=s["head_changed"],
                          index_changed=s["index_changed"], inj_path=r["path"]))
        elif r["type"] == "cmd":
            c = inst.cmds[r["idx"]]
            assert blake16(c.text) == r["cmd_digest"]
            if c.text not in read_cache:
                rs = infer_reads(c.text) if c.is_ro else None
                read_cache[c.text] = (rs.paths, rs.unknown) if rs else ([], False)
            paths, unk = read_cache[c.text]
            s = r["snap"]
            nd = c.is_ro and ("out2_digest" in r) and (r["out2_digest"] != r["out_digest"] or r["rc2"] != r["rc"]
                                                      or bool(r.get("exc2")) != bool(r.get("exc")))
            evs.append(Ev("cmd", r["idx"], text=c.text, is_ro=c.is_ro, fp=fp_of(r),
                          success=(r["rc"] == 0 and not r.get("exc")), t=r["t"], rec_t=c.rec_elapsed_s,
                          rec_start=c.rec_start_s, nondet_run=nd, reads=paths, read_unknown=unk,
                          walk=s["walk"], git=s["git"], head_changed=s["head_changed"],
                          index_changed=s["index_changed"]))
    ncmd = sum(1 for e in evs if e.kind == "cmd")
    if ncmd != len(inst.cmds):
        raise RuntimeError(f"{tag}/{iid}: {ncmd} cmd records vs {len(inst.cmds)} commands")
    return evs


# --------------------------------------------------------------------------------------------
# scopes
# --------------------------------------------------------------------------------------------
def gran_map(s: str, iid: str, gran: str) -> str:
    if gran == "file" or s == GLOBAL:
        return s
    if gran == "global":
        return GLOBAL
    repo = scope(iid, REPO)
    if s == repo or s.startswith(repo + "/"):
        return repo
    return "fs:" + iid


def observed_scopes(ev: Ev, iid: str, mode: str) -> list[str]:
    """Change signal -> scopes to bump. mode: walk | content | git."""
    out = []
    if mode in ("walk", "content"):
        for ch in ev.walk:
            path, typ, kind, cc = ch[0], ch[1], ch[2], ch[3]
            if typ == "mod" and kind == "d":
                if mode == "content":
                    continue  # entry adds/removes are signalled through the children themselves
                # a directory's own metadata: invalidate readers of the directory and its
                # ancestors, not readers of its other children (pseudo-child "<dir>/.")
                out.append(scope(iid, path.rstrip("/") + "/."))
                continue
            if typ == "mod" and mode == "content" and not cc:
                continue
            out.append(scope(iid, path))
    else:
        out.extend(scope(iid, p) for p in ev.git)
    if ev.head_changed:
        out.append(scope(iid, REPO))
    if ev.index_changed:
        out.append(scope(iid, REPO + "/.git"))
    return out


def text_write_scopes(ev: Ev, iid: str, cache: dict) -> list[str]:
    if ev.text not in cache:
        ws = infer_writes(ev.text)
        sc = [scope(iid, p) for p in ws.paths]
        if ws.unknown:
            sc.append(scope(iid, REPO))  # unknown -> repository scope
        cache[ev.text] = sc
    return cache[ev.text]


# --------------------------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------------------------
@dataclass
class Stats:
    calls: int = 0
    reads: int = 0
    cacheable: int = 0
    served: int = 0
    stale: int = 0
    stale_nondet: int = 0
    stale_after_inject: int = 0
    t_total: float = 0.0
    t_saved: float = 0.0
    t_saved_ok: float = 0.0
    rec_t_total: float = 0.0
    rec_t_saved: float = 0.0
    tokens: int = 0
    bumps: int = 0
    stale_events: list = field(default_factory=list)

    def add(self, o: "Stats"):
        for k in ("calls", "reads", "cacheable", "served", "stale", "stale_nondet", "stale_after_inject",
                  "t_total", "t_saved", "t_saved_ok", "rec_t_total", "rec_t_saved", "tokens", "bumps"):
            setattr(self, k, getattr(self, k) + getattr(o, k))


def simulate(evs: list[Ev], iid: str, policy: str, gran: str, nondet_profile: set, cache_any_rc: bool,
             wcache: dict, use_profile: bool = True) -> Stats:
    st = Stats()
    clocks = StateEpochs()
    cache: dict[str, tuple] = {}
    ttl = {"ST-ttl10": 10.0, "ST-ttl60": 60.0}.get(policy)
    mode = {"ST-full": "walk", "ST-full-content": "content", "ST-full-git": "git"}.get(policy)
    injected_paths: set = set()

    def bump_all(scopes):
        for s in set(gran_map(x, iid, gran) for x in scopes):
            clocks.bump(s)
            st.bumps += 1

    for ev in evs:
        if ev.kind == "inject":
            injected_paths.add(ev.inj_path)
            if policy in SEES_EXTERNAL:
                bump_all(observed_scopes(ev, iid, mode))
            continue
        st.calls += 1
        st.t_total += ev.t
        st.rec_t_total += ev.rec_t
        if ev.is_ro:
            st.reads += 1
            ok = not (use_profile and ev.text in nondet_profile)
            if mode is not None:
                wroots = WATCH_ROOTS if mode != "git" else (REPO,)
                ok = ok and all(any(under(p, r) for r in wroots) for p in ev.reads)
            if ok:
                st.cacheable += 1
                scopes = [GLOBAL] if ev.read_unknown else [scope(iid, p) for p in ev.reads]
                scopes = sorted(set(gran_map(s, iid, gran) for s in scopes)) or [GLOBAL]
                token = clocks.epoch(scopes, now=ev.rec_start, ttl_s=ttl) if ttl else clocks.epoch(scopes)
                st.tokens += 1
                key = make_key("bash", TOOL_VERSION, {"command": ev.text}, token)
                ent = cache.get(key)
                if ent is not None:
                    st.served += 1
                    st.t_saved += ev.t
                    st.rec_t_saved += ev.rec_t
                    if ent[0] != ev.fp:
                        if ev.nondet_run or ev.text in nondet_profile:
                            st.stale_nondet += 1
                        else:
                            st.stale += 1
                            after_inj = any(p in injected_paths for p in ev.reads) or \
                                any(any(under(q, p) for q in injected_paths) for p in ev.reads)
                            st.stale_after_inject += 1 if after_inj else 0
                            st.stale_events.append({"idx": ev.idx, "provider_idx": ent[1], "command": ev.text[:200],
                                                    "reads": ";".join(ev.reads)[:300],
                                                    "injected_read": after_inj})
                    else:
                        st.t_saved_ok += ev.t
                elif ev.success or cache_any_rc:
                    cache[key] = (ev.fp, ev.idx)
        # bumps after the call
        if policy == "ST-int-coarse" and not ev.is_ro:
            bump_all([scope(iid, REPO)])
        elif policy == "ST-int-fine" and not ev.is_ro:
            bump_all(text_write_scopes(ev, iid, wcache))
        elif mode is not None:
            sc = observed_scopes(ev, iid, mode)
            if sc:
                bump_all(sc)
    return st


def oracle_ro(evs: list[Ev], nondet_profile: set, cache_any_rc: bool) -> Stats:
    st = Stats()
    last: dict[str, str] = {}
    for ev in evs:
        if ev.kind != "cmd":
            continue
        st.calls += 1
        st.t_total += ev.t
        st.rec_t_total += ev.rec_t
        if not ev.is_ro:
            continue
        st.reads += 1
        if ev.text in nondet_profile:
            continue
        st.cacheable += 1
        if last.get(ev.text) == ev.fp:
            st.served += 1
            st.t_saved += ev.t
            st.t_saved_ok += ev.t
            st.rec_t_saved += ev.rec_t
            continue
        if ev.success or cache_any_rc:
            last[ev.text] = ev.fp
        else:
            last.pop(ev.text, None)
    return st


def replay_ref(evs: list[Ev], iid: str, all_reads: bool, nondet_profile: set) -> tuple[Stats, object]:
    """R (classifier reads/writes) or V (every call a read) through the paper's own replay()."""
    tes = []
    for ev in evs:
        if ev.kind != "cmd":
            continue
        tes.append(ToolEvent(workload="st_swe", task_scope=iid, share_domain="swe::lite", tool="bash",
                             input_key=blake16(ev.text), output_bytes=0, elapsed_ms=ev.t * 1000.0,
                             success=ev.success, is_read=True if all_reads else ev.is_ro,
                             is_write=False if all_reads else not ev.is_ro, task_pass=None, group_id=iid,
                             output_fp=ev.fp))
    rs = replay(tes, "same_task")
    st = Stats(calls=rs.calls, reads=sum(1 for e in evs if e.kind == "cmd" and e.is_ro), served=rs.hits,
               t_total=rs.total_ms / 1000.0, t_saved=0.0, t_saved_ok=rs.avoided_ms / 1000.0)
    return st, rs


def recorded_check(insts: dict) -> dict:
    """Sanity check of the simulator on the RECORDED trace (no replay): policy R through the
    state-epoch simulator (ST-int-coarse @ global, no profiling) and through the paper's replay()
    must both give swe_safe_reuse.py's numbers (373 served, 0 unsafe, 86750.5 ms avoided), and the
    oracle V must give the paper's 695 verified hits / 25.78%."""
    tot = Counter()
    for iid, inst in insts.items():
        evs = [Ev("cmd", c.idx, text=c.text, is_ro=c.is_ro, fp=blake16(c.rec_output),
                  success=(c.rec_rc == 0 and not c.rec_exc), t=c.rec_elapsed_s, rec_t=c.rec_elapsed_s,
                  rec_start=c.rec_start_s) for c in inst.cmds]
        st = simulate(evs, iid, "ST-int-coarse", "global", set(), False, {}, use_profile=False)
        _, rs = replay_ref(evs, iid, all_reads=False, nondet_profile=set())
        _, rv = replay_ref(evs, iid, all_reads=True, nondet_profile=set())
        tot["st_served"] += st.served
        tot["st_stale"] += st.stale + st.stale_nondet
        tot["st_saved_ms"] += st.t_saved_ok * 1000.0
        tot["r_hits"] += rs.hits
        tot["r_mismatch"] += rs.mismatch_hits
        tot["r_avoided_ms"] += rs.avoided_ms
        tot["total_ms"] += rs.total_ms
        tot["v_verified"] += rv.verified_hits
        tot["v_avoided_ms"] += rv.avoided_ms
    out = {k: round(v, 1) for k, v in tot.items()}
    out["r_time_saved_pct"] = pct(tot["r_avoided_ms"], tot["total_ms"])
    out["v_time_saved_pct"] = pct(tot["v_avoided_ms"], tot["total_ms"])
    out["reproduces_swe_safe_R"] = (tot["st_served"] == tot["r_hits"] == 373 and tot["st_stale"] == 0
                                   and tot["r_mismatch"] == 0 and abs(tot["r_avoided_ms"] - 86750.5) < 0.5)
    out["reproduces_paper_V"] = tot["v_verified"] == 695 and abs(out["v_time_saved_pct"] - 25.775) < 0.01
    return out


HEADLINE = [("ST-none", "file"), ("ST-ttl60", "file"), ("ST-int-coarse", "file"), ("ST-int-coarse", "global"),
            ("ST-int-fine", "file"), ("ST-int-fine", "repo"), ("ST-full", "file"), ("ST-full", "repo"),
            ("ST-full", "global"), ("ST-full-content", "file"), ("ST-full-git", "file"), ("R", "global"),
            ("oracle-RO", "-"), ("oracle-all(V)", "-")]


def write_headline(sum_rows: list[dict]) -> list[dict]:
    idx = {(r["p"], r["mode"], r["policy"], r["granularity"]): r for r in sum_rows if r["cache_rc"] == "success"}
    scen = sorted({(r["p"], r["mode"]) for r in sum_rows})
    rows = []
    for pol, gran in HEADLINE:
        row = {"policy": pol, "granularity": gran}
        for p, mode in scen:
            r = idx.get((p, mode, pol, gran))
            if r is None:
                continue
            lab = "p0" if p == 0 else f"{mode}{p:g}"
            row[f"{lab}_hit_pct"] = r["hit_rate_pct_mean"]
            row[f"{lab}_stale"] = r["stale_mean"]
            row[f"{lab}_stale_pct_served"] = r["stale_rate_pct_mean"]
            row[f"{lab}_saved_pct"] = r["time_saved_pct_mean"]
        rows.append(row)
    write_csv(OUT_DIR / "headline.csv", rows)
    return rows


def write_concentration(metric_rows: list[dict]) -> list[dict]:
    rows = []
    base = [r for r in metric_rows if r["tag"] == BASE_TAG and r["cache_rc"] == "success" and r["instance"] != "ALL"]
    by = defaultdict(list)
    for r in base:
        by[(r["policy"], r["granularity"])].append(r)
    for (pol, gran), rs in sorted(by.items()):
        served = sorted(((r["served"], r["instance"]) for r in rs), reverse=True)
        tot = sum(x for x, _ in served)
        saved = sorted(r["time_saved_pct"] for r in rs)
        rows.append({"policy": pol, "granularity": gran, "served_total": tot,
                     "instances_with_hits": sum(1 for x, _ in served if x > 0), "instances": len(rs),
                     "top1": f"{served[0][1]}:{served[0][0]}" if served else "",
                     "top2_share_pct": pct(sum(x for x, _ in served[:2]), tot),
                     "top3_share_pct": pct(sum(x for x, _ in served[:3]), tot),
                     "median_instance_time_saved_pct": saved[len(saved) // 2] if saved else 0.0,
                     "per_instance_served": ";".join(f"{i.split('__')[-1]}={x}" for x, i in served if x > 0)})
    write_csv(OUT_DIR / "concentration.csv", rows)
    return rows


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------
def parse_tag(tag: str) -> tuple[float, int, str]:
    m = re.fullmatch(r"p([0-9.]+)_s(\d+)(?:_([a-z]+))?", tag)
    return float(m.group(1)), int(m.group(2)), (m.group(3) or "")


def pct(a, b):
    return round(100.0 * a / b, 3) if b else 0.0


def row_of(tag, p, seed, iid, policy, gran, variant, st: Stats) -> dict:
    return {
        "tag": tag, "p": p, "seed": seed, "mode": parse_tag(tag)[2], "instance": iid, "policy": policy,
        "granularity": gran,
        "cache_rc": variant, "calls": st.calls, "reads": st.reads, "cacheable": st.cacheable,
        "served": st.served, "stale": st.stale, "stale_nondet": st.stale_nondet,
        "stale_after_injection": st.stale_after_inject,
        "hit_rate_pct": pct(st.served, st.reads), "stale_rate_pct": pct(st.stale, st.served),
        "stale_per_read_pct": pct(st.stale, st.reads),
        "t_total_s": round(st.t_total, 3), "t_saved_s": round(st.t_saved, 3),
        "time_saved_pct": pct(st.t_saved, st.t_total), "time_saved_correct_pct": pct(st.t_saved_ok, st.t_total),
        "rec_time_saved_pct": pct(st.rec_t_saved, st.rec_t_total), "bumps": st.bumps,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    ids = list_instance_ids()
    insts = {i: load_instance(i) for i in ids}
    tags = sorted(d.name for d in RUNS.iterdir() if d.is_dir()) if RUNS.exists() else []
    if BASE_TAG not in tags:
        raise SystemExit("no base run")

    # ---------------- base run: fidelity + nondeterminism profile ----------------
    base = {i: load_run(BASE_TAG, i, insts[i]) for i in ids}
    missing = [i for i, v in base.items() if v is None]
    if missing:
        print(f"WARNING base run missing for {missing}")
    fid_rows, nd_rows, nd_examples = [], [], []
    nondet_profile: dict[str, set] = {}
    base_raw: dict[str, dict] = {}
    for iid in ids:
        if base[iid] is None:
            continue
        recs = {}
        for line in (RUNS / BASE_TAG / f"{iid}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["type"] == "cmd":
                recs[r["idx"]] = r
        base_raw[iid] = recs
        prof = set()
        n = len(recs)
        exact = sum(1 for r in recs.values() if r["out_digest"] == r["rec_digest"] and r["rc"] == r["rec_rc"])
        ro = [r for r in recs.values() if r["is_ro"]]
        mu = [r for r in recs.values() if not r["is_ro"]]
        ro_exact = sum(1 for r in ro if r["out_digest"] == r["rec_digest"] and r["rc"] == r["rec_rc"])
        mu_exact = sum(1 for r in mu if r["out_digest"] == r["rec_digest"] and r["rc"] == r["rec_rc"])
        rc_match = sum(1 for r in recs.values() if r["rc"] == r["rec_rc"])
        nd_calls = 0
        for r in ro:
            c = insts[iid].cmds[r["idx"]]
            if r["out2_digest"] != r["out_digest"] or r["rc2"] != r["rc"]:
                nd_calls += 1
                prof.add(c.text)
                nd_examples.append({"instance": iid, "idx": r["idx"], "command": c.text[:200],
                                    "len1": len(r["out"]), "len2": len(r.get("out2", "")),
                                    "rc1": r["rc"], "rc2": r["rc2"]})
        nondet_profile[iid] = prof
        mism = [r for r in recs.values() if not (r["out_digest"] == r["rec_digest"] and r["rc"] == r["rec_rc"])]
        det_mism = [r for r in mism if not (r["is_ro"] and insts[iid].cmds[r["idx"]].text in prof)]
        t_rep = sum(r["t"] for r in recs.values())
        t_rec = sum(insts[iid].cmds[k].rec_elapsed_s for k in recs)
        fid_rows.append({"instance": iid, "commands": n, "exact_match": exact, "exact_match_pct": pct(exact, n),
                         "ro_commands": len(ro), "ro_exact": ro_exact, "mu_commands": len(mu), "mu_exact": mu_exact,
                         "rc_match": rc_match, "mismatch": len(mism), "mismatch_excl_nondet_ro": len(det_mism),
                         "replay_tool_s": round(t_rep, 2), "recorded_tool_s": round(t_rec, 2)})
        nd_rows.append({"instance": iid, "ro_calls": len(ro), "nondet_ro_calls": nd_calls,
                        "nondet_pct_of_ro": pct(nd_calls, len(ro)),
                        "distinct_ro_cmds": len({insts[iid].cmds[r['idx']].text for r in ro}),
                        "distinct_nondet_cmds": len(prof)})
    tot = {k: sum(r[k] for r in fid_rows) for k in ("commands", "exact_match", "ro_commands", "ro_exact",
                                                     "mu_commands", "mu_exact", "rc_match", "mismatch",
                                                     "mismatch_excl_nondet_ro", "replay_tool_s", "recorded_tool_s")}
    fid_rows.append({"instance": "ALL", **tot, "exact_match_pct": pct(tot["exact_match"], tot["commands"])})
    ndt = {k: sum(r[k] for r in nd_rows) for k in ("ro_calls", "nondet_ro_calls", "distinct_ro_cmds",
                                                    "distinct_nondet_cmds")}
    nd_rows.append({"instance": "ALL", **ndt, "nondet_pct_of_ro": pct(ndt["nondet_ro_calls"], ndt["ro_calls"])})
    write_csv(OUT_DIR / "fidelity.csv", fid_rows)
    write_csv(OUT_DIR / "nondeterminism.csv", nd_rows)
    write_csv(OUT_DIR / "nondeterministic_calls.csv", nd_examples)

    # mismatch detail (base run): what differs and why
    mm_rows = []
    for iid, recs in base_raw.items():
        for k, r in sorted(recs.items()):
            if r["out_digest"] == r["rec_digest"] and r["rc"] == r["rec_rc"]:
                continue
            c = insts[iid].cmds[k]
            a, b = c.rec_output, r["out"]
            pre = 0
            while pre < min(len(a), len(b)) and a[pre] == b[pre]:
                pre += 1
            mm_rows.append({"instance": iid, "idx": k, "is_ro": r["is_ro"],
                            "nondet_within_run": r["is_ro"] and c.text in nondet_profile.get(iid, set()),
                            "rc_rec": r["rec_rc"], "rc_replay": r["rc"], "len_rec": len(a), "len_replay": len(b),
                            "first_diff_at": pre, "rec_snippet": a[max(0, pre - 40):pre + 80],
                            "replay_snippet": b[max(0, pre - 40):pre + 80], "command": c.text[:160]})
    write_csv(OUT_DIR / "fidelity_mismatches.csv", mm_rows)

    # ---------------- policy simulation on every run ----------------
    metric_rows, stale_rows, inj_rows, cross_rows = [], [], [], []
    for tag in tags:
        p, seed, mode = parse_tag(tag)
        pooled: dict[tuple, Stats] = defaultdict(Stats)
        for iid in ids:
            evs = load_run(tag, iid, insts[iid])
            if evs is None:
                continue
            prof = nondet_profile.get(iid, set())
            wcache: dict = {}
            # injections: how many later reads did they actually change (vs the p=0 ground truth)?
            if p > 0 and iid in base_raw:
                injs = [e for e in evs if e.kind == "inject"]
                changed = 0
                for e in evs:
                    if e.kind == "cmd" and e.is_ro and e.text not in prof:
                        b = base_raw[iid][e.idx]
                        if fp_of(b) != e.fp:
                            changed += 1
                inj_rows.append({"tag": tag, "p": p, "seed": seed, "mode": mode, "instance": iid,
                                 "injections": len(injs),
                                 "distinct_injected_files": len({e.inj_path for e in injs}),
                                 "det_reads_changed_vs_p0": changed})
            for variant in ("success", "any"):
                any_rc = variant == "any"
                for policy in ST_POLICIES:
                    for gran in (("file",) if policy in GRAN_FREE else GRANS):
                        st = simulate(evs, iid, policy, gran, prof, any_rc, wcache)
                        metric_rows.append(row_of(tag, p, seed, iid, policy, gran, variant, st))
                        pooled[(policy, gran, variant)].add(st)
                        for se in st.stale_events:
                            stale_rows.append({"tag": tag, "instance": iid, "policy": policy, "granularity": gran,
                                               "cache_rc": variant, **se})
                st = oracle_ro(evs, prof, any_rc)
                metric_rows.append(row_of(tag, p, seed, iid, "oracle-RO", "-", variant, st))
                pooled[("oracle-RO", "-", variant)].add(st)
            # R through the paper's replay(); cross-check with the state-epoch simulator
            st_r, rs_r = replay_ref(evs, iid, all_reads=False, nondet_profile=prof)
            mine = simulate(evs, iid, "ST-int-coarse", "global", prof, False, wcache, use_profile=False)
            cross_rows.append({"tag": tag, "instance": iid, "replay_hits": rs_r.hits,
                               "replay_mismatch": rs_r.mismatch_hits, "st_hits": mine.served,
                               "st_stale_all": mine.stale + mine.stale_nondet,
                               "agree": rs_r.hits == mine.served and rs_r.mismatch_hits == mine.stale + mine.stale_nondet})
            mine.t_saved_ok = rs_r.avoided_ms / 1000.0
            metric_rows.append(row_of(tag, p, seed, iid, "R", "global", "success", mine))
            pooled[("R", "global", "success")].add(mine)
            st_v, rs_v = replay_ref(evs, iid, all_reads=True, nondet_profile=prof)
            vst = Stats(calls=rs_v.calls, reads=rs_v.read_calls, cacheable=rs_v.read_calls, served=rs_v.verified_hits,
                        t_total=rs_v.total_ms / 1000.0, t_saved=rs_v.avoided_ms / 1000.0,
                        t_saved_ok=rs_v.avoided_ms / 1000.0)
            metric_rows.append(row_of(tag, p, seed, iid, "oracle-all(V)", "-", "success", vst))
            pooled[("oracle-all(V)", "-", "success")].add(vst)
        for (policy, gran, variant), st in pooled.items():
            metric_rows.append(row_of(tag, p, seed, "ALL", policy, gran, variant, st))
    write_csv(OUT_DIR / "policy_metrics.csv", metric_rows)
    write_csv(WORK_DIR / "stale_serves.csv", stale_rows)  # large; not a paper-facing summary
    write_csv(OUT_DIR / "injections.csv", inj_rows)
    write_csv(OUT_DIR / "r_crosscheck.csv", cross_rows)
    bad = [r for r in cross_rows if not r["agree"]]
    print(f"R cross-check (state-epoch simulator vs paper replay()): {len(cross_rows) - len(bad)}/{len(cross_rows)} agree")

    # ---------------- summary over seeds (pooled rows) ----------------
    summ = defaultdict(list)
    for r in metric_rows:
        if r["instance"] == "ALL":
            summ[(r["p"], r["mode"], r["policy"], r["granularity"], r["cache_rc"])].append(r)
    sum_rows = []
    for (p, mode, policy, gran, variant), rs in sorted(summ.items()):
        def m(k):
            vals = [x[k] for x in rs]
            return round(statistics.mean(vals), 3), round(min(vals), 3), round(max(vals), 3)
        hr, sr, ts, stl, srv = m("hit_rate_pct"), m("stale_rate_pct"), m("time_saved_pct"), m("stale"), m("served")
        sum_rows.append({"p": p, "mode": mode, "policy": policy, "granularity": gran, "cache_rc": variant,
                         "n_seeds": len(rs),
                         "reads": rs[0]["reads"], "served_mean": srv[0], "stale_mean": stl[0], "stale_min": stl[1],
                         "stale_max": stl[2], "hit_rate_pct_mean": hr[0], "stale_rate_pct_mean": sr[0],
                         "stale_rate_pct_max": sr[2], "time_saved_pct_mean": ts[0],
                         "time_saved_correct_pct_mean": round(statistics.mean(x["time_saved_correct_pct"] for x in rs), 3),
                         "stale_after_injection_mean": round(statistics.mean(x["stale_after_injection"] for x in rs), 3)})
    write_csv(OUT_DIR / "policy_summary.csv", sum_rows)

    # ---------------- change-signal cost ----------------
    cost_rows = []
    agg = defaultdict(list)
    for tag in tags:
        for iid in ids:
            path = RUNS / tag / f"{iid}.jsonl"
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r["type"] == "init":
                    agg[(iid, "init")].append(r)
                elif r["type"] in ("cmd", "inject"):
                    s = r["snap"]
                    s["_t_cmd"] = r.get("t", 0.0)
                    s["_is_ro"] = r.get("is_ro", False)
                    s["_kind"] = r["type"]
                    agg[(iid, "snap")].append(s)
    all_snaps = []
    for iid in ids:
        snaps = agg.get((iid, "snap"), [])
        inits = agg.get((iid, "init"), [])
        if not snaps:
            continue
        all_snaps.extend(snaps)
        cost_rows.append(cost_row(iid, snaps, inits))
    cost_rows.append(cost_row("ALL", all_snaps, [x for (i, k), v in agg.items() if k == "init" for x in v]))
    write_csv(OUT_DIR / "signal_cost.csv", cost_rows)

    # ---------------- soundness of the text-level inference vs observed changes (base run) -------
    snd_rows = []
    for iid in ids:
        evs = base[iid]
        if evs is None:
            continue
        wcache: dict = {}
        for e in evs:
            if e.kind != "cmd":
                continue
            content_changes = [c[0] for c in e.walk if not (c[1] == "mod" and (c[2] == "d" or not c[3]))]
            if e.is_ro:
                if content_changes:
                    snd_rows.append({"instance": iid, "idx": e.idx, "issue": "read-only cmd changed files",
                                     "paths": ";".join(content_changes[:5]), "command": e.text[:160]})
                continue
            ws = infer_writes(e.text)
            if ws.unknown:
                continue
            missed = [q for q in content_changes if not any(under(q, w) for w in ws.paths)]
            if missed:
                snd_rows.append({"instance": iid, "idx": e.idx, "issue": "observed change outside inferred write set",
                                 "paths": ";".join(missed[:5]), "command": e.text[:160]})
    write_csv(OUT_DIR / "inference_soundness.csv", snd_rows)

    rec = recorded_check(insts)
    head = write_headline(sum_rows)
    conc = write_concentration(metric_rows)
    summary = {"recorded_trace_check": rec, "fidelity": fid_rows[-1], "nondeterminism": nd_rows[-1],
               "signal_cost": cost_rows[-1], "inference_soundness_issues": len(snd_rows),
               "r_crosscheck_agree": f"{len(cross_rows) - len(bad)}/{len(cross_rows)}",
               "runs": {t: sum(1 for i in ids if (RUNS / t / f"{i}.jsonl").exists()) for t in tags},
               "headline": head}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # ---------------- console ----------------
    print("\nrecorded-trace check:", rec)
    print("\nfidelity:", fid_rows[-1])
    print("nondeterminism:", nd_rows[-1])
    print(f"inference soundness issues: {len(snd_rows)}")
    for r in sum_rows:
        if r["cache_rc"] == "success":
            print(f"p={r['p']:.2f}{r['mode']:>4s} {r['policy']:16s} {r['granularity']:6s} hit={r['hit_rate_pct_mean']:6.2f}% "
                  f"stale={r['stale_mean']:7.1f} ({r['stale_rate_pct_mean']:5.2f}% of served, max {r['stale_max']}) "
                  f"saved={r['time_saved_pct_mean']:6.2f}% n={r['n_seeds']}")
    print("\nsignal cost ALL:", cost_rows[-1])


def cost_row(iid: str, snaps: list, inits: list) -> dict:
    def ms(vals):
        vals = sorted(vals)
        if not vals:
            return 0.0, 0.0, 0.0
        return (round(1000 * statistics.mean(vals), 2), round(1000 * vals[len(vals) // 2], 2),
                round(1000 * vals[min(len(vals) - 1, int(0.95 * len(vals)))], 2))
    cmd_snaps = [s for s in snaps if s["_kind"] == "cmd"]
    t_tool = sum(s["_t_cmd"] for s in cmd_snaps)
    mu_snaps = [s for s in cmd_snaps if not s["_is_ro"]]
    git_t = [s["t_git"] + s["t_ghash"] for s in snaps]
    walk_t = [s["t_walk"] + s["t_whash"] for s in snaps]
    tot_t = [s["t_total"] for s in snaps]
    rt = [s["t_roundtrip"] for s in snaps]
    return {
        "instance": iid, "snapshots": len(snaps), "walk_entries_mean": round(statistics.mean(s["n_walk"] for s in snaps), 1),
        "git_status_ms_mean": ms([s["t_git"] for s in snaps])[0], "git_status_ms_p50": ms([s["t_git"] for s in snaps])[1],
        "git_status_ms_p95": ms([s["t_git"] for s in snaps])[2],
        "git_hash_ms_mean": ms([s["t_ghash"] for s in snaps])[0], "git_listed_mean": round(statistics.mean(s["n_git"] for s in snaps), 1),
        "git_signal_ms_mean": ms(git_t)[0], "git_signal_ms_p95": ms(git_t)[2],
        "walk_ms_mean": ms([s["t_walk"] for s in snaps])[0], "walk_ms_p95": ms([s["t_walk"] for s in snaps])[2],
        "walk_hash_ms_mean": ms([s["t_whash"] for s in snaps])[0],
        "walk_signal_ms_mean": ms(walk_t)[0], "walk_signal_ms_p95": ms(walk_t)[2],
        "snapshot_ms_mean": ms(tot_t)[0], "roundtrip_ms_mean": ms(rt)[0],
        "tool_s_total": round(t_tool, 2),
        "git_signal_pct_of_tool_every_cmd": pct(sum(s["t_git"] + s["t_ghash"] for s in cmd_snaps), t_tool),
        "walk_signal_pct_of_tool_every_cmd": pct(sum(s["t_walk"] + s["t_whash"] for s in cmd_snaps), t_tool),
        "git_signal_pct_of_tool_mutating_only": pct(sum(s["t_git"] + s["t_ghash"] for s in mu_snaps), t_tool),
        "walk_signal_pct_of_tool_mutating_only": pct(sum(s["t_walk"] + s["t_whash"] for s in mu_snaps), t_tool),
        "init_full_hash_ms_mean": round(1000 * statistics.mean(i["t_total"] for i in inits), 1) if inits else 0.0,
        "init_hashed_mb_mean": round(statistics.mean(i["b_whash"] for i in inits) / 1e6, 1) if inits else 0.0,
    }


if __name__ == "__main__":
    main()
