#!/usr/bin/env python3
"""ST-SWE replay: re-execute the recorded mini-swe-agent bash commands in fresh SWE-bench
containers and record ground truth for the state-epoch validity analysis (st_swe_analyze.py).

One job = one (instance, p, seed) = one fresh container from the instance's cached image:

    docker run -d --name ... -w /testbed --rm <image> sleep 2h     (as the agent; --pull never)
    helper = long-lived in-container change detector (st_swe_common.HELPER_SRC), initial snapshot
    for every recorded command, in order:
        [with probability p: EXTERNAL WRITER edits a file that a later read-only command reads --
         done by the helper, i.e. not through TwinHash -- then snapshot. Two edit modes:
           app : append a comment line at the end of the file (benign edit)
           dup : insert, after a line that the later read displays (its p=0 output), a commented
                 copy of that line (adversarial edit: valid Python, visible to grep/cat/sed);
                 falls back to app when no such line exists]
        exec #1: docker exec -w /testbed -e <agent env> <c> bash -c <cmd>, timeout = agent's (60 s)
        exec #2: read-only commands only, immediately again (no state change in between) ->
                 within-run output nondeterminism (profiling)
        snapshot: filesystem diff since the previous snapshot (stat walk + content hashes) and the
                  git-status diff -- the actual change, i.e. the file-watch change signal
    docker rm -f (always, also on error)

Injection times are coupled across p for a given seed (u_i ~ U(0,1) per command, inject iff
u_i < p), so the p=0.01 injection set is a subset of p=0.05's, which is a subset of p=0.1's.

Live launcher (needs Docker + real SWE-bench container images), so it is not part of run_offline.sh;
st_swe_analyze.py replays its recorded output.

Outputs: RAW/rev1/st_swe/runs/<tag>/<instance>.jsonl  (+ .meta.json),
         tag = p0.00_s0 (base run) or p<p>_s<seed>_<mode>
Usage:  st_swe_replay.py [--instances a,b] [--ps 0.01,0.05,0.1] [--seeds 1,2,3] [--modes dup,app]
                         [--workers 2]      (the base run of every instance always goes first)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # swe_files/ (st_swe_common.py)
from st_swe_common import (  # noqa: E402
    Helper,
    RUNS_DIR,
    blake16,
    docker_exec,
    docker_rm,
    docker_run,
    infer_reads,
    list_instance_ids,
    list_st_containers,
    load_instance,
)

RUNS = RUNS_DIR


BASE_TAG = "p0.00_s0"
MAX_HAYSTACK_READS = 5


def tag_of(p: float, seed: int, mode: str = "") -> str:
    return BASE_TAG if p <= 0 else f"p{p:.2f}_s{seed}_{mode}"


def base_outputs(iid: str) -> dict[int, str]:
    path = RUNS / BASE_TAG / f"{iid}.jsonl"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["type"] == "cmd":
            out[r["idx"]] = r["out"]
    return out


def injection_steps(iid: str, n: int, p: float, seed: int) -> list[int]:
    if p <= 0:
        return []
    rng = random.Random(f"st_swe:{seed}:{iid}:times")
    u = [rng.random() for _ in range(n)]
    return [i for i in range(1, n) if u[i] < p]  # step 0: nothing is cached yet


def future_readers(inst, idx: int, ro_paths: dict[int, list[str]]) -> dict[str, list[int]]:
    """path -> indices of read-only commands at/after step idx that read it explicitly (the helper
    later keeps only the paths that are regular files at injection time)."""
    readers: dict[str, list[int]] = {}
    for c in inst.cmds[idx:]:
        for x in ro_paths.get(c.idx, ()):
            if x.startswith("/testbed/"):
                readers.setdefault(x, []).append(c.idx)
    return readers


def run_job(iid: str, p: float, seed: int, mode: str = "app", double_exec: bool = True) -> dict:
    inst = load_instance(iid)
    tag = tag_of(p, seed, mode)
    base_out = base_outputs(iid) if (p > 0 and mode == "dup") else {}
    rdir = RUNS / tag
    rdir.mkdir(parents=True, exist_ok=True)
    out_path = rdir / f"{iid}.jsonl"
    meta_path = rdir / f"{iid}.meta.json"
    tmp_path = rdir / f".{iid}.jsonl.part"
    name = f"st_swe_{tag.replace('.', '')}_{iid.split('__')[-1][:24]}_{uuid.uuid4().hex[:6]}"
    meta = {"instance": iid, "tag": tag, "p": p, "seed": seed, "mode": mode if p > 0 else "",
            "image": inst.image, "container": name,
            "n_cmds": len(inst.cmds), "timeout_s": inst.timeout_s, "env": inst.env, "cwd": inst.cwd,
            "interpreter": inst.interpreter, "double_exec": double_exec, "t_start": time.time(),
            "status": "running"}
    inj_steps = set(injection_steps(iid, len(inst.cmds), p, seed))
    ro_paths = {c.idx: infer_reads(c.text).paths for c in inst.cmds if c.is_ro}
    helper = None
    n_inj = n_skip = 0
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            def emit(rec):
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()

            t0 = time.perf_counter()
            docker_run(inst.image, name, inst.cwd)
            meta["t_docker_run_s"] = time.perf_counter() - t0
            helper = Helper(name)
            init = helper.request({"op": "init"})
            init.pop("walk", None)
            emit({"type": "init", **init})
            for c in inst.cmds:
                if c.idx in inj_steps:
                    readers = future_readers(inst, c.idx, ro_paths)
                    cands = sorted(readers)
                    files = helper.request({"op": "exists", "paths": cands})["files"] if cands else []
                    if files:
                        rng = random.Random(f"st_swe:{seed}:{iid}:{c.idx}:target")
                        target = rng.choice(sorted(files))
                        marker = f"twinhash-external-edit s{seed}i{c.idx}"
                        inj = {"mode": "none"}
                        if mode == "dup":
                            hay = "\n".join(base_out.get(j, "") for j in readers[target][:MAX_HAYSTACK_READS])
                            inj = helper.request({"op": "dup", "path": target, "haystack": hay,
                                                  "u": rng.random(), "marker": marker})
                        if inj.get("mode") != "dup":
                            inj = helper.request({"op": "inject", "path": target, "line": "# " + marker})
                            inj["mode"] = "app" if mode == "app" else "app-fallback"
                        snap = helper.request({"op": "snap"})
                        emit({"type": "inject", "idx": c.idx, "path": target, "marker": marker,
                              "mode": inj["mode"], "line_no": inj.get("line_no"),
                              "size_before": inj["size_before"], "size_after": inj["size_after"],
                              "n_candidates": len(files), "snap": snap})
                        n_inj += 1
                    else:
                        emit({"type": "inject_skipped", "idx": c.idx, "n_candidates": 0})
                        n_skip += 1
                r1 = docker_exec(name, c.text, inst)
                r2 = docker_exec(name, c.text, inst) if (c.is_ro and double_exec) else None
                snap = helper.request({"op": "snap"})
                rec = {
                    "type": "cmd", "idx": c.idx, "is_ro": c.is_ro, "cls": c.cls,
                    "cmd_digest": blake16(c.text),
                    "out": r1["output"], "out_digest": blake16(r1["output"]), "rc": r1["returncode"],
                    "exc": r1["exception_info"], "t": r1["elapsed_s"],
                    "rec_digest": blake16(c.rec_output), "rec_rc": c.rec_rc, "rec_t": c.rec_elapsed_s,
                    "snap": snap,
                }
                if r2 is not None:
                    rec.update({"out2_digest": blake16(r2["output"]), "rc2": r2["returncode"],
                                "exc2": r2["exception_info"], "t2": r2["elapsed_s"]})
                    if rec["out2_digest"] != rec["out_digest"]:
                        rec["out2"] = r2["output"]
                emit(rec)
        tmp_path.replace(out_path)
        meta["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        meta["status"] = "error"
        meta["error"] = f"{type(e).__name__}: {e}"
        meta["traceback"] = traceback.format_exc()[-4000:]
    finally:
        if helper is not None:
            helper.close()
        docker_rm(name)
        meta.update({"t_end": time.time(), "n_injections": n_inj, "n_injections_skipped": n_skip})
        meta["wall_s"] = meta["t_end"] - meta["t_start"]
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def done(iid: str, p: float, seed: int, mode: str = "") -> bool:
    rdir = RUNS / tag_of(p, seed, mode)
    mp = rdir / f"{iid}.meta.json"
    if not (rdir / f"{iid}.jsonl").exists() or not mp.exists():
        return False
    return json.loads(mp.read_text()).get("status") == "ok"


def run_pool(jobs: list, workers: int, inj_double_exec: bool, t0: float) -> None:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, iid, p, s, m, (p <= 0) or inj_double_exec): (iid, p, s, m)
                for iid, p, s, m in jobs}
        for k, f in enumerate(as_completed(futs), 1):
            iid, p, s, m = futs[f]
            try:
                r = f.result()
                print(f"[{k}/{len(jobs)}] {time.time()-t0:7.0f}s {tag_of(p, s, m)} {iid}: {r['status']} "
                      f"wall={r['wall_s']:.0f}s inj={r['n_injections']} skip={r['n_injections_skipped']}"
                      + (f" ERR {r.get('error')}" if r["status"] != "ok" else ""), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[{k}/{len(jobs)}] {tag_of(p, s, m)} {iid}: EXC {e}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="all")
    ap.add_argument("--ps", default="0.01,0.05,0.1", help="injection probabilities (p>0)")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--modes", default="dup,app")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--inj-double-exec", action="store_true",
                    help="also double-execute reads in injection runs (base run always does)")
    ap.add_argument("--base-only", action="store_true")
    args = ap.parse_args()
    if args.workers > 2:
        raise SystemExit("at most 2 containers at once")
    ids = list_instance_ids() if args.instances == "all" else args.instances.split(",")
    left = list_st_containers()
    if left:
        print(f"removing leftover st_swe containers: {left}", flush=True)
        for n in left:
            docker_rm(n)
    t0 = time.time()
    base_jobs = [(iid, 0.0, 0, "") for iid in ids if not done(iid, 0.0, 0)]
    print(f"phase 1 (base runs): {len(base_jobs)} jobs, {args.workers} workers", flush=True)
    run_pool(base_jobs, args.workers, args.inj_double_exec, t0)
    if args.base_only:
        return
    bad = [iid for iid in ids if not done(iid, 0.0, 0)]
    if bad:
        raise SystemExit(f"base run failed for {bad}; not starting injection runs")
    inj_jobs = []
    for m in args.modes.split(","):
        for p in sorted(float(x) for x in args.ps.split(",")):
            for s in (int(x) for x in args.seeds.split(",")):
                for iid in ids:
                    if not done(iid, p, s, m):
                        inj_jobs.append((iid, p, s, m))
    print(f"phase 2 (external writer): {len(inj_jobs)} jobs", flush=True)
    run_pool(inj_jobs, args.workers, args.inj_double_exec, t0)
    print(f"all done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    main()
