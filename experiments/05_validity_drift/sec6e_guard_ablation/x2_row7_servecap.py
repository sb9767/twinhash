#!/usr/bin/env python3
"""X2 row 7: AB-MCTS MATH per-key serving cap K — recomputed from raw run dirs.

Read-only. For each campaign (K = inf / 2 / 1) reads every run directory's results.csv
(last row, status must be ok), energy.csv (duration_s, gpu_net_j) and proxy_log.jsonl
(requests, hits, livelock_break = forced fresh decodes). Byte-identical run directories
(abmcts_cap1_probe_batchA/math/joint_r* are copies of abmcts_cap1_probe/math/joint_r*)
are counted once; the builder-equivalent (with duplicates) numbers are kept for the diff.
Campaign dirs are the ones named in paper_figs/build_abmcts_cap_sweep.py::CONFIGS.
Quality delta and savings are within-campaign (joint vs. that campaign's own baselines).
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

RES = RAW
OUT = PROCESSED / "sec6e_guard_ablation" / "evidence"
PAPER_CSV = RAW / "figs_paper" / "data" / "abmcts_serve_cap_sweep.csv"

CONFIGS = [
    ("inf", ["abmcts_probe_v2/math/baseline_r*"], ["abmcts_probe_v2/math/joint_r*"]),
    ("2", ["abmcts_cap2_probe/math/baseline_r*"], ["abmcts_cap2_probe/math/joint_r*"]),
    ("1", ["abmcts_cap1_probe/math/baseline_r*"], ["abmcts_cap1_probe/math/joint_r*",
                                                   "abmcts_cap1_probe_batchA/math/joint_r*"]),
]


def dir_hash(d: Path) -> str:
    h = hashlib.sha1()
    for name in ("results.csv", "proxy_log.jsonl", "energy.csv"):
        p = d / name
        h.update(name.encode())
        h.update(p.read_bytes() if p.exists() else b"-")
    return h.hexdigest()


def run_info(d: Path) -> dict:
    info = {"dir": str(d.relative_to(RES)), "status": "missing results.csv"}
    rp = d / "results.csv"
    if rp.exists():
        rows = list(csv.DictReader(rp.open(encoding="utf-8-sig")))
        if rows:
            r = rows[-1]
            info.update(status=r.get("status"), acc=float(r["quality_accuracy"]) if r.get("quality_accuracy") else None,
                        passed=r.get("quality_pass_count"), samples=r.get("quality_samples"),
                        elapsed_s=float(r["elapsed_s"]) if r.get("elapsed_s") else None,
                        p_object_mode=r.get("p_object_mode"))
    ep = d / "energy.csv"
    if ep.exists():
        e = list(csv.DictReader(ep.open(encoding="utf-8-sig")))[-1]
        info.update(rc=e["returncode"], duration_s=float(e["duration_s"]), gpu_net_j=float(e["gpu_net_j"]))
    pp = d / "proxy_log.jsonl"
    req = hits = brk = 0
    if pp.exists():
        for line in pp.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            req += 1
            hits += r.get("cache_result") == "hit"
            brk += r.get("cache_result") == "livelock_break"
    info.update(proxy_requests=req, proxy_hits=hits, forced_fresh=brk, hash=dir_hash(d))
    return info


def arms(patterns, dedupe: bool):
    out, seen = [], set()
    for pat in patterns:
        for d in sorted(glob.glob(str(RES / pat))):
            info = run_info(Path(d))
            if info.get("status") != "ok":
                out.append({**info, "excluded": "status!=ok"})
                continue
            if dedupe and info["hash"] in seen:
                out.append({**info, "excluded": "byte-identical duplicate"})
                continue
            seen.add(info["hash"])
            out.append(info)
    return out


def summarize(cap, bpats, jpats, dedupe: bool):
    b_all, j_all = arms(bpats, dedupe), arms(jpats, dedupe)
    b = [x for x in b_all if "excluded" not in x]
    j = [x for x in j_all if "excluded" not in x]
    ba, ja = [x["acc"] for x in b], [x["acc"] for x in j]
    wall_b, wall_j = st.mean(x["elapsed_s"] for x in b), st.mean(x["elapsed_s"] for x in j)
    gb, gj = st.mean(x["gpu_net_j"] for x in b), st.mean(x["gpu_net_j"] for x in j)
    return {
        "serve_cap": cap, "dedupe": dedupe,
        "baseline_acc": ba, "joint_acc": ja,
        "baseline_acc_mean": round(st.mean(ba), 3), "joint_acc_mean": round(st.mean(ja), 3),
        "joint_acc_std": round(st.stdev(ja), 3) if len(ja) > 1 else 0.0,
        "baseline_n": len(ba), "joint_n": len(ja),
        "delta_quality": round(st.mean(ja) - st.mean(ba), 3),
        "time_saving_pct": round(100 * (1 - wall_j / wall_b), 1),
        "energy_saving_pct": round(100 * (1 - gj / gb), 1),
        "decode_requests": sum(x["proxy_requests"] for x in j),
        "decode_hits": sum(x["proxy_hits"] for x in j),
        "forced_fresh_decodes": sum(x["forced_fresh"] for x in j),
        "decode_hit_pct": round(100 * sum(x["proxy_hits"] for x in j) / max(1, sum(x["proxy_requests"] for x in j)), 1),
        "runs": b_all + j_all,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paper = {r["serve_cap"]: r for r in csv.DictReader(PAPER_CSV.open(encoding="utf-8-sig"))
             if r["row_kind"] == "summary"}
    res, diffs = [], []
    for cap, bp, jp in CONFIGS:
        raw = summarize(cap, bp, jp, dedupe=False)
        ded = summarize(cap, bp, jp, dedupe=True)
        p = paper.get(cap, {})
        for k_raw, k_paper in (("delta_quality", "delta_quality"), ("time_saving_pct", "e2e_time_saving_pct"),
                               ("energy_saving_pct", "e2e_energy_saving_pct"), ("joint_n", "joint_n"),
                               ("decode_requests", "decode_requests"), ("decode_hits", "decode_hits"),
                               ("forced_fresh_decodes", "cap_trips")):
            if p and float(raw[k_raw]) != float(p[k_paper]):
                diffs.append(f"K={cap} {k_paper}: builder-equivalent recompute={raw[k_raw]} paper CSV={p[k_paper]}")
            if p and float(ded[k_raw]) != float(p[k_paper]):
                diffs.append(f"K={cap} {k_paper}: DEDUPED={ded[k_raw]} paper CSV={p[k_paper]}")
        res.append({"builder_equivalent": raw, "deduped": ded})
    out = {"campaigns": res, "diffs_vs_paper_csv": diffs}
    (OUT / "row7_abmcts_servecap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in res:
        d = r["deduped"]
        print(f"K={d['serve_cap']:>3}: base {d['baseline_acc']} joint {d['joint_acc']} dQ={d['delta_quality']:+.3f} "
              f"time={d['time_saving_pct']}% energy={d['energy_saving_pct']}% hits={d['decode_hits']}/"
              f"{d['decode_requests']} ({d['decode_hit_pct']}%) forced_fresh={d['forced_fresh_decodes']}")
        for x in d["runs"]:
            if "excluded" in x:
                print(f"    excluded {x['dir']}: {x['excluded']} (status={x.get('status')}, rc={x.get('rc')})")
    print("diffs:", *diffs, sep="\n  ")


if __name__ == "__main__":
    main()
