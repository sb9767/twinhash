#!/usr/bin/env python3
"""Fig. 14, 2-axis placement: tool-object panel (tau-bench, the same B1 tool simulator as
e6.py) + response-object 3x3 grid (LATS/AB-MCTS/AFlow x hotpotqa/math/humaneval).
Entirely proxy_log.jsonl / already-recorded trace replay -- no GPU needed. Reuses
common.placement_sim.TieredStore.

LATS only uses its base-config run (e9_t0_matrix, not the width sweep) -- matching the
same tier as abmcts_probe / e10_aflow.

Reads e6.py's own e6_placement_gain.csv
output for the tau-bench panel, so e6.py must run first (see run_offline.sh).
"""
from __future__ import annotations

import sys
import json
import csv
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW, PROCESSED  # noqa: E402
from common.placement_sim import TieredStore  # noqa: E402  (same placement rule as e6.py)

OUT_DIR = PROCESSED / "fig14_placement_gain"

FRACS = (0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0)


# Curated to only the base-config T0-on arms (excludes archived/smoke/timeout/runaway/fix reruns).
def arms(base, names):
    return [RAW / base / n / "proxy_log.jsonl" for n in names]


# e9_t0_matrix includes reps with status!='ok' (runaway/timeout, e.g. lats_hotpotqa
# cache_r1=107k calls from a livelock) -- use only ok reps, the same rule the latency-breakdown
# figure uses. abmcts/aflow are already a canonical source, no filtering needed.
def _e9_ok_reps():
    ok = set()
    summ = RAW / "e9_t0_matrix" / "e9_matrix_summary.csv"
    if not summ.exists():
        return ok
    for line in summ.open(encoding="utf-8-sig"):
        f = line.split(",")
        if len(f) > 3 and f[3].strip() == "ok":       # cell,arm,repeat,status,...
            ok.add((f[0].strip(), f[1].strip(), f[2].strip()))
    return ok


E9_OK = _e9_ok_reps()


def _keep(path: Path) -> bool:
    """For an e9_t0_matrix path, only an ok-status rep passes; everything else
    (abmcts/aflow) always passes."""
    parts = path.parts
    if "e9_t0_matrix" not in parts:
        return True
    i = parts.index("e9_t0_matrix")
    cell = parts[i + 1]
    armrep = parts[i + 2]                              # e.g. cache_r2
    arm, _, rep = armrep.rpartition("_r")
    return (cell, arm, rep) in E9_OK

# Arm selection = the same canonical source used elsewhere for this reuse/savings data
# (pooled across reps). Metric = cache_result==hit pooled across reps (sum hits / sum
# reads) -> plateau = the paper's own hit rate.
#   AFlow = e10_aflow_v2 joint-arm pooling (HotpotQA 93.4 / HumanEval 86.1 / MATH 70.3,
#   matches the headline numbers)
#   AB-MCTS = abmcts_probe(v1)+v2 joint, 4 reps pooled (~92/85/81)
#   LATS = e9_t0_matrix base config (28.4/17.2/23.0)
RESPONSE_CELLS = {
    ("LATS", "hotpotqa"):  arms("e9_t0_matrix/lats_hotpotqa", ["cache_r1", "cache_r2"]),
    ("LATS", "math"):      arms("e9_t0_matrix/lats_math",     ["cache_r1", "cache_r2"]),
    ("LATS", "humaneval"): arms("e9_t0_matrix/lats_humaneval",["cache_r1", "cache_r2"]),
    ("AB-MCTS", "hotpotqa"):  arms("abmcts_probe/hotpotqa", ["joint_r1","joint_r2"]) + arms("abmcts_probe_v2/hotpotqa", ["joint_r1","joint_r2"]),
    ("AB-MCTS", "math"):      arms("abmcts_probe/math",     ["joint_r1","joint_r2"]) + arms("abmcts_probe_v2/math",     ["joint_r1","joint_r2"]),
    ("AB-MCTS", "humaneval"): arms("abmcts_probe/humaneval",["joint_r1","joint_r2"]) + arms("abmcts_probe_v2/humaneval",["joint_r1","joint_r2"]),
    ("AFlow", "hotpotqa"):  arms("e10_aflow_v2/HotpotQA", ["joint_r1","joint_r2"]),
    ("AFlow", "math"):      arms("e10_aflow_v2/MATH",     ["joint_r1","joint_r2"]),
    ("AFlow", "humaneval"): arms("e10_aflow_v2/HumanEval",["joint_r1","joint_r2"]),
}
FRAMEWORKS = ["LATS", "AB-MCTS", "AFlow"]
WORKLOADS = ["hotpotqa", "math", "humaneval"]


def load_rep(path: Path):
    """One rep's (key, bytes, was_hit), in timestamp order. was_hit = cache_result==hit
    (that run's actual cache serve -- respects no-coalescing; a concurrent in-flight
    sibling request counts as a miss). One rep = one independent cache lifetime."""
    rows = []
    for line in path.open():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if not r.get("cacheable"):
            continue
        k = r.get("key_sha256")
        if k is None:
            continue
        rows.append((r.get("ts", 0), k, int(r.get("response_bytes") or 0),
                     "hit" in str(r.get("cache_result") or "").lower()))
    rows.sort(key=lambda x: x[0])
    return [(k, b, h) for _, k, b, h in rows]


def sim(rep, tiers):
    """One rep: unlimited OIT + byte-capacity-limited residency (OPT). Returns (reads,
    resident). resident = was_hit (reuse actually served in that run) AND the bytes are
    resident under this tier configuration. At full capacity, resident == hit count, so
    hits/reads is the measured hit rate."""
    store = TieredStore(tiers)
    reads = resident = 0
    for k, b, was_hit in rep:
        reads += 1
        if was_hit and store.find(k) is not None:
            resident += 1
            continue
        store.insert(k, b)
    return reads, resident


def footprint(rep):
    d = {}
    for k, b, _ in rep:
        d[k] = b
    return sum(d.values())


# Reference hit rates (from e10_width_reuse_scatter.csv / e9_t0_spectrum.csv) -- for
# comparison against the plateau.
REF_HIT = {("LATS","hotpotqa"):28.4,("LATS","math"):17.2,("LATS","humaneval"):23.0,
           ("AB-MCTS","hotpotqa"):92.05,("AB-MCTS","math"):85.47,("AB-MCTS","humaneval"):80.74,
           ("AFlow","hotpotqa"):93.42,("AFlow","math"):70.3,("AFlow","humaneval"):86.07}


def response_rows():
    out = []
    print(f"  {'cell':22s} {'fp':>8s} {'plateau':>8s} {'ref':>10s} {'1%id->pl':>10s}")
    for fw in FRAMEWORKS:
        for wl in WORKLOADS:
            paths = [p for p in RESPONSE_CELLS[(fw, wl)] if p.exists() and _keep(p)]
            reps = [r for r in (load_rep(p) for p in paths) if len(r) >= 3]
            if not reps:
                print(f"  {fw+' '+wl:22s} (no/short arms)")
                continue
            fp_reps = [footprint(r) for r in reps]
            plateau = at1_id = at1_pl = None
            for frac in FRACS:
                # simulate with a fresh cache per rep, then pool counts (sum hits / sum
                # reads) -> plateau = pooled hit rate
                sr_id = sr_pl = tot = 0
                for rep, fp in zip(reps, fp_reps):
                    cap = max(int(fp * frac), 4096)
                    rd, res1 = sim(rep, [("DRAM", cap)])
                    _, res2 = sim(rep, [("DRAM", cap), ("CXL", cap * 5), ("NVMe", float("inf"))])
                    sr_id += res1; sr_pl += res2; tot += rd
                idp, plp = 100 * sr_id / max(tot, 1), 100 * sr_pl / max(tot, 1)
                out.append({
                    "object_axis": "response", "framework": fw, "workload": wl,
                    "footprint_kb": round(sum(fp_reps) / 1024, 1), "dram_capacity_pct": frac * 100,
                    "identity_only_hit_pct": round(idp, 2),
                    "identity_plus_placement_hit_pct": round(plp, 2),
                })
                if frac == 1.0:
                    plateau = plp
                if frac == 0.01:
                    at1_id, at1_pl = idp, plp
            print(f"  {fw+' '+wl:22s} fp={sum(fp_reps)/1024:6.0f}K plateau={plateau:5.1f}% "
                  f"ref={REF_HIT[(fw,wl)]:5.1f}% | 1%: {at1_id:4.0f}->{at1_pl:3.0f}")
    return out


def tau_tool_rows():
    """tau-bench tool-object panel: carried over from e6.py's own CSV (same B1
    tool-simulator result)."""
    src = OUT_DIR / "e6_placement_gain.csv"
    rows = []
    for r in csv.DictReader(src.open(encoding="utf-8-sig")):
        if r["workload"].strip() != "τ-bench":
            continue
        rows.append({
            "object_axis": "tool", "framework": "τ-bench (FC)", "workload": "τ-retail/airline",
            "footprint_kb": "", "dram_capacity_pct": float(r["dram_capacity_pct"]),
            "identity_only_hit_pct": float(r["identity_only_hit_pct"]),
            "identity_plus_placement_hit_pct": float(r["identity_plus_placement_hit_pct"]),
        })
    return rows


def draw(tau, resp, out_pdf: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"LATS": "#0072B2", "AB-MCTS": "#D55E00", "AFlow": "#009E73"}
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.5), sharey=True)

    # panel 0: tau-bench tool
    ax = axes[0]
    xs = [r["dram_capacity_pct"] for r in tau]
    ident = [r["identity_only_hit_pct"] for r in tau]
    opt = [r["identity_plus_placement_hit_pct"] for r in tau]
    ax.plot(xs, opt, color="#0072B2", marker="o", ms=3, lw=1.6, label="+placement")
    ax.plot(xs, ident, color="#E69F00", marker="s", ms=3, lw=1.4, ls="--", label="identity only")
    ax.fill_between(xs, ident, opt, color="#0072B2", alpha=0.12)
    ax.set_title("τ-bench (tool objects)", fontsize=9)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    ax.set_ylabel("Reuse preserved (% of reads)", fontsize=8)

    # panels 1-3: response, one per workload, 3 frameworks
    by = defaultdict(dict)
    for r in resp:
        by[r["workload"]].setdefault(r["framework"], []).append(r)
    for ax, wl in zip(axes[1:], WORKLOADS):
        for fw in FRAMEWORKS:
            rr = sorted(by[wl].get(fw, []), key=lambda r: r["dram_capacity_pct"])
            if not rr:
                continue
            xs = [r["dram_capacity_pct"] for r in rr]
            ax.plot(xs, [r["identity_plus_placement_hit_pct"] for r in rr],
                    color=COL[fw], marker="o", ms=2.5, lw=1.6, label=f"{fw} +place")
            ax.plot(xs, [r["identity_only_hit_pct"] for r in rr],
                    color=COL[fw], marker="s", ms=2.5, lw=1.2, ls="--", alpha=0.8)
        ax.set_title(f"{wl} (response objects)", fontsize=9)
        ax.legend(frameon=False, fontsize=6, loc="lower left")

    for ax in axes:
        ax.set_xscale("log"); ax.invert_xaxis()
        ax.set_xlabel("hot-tier cap. (% of fp)", fontsize=7.5)
        ax.set_ylim(0, 100)
    fig.suptitle("Placement rescues reuse under hot-tier pressure — tool objects (τ-bench) and response objects (search frameworks)", fontsize=9, y=1.03)
    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    print("figure ->", out_pdf)


def main():
    print("response 3×3 sim...")
    resp = response_rows()
    tau = tau_tool_rows()
    # combined CSV
    outcsv = OUT_DIR / "e6_placement_two_axis.csv"
    fields = ["object_axis", "framework", "workload", "footprint_kb",
              "dram_capacity_pct", "identity_only_hit_pct", "identity_plus_placement_hit_pct"]
    with outcsv.open("w", newline="", encoding="utf-8-sig") as fh:  # BOM: prevents "τ" from mojibake-ing (house convention, matches figstyle.write_csv)
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        w.writerows(tau + resp)
    print("csv ->", outcsv)
    # summary table
    print("\n=== @1% / @100% (identity-only → +placement) ===")
    for fw in FRAMEWORKS:
        line = f"{fw:8s} "
        for wl in WORKLOADS:
            rr = {r["dram_capacity_pct"]: r for r in resp if r["framework"] == fw and r["workload"] == wl}
            if 1.0 in rr:
                a, b = rr[1.0]["identity_only_hit_pct"], rr[1.0]["identity_plus_placement_hit_pct"]
                pl = rr[100.0]["identity_plus_placement_hit_pct"]
                line += f"| {wl[:6]:6s} 1%:{a:4.0f}->{b:4.0f} (max {pl:4.0f}) "
        print(line)
    draw(tau, resp, OUT_DIR / "e6_placement_two_axis.pdf")


if __name__ == "__main__":
    main()
