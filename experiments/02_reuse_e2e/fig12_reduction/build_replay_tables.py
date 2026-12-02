#!/usr/bin/env python3
"""Replay A/B results -> isolated GPU-layer gain CSVs.

Without touching the other six layer-saving tables, builds **two separate** files:
  replay_gpu_layer_time_saving.csv    -- wall-clock saving under a fixed workload
  replay_gpu_layer_energy_saving.csv  -- GPU board energy saving under a fixed workload

Difference from the free-running tables (gpu_layer_*.csv):
  free-running = the agent runs on its own; serving can change its own trajectory ("real" behavior)
  replay       = a captured request sequence is replayed in the same order/concurrency ->
                 trajectory is fixed, so the only difference between the two arms is
                 recompute-vs-serve (an isolated gain)

What this builder filters out itself (all defenses that came out of real measurement incidents):
  1) stale output    -- if energy.csv is older than replay_result.csv, it's left over from a
                         previous run. Observed: aflow_math had a duration_s=0.23 / gpu_net_j=0
                         leftover.
  2) warm-up contamination -- firing the warm-up through the proxy fills the cache on the "on"
                         arm only, turning those requests into free hits inside the timing
                         window. Observed: llmcompiler_hotpotqa's trace has 0 duplicate keys, yet
                         3 hits were recorded -- the entire 5.0% saving was an artifact.
  3) upstream mismatch -- if the wall-clock saving doesn't match the upstream work reduction,
                         it's an ordering/warm-up effect, not a real saving.
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import PROCESSED, RAW  # noqa: E402

SRC = RAW / "llm_trace_replay"
OUT = PROCESSED / "fig12_reduction"

AGENTS = ["τ-bench", "mini-SWE", "ReAct", "LLMCompiler", "LATS", "AB-MCTS", "AFlow"]
WORKLOADS = {
    "τ-bench": ["τ-airline", "τ-retail"],
    "mini-SWE": ["SWE-bench Lite"],
    "ReAct": ["HotpotQA", "Math", "HumanEval"],
    "LLMCompiler": ["HotpotQA", "Math", "HumanEval"],
    "LATS": ["HotpotQA", "Math", "HumanEval"],
    "AB-MCTS": ["HotpotQA", "Math", "HumanEval"],
    "AFlow": ["HotpotQA", "Math", "HumanEval"],
}
# cell directory name -> (agent, workload)
CELLDIR = {}
for a, pre in (("ReAct", "react"), ("LLMCompiler", "llmcompiler"), ("LATS", "lats"),
               ("AB-MCTS", "abmcts"), ("AFlow", "aflow")):
    for wl, key in (("HotpotQA", "hotpotqa"), ("Math", "math"), ("HumanEval", "humaneval")):
        CELLDIR[f"{pre}_{key}"] = (a, wl)


def proxy_stats(d: Path) -> tuple[float, int, int]:
    """(seconds the upstream actually spent working, requests the proxy saw, hits).

    Upstream time is a validity cross-check: a served call never reaches the upstream, so
    the wall-clock saving must match the decrease in this value.
    Request count detects warm-up contamination: if the proxy saw more requests than the
    trace has, the warm-up went through the proxy too, which hands the "on" arm free hits."""
    p = d / "proxy_log.jsonl"
    if not p.exists():
        return -1.0, -1, -1
    s = 0.0
    n = hits = 0
    for line in p.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        n += 1
        hits += int(r.get("cache_result") == "hit")
        v = r.get("upstream_elapsed_ms")
        if v:
            s += float(v)
    return s / 1000.0, n, hits


def timed_window_energy(d: Path, duration_s: float, wall_s: float,
                        idle_w: float) -> tuple[float, float] | None:
    """(net_j, gross_j) -- GPU energy integrated over **the timing window only**.

    Why this is needed: the monitor integrates the whole window including warm-up, but the
    time metric uses `wall_s` (warm-up excluded) -- the two tables would be measuring
    different windows. Worse, the warm-up's share is **systematically larger on the "on"
    arm** (the timing window shrinks, so the same fixed 3 warm-up requests are a bigger
    fraction of it -- observed: lats_humaneval off 26.1% vs on 33.7%), so an energy saving
    that includes warm-up comes out smaller than it really is (lats_humaneval was
    understated by 7.6pt).

    The warm-up finishes before timing starts, so the timing window is the monitor window's
    **last wall_s seconds**.
    """
    p = d / "energy_samples.csv"
    if not p.exists() or wall_s <= 0 or duration_s <= 0:
        return None
    ts, ws = [], []
    for r in csv.DictReader(p.open(encoding="utf-8-sig")):
        try:
            ts.append(float(r["t_s"]))
            ws.append(float(r["gpu_power_w"]))
        except (ValueError, KeyError, TypeError):
            continue
    if len(ts) < 2:
        return None
    t0 = max(0.0, duration_s - wall_s)
    gross = 0.0
    for i in range(1, len(ts)):
        a, b = ts[i - 1], ts[i]
        if b <= t0:
            continue
        lo = max(a, t0)
        gross += (ws[i - 1] + ws[i]) / 2.0 * (b - lo)   # trapezoid, only the part inside the window
    span = ts[-1] - t0
    if span <= 0:
        return None
    return max(0.0, gross - idle_w * span), gross


def read_arm(d: Path) -> dict | None:
    """One arm's measurements. Stale energy.csv is filtered out here."""
    rr, ee = d / "replay_result.csv", d / "energy.csv"
    if not rr.exists() or not ee.exists():
        return None
    # The monitor writes energy.csv after its child exits -> it must always be newer than
    # replay_result.csv. If it's older, it's leftover from a previous run this run never wrote.
    if ee.stat().st_mtime < rr.stat().st_mtime - 5:
        return {"stale": True}
    try:
        r = list(csv.DictReader(rr.open(encoding="utf-8-sig")))[-1]
        e = list(csv.DictReader(ee.open(encoding="utf-8-sig")))[-1]
    except (ValueError, IndexError, KeyError):
        return None
    up_s, prox_n, prox_hits = proxy_stats(d)
    try:
        wall_s = float(r.get("wall_s") or e["duration_s"])
        dur_s = float(e["duration_s"])
        idle_w = float(e.get("gpu_idle_w") or 0.0)
        net_j, gross_j = float(e["gpu_net_j"]), float(e.get("gpu_gross_j") or 0.0)
        # Re-integrate over the **same window** as the time metric (if samples exist);
        # fall back to the full-window value otherwise.
        win = timed_window_energy(d, dur_s, wall_s, idle_w)
        return {
            "stale": False,
            # wall_s = the replayer's own timing window (warm-up excluded). duration_s includes warm-up.
            "wall_s": wall_s,
            "duration_s": dur_s,
            "gpu_net_j": win[0] if win else net_j,
            "gpu_gross_j": win[1] if win else gross_j,
            "energy_window": "timed (warm-up excluded)" if win else "full monitor window",
            "gpu_idle_w": idle_w,
            "requests": int(r["requests"]),
            "hits": int(r["t0_hits"]),
            "failed": int(r["failed"]),
            "http_4xx": int(r.get("http_4xx") or 0),
            "warmup": int(r.get("warmup") or 0),
            # only the new schema has this column; if absent, this is an old run -> detect
            # contamination from the proxy log instead.
            "warmup_bypassed": r.get("warmup_bypassed_cache"),
            "proxy_n": prox_n,
            "proxy_hits": prox_hits,
            "upstream_s": up_s,
        }
    except (ValueError, KeyError):
        return None


def contamination(off: dict, on: dict) -> str:
    """Returns a reason if the warm-up went through the proxy and gave the "on" arm free hits."""
    if on.get("warmup_bypassed") == "1":
        return ""
    for tag, arm in (("off", off), ("on", on)):
        extra = arm["proxy_n"] - arm["requests"]
        if arm["proxy_n"] > 0 and extra > 0:
            return (f"EXCLUDED: warmup went through the T0 proxy ({tag} arm saw "
                    f"{arm['proxy_n']} requests for a {arm['requests']}-request trace), so the "
                    f"warmup entries are served back as free hits inside the timed window -- "
                    f"re-run with --warmup-base pointing at the upstream server")
    return ""


def spread(vals: list[float]) -> tuple[float, float, float]:
    """(min, max, sample std-dev). std=0 if n<2."""
    n = len(vals)
    m = sum(vals) / n
    sd = (sum((v - m) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return min(vals), max(vals), sd


def cell_reps(d: Path) -> list[tuple[dict, dict]]:
    """One cell's repeated measurements. Pairs `replay_off` + `replay_off_r2` ... by suffix.

    Why repeats are needed: replay fixes request **inputs** but not **output length**. On a
    temperature>0 cell the off arm resamples every time, so the decode length moves
    (observed: abmcts_humaneval's hit count is 74/99 all 3 times, but the saving ranges
    51.6-62.0%). A cell with a large trace or a dominant hit rate averages out stably
    (abmcts_hotpotqa 93.0/92.8, lats_hotpotqa 20.9/20.2)."""
    out = []
    for offdir in sorted(glob.glob(str(d / "replay_off*"))):
        suf = Path(offdir).name[len("replay_off"):]
        ondir = d / f"replay_on{suf}"
        off, on = read_arm(Path(offdir)), read_arm(ondir)
        if not off or not on or off.get("stale") or on.get("stale"):
            continue
        out.append((off, on))
    return out


def main() -> None:
    rows_t, rows_e = [], []
    found, skipped = {}, []
    for d in sorted(glob.glob(str(SRC / "*"))):
        d = Path(d)
        if not d.is_dir() or d.name not in CELLDIR:
            continue
        reps = cell_reps(d)
        if not reps:
            continue
        found[CELLDIR[d.name]] = (d.name, reps)

    for a in AGENTS:
        for wl in WORKLOADS[a]:
            k = (a, wl)
            blank = {"agent": a, "workload": wl, "saving_pct": "n/a", "requests": "n/a",
                     "t0_hits": "n/a", "hit_pct": "n/a", "off_value": "n/a", "on_value": "n/a",
                     "upstream_reduction_pct": "n/a", "cross_check_pct": "n/a",
                     "http_4xx": "n/a", "warmup_bypassed_cache": "n/a",
                     "stat_min": "n/a", "stat_max": "n/a", "stat_std": "n/a", "stat_n": 0,
                     "basis": "n/a", "note": ""}
            if k not in found:
                note = ("no replay trace captured for this cell yet"
                        if a not in ("τ-bench", "mini-SWE") else
                        "replay harness targets the LLM request path; this agent's savings are "
                        "tool-side (see the tool-layer tables)")
                for rows in (rows_t, rows_e):
                    rows.append({**blank, "note": note})
                continue
            cell, reps = found[k]
            n = len(reps)
            # per rep: compute the saving separately, then the headline is the **mean** over
            # reps, with min/max/std as the spread (off/on are paired within a rep, so a
            # per-rep ratio is a valid paired statistic).
            def per_rep(fn):
                return [fn(o, n_) for o, n_ in reps]
            wreds = per_rep(lambda o, x: 100 * (1 - x["wall_s"] / o["wall_s"]) if o["wall_s"] > 0 else 0.0)
            ereds = per_rep(lambda o, x: 100 * (1 - x["gpu_net_j"] / o["gpu_net_j"]) if o["gpu_net_j"] > 0 else 0.0)
            # gross (idle not subtracted) energy saving. net subtracts an idle baseline
            # measured separately per arm, and the second arm has a warmer GPU (higher
            # idle_w), which inflates the saving a little (confirmed with an order-reversal
            # null test: about 0.5pt, sign follows the order). gross has no such asymmetry,
            # so it's reported alongside net.
            greds = per_rep(lambda o, x: 100 * (1 - x["gpu_gross_j"] / o["gpu_gross_j"])
                            if o["gpu_gross_j"] > 0 else 0.0)
            ureds = per_rep(lambda o, x: 100 * (1 - x["upstream_s"] / o["upstream_s"])
                            if o["upstream_s"] > 0 else 0.0)
            off, on = reps[-1]
            hit_pct = round(sum(x["hits"] / max(x["requests"], 1) for _, x in reps) / n * 100, 1)
            fail = sum(o["failed"] + x["failed"] for o, x in reps)
            wred, ered = sum(wreds) / n, sum(ereds) / n
            gred, ured = sum(greds) / n, round(sum(ureds) / n, 1)

            bad = contamination(off, on)
            if fail > 0:
                bad = f"EXCLUDED: {fail} request(s) failed during replay (arms did not do equal work)"
            elif not bad and abs(wred - ured) > 20:
                bad = (f"EXCLUDED: wall saving {wred:.1f}% does not match upstream work reduction "
                       f"{ured:.1f}% -- order/warmup artifact rather than a serving benefit")
            common = {"agent": a, "workload": wl, "requests": off["requests"],
                      "t0_hits": on["hits"], "hit_pct": hit_pct,
                      "upstream_reduction_pct": ured, "http_4xx": on["http_4xx"],
                      "warmup_bypassed_cache": on.get("warmup_bypassed") or "0", "stat_n": n}
            if bad:
                for rows in (rows_t, rows_e):
                    rows.append({**blank, **common, "saving_pct": "n/a", "off_value": "n/a",
                                 "on_value": "n/a", "cross_check_pct": "n/a",
                                 "basis": "invalid -- see note", "note": bad})
                continue
            basis = (f"measured: trace replay of {off['requests']} captured LLM requests, identical "
                     f"order and concurrency in both arms (T0 off vs on) -- trajectory is fixed by "
                     f"construction, so the delta isolates recompute-vs-serve. Headline is the mean "
                     f"over {n} replay repetition(s); stat_* is the spread across them")
            note = f"cross-check ok: upstream work reduced {ured:.1f}% vs wall {wred:.1f}%"
            if n < 2:
                note += ("; SINGLE REPETITION -- the replay fixes request inputs but not sampled "
                         "output lengths, so temperature>0 cells still vary run to run")
            wmn, wmx, wsd = spread(wreds)
            emn, emx, esd = spread(ereds)
            rows_t.append({**common, "saving_pct": round(wred, 1),
                           "off_value": round(sum(o["wall_s"] for o, _ in reps) / n, 1),
                           "on_value": round(sum(x["wall_s"] for _, x in reps) / n, 1),
                           "cross_check_pct": ured,
                           "stat_min": round(wmn, 1), "stat_max": round(wmx, 1),
                           "stat_std": round(wsd, 2),
                           "basis": basis + " (wall-clock seconds, warm-up excluded)", "note": note})
            rows_e.append({**common, "saving_pct": round(ered, 1),
                           "off_value": round(sum(o["gpu_net_j"] for o, _ in reps) / n / 1000, 1),
                           "on_value": round(sum(x["gpu_net_j"] for _, x in reps) / n / 1000, 1),
                           "cross_check_pct": round(gred, 1),
                           "stat_min": round(emn, 1), "stat_max": round(emx, 1),
                           "stat_std": round(esd, 2),
                           "basis": basis + f" (GPU board energy, kJ, net of idle, integrated over "
                                            f"the {on['energy_window']} so it matches the time table's "
                                            f"window; cross_check_pct is the same ratio on gross "
                                            f"energy, which carries no per-arm idle-baseline asymmetry)",
                           "note": note + f"; gross-energy saving {gred:.1f}%"})

    fields = ["agent", "workload", "saving_pct", "stat_min", "stat_max", "stat_std", "stat_n",
              "requests", "t0_hits", "hit_pct", "off_value", "on_value",
              "upstream_reduction_pct", "cross_check_pct",
              "http_4xx", "warmup_bypassed_cache", "basis", "note"]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("replay_gpu_layer_time_saving.csv", rows_t),
                       ("replay_gpu_layer_energy_saving.csv", rows_e)):
        p = OUT / name
        with p.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {p.name} ({len(rows)} rows, {len(found)} measured)")
    for s in skipped:
        print(f"  SKIPPED {s}")
    for k, (cell, reps) in sorted(found.items()):
        off, on = reps[-1]
        flag = ("" if on.get("warmup_bypassed") == "1" else
                "  [warmup via proxy]" if on["proxy_n"] > on["requests"] else
                "  [old harness: no warm-up, no cool-down]")
        sv = [100 * (1 - x["wall_s"] / o["wall_s"]) for o, x in reps if o["wall_s"] > 0]
        print(f"  {k[0]:12s} {k[1]:10s} reqs={off['requests']:5d} hits={on['hits']:5d} n={len(reps)} "
              f"wall-saving " + "/".join(f"{v:.1f}" for v in sv) + f"%{flag}")


if __name__ == "__main__":
    main()
