#!/usr/bin/env python3
"""Shared event-pool loaders for the figure/table scripts in this package.

Factored out of the original wide-figure builder's __main__ block (which assembled these
same pools inline): load_pools() below turns that pool-construction logic -- including the
per-run tagging (_tagged) that lets several sweeps be pooled into one larger n without
losing which run a duplicate came from -- into a function, so each figure/table module can
pull out just the shape it needs.

"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from dataclasses import replace as _dcreplace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/
from common.paths import RAW  # noqa: E402
from common.placement_sim import simulate, unique_footprint  # noqa: E402
from common.tool_reuse_replay import (  # noqa: E402
    AGENTFLOW_E1_TRACE,
    AGENTFLOW_E1C_TRACE,
    load_agentbench,
    load_agentflow,
    load_swe_bench_lite,
    load_tau,
    replay,
)


def read_rows(path: Path) -> list[dict]:
    # utf-8-sig: figstyle.py::write_csv now writes a BOM (Excel/pandas compatibility) --
    # utf-8-sig strips it transparently on read (and is a no-op on files without one), so
    # this stays correct for both this package's own CSVs and un-BOM'd external source CSVs.
    return list(csv.DictReader(path.open(encoding="utf-8-sig")))


def read_planner_summary(path: Path) -> dict[str, tuple[float, int]]:
    """Reads e1c_small_planners/<tag>/summary.csv or a1_planner_sizes/<tag>/summary.csv.

    benchmark -> (tool_share_pct, tasks), subset == 'all_completed' rows only (the same
    rule used elsewhere for this per-benchmark planner-size summary, so later figures can
    reuse it unchanged).
    """
    if not path.exists():
        return {}
    return {r["benchmark"]: (float(r["tool_share_pct"]), int(r["tasks"]))
            for r in read_rows(path) if r["subset"] == "all_completed"}


# Workload label -> agent framework / tool class / dataset name (values kept fixed so
# numeric/grouped-axis assignment matches the rest of this package consistently).
def agent_framework(label: str) -> str:
    if label.startswith("τ-"):
        # Uses "τ-bench" (symbol), not "tau-bench": this package's own labels (figstyle.py's
        # WIN_SET/DISPLAY_NAME, "τ-airline"/"τ-retail") already use the symbol, and this
        # return value lands directly in the agent_framework column of several CSVs, so it
        # follows that convention.
        return "τ-bench FC agent"
    if "LATS" in label:
        return "LATS tree search"
    return "AgentFlow planner"


WL_CLASS = {
    "τ-airline": "DB read", "τ-retail": "DB read",
    "bamboogle": "wiki RAG", "musique": "wiki RAG",
    "hotpotqa": "wiki RAG", "2wiki": "wiki RAG",
    "gameof24": "compute", "aime24": "compute",
    "HotpotQA (LATS)": "web search",
}
DATASET = {"τ-airline": "airline", "τ-retail": "retail", "HotpotQA (LATS)": "hotpotqa"}


def _tagged(events, run: str):
    return [_dcreplace(e, share_domain=f"{run}::{e.share_domain}") for e in events]


def load_pools() -> dict:
    """Factored out of the original wide-figure builder's __main__ block (same logic, no
    reordering).

    Note: the dict keys below ("fig4a_inputs", "fig5b_pools", "pools_9") keep their
    original internal lettering from before the HPCA revision renumbered the figures; they
    do not correspond to this paper's final Fig. 4/Fig. 5 (kept unchanged here since
    several modules in this package already consume these exact key names).

    Returns a dict:
      tau, ab, af7, af14, a1   -- raw event lists
      tau_air, tau_ret         -- tau split by domain
      af_by, a1_by             -- af7/a1, single run, by benchmark (for the same_task policy)
      af_all_by, a1_all_by     -- the full planner-size sweep, pooled across run tags, by benchmark
      pools_9                  -- the 9-workload dict, pooled across run tags
      fig4a_inputs             -- {label: (events, policy)} inputs for replay()
      fig5b_pools              -- {label: events} batch inputs (tau-bench/LATS/AgentFlow)
    """
    tau = load_tau()
    ab = load_agentbench()
    af7 = load_agentflow(AGENTFLOW_E1_TRACE, "af7", None, None)
    af14 = load_agentflow(AGENTFLOW_E1C_TRACE, "af14", None, None)
    a1 = load_agentflow(RAW / "a1_compute_tools" / "raw" / "calls.jsonl", "a1", None, None)

    tau_air = [e for e in tau if e.share_domain == "tau::airline"]
    tau_ret = [e for e in tau if e.share_domain == "tau::retail"]
    af_by = defaultdict(list)
    for e in af7:
        af_by[e.share_domain.split("::")[1]].append(e)
    a1_by = defaultdict(list)
    for e in a1:
        a1_by[e.share_domain.split("::")[1]].append(e)

    # Pooling for the duplicate-content figure: wiki benchmarks combine the 7B+14B (plus
    # 1.5B/3B when present) runs to grow n, but duplicate detection still only counts within
    # one run (share_domain tag) at a time -- the duplicate-content figure's build script
    # reuses this pool as-is.
    af_pool = _tagged(af7, "run7b") + _tagged(af14, "run14b")
    for tag in ("qwen25_1p5b", "qwen25_3b", "qwen25_7b"):
        p = RAW / "e1c_small_planners" / tag / "raw" / "calls.jsonl"
        if p.exists():
            af_pool += _tagged(load_agentflow(p, f"af_{tag}", None, None), tag)
    af_all_by = defaultdict(list)
    for e in af_pool:
        af_all_by[e.share_domain.split("::")[-1]].append(e)

    a1_pool = _tagged(a1, "run7b_a1")
    for tag in ("qwen25_1p5b", "qwen25_3b", "qwen25_7b", "qwen3_14b"):
        p = RAW / "a1_planner_sizes" / tag / "raw" / "calls.jsonl"
        if p.exists():
            a1_pool += _tagged(load_agentflow(p, f"a1_{tag}", None, None), tag)
    a1_all_by = defaultdict(list)
    for e in a1_pool:
        a1_all_by[e.share_domain.split("::")[-1]].append(e)

    pools_9 = {
        "τ-airline": _tagged(tau_air, "hist"), "τ-retail": _tagged(tau_ret, "hist"),
        "bamboogle": af_all_by["bamboogle"], "musique": af_all_by["musique"],
        "hotpotqa": af_all_by["hotpotqa"], "2wiki": af_all_by["2wiki"],
        "gameof24": a1_all_by["gameof24"], "aime24": a1_all_by["aime24"],
        "HotpotQA (LATS)": _tagged(ab, "lats14b"),
    }

    fig4a_inputs = {
        "τ-airline": (tau_air, "global"), "τ-retail": (tau_ret, "global"),
        "bamboogle": (af_by["bamboogle"], "same_task"), "musique": (af_by["musique"], "same_task"),
        "hotpotqa": (af_by["hotpotqa"], "same_task"), "2wiki": (af_by["2wiki"], "same_task"),
        "gameof24": (a1_by["gameof24"], "same_task"), "aime24": (a1_by["aime24"], "same_task"),
        "HotpotQA (LATS)": (ab, "same_task"),
    }

    return {
        "tau": tau, "ab": ab, "af7": af7, "af14": af14, "a1": a1,
        "tau_air": tau_air, "tau_ret": tau_ret,
        "af_by": af_by, "a1_by": a1_by,
        "af_all_by": af_all_by, "a1_all_by": a1_all_by,
        "pools_9": pools_9,
        "fig4a_inputs": fig4a_inputs,
        "fig5b_pools": {"τ-bench": tau, "HotpotQA (LATS)": ab, "AgentFlow": af7},
    }
