#!/usr/bin/env python3
"""AFlow (T0 response-cache A/B) analysis.

Reads the output run_aflow_cells.sh writes under RAW/e10_aflow_t0/<bench>/{baseline,cache}_r{N}/:
  - proxy_log.jsonl        per-call log from the T0 response-cache proxy (hit/miss)
  - run.log                run.py stdout+stderr (wrapped by the energy monitor) -- carries
                            AFlow's own print()/logger output as-is. LLM call count/tokens/
                            round boundaries are scraped from here (see below).
  - workflows/results.json AFlow's own per-round {round,score,avg_cost,total_cost,time}
  - energy.csv             run_with_gpu_cpu_energy_monitor.py summary (time/GPU energy)
  - run_start_epoch.txt    the unix epoch run_aflow_cells.sh stamped right before launching python

How round boundaries are found in run.log (confirmed by an actual server-less dry run):
  The first plan was to use optimizer.py's `logger.info(directory)` line (a single
  ".../round_N" path) as the boundary, but that line is only printed when that round's
  optimizer call actually succeeded -- if the optimizer's own LLM call fails (e.g. the
  server is down), an exception fires before write_graph_files and the line never prints
  at all. `optimizer.py:Optimizer.optimize()`'s `logger.info(f"Score for round
  {self.round}: {score}")`, however, prints unconditionally on every for-loop iteration
  regardless of success/failure (score None) -- confirmed: a dry run where every call
  failed on connection-refused still printed "Score for round 2: None", "Score for round
  3: None" in order. So this line is used as the primary boundary. Its round number is
  AFlow's own self.round (post-increment) -- i.e. round 1's initial evaluation itself has
  no boundary line of its own (the first for-loop iteration only prints once it reaches
  "round 2"), so round 1's own execution (the initial-evaluation executor call) is folded
  into round 2's bucket. Buckets are always **cumulative** -- the running total from the
  start of the run up to that point, not that one round's own increment alone.

  Per-round scores themselves are not read from the log -- results.json is already an
  exact, structured source, so that is the authoritative one.

Token-count source: scripts/async_llm.py:AsyncLLM.__call__ prints
  `print(f"Token usage: {input} input + {output} output = {total} total")` to stdout on
  every successful call (a failed call prints nothing, as expected). run.log captures this
  as-is. Note: results.json's avg_cost/total_cost always read 0 for a local model, because
  ModelPricing.PRICES (scripts/async_llm.py) has no qwen3-14b entry -- not a bug, just
  AFlow's USD price table not knowing this model.

"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import RAW  # noqa: E402

DEFAULT_OUT = RAW / "e10_aflow_t0"
ARMS = ("baseline", "cache")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
TOKEN_USAGE_RE = re.compile(r"Token usage:\s*(\d+)\s*input\s*\+\s*(\d+)\s*output\s*=\s*(\d+)\s*total")
SCORE_ROUND_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) - INFO - Score for round (?P<round>\d+): (?P<score>None|[\d.]+)$"
)
ROUND_DIR_RE = re.compile(r"workflows/round_(\d+)(?:/|$)")


def strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def proxy_stats(events: list[dict[str, Any]]) -> dict[str, Any]:
    # The T0 response-cache proxy does not coalesce in-flight requests -- only hit/miss/
    # miss_error outcomes exist (see the proxy module's own docstring).
    cacheable = [e for e in events if e.get("cacheable")]
    hits = [e for e in cacheable if e.get("cache_result") == "hit"]
    misses = [e for e in cacheable if e.get("cache_result") in ("miss", "miss_error")]
    unique_keys = {e.get("key_sha256") for e in cacheable if e.get("key_sha256")}
    return {
        "proxy_total_calls": len(events),
        "proxy_cacheable_calls": len(cacheable),
        "proxy_hits": len(hits),
        "proxy_misses": len(misses),
        "proxy_unique_keys": len(unique_keys),
        "proxy_hit_rate_pct": round(100.0 * len(hits) / len(cacheable), 2) if cacheable else "",
    }


def read_last_csv_row(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1] if rows else {}


def read_run_start_epoch(arm_dir: Path) -> float | None:
    path = arm_dir / "run_start_epoch.txt"
    if not path.exists():
        return None
    try:
        return float(path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None


def parse_run_log(path: Path, run_start_epoch: float | None) -> dict[str, Any]:
    """Walks run.log in order, pulling out the cumulative LLM call count/tokens and the
    round boundaries.

    Returns:
      llm_calls_total / prompt_tokens_total / completion_tokens_total / total_tokens_total
      rounds: [{round, cumulative_llm_calls, cumulative_prompt_tokens,
                cumulative_completion_tokens, cumulative_total_tokens,
                log_ts, elapsed_s_since_run_start, logged_score}, ...]
      round_dirs_written: round numbers that actually got far enough to call
                          write_graph_files and create a directory (a round whose
                          optimizer call failed is not in this list -- secondary signal only)
    """
    calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    rounds: list[dict[str, Any]] = []
    round_dirs_written: set[int] = set()

    if not path.exists():
        return {
            "llm_calls_total": 0,
            "prompt_tokens_total": 0,
            "completion_tokens_total": 0,
            "total_tokens_total": 0,
            "rounds": [],
            "round_dirs_written": [],
        }

    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = strip_ansi(raw_line).rstrip("\n")

            m = TOKEN_USAGE_RE.search(line)
            if m:
                calls += 1
                prompt_tokens += int(m.group(1))
                completion_tokens += int(m.group(2))
                total_tokens += int(m.group(3))
                continue

            rd = ROUND_DIR_RE.search(line)
            if rd:
                round_dirs_written.add(int(rd.group(1)))

            sm = SCORE_ROUND_RE.match(line)
            if sm:
                log_ts = sm.group("ts")
                elapsed = None
                if run_start_epoch is not None:
                    import time

                    try:
                        # scripts/logs.py's SimpleLogger timestamps with datetime.now()
                        # (local wall clock). run_start_epoch.txt is `date +%s` (UTC
                        # epoch). Converting a local naive struct_time to an epoch must use
                        # mktime (timegm would misinterpret the struct_time as UTC and be
                        # off by this system's UTC offset -- confirmed: 9h=32400s off on a
                        # KST system).
                        t = time.strptime(log_ts, "%Y-%m-%d %H:%M:%S")
                        elapsed = time.mktime(t) - run_start_epoch
                    except ValueError:
                        elapsed = None
                rounds.append(
                    {
                        "round": int(sm.group("round")),
                        "cumulative_llm_calls": calls,
                        "cumulative_prompt_tokens": prompt_tokens,
                        "cumulative_completion_tokens": completion_tokens,
                        "cumulative_total_tokens": total_tokens,
                        "log_ts": log_ts,
                        "elapsed_s_since_run_start": elapsed,
                        "logged_score": sm.group("score"),
                    }
                )

    return {
        "llm_calls_total": calls,
        "prompt_tokens_total": prompt_tokens,
        "completion_tokens_total": completion_tokens,
        "total_tokens_total": total_tokens,
        "rounds": rounds,
        "round_dirs_written": sorted(round_dirs_written),
    }


def read_results_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def build_row(arm_dir: Path, bench: str, arm: str, repeat: int) -> dict[str, Any]:
    events = read_jsonl(arm_dir / "proxy_log.jsonl")
    run_start = read_run_start_epoch(arm_dir)
    log_stats = parse_run_log(arm_dir / "run.log", run_start)
    results = read_results_json(arm_dir / "workflows" / "results.json")
    energy_row = read_last_csv_row(arm_dir / "energy.csv")

    row: dict[str, Any] = {
        "bench": bench,
        "arm": arm,
        "repeat": repeat,
        "status_done": (arm_dir / "DONE").exists(),
        "num_result_entries": len(results),
    }

    if results:
        best = max(results, key=lambda r: (r.get("score") is not None, r.get("score", float("-inf"))))
        last = results[-1]
        row["best_round"] = best.get("round")
        row["best_score"] = best.get("score")
        row["last_round"] = last.get("round")
        row["last_round_score"] = last.get("score")
        row["last_total_cost_usd"] = last.get("total_cost")
    else:
        row["best_round"] = row["best_score"] = row["last_round"] = row["last_round_score"] = row["last_total_cost_usd"] = ""

    row["rounds_attempted_loglines"] = len(log_stats["rounds"])
    row["round_dirs_written"] = ",".join(str(r) for r in log_stats["round_dirs_written"])
    row["llm_calls_total"] = log_stats["llm_calls_total"]
    row["prompt_tokens_total"] = log_stats["prompt_tokens_total"]
    row["completion_tokens_total"] = log_stats["completion_tokens_total"]
    row["total_tokens_total"] = log_stats["total_tokens_total"]

    row["duration_s_wrapped"] = energy_row.get("duration_s", "")
    row["gpu_net_j"] = energy_row.get("gpu_net_j", "")
    row["gpu_net_wh"] = energy_row.get("gpu_net_wh", "")
    row["cpu_net_j"] = energy_row.get("cpu_net_j", "")

    row.update(proxy_stats(events))
    row["_round_rows"] = log_stats["rounds"]  # consumed by write_round_csv, not in the final CSV
    return row


def discover_rows(out_dir: Path, benches: list[str] | None) -> list[dict[str, Any]]:
    rows = []
    bench_dirs = sorted(p for p in out_dir.iterdir() if p.is_dir()) if out_dir.exists() else []
    for bench_dir in bench_dirs:
        if benches and bench_dir.name not in benches:
            continue
        for arm_dir in sorted(bench_dir.iterdir()):
            if not arm_dir.is_dir():
                continue
            m = re.match(r"(baseline|cache)_r(\d+)$", arm_dir.name)
            if not m:
                continue
            rows.append(build_row(arm_dir, bench_dir.name, m.group(1), int(m.group(2))))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], drop_keys: tuple[str, ...] = ("_round_rows",)) -> None:
    clean_rows = [{k: v for k, v in row.items() if k not in drop_keys} for row in rows]
    fields: list[str] = []
    for row in clean_rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(clean_rows)


def write_round_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    long_rows = []
    for row in rows:
        for r in row.get("_round_rows", []):
            long_rows.append(
                {
                    "bench": row["bench"],
                    "arm": row["arm"],
                    "repeat": row["repeat"],
                    **r,
                }
            )
    write_csv(path, long_rows, drop_keys=())


def pct_change(base: Any, cache: Any) -> Any:
    try:
        base_f, cache_f = float(base), float(cache)
    except (TypeError, ValueError):
        return ""
    if base_f == 0:
        return ""
    return round(100.0 * (cache_f - base_f) / base_f, 2)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    lines: list[str] = ["# AFlow x T0 response cache", ""]
    benches = sorted({r["bench"] for r in rows})
    for bench in benches:
        lines.append(f"## {bench}")
        lines.append("")
        lines.append("| repeat | arm | done | llm_calls | proxy hit% | tokens_total | best_score | duration_s |")
        lines.append("|---|---|---|---|---|---|---|---|")
        bench_rows = [r for r in rows if r["bench"] == bench]
        for r in sorted(bench_rows, key=lambda x: (x["repeat"], x["arm"])):
            lines.append(
                f"| {r['repeat']} | {r['arm']} | {r['status_done']} | {r['llm_calls_total']} | "
                f"{r['proxy_hit_rate_pct']} | {r['total_tokens_total']} | {r['best_score']} | "
                f"{r['duration_s_wrapped']} |"
            )
        lines.append("")

        by_repeat: dict[int, dict[str, dict]] = {}
        for r in bench_rows:
            by_repeat.setdefault(r["repeat"], {})[r["arm"]] = r
        for repeat, arm_map in sorted(by_repeat.items()):
            base, cache = arm_map.get("baseline"), arm_map.get("cache")
            if not base or not cache:
                continue
            d_time = pct_change(base.get("duration_s_wrapped"), cache.get("duration_s_wrapped"))
            d_calls = pct_change(base.get("llm_calls_total"), cache.get("llm_calls_total"))
            lines.append(
                f"- r{repeat}: cache proxy hit rate {cache.get('proxy_hit_rate_pct')}% "
                f"(hit {cache.get('proxy_hits')}/{cache.get('proxy_cacheable_calls')}), "
                f"time change {d_time}%, llm_calls_total change {d_calls}% "
                f"(baseline={base.get('llm_calls_total')}, cache={cache.get('llm_calls_total')})"
            )
        lines.append("")

    lines.append("## Known limitations")
    lines.append("")
    lines.append(
        "- avg_cost/total_cost (results.json) always read 0 because AFlow's ModelPricing "
        "table has no qwen3-14b entry -- not a bug, just missing USD price information."
    )
    lines.append(
        "- Round buckets are **cumulative**, bounded by the `Score for round N:` log line. "
        "Round 1's initial executor evaluation has no boundary line of its own and is folded "
        "into round 2's (cumulative) bucket -- that is how optimizer.py's own round "
        "numbering works, not an artifact of this script."
    )
    lines.append(
        "- The baseline/cache arms each run their own independent MCTS search (select_round's "
        "np.random.choice, load_log's random.sample -- neither seeds its RNG), so there is no "
        "guarantee the two arms follow 'the same workflow trajectory' -- the comparison is "
        "call count/time/hit-rate along whatever trajectory each arm actually took, not "
        "identity of the trajectories themselves."
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--benches", nargs="*", default=None)
    parser.add_argument("--summary-csv", type=Path, default=None)
    parser.add_argument("--rounds-csv", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()

    rows = discover_rows(args.out_dir, args.benches)
    if not rows:
        print(f"[analyze_aflow_run] no arm directories found under {args.out_dir}")
        return 1

    summary_csv = args.summary_csv or (args.out_dir / "aflow_summary.csv")
    rounds_csv = args.rounds_csv or (args.out_dir / "aflow_rounds.csv")
    markdown = args.markdown or (args.out_dir / "aflow_summary.md")

    write_csv(summary_csv, rows)
    write_round_csv(rounds_csv, rows)
    write_markdown(markdown, rows)

    print(f"[analyze_aflow_run] {len(rows)} arm-rows -> {summary_csv}")
    print(f"[analyze_aflow_run] rounds long-format -> {rounds_csv}")
    print(f"[analyze_aflow_run] markdown -> {markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
