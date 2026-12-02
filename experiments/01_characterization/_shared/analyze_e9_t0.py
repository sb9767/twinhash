#!/usr/bin/env python3
"""E9: T0 response-cache A/B analysis (baseline=T0_CACHE off vs cache=T0_CACHE on).

Single-pair mode (default, RAW/e9_t0_response_cache/):
  - {baseline,cache}/results.csv       -- agentbench_probe.py output (quality/call counts/time)
  - {baseline,cache}/energy.csv        -- run_with_gpu_cpu_energy_monitor.py summary (time/GPU energy)
  - {baseline,cache}/proxy_log.jsonl   -- per-call log from the T0 response-cache proxy (hit/miss)
  Output: e9_summary.csv (one row per arm) + e9_summary.md

Matrix mode (--matrix, RAW/e9_t0_matrix/):
  - <cell>/{baseline,cache}_r{1,2}/results.csv, energy.csv, proxy_log.jsonl
    (the directory structure run_e9_t0_matrix.sh produces -- cell = agent_workload,
    e.g. lats_hotpotqa)
  Output: e9_matrix_summary.csv (one row per cell x arm x repeat) + e9_matrix_summary.md
  (one table row per cell)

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

DEFAULT_OUT = RAW / "e9_t0_response_cache"
ARMS = ("baseline", "cache")


def read_last_csv_row(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1] if rows else {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def num(row: dict[str, str], key: str) -> float | str:
    value = row.get(key, "")
    if value is None or value == "":
        return ""
    try:
        return float(value)
    except ValueError:
        return value


def proxy_stats(events: list[dict[str, Any]]) -> dict[str, Any]:
    # The T0 response-cache proxy does not coalesce in-flight requests (preserves sample
    # diversity under concurrent fan-out -- see the proxy module's own docstring), so
    # cache_result only ever comes out as hit (a completed, stored response reused) / miss /
    # miss_error.
    cacheable = [e for e in events if e.get("cacheable")]
    hits = [e for e in cacheable if e.get("cache_result") == "hit"]
    misses = [e for e in cacheable if e.get("cache_result") in ("miss", "miss_error")]
    unique_keys = {e.get("key_sha256") for e in cacheable if e.get("key_sha256")}
    total_bytes = sum(int(e.get("response_bytes") or 0) for e in events)
    saved_bytes = sum(int(e.get("response_bytes") or 0) for e in hits)
    return {
        "proxy_total_calls": len(events),
        "proxy_cacheable_calls": len(cacheable),
        "proxy_hits": len(hits),
        "proxy_misses": len(misses),
        "proxy_unique_keys": len(unique_keys),
        "proxy_hit_rate_pct": round(100.0 * len(hits) / len(cacheable), 2) if cacheable else "",
        "proxy_response_bytes_total": total_bytes,
        "proxy_response_bytes_saved": saved_bytes,
    }


def build_row_from_dir(arm_dir: Path) -> dict[str, Any]:
    result_row = read_last_csv_row(arm_dir / "results.csv")
    energy_row = read_last_csv_row(arm_dir / "energy.csv")
    events = read_jsonl(arm_dir / "proxy_log.jsonl")

    row: dict[str, Any] = {}
    row["status"] = result_row.get("status", "")
    row["quality_samples"] = num(result_row, "quality_samples")
    row["quality_pass_count"] = num(result_row, "quality_pass_count")
    row["quality_accuracy"] = num(result_row, "quality_accuracy")
    row["quality_score_mean"] = num(result_row, "quality_score_mean")
    row["llm_calls"] = num(result_row, "llm_calls")
    row["llm_async_calls"] = num(result_row, "llm_async_calls")
    row["elapsed_s_probe"] = num(result_row, "elapsed_s")
    row["llm_time_s"] = num(result_row, "llm_time_s")
    row["prompt_tokens"] = num(result_row, "prompt_tokens")
    row["completion_tokens"] = num(result_row, "completion_tokens")
    row["p_object_mode"] = result_row.get("p_object_mode", "")
    row["p_object_eligible_calls"] = num(result_row, "p_object_eligible_calls")
    row["p_object_hits"] = num(result_row, "p_object_hits")
    row["p_object_reused_calls"] = num(result_row, "p_object_reused_calls")
    row["error"] = result_row.get("error", "")

    row["duration_s_wrapped"] = num(energy_row, "duration_s")
    row["gpu_net_j"] = num(energy_row, "gpu_net_j")
    row["gpu_net_wh"] = num(energy_row, "gpu_net_wh")
    row["gpu_gross_j"] = num(energy_row, "gpu_gross_j")
    row["cpu_net_j"] = num(energy_row, "cpu_net_j")

    row.update(proxy_stats(events))
    return row


def build_row(out_dir: Path, arm: str) -> dict[str, Any]:
    row = build_row_from_dir(out_dir / arm)
    return {"arm": arm, **row}


def pct_change(base: Any, cache: Any) -> Any:
    if not isinstance(base, float) or not isinstance(cache, float) or base == 0:
        return ""
    return round(100.0 * (cache - base) / base, 2)


def mean(values: list[float]) -> float | str:
    return round(sum(values) / len(values), 4) if values else ""


# ---- matrix mode: RAW/e9_t0_matrix/<cell>/<arm>_r{1,2}/ ----
# arm: baseline/cache (=T0-only, run_e9_t0_matrix.sh) + t3only/joint (run_e9_t0_matrix_joint.sh)

ARM_REPEAT_RE = re.compile(r"^(baseline|cache|t3only|joint)_r(\d+)$")


def discover_matrix_rows(matrix_dir: Path) -> list[dict[str, Any]]:
    """Walks <matrix_dir>/<cell>/{baseline,cache}_r{N}/, one row per (cell, arm, repeat) --
    exactly the directory structure run_e9_t0_matrix.sh produces."""
    rows: list[dict[str, Any]] = []
    if not matrix_dir.exists():
        return rows
    for cell_dir in sorted(p for p in matrix_dir.iterdir() if p.is_dir()):
        for arm_dir in sorted(p for p in cell_dir.iterdir() if p.is_dir()):
            match = ARM_REPEAT_RE.match(arm_dir.name)
            if not match:
                continue
            arm, repeat = match.group(1), int(match.group(2))
            row = build_row_from_dir(arm_dir)
            rows.append({"cell": cell_dir.name, "arm": arm, "repeat": repeat, **row})
    return rows


def write_matrix_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, rows)


def write_matrix_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    cells = sorted({r["cell"] for r in rows})
    lines: list[str] = []
    lines.append("# E9 matrix: T0 response cache A/B (agent x workload)")
    lines.append("")
    lines.append(
        "Each of the baseline/cache arms is aggregated per repeat, then averaged "
        "(quality_accuracy/duration_s_wrapped/gpu_net_j/proxy_hit_rate_pct)."
    )
    lines.append("")
    lines.append(
        "| cell | repeats(b/c) | quality b | quality c | quality flag | "
        "duration_s b | duration_s c | time change | GPU J b | GPU J c | energy change | cache hit% |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")

    for cell in cells:
        cell_rows = [r for r in rows if r["cell"] == cell]
        base_rows = [r for r in cell_rows if r["arm"] == "baseline" and r.get("status") == "ok"]
        cache_rows = [r for r in cell_rows if r["arm"] == "cache" and r.get("status") == "ok"]

        def col(rs: list[dict[str, Any]], key: str) -> float | str:
            values = [r[key] for r in rs if isinstance(r.get(key), float)]
            return mean(values)

        q_b, q_c = col(base_rows, "quality_accuracy"), col(cache_rows, "quality_accuracy")
        d_b, d_c = col(base_rows, "duration_s_wrapped"), col(cache_rows, "duration_s_wrapped")
        e_b, e_c = col(base_rows, "gpu_net_j"), col(cache_rows, "gpu_net_j")
        hit_c = col(cache_rows, "proxy_hit_rate_pct")

        quality_flag = "same" if (q_b != "" and q_b == q_c) else ("differs" if q_b != "" and q_c != "" else "-")
        d_delta = pct_change(d_b, d_c) if isinstance(d_b, float) and isinstance(d_c, float) else ""
        e_delta = pct_change(e_b, e_c) if isinstance(e_b, float) and isinstance(e_c, float) else ""

        lines.append(
            f"| {cell} | {len(base_rows)}/{len(cache_rows)} | {q_b} | {q_c} | {quality_flag} | "
            f"{d_b} | {d_c} | {d_delta if d_delta != '' else '-'}% | "
            f"{e_b} | {e_c} | {e_delta if e_delta != '' else '-'}% | {hit_c if hit_c != '' else '-'} |"
        )

    lines.append("")
    lines.append(
        "Note: the baseline arm has T0_CACHE=off, so proxy_hit_rate_pct is always 0 "
        "(cache_result=disabled) -- the table only shows the cache arm's hit%. A repeat with "
        "status != ok (timeout/error) is excluded from the average -- a repeats(b/c) column "
        "lower than REPEAT (default 2) means that many repeats failed."
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_matrix4_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    """baseline/T3(t3only)/T0(cache)/joint 4-arm table.

    The "synergy" column: if T3 and T0 saved time fully independently, joint's duration
    ratio should equal (T3/baseline) x (T0/baseline) (multiplicative composition -- these
    are ratios, so multiplication is the correct combination, not addition). If the actual
    joint ratio comes out lower than that prediction (more savings), the two layers are
    super-additive (synergistic); if higher (less savings), the two layers overlap on the
    same savings opportunity -- e.g. a tool call T3 already cached might mean T0 never even
    sees the LLM call it would otherwise have cached, so the two can overlap.
    """
    cells = sorted({r["cell"] for r in rows})
    arm_names = {"baseline": "baseline", "t3only": "T3", "cache": "T0", "joint": "joint"}
    lines: list[str] = []
    lines.append("# E9 matrix: baseline / T3 (tool memoization) / T0 (response cache) / joint 4-arm")
    lines.append("")
    lines.append(
        "Each arm is aggregated per repeat, then averaged. Synergy column = "
        "100 x (joint_measured_ratio - T3_ratio x T0_ratio) / (T3_ratio x T0_ratio) "
        "-- ratios are duration_s_wrapped/baseline. Negative means joint saves more than the "
        "two layers' independent-multiplicative prediction (super-additive synergy); "
        "positive means it saves less (the two layers' savings opportunities overlap)."
    )
    lines.append("")
    lines.append(
        "| cell | quality (b/T3/T0/joint) | duration_s (b/T3/T0/joint) | "
        "GPU J (b/T3/T0/joint) | T0 hit% (T0/joint) | T3 reuse (T3/joint) | synergy% |"
    )
    lines.append("|---|---|---|---|---|---|---|")

    for cell in cells:
        cell_rows = [r for r in rows if r["cell"] == cell]

        def col(arm: str, key: str) -> float | str:
            values = [
                r[key] for r in cell_rows
                if r["arm"] == arm and r.get("status") == "ok" and isinstance(r.get(key), float)
            ]
            return mean(values)

        have_arms = {r["arm"] for r in cell_rows}
        if not {"baseline", "t3only", "cache", "joint"} & have_arms:
            continue

        q = {a: col(a, "quality_accuracy") for a in arm_names}
        d = {a: col(a, "duration_s_wrapped") for a in arm_names}
        e = {a: col(a, "gpu_net_j") for a in arm_names}
        hit_t0 = col("cache", "proxy_hit_rate_pct")
        hit_joint = col("joint", "proxy_hit_rate_pct")
        reuse_t3 = col("t3only", "p_object_reused_calls")
        reuse_joint = col("joint", "p_object_reused_calls")

        synergy = ""
        if all(isinstance(d[a], float) and d[a] != 0 for a in ("baseline", "t3only", "cache", "joint")):
            ratio_t3 = d["t3only"] / d["baseline"]
            ratio_t0 = d["cache"] / d["baseline"]
            ratio_joint_actual = d["joint"] / d["baseline"]
            ratio_joint_expected = ratio_t3 * ratio_t0
            if ratio_joint_expected != 0:
                synergy = round(100.0 * (ratio_joint_actual - ratio_joint_expected) / ratio_joint_expected, 2)

        def fmt4(vals: dict[str, float | str]) -> str:
            return "/".join(str(vals[a]) if vals[a] != "" else "-" for a in ("baseline", "t3only", "cache", "joint"))

        lines.append(
            f"| {cell} | {fmt4(q)} | {fmt4(d)} | {fmt4(e)} | "
            f"{hit_t0 if hit_t0 != '' else '-'}/{hit_joint if hit_joint != '' else '-'} | "
            f"{reuse_t3 if reuse_t3 != '' else '-'}/{reuse_joint if reuse_joint != '' else '-'} | "
            f"{synergy if synergy != '' else '-'} |"
        )

    lines.append("")
    lines.append(
        "Note: a cell appears if any of baseline/t3only/cache/joint exists -- an arm not yet "
        "run shows '-'. A repeat with status != ok (timeout/error) is excluded from the average."
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, base: dict[str, Any], cache: dict[str, Any]) -> None:
    quality_known = base.get("quality_accuracy") != "" and cache.get("quality_accuracy") != ""
    quality_same = quality_known and base.get("quality_accuracy") == cache.get("quality_accuracy")
    quality_flag = (
        "same" if quality_same else ("differs (needs a qualitative check)" if quality_known else "cannot tell (no result)")
    )

    def fmt(v: Any) -> str:
        if v == "" or v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}"
        return str(v)

    lines: list[str] = []
    lines.append("# E9: T0 response cache A/B (LATS seed-varied repeated calls)")
    lines.append("")
    lines.append(f"- baseline (T0_CACHE=off) status: `{base.get('status','')}`")
    lines.append(f"- cache (T0_CACHE=on) status: `{cache.get('status','')}`")
    lines.append("")
    lines.append("## Summary table")
    lines.append("")
    lines.append("| metric | baseline (off) | cache (on) | change |")
    lines.append("|---|---|---|---|")

    def row_line(label: str, key: str, pct: bool = False) -> str:
        b, c = base.get(key, ""), cache.get(key, "")
        delta = pct_change(b, c) if pct else ""
        delta_str = f"{delta}%" if delta != "" else ""
        return f"| {label} | {fmt(b)} | {fmt(c)} | {delta_str} |"

    lines.append(row_line("quality accuracy", "quality_accuracy"))
    lines.append(
        f"| quality pass/samples | {fmt(base.get('quality_pass_count'))}/{fmt(base.get('quality_samples'))} "
        f"| {fmt(cache.get('quality_pass_count'))}/{fmt(cache.get('quality_samples'))} | {quality_flag} |"
    )
    lines.append(row_line("quality score_mean", "quality_score_mean"))
    lines.append(row_line("LLM calls", "llm_calls"))
    lines.append(row_line("probe elapsed_s", "elapsed_s_probe", pct=True))
    lines.append(row_line("wrapped duration_s", "duration_s_wrapped", pct=True))
    lines.append(row_line("GPU net J", "gpu_net_j", pct=True))
    lines.append(row_line("GPU net Wh", "gpu_net_wh", pct=True))
    lines.append(row_line("CPU net J (RAPL)", "cpu_net_j", pct=True))
    lines.append(row_line("proxy cacheable calls", "proxy_cacheable_calls"))
    lines.append(row_line("proxy unique keys", "proxy_unique_keys"))
    lines.append(row_line("proxy hits/misses", "proxy_hits"))
    lines.append(row_line("proxy hit rate %", "proxy_hit_rate_pct"))
    lines.append(row_line("proxy response bytes saved", "proxy_response_bytes_saved"))
    lines.append("")

    lines.append("## Interpretation")
    lines.append("")
    lines.append(f"- Quality (by quality_accuracy): {quality_flag}")
    d_time = pct_change(base.get("duration_s_wrapped"), cache.get("duration_s_wrapped"))
    if d_time != "":
        lines.append(f"- Time (wrapped duration_s): {d_time}% vs baseline (negative = shorter)")
    d_energy = pct_change(base.get("gpu_net_j"), cache.get("gpu_net_j"))
    if d_energy != "":
        lines.append(f"- GPU energy (net J): {d_energy}% vs baseline (negative = saved)")
    hit_rate = cache.get("proxy_hit_rate_pct", "")
    lines.append(
        f"- Proxy hit rate (cache arm; key excludes seed = model/messages/temperature/top_p/"
        f"max_tokens/stop, no in-flight coalescing -- concurrent fan-out always calls its own "
        f"upstream): {fmt(hit_rate)}% "
        f"(hit {fmt(cache.get('proxy_hits'))} / cacheable {fmt(cache.get('proxy_cacheable_calls'))}, "
        f"{fmt(cache.get('proxy_unique_keys'))} unique keys)"
    )
    lines.append(
        "- The baseline arm has T0_CACHE=off (a plain reverse proxy with the cache logic "
        "itself disabled), so its proxy hit rate is always 0 (cache_result=disabled)."
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


DEFAULT_MATRIX = RAW / "e9_t0_matrix"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--matrix", action="store_true",
        help="analyze the RAW/e9_t0_matrix/<cell>/{baseline,cache}_r{N}/ structure (2-arm)",
    )
    parser.add_argument(
        "--matrix4", action="store_true",
        help="like --matrix, but also includes t3only/joint (run_e9_t0_matrix_joint.sh), "
        "producing a baseline/T3/T0/joint 4-arm table with a synergy column",
    )
    args = parser.parse_args()

    if args.matrix or args.matrix4:
        matrix_dir = args.out_dir or DEFAULT_MATRIX
        rows = discover_matrix_rows(matrix_dir)
        if not rows:
            print(f"no matrix rows found under {matrix_dir}")
            return
        summary_csv = matrix_dir / ("e9_matrix4_summary.csv" if args.matrix4 else "e9_matrix_summary.csv")
        write_matrix_csv(summary_csv, rows)
        summary_md = matrix_dir / ("e9_matrix4_summary.md" if args.matrix4 else "e9_matrix_summary.md")
        if args.matrix4:
            write_matrix4_markdown(summary_md, rows)
        else:
            write_matrix_markdown(summary_md, rows)
        cells = sorted({r["cell"] for r in rows})
        print(f"{len(cells)} cells, {len(rows)} (cell,arm,repeat) rows")
        for row in rows:
            print({k: row[k] for k in ("cell", "arm", "repeat", "status", "quality_accuracy", "proxy_hit_rate_pct")})
        print(f"wrote {summary_csv}")
        print(f"wrote {summary_md}")
        return

    out_dir: Path = args.out_dir or DEFAULT_OUT
    rows = [build_row(out_dir, arm) for arm in ARMS]
    by_arm = {row["arm"]: row for row in rows}

    summary_csv = out_dir / "e9_summary.csv"
    write_csv(summary_csv, rows)

    summary_md = out_dir / "e9_summary.md"
    write_markdown(summary_md, by_arm.get("baseline", {}), by_arm.get("cache", {}))

    for row in rows:
        print(row)
    print(f"wrote {summary_csv}")
    print(f"wrote {summary_md}")


if __name__ == "__main__":
    main()
