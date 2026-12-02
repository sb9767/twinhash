#!/usr/bin/env python3
"""LIVE launcher (calls a live model-serving API, --api-base) -- produces part of Fig. 2's
measured quality-pareto data for MuSiQue (results/processed/fig02_hard_dag/). Launched by
run_musique_quality_pareto_tmux.sh, which also starts the vLLM server this script calls.

"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
import re
import statistics
import time
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # experiments/
from common.paths import PROCESSED, RAW, ROOT, TEMP  # noqa: E402

DATA_DIR = PROCESSED / "fig02_hard_dag"
OUT_DIR = RAW / "fig02_hard_dag_quality_pareto" / "musique"
ROWS_JSONL = OUT_DIR / "musique_quality_pareto_rows.jsonl"
SUMMARY_CSV = DATA_DIR / "musique_quality_pareto_summary.csv"
POINTS_CSV = DATA_DIR / "musique_quality_pareto_points.csv"
DOC_MD = TEMP / "fig02_hard_dag" / "musique_quality_pareto.md"
MANIFEST_JSON = OUT_DIR / "musique_quality_pareto.json"


def norm_text(text: Any) -> str:
    text = str(text).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, ground_truth: str) -> float:
    pred = norm_text(prediction).split()
    gold = norm_text(ground_truth).split()
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    counts: dict[str, int] = {}
    for tok in gold:
        counts[tok] = counts.get(tok, 0) + 1
    same = 0
    for tok in pred:
        if counts.get(tok, 0) > 0:
            same += 1
            counts[tok] -= 1
    if same == 0:
        return 0.0
    precision = same / len(pred)
    recall = same / len(gold)
    return 2.0 * precision * recall / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(norm_text(prediction) == norm_text(ground_truth))


def clean_short_answer(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    for pattern in (r"FINAL\s*:\s*(.+)", r"ANSWER\s*:\s*(.+)"):
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            text = match.group(1).strip()
            break
    text = text.splitlines()[0].strip() if text else ""
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text)
    return text[:128]


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


class RemoteChatModel:
    def __init__(self, api_base: str, model_name: str) -> None:
        self.api_base = api_base.rstrip("/")
        self.model_name = model_name

    def generate(self, prompt: str, max_tokens: int) -> dict[str, Any]:
        start = time.perf_counter()
        response = requests.post(
            self.api_base + "/chat/completions",
            json={
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "none",
            },
            timeout=900,
        )
        response.raise_for_status()
        payload = response.json()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        usage = payload.get("usage", {}) or {}
        return {
            "output_text": payload["choices"][0]["message"]["content"].strip(),
            "prompt_tokens": int(usage.get("prompt_tokens") or max(1, len(prompt.split()))),
            "decode_tokens": int(usage.get("completion_tokens") or 0),
            "wall_ms": elapsed_ms,
        }


def paragraphs(example: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in example.get("paragraphs", []) or []:
        title = str(item.get("title", ""))
        text = str(item.get("paragraph_text", ""))
        if title or text:
            out.append(
                {
                    "idx": int(item.get("idx", len(out))),
                    "title": title,
                    "text": text,
                    "is_supporting": bool(item.get("is_supporting", False)),
                }
            )
    return out


def retrieve(example: dict[str, Any], k: int) -> list[dict[str, Any]]:
    q_terms = set(norm_text(example["question"]).split())
    scored: list[tuple[float, dict[str, Any]]] = []
    for para in paragraphs(example):
        title_terms = set(norm_text(para["title"]).split())
        text_terms = set(norm_text(para["text"]).split())
        score = 3.0 * len(q_terms & title_terms) + len(q_terms & text_terms)
        score += 0.03 / max(1, len(text_terms))
        scored.append((score, para))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [para for _score, para in scored[:k]]


def evidence_text(items: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for para in items:
        lines.append(f"[{para['title']}] {para['text']}")
    return "\n".join(lines)


def answer_candidates(example: dict[str, Any]) -> list[str]:
    candidates = [str(example.get("answer", ""))]
    aliases = example.get("answer_aliases") or []
    if isinstance(aliases, list):
        candidates.extend(str(alias) for alias in aliases)
    return [item for item in candidates if item]


def score_answer(prediction: str, example: dict[str, Any]) -> tuple[float, float]:
    candidates = answer_candidates(example)
    if not candidates:
        return 0.0, 0.0
    return (
        max(exact_match(prediction, cand) for cand in candidates),
        max(token_f1(prediction, cand) for cand in candidates),
    )


def build_specs(example: dict[str, Any]) -> list[dict[str, Any]]:
    question = example["question"]
    titles = ", ".join(para["title"] for para in paragraphs(example)[:12])
    specs: list[dict[str, Any]] = [
        {
            "policy": "direct",
            "policy_label": "Direct",
            "complexity_level": 1,
            "tool_calls": 0,
            "prompt": (
                "Answer the MuSiQue multi-hop question with the shortest exact answer. Do not explain.\n"
                f"Question: {question}\nAnswer:"
            ),
        },
        {
            "policy": "titles",
            "policy_label": "Titles",
            "complexity_level": 2,
            "tool_calls": 1,
            "prompt": (
                "Answer the MuSiQue multi-hop question with the shortest exact answer. Do not explain.\n\n"
                f"Question: {question}\n\nAvailable paragraph titles:\n{titles}\n\nAnswer:"
            ),
        },
    ]
    for complexity, k in ((3, 1), (4, 2), (5, 4), (6, 6)):
        evidence = retrieve(example, k)
        specs.append(
            {
                "policy": f"rag{k}",
                "policy_label": f"RAG k={k}",
                "complexity_level": complexity,
                "tool_calls": 1,
                "prompt": (
                    "Use only the evidence below. Answer the MuSiQue question with the shortest exact answer. "
                    "Do not explain.\n\n"
                    f"Question: {question}\n\nEvidence:\n{evidence_text(evidence)}\n\nAnswer:"
                ),
                "evidence": evidence,
            }
        )
    for complexity, k in ((7, 2), (8, 4), (9, 6)):
        evidence = retrieve(example, k)
        specs.append(
            {
                "policy": f"rag{k}_verify",
                "policy_label": f"RAG k={k}+verify",
                "complexity_level": complexity,
                "tool_calls": 1,
                "verify": True,
                "prompt": (
                    "Use only the evidence below. Answer the MuSiQue question with the shortest exact answer. "
                    "Do not explain.\n\n"
                    f"Question: {question}\n\nEvidence:\n{evidence_text(evidence)}\n\nAnswer:"
                ),
                "evidence": evidence,
            }
        )
    return specs


def load_examples(split: str, limit: int, offset: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("dgslibisey/MuSiQue", split=split)
    examples: list[dict[str, Any]] = []
    for idx, item in enumerate(ds):
        if idx < offset:
            continue
        if not item.get("answerable", True):
            continue
        examples.append(item)
        if len(examples) >= limit:
            break
    return examples


def run(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    examples = load_examples(args.split, args.limit, args.offset)
    model = None if args.dry_run else RemoteChatModel(args.api_base, args.model_name or args.model_tag)
    rows: list[dict[str, Any]] = []
    ROWS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    ROWS_JSONL.write_text("", encoding="utf-8")
    for idx, example in enumerate(examples):
        specs = build_specs(example)
        selected_specs = specs if not args.quick else [specs[0], specs[2], specs[-1]]
        for spec in selected_specs:
            print(f"[musique {idx + 1}/{len(examples)}] policy={spec['policy']}", flush=True)
            if args.dry_run:
                generated = {
                    "output_text": example["answer"],
                    "prompt_tokens": max(1, len(spec["prompt"].split())),
                    "decode_tokens": 8,
                    "wall_ms": 1.0,
                }
            else:
                generated = model.generate(spec["prompt"], args.max_tokens)  # type: ignore[union-attr]
            prediction = clean_short_answer(str(generated["output_text"]))
            wall_ms = float(generated["wall_ms"])
            prompt_tokens = int(generated["prompt_tokens"])
            decode_tokens = int(generated["decode_tokens"])
            llm_calls = 1
            raw_output = str(generated["output_text"])
            if spec.get("verify"):
                verify_prompt = (
                    "You are a strict verifier. Check whether the candidate answer is supported by the evidence. "
                    "Return exactly `FINAL: <short answer>` and no explanation.\n\n"
                    f"Question: {example['question']}\nCandidate answer: {prediction}\n\n"
                    f"Evidence:\n{evidence_text(spec['evidence'])}\n\nFINAL:"
                )
                if args.dry_run:
                    verified = {
                        "output_text": f"FINAL: {example['answer']}",
                        "prompt_tokens": max(1, len(verify_prompt.split())),
                        "decode_tokens": 8,
                        "wall_ms": 1.0,
                    }
                else:
                    verified = model.generate(verify_prompt, args.max_tokens)  # type: ignore[union-attr]
                replacement = clean_short_answer(str(verified["output_text"]))
                if replacement:
                    prediction = replacement
                raw_output = str(verified["output_text"])
                wall_ms += float(verified["wall_ms"])
                prompt_tokens += int(verified["prompt_tokens"])
                decode_tokens += int(verified["decode_tokens"])
                llm_calls += 1
            em, f1 = score_answer(prediction, example)
            row = {
                "task": "musique",
                "task_label": "MuSiQue",
                "benchmark": "MuSiQue",
                "model_tag": args.model_tag,
                "example_id": example["id"],
                "example_index": idx,
                "policy": spec["policy"],
                "policy_label": spec["policy_label"],
                "complexity_level": spec["complexity_level"],
                "official_metric": "answer_f1",
                "quality": f1,
                "em": em,
                "prediction": prediction,
                "reference": example["answer"],
                "wall_ms": wall_ms,
                "prompt_tokens": prompt_tokens,
                "decode_tokens": decode_tokens,
                "llm_calls": llm_calls,
                "tool_calls": int(spec["tool_calls"]),
                "calls": llm_calls + int(spec["tool_calls"]),
                "raw_output": raw_output,
                "boundary": "MuSiQue validation; local non-oracle lexical retrieval policy; answer EM/F1 over generated output.",
            }
            rows.append(row)
            append_jsonl(ROWS_JSONL, [row])
    summary = summarize(rows)
    return rows, summary


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["policy"]), []).append(row)
    out: list[dict[str, Any]] = []
    baseline: dict[str, Any] | None = None
    for policy, sub in grouped.items():
        first = sub[0]
        row = {
            "task": "musique",
            "task_label": "MuSiQue",
            "benchmark": "MuSiQue",
            "model_tag": first["model_tag"],
            "policy": policy,
            "policy_label": first["policy_label"],
            "complexity_level": int(first["complexity_level"]),
            "official_metric": first["official_metric"],
            "quality": mean([float(item["quality"]) for item in sub]),
            "em": mean([float(item["em"]) for item in sub]),
            "mean_wall_ms": mean([float(item["wall_ms"]) for item in sub]),
            "mean_prompt_tokens": mean([float(item["prompt_tokens"]) for item in sub]),
            "mean_decode_tokens": mean([float(item["decode_tokens"]) for item in sub]),
            "mean_calls": mean([float(item["calls"]) for item in sub]),
            "examples": len(sub),
            "official_status": "evaluated",
            "boundary": first["boundary"],
        }
        if baseline is None or int(row["complexity_level"]) < int(baseline["complexity_level"]):
            baseline = row
        out.append(row)
    if baseline is not None:
        base_dag = float(baseline["mean_prompt_tokens"]) * float(baseline["mean_calls"])
        for row in out:
            row["normalized_wall_time"] = float(row["mean_wall_ms"]) / max(float(baseline["mean_wall_ms"]), 1e-9)
            row["normalized_prompt_pressure"] = float(row["mean_prompt_tokens"]) / max(
                float(baseline["mean_prompt_tokens"]), 1e-9
            )
            row["normalized_dag_pressure"] = (
                float(row["mean_prompt_tokens"]) * float(row["mean_calls"]) / max(base_dag, 1e-9)
            )
            row["quality_delta_vs_direct"] = float(row["quality"]) - float(baseline["quality"])
    out.sort(key=lambda row: int(row["complexity_level"]))
    return out


def normalize_points(rows: list[dict[str, Any]], summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base_by_example: dict[str, float] = {}
    for row in rows:
        if row["policy"] == "direct":
            base_by_example[str(row["example_id"])] = max(
                float(row["prompt_tokens"]) * max(float(row["calls"]), 1.0), 1e-9
            )
    pressure_by_policy = {
        str(row["policy"]): float(row.get("normalized_dag_pressure", 1.0) or 1.0)
        for row in summary
    }
    out: list[dict[str, Any]] = []
    for row in rows:
        base = base_by_example.get(str(row["example_id"]))
        if base is None:
            pressure = pressure_by_policy.get(str(row["policy"]), 1.0)
        else:
            pressure = float(row["prompt_tokens"]) * max(float(row["calls"]), 1.0) / base
        out.append({**row, "normalized_dag_pressure": pressure})
    return out


def write_doc(summary: list[dict[str, Any]], rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    lines = [
        "# MuSiQue Quality-Pressure Pareto",
        "",
        "MuSiQue is added as a HotpotQA-like multi-hop QA anchor with soft answer F1.",
        "",
        "## Setup",
        "",
        "- Dataset: `dgslibisey/MuSiQue`, validation split.",
        f"- Model tag: `{args.model_tag}`",
        f"- Examples: `{args.limit}` from offset `{args.offset}`.",
        "- Policies: direct, paragraph-title hint, lexical retrieval k sweep, and retrieval+verify.",
        "- Retrieval is non-oracle: support labels/decomposition are not used.",
        "- Primary quality: answer token F1, max over answer aliases; EM is reported separately.",
        "",
        "## Summary",
        "",
        "| Policy | F1 | EM | Pressure | Calls | Prompt tokens | Examples |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['policy_label']} | {float(row['quality']):.3f} | {float(row['em']):.3f} | "
            f"{float(row['normalized_dag_pressure']):.2f} | {float(row['mean_calls']):.1f} | "
            f"{float(row['mean_prompt_tokens']):.1f} | {int(row['examples'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- This is a paper-facing workload-validity anchor, not a full MuSiQue leaderboard run.",
            "- It tests whether a harder retrieval/verification DAG can improve small-model answer quality while increasing prompt/call pressure.",
            "- Because retrieval is lexical and non-oracle, weak points are retained rather than hidden.",
            "",
            "## Artifacts",
            "",
            f"- Summary CSV: `{rel(SUMMARY_CSV)}`",
            f"- Point CSV: `{rel(POINTS_CSV)}`",
            f"- Raw rows: `{rel(ROWS_JSONL)}`",
            f"- Manifest: `{rel(MANIFEST_JSON)}`",
            f"- Point rows: `{len(rows)}`",
        ]
    )
    DOC_MD.parent.mkdir(parents=True, exist_ok=True)
    DOC_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", default="")
    parser.add_argument("--model-name", default="")
    parser.add_argument("--model-tag", default="Qwen_Qwen3_8B")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not args.api_base:
        raise ValueError("--api-base is required unless --dry-run is set")

    rows, summary = run(args)
    points = normalize_points(rows, summary)
    write_csv(SUMMARY_CSV, summary)
    write_csv(POINTS_CSV, points)
    write_doc(summary, points, args)
    MANIFEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_JSON.write_text(
        json.dumps(
            {
                "summary_csv": rel(SUMMARY_CSV),
                "points_csv": rel(POINTS_CSV),
                "raw_jsonl": rel(ROWS_JSONL),
                "doc": rel(DOC_MD),
                "model_tag": args.model_tag,
                "split": args.split,
                "limit": args.limit,
                "offset": args.offset,
                "quick": args.quick,
                "dry_run": args.dry_run,
                "summary": summary,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {POINTS_CSV}")
    print(f"Wrote {DOC_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
