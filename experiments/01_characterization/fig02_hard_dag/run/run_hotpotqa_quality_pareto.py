#!/usr/bin/env python3
"""LIVE launcher (loads a model, runs real inference) -- produces Fig. 2's measured
HotpotQA quality-pareto data (simple_direct vs complex_retrieve_verify policy), written to
results/processed/fig02_hard_dag/. Needs a GPU. The optional plot() step imports a plotting
helper that is not part of this repository; the CSV output does not depend on it.

"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
import re
import statistics
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # experiments/
from common.paths import PROCESSED, RAW, ROOT, TEMP  # noqa: E402

DATA_DIR = PROCESSED / "fig02_hard_dag"
FIG_DIR = TEMP / "fig02_hard_dag" / "figures_pyplot"
PAPER_FIG_DIR = TEMP / "fig02_hard_dag" / "figures_paper"
OUT_DIR = RAW / "fig02_hard_dag_quality_pareto" / "hotpotqa"
DOC_MD = TEMP / "fig02_hard_dag" / "hotpotqa_measured_quality_pareto.md"
RESULTS_JSONL = OUT_DIR / "hotpotqa_measured_quality_pareto.jsonl"
SUMMARY_CSV = DATA_DIR / "hotpotqa_measured_quality_pareto_summary.csv"
MANIFEST_JSON = OUT_DIR / "hotpotqa_quality_pareto.json"


def norm_text(text: str) -> str:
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
    common: dict[str, int] = {}
    for tok in gold:
        common[tok] = common.get(tok, 0) + 1
    same = 0
    for tok in pred:
        if common.get(tok, 0) > 0:
            same += 1
            common[tok] -= 1
    if same == 0:
        return 0.0
    precision = same / len(pred)
    recall = same / len(gold)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(norm_text(prediction) == norm_text(ground_truth))


def clean_answer(text: str) -> str:
    text = str(text).strip()
    match = re.search(r"FINAL\s*:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1).strip()
    match = re.search(r"ANSWER\s*:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1).strip()
    text = text.splitlines()[0].strip() if text else ""
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text)
    text = re.sub(r"\s*\(.*?\)\s*$", "", text).strip()
    if len(text) > 96:
        text = text[:96]
    return text


def flatten_context(example: dict[str, Any]) -> list[tuple[str, str]]:
    ctx = example["context"]
    titles = ctx["title"]
    sentences = ctx["sentences"]
    out: list[tuple[str, str]] = []
    for title, sent_list in zip(titles, sentences):
        text = " ".join(str(s).strip() for s in sent_list)
        out.append((str(title), text))
    return out


def retrieve_evidence(example: dict[str, Any], k: int = 4) -> list[tuple[str, str, float]]:
    question_terms = set(norm_text(example["question"]).split())
    scored: list[tuple[str, str, float]] = []
    for title, paragraph in flatten_context(example):
        title_terms = set(norm_text(title).split())
        para_terms = set(norm_text(paragraph).split())
        score = 3.0 * len(question_terms & title_terms) + 1.0 * len(question_terms & para_terms)
        # Favor concise paragraphs after overlap so evidence stays compact.
        score += 0.05 / max(1, len(para_terms))
        scored.append((title, paragraph, score))
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:k]


def evidence_text(evidence: list[tuple[str, str, float]]) -> str:
    lines = []
    for title, paragraph, _score in evidence:
        lines.append(f"[{title}] {paragraph}")
    return "\n".join(lines)


def build_simple_prompt(example: dict[str, Any]) -> str:
    return (
        "Answer the HotpotQA question with the shortest exact answer. "
        "Do not explain. If the question cannot be answered from memory, still give the best short answer.\n"
        f"Question: {example['question']}\n"
        "Answer:"
    )


def build_answer_prompt(example: dict[str, Any], evidence: list[tuple[str, str, float]]) -> str:
    return (
        "Use only the evidence below. Answer the HotpotQA question with the shortest exact answer. "
        "Do not explain.\n\n"
        f"Question: {example['question']}\n\n"
        f"Evidence:\n{evidence_text(evidence)}\n\n"
        "Answer:"
    )


def build_verify_prompt(example: dict[str, Any], evidence: list[tuple[str, str, float]], candidate: str) -> str:
    return (
        "You are a strict verifier. Check whether the candidate answer is supported by the evidence. "
        "Return exactly `FINAL: <short answer>` and no explanation.\n\n"
        f"Question: {example['question']}\n"
        f"Candidate answer: {candidate}\n\n"
        f"Evidence:\n{evidence_text(evidence)}\n\n"
        "FINAL:"
    )


def generate_text(tokenizer: Any, model: Any, prompt: str, device: str, max_new_tokens: int) -> dict[str, Any]:
    import torch

    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    new_tokens = outputs[0, input_ids.shape[-1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return {
        "prompt_tokens": int(input_ids.shape[-1]),
        "decode_tokens": int(new_tokens.shape[-1]),
        "wall_ms": elapsed_ms,
        "output_text": text.strip(),
    }


def load_model(model_id: str, device: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": device},
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    return tokenizer, model


def load_examples(limit: int, split: str, levels: set[str]) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("hotpot_qa", "distractor", split=split)
    examples: list[dict[str, Any]] = []
    for item in ds:
        if levels and str(item.get("level", "")).lower() not in levels:
            continue
        examples.append(item)
        if len(examples) >= limit:
            break
    return examples


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for policy in ["simple_direct", "complex_retrieve_verify"]:
        sub = [row for row in rows if row["policy"] == policy]
        out.append(
            {
                "policy": policy,
                "examples": len(sub),
                "em": mean([float(row["em"]) for row in sub]),
                "f1": mean([float(row["f1"]) for row in sub]),
                "mean_wall_ms": mean([float(row["wall_ms"]) for row in sub]),
                "mean_prompt_tokens": mean([float(row["prompt_tokens"]) for row in sub]),
                "mean_decode_tokens": mean([float(row["decode_tokens"]) for row in sub]),
                "mean_calls": mean([float(row["calls"]) for row in sub]),
                "mean_llm_calls": mean([float(row["llm_calls"]) for row in sub]),
                "mean_tool_calls": mean([float(row["tool_calls"]) for row in sub]),
                "normalized_latency": 0.0,
                "normalized_prompt_pressure": 0.0,
            }
        )
    simple = next(row for row in out if row["policy"] == "simple_direct")
    for row in out:
        row["normalized_latency"] = row["mean_wall_ms"] / max(simple["mean_wall_ms"], 1e-9)
        row["normalized_prompt_pressure"] = row["mean_prompt_tokens"] / max(simple["mean_prompt_tokens"], 1e-9)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(summary: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    PYPLOT_DIR = ROOT / "archive" / "legacy_20261103" / "paperwork" / "pyplot"  # see module docstring -- this import was already broken in the source tree
    import sys

    if str(PYPLOT_DIR) not in sys.path:
        sys.path.insert(0, str(PYPLOT_DIR))
    from paperfig import COLORS, export_figure, format_axes, new_figure, style

    st = style()
    fig = new_figure(st.double_column_width, 3.25, st)
    gs = fig.add_gridspec(1, 3, wspace=0.42)
    labels = ["Simple\nDirect", "Complex\nRetrieve+Verify"]
    colors = [COLORS["gray"], COLORS["blue"]]

    ax = fig.add_subplot(gs[0, 0])
    x = [row["f1"] for row in summary]
    y = [row["normalized_latency"] for row in summary]
    ax.plot(x, y, color=COLORS["dark_gray"], linewidth=1.0)
    for idx, row in enumerate(summary):
        ax.scatter(
            row["f1"],
            row["normalized_latency"],
            s=48,
            color=colors[idx],
            edgecolor="black",
            linewidth=0.45,
            label=labels[idx].replace("\n", " "),
            zorder=3,
        )
    ax.set_xlabel("Measured HotpotQA F1")
    ax.set_ylabel("Norm. wall time")
    ax.set_title("(a) Measured Pareto")
    ax.legend(loc="best", frameon=False, fontsize=7.0)
    format_axes(ax, st)

    ax = fig.add_subplot(gs[0, 1])
    width = 0.34
    xs = [0, 1]
    ax.bar([v - width / 2 for v in xs], [row["em"] for row in summary], width=width, color=COLORS["gray"], edgecolor="black", linewidth=0.35, label="EM")
    ax.bar([v + width / 2 for v in xs], [row["f1"] for row in summary], width=width, color=COLORS["blue"], edgecolor="black", linewidth=0.35, label="F1")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Quality")
    ax.set_title("(b) Answer quality")
    ax.legend(loc="upper left", frameon=False, fontsize=7.0)
    format_axes(ax, st)

    ax = fig.add_subplot(gs[0, 2])
    ax.bar([v - width / 2 for v in xs], [row["mean_calls"] for row in summary], width=width, color=COLORS["gray"], edgecolor="black", linewidth=0.35, label="calls")
    ax.bar([v + width / 2 for v in xs], [row["mean_prompt_tokens"] / 1000.0 for row in summary], width=width, color=COLORS["green"], edgecolor="black", linewidth=0.35, label="prompt ktok")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Workload pressure")
    ax.set_title("(c) DAG pressure")
    ax.legend(loc="upper left", frameon=False, fontsize=7.0)
    format_axes(ax, st)

    export_figure(fig, FIG_DIR, "fig53_hotpotqa_measured_quality_pareto")
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        (PAPER_FIG_DIR / f"53_hotpotqa_measured_quality_pareto.{suffix}").write_bytes(
            (FIG_DIR / f"fig53_hotpotqa_measured_quality_pareto.{suffix}").read_bytes()
        )


def write_doc(summary: list[dict[str, Any]], args: argparse.Namespace) -> None:
    simple = next(row for row in summary if row["policy"] == "simple_direct")
    complex_row = next(row for row in summary if row["policy"] == "complex_retrieve_verify")
    text = f"""# HotpotQA Measured Quality Pareto

This is the paired quality experiment that the proxy-only `quality_pressure_tradeoff` figure did not provide.

## Setup

- Dataset: HotpotQA `distractor`, split `{args.split}`, first {args.limit} examples after level filter `{','.join(sorted(args.levels))}`.
- Model: `{args.model_id}`, local HF/Transformers, greedy decoding.
- Simple DAG: one LLM call, question-only direct answer.
- Complex DAG: deterministic lexical retrieval tool over HotpotQA context, one answer LLM call, one verifier LLM call.
- Metric: HotpotQA-style normalized exact match and token F1 against `answer`.

## Result

| Policy | EM | F1 | Norm wall time | Mean wall ms | Mean calls | Mean prompt tokens |
|---|---:|---:|---:|---:|---:|---:|
| Simple direct | {simple['em']:.3f} | {simple['f1']:.3f} | {simple['normalized_latency']:.3f} | {simple['mean_wall_ms']:.1f} | {simple['mean_calls']:.1f} | {simple['mean_prompt_tokens']:.1f} |
| Complex retrieve+verify | {complex_row['em']:.3f} | {complex_row['f1']:.3f} | {complex_row['normalized_latency']:.3f} | {complex_row['mean_wall_ms']:.1f} | {complex_row['mean_calls']:.1f} | {complex_row['mean_prompt_tokens']:.1f} |

## Readout

- This is a real paired quality trend, unlike the previous proxy bridge.
- The complex DAG is intentionally more expensive: it performs retrieval and verification, so it should be used to motivate why quality-oriented agent workflows create the pressure AMU/KVMU targets.
- This still should not be overclaimed as a full paper benchmark: it is HotpotQA-only and uses a simple lexical retriever rather than a production RAG stack.

## Artifacts

- Row results: `build/hotpotqa_quality_pareto/hotpotqa_measured_quality_pareto.jsonl`
- Summary CSV: `results/processed/fig02_hard_dag/hotpotqa_measured_quality_pareto_summary.csv`
"""
    DOC_MD.parent.mkdir(parents=True, exist_ok=True)
    DOC_MD.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--split", default="train")
    parser.add_argument("--levels", default="medium,hard")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    args.levels = {part.strip().lower() for part in args.levels.split(",") if part.strip()}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    examples = load_examples(args.limit, args.split, args.levels)
    tokenizer, model = load_model(args.model_id, args.device)

    rows: list[dict[str, Any]] = []
    with RESULTS_JSONL.open("w", encoding="utf-8") as f:
        for idx, ex in enumerate(examples):
            simple = generate_text(tokenizer, model, build_simple_prompt(ex), args.device, args.max_new_tokens)
            simple_answer = clean_answer(simple["output_text"])
            simple_row = {
                "example_index": idx,
                "example_id": ex["id"],
                "level": ex.get("level", ""),
                "question": ex["question"],
                "gold_answer": ex["answer"],
                "policy": "simple_direct",
                "prediction": simple_answer,
                "raw_output": simple["output_text"],
                "em": exact_match(simple_answer, ex["answer"]),
                "f1": token_f1(simple_answer, ex["answer"]),
                "wall_ms": simple["wall_ms"],
                "prompt_tokens": simple["prompt_tokens"],
                "decode_tokens": simple["decode_tokens"],
                "calls": 1,
                "llm_calls": 1,
                "tool_calls": 0,
            }
            rows.append(simple_row)
            f.write(json.dumps(simple_row, ensure_ascii=True, sort_keys=True) + "\n")

            evidence = retrieve_evidence(ex, k=4)
            answer = generate_text(tokenizer, model, build_answer_prompt(ex, evidence), args.device, args.max_new_tokens)
            candidate = clean_answer(answer["output_text"])
            verify = generate_text(tokenizer, model, build_verify_prompt(ex, evidence, candidate), args.device, args.max_new_tokens)
            final_answer = clean_answer(verify["output_text"]) or candidate
            complex_row = {
                "example_index": idx,
                "example_id": ex["id"],
                "level": ex.get("level", ""),
                "question": ex["question"],
                "gold_answer": ex["answer"],
                "policy": "complex_retrieve_verify",
                "prediction": final_answer,
                "candidate_prediction": candidate,
                "raw_output": verify["output_text"],
                "selected_titles": [title for title, _paragraph, _score in evidence],
                "em": exact_match(final_answer, ex["answer"]),
                "f1": token_f1(final_answer, ex["answer"]),
                "wall_ms": answer["wall_ms"] + verify["wall_ms"],
                "prompt_tokens": answer["prompt_tokens"] + verify["prompt_tokens"],
                "decode_tokens": answer["decode_tokens"] + verify["decode_tokens"],
                "calls": 3,
                "llm_calls": 2,
                "tool_calls": 1,
            }
            rows.append(complex_row)
            f.write(json.dumps(complex_row, ensure_ascii=True, sort_keys=True) + "\n")
            print(
                f"[{idx + 1}/{len(examples)}] simple F1={simple_row['f1']:.2f}, "
                f"complex F1={complex_row['f1']:.2f}, gold={ex['answer']!r}",
                flush=True,
            )

    summary = summarize(rows)
    write_csv(SUMMARY_CSV, summary)
    plot(summary)
    write_doc(summary, args)
    MANIFEST_JSON.write_text(
        json.dumps(
            {
                "boundary": "paired measured HotpotQA quality; not tau/SWE quality",
                "model_id": args.model_id,
                "examples": len(examples),
                "results_jsonl": str(RESULTS_JSONL.relative_to(ROOT)),
                "summary_csv": str(SUMMARY_CSV.relative_to(ROOT)),
                "doc": str(DOC_MD.relative_to(ROOT)),
                "summary": summary,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
