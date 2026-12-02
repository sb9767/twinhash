#!/usr/bin/env python3
"""Prepares AFlow's 3 benchmark datasets (HumanEval/MATH/HotpotQA) and
shrinks their validation-set size.

AFlow fetches all 6 of its datasets in one shot via its own downloader
(data/download_data.py) (Google Drive, 3.3MB -- no landmines found in
practice, no confirm-token issue, downloads cleanly as-is). This script
just calls that official downloader through AFlow's own venv (not
reimplemented here).

Shrinking the validation problem count:
  AFlow's Evaluator.graph_evaluate() hardcodes va_list to always be None
  (evaluator.py:51-53) -- i.e. there is no official knob anywhere in the
  optimizer/evaluator code path for controlling "how many validation
  problems." Since va_list=None means "every line in the file" inside
  BaseBenchmark.load_data(None) (benchmarks/benchmark.py:26-34), the only
  way to reduce the problem count without touching AFlow's source is to
  shrink the data/datasets/<name>_validate.jsonl file the evaluator reads,
  directly.

  So this script:
    1) backs up the original to <name>_validate.full.jsonl once (skipped
       if it already exists -- idempotent)
    2) (re)generates <name>_validate.jsonl as the first N lines of that
       backup
  This way AFlow's code is never touched, and "validation problem count"
  is exposed as this script's own --validation-n argument /
  AFLOW_VALIDATION_N env var. --restore reverts it.

Usage:
  .venv/bin/python prepare_aflow_datasets.py --validation-n 15
  .venv/bin/python prepare_aflow_datasets.py --restore
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import THIRD_PARTY  # noqa: E402

AFLOW = THIRD_PARTY / "AFlow"
AFLOW_PY = AFLOW / ".venv" / "bin" / "python"

# AFlow --dataset name -> data/datasets/<lower>_validate.jsonl filename prefix
# (Evaluator._get_data_path: f"data/datasets/{dataset.lower()}")
BENCH_TO_FILE = {
    "HumanEval": "humaneval",
    "MATH": "math",
    "HotpotQA": "hotpotqa",
}
DEFAULT_BENCHES = ["HumanEval", "MATH", "HotpotQA"]
DEFAULT_VALIDATION_N = 15  # within the requested 10-20 range, safely under HumanEval's own 33 lines


def ensure_datasets_downloaded(force: bool) -> None:
    datasets_dir = AFLOW / "data/datasets"
    needed = [f"{BENCH_TO_FILE[b]}_validate.jsonl" for b in DEFAULT_BENCHES]
    have_all = datasets_dir.exists() and all((datasets_dir / f).exists() for f in needed)
    if have_all and not force:
        print(f"[prepare_aflow_datasets] datasets already present: {datasets_dir}")
        return
    print(f"[prepare_aflow_datasets] downloading via AFlow's own data/download_data.py (force={force})")
    code = (
        "from data.download_data import download\n"
        f"download(['datasets'], force_download={force})\n"
    )
    subprocess.run([str(AFLOW_PY), "-c", code], cwd=str(AFLOW), check=True)


def truncate_one(bench: str, validation_n: int) -> None:
    prefix = BENCH_TO_FILE[bench]
    live = AFLOW / f"data/datasets/{prefix}_validate.jsonl"
    backup = AFLOW / f"data/datasets/{prefix}_validate.full.jsonl"
    if not live.exists() and not backup.exists():
        raise FileNotFoundError(f"{live} not found -- run without --restore first (needs download)")

    if not backup.exists():
        backup.write_text(live.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[prepare_aflow_datasets] backed up {live.name} -> {backup.name}")

    full_lines = backup.read_text(encoding="utf-8").splitlines(keepends=True)
    n = min(validation_n, len(full_lines))
    live.write_text("".join(full_lines[:n]), encoding="utf-8")
    print(f"[prepare_aflow_datasets] {bench}: {prefix}_validate.jsonl <- first {n}/{len(full_lines)} lines of full backup")


def restore_one(bench: str) -> None:
    prefix = BENCH_TO_FILE[bench]
    live = AFLOW / f"data/datasets/{prefix}_validate.jsonl"
    backup = AFLOW / f"data/datasets/{prefix}_validate.full.jsonl"
    if not backup.exists():
        print(f"[prepare_aflow_datasets] {bench}: no backup found, nothing to restore ({backup})")
        return
    live.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[prepare_aflow_datasets] {bench}: restored {prefix}_validate.jsonl from full backup "
          f"({sum(1 for _ in backup.open(encoding='utf-8'))} lines)")


def status_one(bench: str) -> None:
    prefix = BENCH_TO_FILE[bench]
    live = AFLOW / f"data/datasets/{prefix}_validate.jsonl"
    backup = AFLOW / f"data/datasets/{prefix}_validate.full.jsonl"
    live_n = sum(1 for _ in live.open(encoding="utf-8")) if live.exists() else -1
    backup_n = sum(1 for _ in backup.open(encoding="utf-8")) if backup.exists() else -1
    print(f"[prepare_aflow_datasets] {bench}: live={live_n} lines, full_backup={backup_n} lines")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmarks", nargs="+", default=DEFAULT_BENCHES, choices=list(BENCH_TO_FILE))
    parser.add_argument(
        "--validation-n",
        type=int,
        default=int(os.environ.get("AFLOW_VALIDATION_N", DEFAULT_VALIDATION_N)),
        help="validation set problem-count cap (default 15, clamped to the file's own length if shorter)",
    )
    parser.add_argument("--restore", action="store_true", help="restore the full backup instead of shrinking")
    parser.add_argument("--status", action="store_true", help="print current line counts only, no changes")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--skip-download", action="store_true", help="skip the download step (assume already present)")
    args = parser.parse_args()

    if not AFLOW_PY.exists():
        print(f"[prepare_aflow_datasets] no AFlow venv: {AFLOW_PY} (run setup_aflow_env.sh first)", file=sys.stderr)
        return 1

    if args.status:
        for b in args.benchmarks:
            status_one(b)
        return 0

    if not args.skip_download:
        ensure_datasets_downloaded(args.force_download)

    for b in args.benchmarks:
        if args.restore:
            restore_one(b)
        else:
            truncate_one(b, args.validation_n)
        status_one(b)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
