#!/usr/bin/env python3
"""Print N deterministic SWE-bench Lite instance_ids (one per line) for a SWE-bench
smoke/campaign launcher.

Loads via the SAME dataset spec mini-swe-agent's own benchmark runner uses
(minisweagent.run.benchmarks.swebench.DATASET_MAPPING["lite"] ==
"princeton-nlp/SWE-Bench_Lite"), so this reads whatever `mini-extra swebench(-single)`
would actually load -- no second dataset identity to drift out of sync with. Offline
after the first call (cached under ~/.cache/huggingface).

Usage: <venv>/bin/python select_instances.py [N]   (default N=10)
"""
import os
import sys
from pathlib import Path

# Must be set before the first `import minisweagent` (module-level code creates this
# dir) -- keeps artifacts next to this module instead of spilling a
# ~/.config/mini-swe-agent/ dotfile dir (same override as run_smoke_trace.py;
# setdefault so an externally-exported value still wins).
os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", str(Path(__file__).resolve().parent / ".mswea_config"))
os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

from datasets import load_dataset  # noqa: E402
from minisweagent.run.benchmarks.swebench import DATASET_MAPPING  # noqa: E402


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    dataset_path = DATASET_MAPPING["lite"]
    ds = load_dataset(dataset_path, split="test")
    ids = sorted(row["instance_id"] for row in ds)
    print(f"# dataset={dataset_path} split=test total_instances={len(ids)} selected={min(n, len(ids))}", file=sys.stderr)
    for instance_id in ids[:n]:
        print(instance_id)


if __name__ == "__main__":
    main()
