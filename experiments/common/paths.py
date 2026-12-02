"""Repository paths. Every experiment script imports its locations from here.

Nothing depends on where the repository lives. Optional overrides:
  TWINHASH_PROCESSED       write processed CSVs elsewhere (used by verification runs)
  TWINHASH_RAW             read run records from another location
  TWINHASH_THIRD_PARTY     harness checkouts made by third_party/fetch.sh
  TWINHASH_SERVING_PYTHON  interpreter with vLLM, LMCache and SGLang installed
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
RAW = Path(os.environ.get("TWINHASH_RAW", ROOT / "results" / "raw"))
PROCESSED = Path(os.environ.get("TWINHASH_PROCESSED", ROOT / "results" / "processed"))
TEMP = ROOT / "temp"
THIRD_PARTY = Path(os.environ.get("TWINHASH_THIRD_PARTY", ROOT / "third_party"))
SERVING_PYTHON = os.environ.get("TWINHASH_SERVING_PYTHON", sys.executable)

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
