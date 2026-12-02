#!/bin/bash
# Dedicated venv for AFlow. Idempotent -- if it already exists, this just verifies it and exits.
#
# Landmines hit on first install:
#   - requirements.txt is missing `requests`. data/download_data.py does `import requests` to
#     fetch the datasets, but requirements.txt never declares it (openai/pandas/pyyaml etc. are
#     all declared correctly). Left requirements.txt untouched and pip install it separately
#     here instead.
#   - the rest of requirements.txt (31 packages: numpy/pandas/openai/pydantic/tree-sitter etc.)
#     installs cleanly with no compile errors on python 3.13.5 -- no dependency on the metagpt
#     monorepo itself (AFlow's README still has leftover wording from its old metagpt-monorepo
#     days, but this checkout is already self-contained, with its own lightweight
#     OpenAI-compatible LLM wrapper in scripts/async_llm.py).
#   - tree-sitter gets installed but is never actually used (scripts/utils/sanitize.py imports
#     `from tree_sitter import Node` only as a type hint, and all code extraction goes through
#     the standard ast-module fallback (fallback_sanitize_with_ast) instead). No
#     tree-sitter-python or other language-grammar package is needed.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# experiments/02_reuse_e2e/run -> experiments/02_reuse_e2e -> experiments -> repo root
ROOT="$(cd "$HERE/../../.." && pwd)"
AF="${TWINHASH_THIRD_PARTY:-$ROOT/third_party}/AFlow"
VENV=$AF/.venv

if [ ! -d "$AF" ]; then
  echo "[setup_aflow_env] no AFlow checkout: $AF (git clone it first)"; exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
  echo "[setup_aflow_env] creating venv: $VENV"
  python3 -m venv "$VENV"
fi

"$VENV/bin/pip" install --upgrade pip -q
"$VENV/bin/pip" install -r "$AF/requirements.txt" -q
"$VENV/bin/pip" install requests -q   # landmine: missing from requirements.txt

echo "[setup_aflow_env] python: $("$VENV/bin/python" --version)"
echo "[setup_aflow_env] key packages:"
"$VENV/bin/pip" show openai pandas pydantic requests 2>/dev/null | grep -E "^(Name|Version):"

echo "[setup_aflow_env] import smoke test"
( cd "$AF" && "$VENV/bin/python" -c "
from scripts.evaluator import Evaluator
from scripts.optimizer import Optimizer
from scripts.async_llm import LLMsConfig, create_llm_instance
from data.download_data import download
print('[setup_aflow_env] core imports OK')
" )
STATUS=$?
if [ $STATUS -eq 0 ]; then
  echo "[setup_aflow_env] DONE ok"
else
  echo "[setup_aflow_env] DONE FAILED status=$STATUS"
fi
exit $STATUS
