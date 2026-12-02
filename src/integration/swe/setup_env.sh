#!/bin/bash
# SWE-bench tool-track: dedicated venv for mini-swe-agent.
#
# Does NOT touch the serving environment (no shared-env contamination for this track) or
# the base conda env -- everything lands in this directory's own .venv,
# self-contained and removable with `rm -rf .venv`.
# CPU-only: pip install has no GPU/CUDA dependency (mini-swe-agent's own declared deps
# are pyyaml/requests/jinja2/pydantic/litellm/tenacity/rich/typer/datasets/openai, plus
# fastapi/orjson installed below for an undeclared transitive need -- see that install
# step's comment -- no torch, no vLLM/SGLang anywhere in the tree).
#
# Usage: bash setup_env.sh
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"

PYTHON_BIN="${PYTHON_BIN:-python3}"
echo "[setup_env] python: $("$PYTHON_BIN" --version) ($(command -v "$PYTHON_BIN"))"
"$PYTHON_BIN" -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip -q
"$VENV/bin/pip" install "mini-swe-agent" -q

# fastapi/orjson: NOT declared as mini-swe-agent dependencies, but litellm.completion()
# unconditionally does `if tools: from litellm.responses.mcp... import ...` (see
# litellm/main.py) whenever `tools=` is passed -- and mini-swe-agent's LitellmModel
# ALWAYS passes tools=[BASH_TOOL] (see minisweagent.models.litellm_model). That import
# chain reaches litellm/proxy/litellm_pre_call_utils.py, which needs fastapi (pulls in
# starlette) and litellm/proxy/common_utils/http_parsing_utils.py, which needs orjson --
# both normally proxy-server-only deps, needed here just for a plain client completion()
# call. Found via a real calibration run crashing with ModuleNotFoundError: 'fastapi'
# (mock-LLM smoke doesn't exercise litellm at all, so it didn't catch this). Version
# bounds match litellm's own declared `[proxy]` extra (checked via PyPI metadata) --
# NOT installing that whole extra: it also pulls gunicorn/uvicorn/boto3/azure-*/mcp/
# prisma/polars/... (dozens of unrelated heavy packages for running litellm AS a proxy
# server, none of which this client-only usage needs).
"$VENV/bin/pip" install "fastapi>=0.136.3,<1.0" "orjson>=3.11.6,<4.0" -q

echo "[setup_env] --- installed ---"
"$VENV/bin/pip" show mini-swe-agent | grep -E "^(Name|Version|Location)"
# MSWEA_GLOBAL_CONFIG_DIR: importing minisweagent creates this dir unconditionally
# (module-level code) -- sandbox it under .venv instead of the default ~/.config/
# mini-swe-agent/, keeping every artifact inside this directory. run_smoke_trace.py
# sets the same override.
MSWEA_GLOBAL_CONFIG_DIR="$HERE/.mswea_config" MSWEA_SILENT_STARTUP=1 \
  "$VENV/bin/python" -c "import minisweagent; print('minisweagent', minisweagent.__version__)"
echo "[setup_env] --- venv size ---"
du -sh "$VENV"
echo "[setup_env] done -- venv at $VENV"
