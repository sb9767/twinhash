#!/usr/bin/env python3
"""Renders AFlow's config/config2.yaml from the environment.

AFlow itself (scripts/async_llm.py:LLMsConfig.default()) has no
env-interpolation support -- it reads `config/config2.yaml` (CWD-relative)
as-is and pulls `models.<name>.{api_type,base_url,api_key,temperature,
top_p}` straight out of it. So the place that makes "api_base injectable
from env" possible isn't inside AFlow -- it's this renderer: we read the
env and rewrite config2.yaml before every run.

The optimizer LLM and the executor LLM both point at the same local model
(qwen3-14b), so this makes just one model key -- run.py's
--opt_model_name/--exec_model_name can both point at it (both call
AsyncOpenAI(base_url=...) through the same T0 proxy :8020/v1, to the same
SGLang :8010).

env:
  AFLOW_MODEL_NAME   the model key name, and the literal model= value (default qwen3-14b)
  AFLOW_API_BASE     OpenAI-compatible base_url (default http://127.0.0.1:8020/v1 -- the T0 proxy)
  AFLOW_API_KEY      (default EMPTY -- the local server does not check it)
  AFLOW_TEMPERATURE  (default 0 -- greedy; async_llm.py's own default is 1, so this must be set
                      explicitly)
  AFLOW_TOP_P        (default 1)

Dependencies: standard library only (writes the YAML by hand -- safe since
every value is a scalar).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/
from common.paths import THIRD_PARTY  # noqa: E402

DEFAULT_OUT = THIRD_PARTY / "AFlow" / "config" / "config2.yaml"


def yaml_scalar(value: str) -> str:
    """Safely quotes a YAML scalar (guards against colons/special characters)."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def render(model_name: str, api_base: str, api_key: str, temperature: str, top_p: str) -> str:
    return (
        "models:\n"
        f"  {yaml_scalar(model_name)}:\n"
        '    api_type: "openai"\n'
        f"    base_url: {yaml_scalar(api_base)}\n"
        f"    api_key: {yaml_scalar(api_key)}\n"
        f"    temperature: {temperature}\n"
        f"    top_p: {top_p}\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model-name", default=os.environ.get("AFLOW_MODEL_NAME", "qwen3-14b"))
    parser.add_argument("--api-base", default=os.environ.get("AFLOW_API_BASE", "http://127.0.0.1:8020/v1"))
    parser.add_argument("--api-key", default=os.environ.get("AFLOW_API_KEY", "EMPTY"))
    parser.add_argument("--temperature", default=os.environ.get("AFLOW_TEMPERATURE", "0"))
    parser.add_argument("--top-p", default=os.environ.get("AFLOW_TOP_P", "1"))
    args = parser.parse_args()

    content = render(args.model_name, args.api_base, args.api_key, args.temperature, args.top_p)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8")
    print(f"[render_aflow_config] wrote {args.out}")
    print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
