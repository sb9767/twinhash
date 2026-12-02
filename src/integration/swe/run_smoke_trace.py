#!/usr/bin/env python3
"""SWE-bench tool-track instrumentation smoke test -- mock LLM, no GPU, no docker.

Exercises the REAL mini-swe-agent DefaultAgent.run() loop (query + execute_actions)
through InstrumentedAgent, using only mini-swe-agent's own building blocks:

  - minisweagent.models.test_models.DeterministicToolcallModel: a scripted, fixed
    sequence of tool-call responses (no network, no GPU) -- mini-swe-agent's own
    test-double, built for exactly this purpose.
  - minisweagent.environments.local.LocalEnvironment: runs the scripted bash commands
    directly in a scratch tempdir, no docker image pull needed.

This is intentionally NOT a real SWE-bench instance run (no dataset, no docker, no
GPU) -- it validates the *instrumentation plumbing* (does InstrumentedAgent emit a
correctly-shaped agentbench_object_trace_v1 trace for a real query()/execute_actions()
loop). The real-instance path (SWE-bench Lite + docker + SGLang) is a separate
campaign launcher, prepared but not executed here.

Usage: <venv>/bin/python run_smoke_trace.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# src/integration/swe/run_smoke_trace.py -> parents[3] is the repo root.
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))

# Must be set before the first `import minisweagent` (module-level code creates this
# dir) -- keeps all artifacts under this directory and TEMP, instead of spilling a
# ~/.config/mini-swe-agent/ dotfile dir.
os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", str(HERE / ".mswea_config"))
os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

from instrumented_agent import InstrumentedAgent  # noqa: E402
from minisweagent.environments.local import LocalEnvironment  # noqa: E402
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output  # noqa: E402

OUT_DIR = ROOT / "temp" / "swe_smoke"
TRACE_PATH = OUT_DIR / "trace.events.jsonl"
INSTANCE_ID = "smoke__fake-instance-1"
AGENT_KEY = f"minisweagent_{INSTANCE_ID}"


def _tool_call(call_id: str, command: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "bash", "arguments": json.dumps({"command": command})},
    }


def build_outputs() -> list[dict]:
    """4-turn scripted trajectory: explore, write a fake patch, re-read it (deliberate
    output_digest duplicate -- illustrates what M2's dup-rate metric would see), submit.
    """
    turns = [
        ("THOUGHT: look around the repo first.", "ls -la"),
        ("THOUGHT: write a fake fix.", "printf 'fixed_line_1\\nfixed_line_2\\n' > patch.txt && cat patch.txt"),
        ("THOUGHT: double check the patch before submitting (repeat read).", "cat patch.txt"),
        (None, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"),
    ]
    outputs = []
    for i, (thought, command) in enumerate(turns, start=1):
        call_id = f"call_{i}"
        outputs.append(
            make_toolcall_output(thought, [_tool_call(call_id, command)], [{"command": command, "tool_call_id": call_id}])
        )
    return outputs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if TRACE_PATH.exists():
        TRACE_PATH.unlink()  # fresh trace each smoke run

    with tempfile.TemporaryDirectory(prefix="swe_track_smoke_") as scratch:
        model = DeterministicToolcallModel(outputs=build_outputs())
        env = LocalEnvironment(cwd=scratch, timeout=30)
        agent = InstrumentedAgent(
            model,
            env,
            system_template="You are a helpful assistant that can interact with a computer shell to solve programming tasks.",
            instance_template="<pr_description>{{task}}</pr_description>",
            step_limit=10,
            cost_limit=0,  # 0 disables the cost-based stop check (see AgentConfig /
            # DefaultAgent.query(): `0 < cost_limit <= cost`) -- default 3.0 would
            # trip LimitsExceeded on the 4th call since DeterministicToolcallModel's
            # default cost_per_call=1.0 reaches exactly 3.0 after 3 calls.
            trace_path=TRACE_PATH,
            trace_agent_key=AGENT_KEY,
        )
        info = agent.run("[SMOKE TEST] fake PR description, not a real SWE-bench instance.")

    print(f"agent run finished: exit_status={info.get('exit_status')!r} submission_len={len(info.get('submission') or '')}")

    # --- verification: shape of our own output ---
    lines = [json.loads(row) for row in TRACE_PATH.read_text(encoding="utf-8").splitlines() if row.strip()]
    kinds: dict[str, int] = {}
    for row in lines:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    print(f"wrote {len(lines)} events to {TRACE_PATH}: kind counts = {kinds}")
    assert kinds.get("tool", 0) == 4, f"expected 4 tool events (3 read/write + 1 finish), got {kinds}"
    assert kinds.get("llm", 0) == 4, f"expected 4 llm events, got {kinds}"
    finish_events = [r for r in lines if r["kind"] == "tool" and r["is_finish_or_reset"]]
    assert len(finish_events) == 1, f"expected exactly 1 is_finish_or_reset tool event, got {len(finish_events)}"
    for row in lines:
        assert row["schema_version"] == "agentbench_object_trace_v1"
        assert row["agent_key"] == AGENT_KEY
        if row["kind"] == "tool":
            # A real loader doing row["input_digest"] with no fallback would hard
            # KeyError on a missing key, so this must always be present.
            assert row.get("input_digest"), "input_digest missing/empty"

    summary = {
        "trace_path": str(TRACE_PATH),
        "n_events": len(lines),
        "kind_counts": kinds,
        "exit_status": info.get("exit_status"),
    }
    (OUT_DIR / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("OK -- trace schema validated")


if __name__ == "__main__":
    main()
