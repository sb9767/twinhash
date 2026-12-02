"""Unit tests for object_trace.py (agentbench_object_trace_v1 writer, SWE-bench track).

Run: <venv-or-any-python3-with-pytest>/bin/python -m pytest src/integration/tests/test_object_trace.py -q
"""
import json

from integration.swe.object_trace import SCHEMA_VERSION, ObjectTraceWriter, digest_summary


def test_digest_summary_stable_and_shaped():
    a = digest_summary("hello world", "input")
    b = digest_summary("hello world", "input")
    assert a == b  # deterministic
    assert set(a) == {"input_digest", "input_bytes", "input_chars", "input_token_est", "input_preview"}
    assert len(a["input_digest"]) == 32  # blake2b digest_size=16 -> 32 hex chars
    assert digest_summary("x", "input")["input_digest"] != digest_summary("y", "input")["input_digest"]


def test_writer_emits_required_loader_fields(tmp_path):
    trace_path = tmp_path / "trace.events.jsonl"
    w = ObjectTraceWriter(trace_path, "minisweagent_demo-1", backend="minisweagent")
    w.log_tool(command="ls", output_text="a.py\n", elapsed_s=0.01, returncode=0, exception_info="", is_finish=False)
    w.log_tool(command="echo done", output_text="done\n", elapsed_s=0.01, returncode=0, exception_info="", is_finish=True)
    w.log_llm(
        prompt_messages=[{"role": "user", "content": "hi"}],
        response_message={"role": "assistant", "content": "ok"},
        elapsed_s=0.02,
        usage={"prompt_tokens": 5, "completion_tokens": 2},
    )

    rows = [json.loads(row) for row in trace_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    tool_rows = [r for r in rows if r["kind"] == "tool"]
    llm_rows = [r for r in rows if r["kind"] == "llm"]
    assert len(tool_rows) == 2 and len(llm_rows) == 1
    for r in rows:
        assert r["schema_version"] == SCHEMA_VERSION
        assert r["agent_key"] == "minisweagent_demo-1"
        assert r["policy"] == "minisweagent" and r["task"] == "demo-1"
    # fields the figure-analysis loaders (experiments/-side) require
    for r in tool_rows:
        for field in ("kind", "is_finish_or_reset", "name", "input_digest", "output_digest", "output_bytes", "elapsed_s"):
            assert field in r
    assert tool_rows[0]["is_finish_or_reset"] is False
    assert tool_rows[1]["is_finish_or_reset"] is True
    assert llm_rows[0]["usage_prompt_tokens"] == 5
    assert llm_rows[0]["usage_completion_tokens"] == 2
    # event_id is sequential, and end_offset_s (wall-clock time since writer creation)
    # is non-decreasing across events -- both hold regardless of the (here: synthetic,
    # disconnected-from-real-timing) elapsed_s values passed above.
    assert [r["event_id"] for r in rows] == [1, 2, 3]
    assert rows[0]["end_offset_s"] <= rows[1]["end_offset_s"] <= rows[2]["end_offset_s"]
    for r in rows:
        assert r["start_offset_s"] <= r["end_offset_s"]
