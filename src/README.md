# Source tree

| Package | Contents |
|---|---|
| `oit/` | `runtime.py` (OIT and tool reuse), `state_epoch.py`, `tool_registry.py` (validity policy per tool), `response_proxy.py` (LLM response reuse), `native_src/` (C++/CUDA directory) |
| `opt/` | `model/` (reference models), `power/` (power flow and energy model), `rtl/`, `tb/`, `synth/` (hardware design) |
| `integration/` | `agentbench_probe.py`, `abmcts_probe.py`, `tau_probe.py`, `swe/`, `aflow/`, and `patches/` for the upstream harnesses |

Tests are in `oit/tests/` and `integration/tests/`. `make test` runs them.

`integration/` imports upstream code from `third_party/`, so run `make harnesses` first.
The design guide explains each concept: [docs/design/](../docs/design/README.md).
