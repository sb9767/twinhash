# Environments

Pinned Python dependencies for each role.

| File | Python | Purpose |
|---|---|---|
| `core.txt` | 3.11 | Runtime, tests, and all offline regeneration |
| `serving.txt`, `serving_conda_explicit.txt` | 3.11 | vLLM, LMCache and SGLang for live runs |
| `agentbench.txt` | 3.13 | AgentBench harness for live runs and its tests |
| `aflow.txt` | 3.13 | AFlow harness for live runs |
| `lats.txt`, `llmcompiler.txt` | 3.11 | Framework-specific dependencies |

`core.txt` installs a CUDA build of PyTorch. Offline regeneration uses the CPU only. The
native OIT extension needs a GPU and `nvcc`, so its tests are skipped without CUDA.

Leave `PYTHONNOUSERSITE` unset when using `agentbench.txt`. Its header explains why.
