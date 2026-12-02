# Third-party harnesses

Upstream agent frameworks and serving code are not vendored. `fetch.sh` clones each one
at the commit pinned in `pins.tsv`, then applies the matching patch from
`src/integration/patches/`.

```bash
bash third_party/fetch.sh
```

The script can be run repeatedly. A clone already at its pinned commit is left alone.

The offline regeneration needs only `tau-bench`, for its recorded trajectories. Live
runs need the framework under test.

| Name | Used for |
|---|---|
| AgentBench | ReAct and the unified harness |
| AgentBench-THUDM | DBBench data |
| AFlow | Workflow optimization |
| LanguageAgentTreeSearch | LATS |
| LLMCompiler | LLMCompiler |
| ReAct | Standalone ReAct |
| tau-bench | Database agent and recorded trajectories |
| sglang, KVFlow | Serving stack and the prefix-aware scheduling baseline |

vLLM, LMCache and the SGLang package are pip dependencies pinned in `envs/serving.txt`.
