# Artifact guide

The results can be checked at three levels. Each level needs more hardware than the
one before it.

| Level | What it checks | Needs |
|---|---|---|
| 1. Offline regeneration | Paper values follow from the recorded runs | CPU, raw records |
| 2. RTL check | The table matches its reference model | CPU, Verilator, Icarus Verilog |
| 3. Live runs | New runs behave like the recorded ones | GPU, models, network, API keys |

## Level 1: offline regeneration

Requirements: Linux, Python 3.11, about 8 GB of disk for the environment, and 2 GB for
the raw records.

```bash
make setup
make harnesses
make test
# Unpack the raw records into results/raw/ (see results/README.md)
make regen
make compare
```

`make setup` uses `python3`. Set `BASE_PYTHON` if that is not Python 3.11.

`make test` needs a CUDA machine for the native extension tests. Without one, those
tests are skipped and the rest still run.

`make regen` writes to `temp/regen/all` and prints one line per group. It takes about
17 minutes on one CPU, most of it in `05_validity_drift`. `make compare` reports every
result file as identical, varying, different, or not regenerated. After `make regen` and
`make rtl`, the last line should read:

```
88 identical, 1 vary, 0 differ, 22 not regenerated
```

The varying file holds Monte Carlo estimates. The files that are not regenerated, and the
reason for each, are listed in [known_differences.md](known_differences.md).

## Level 2: RTL check

Requirements: Verilator 5 and Icarus Verilog 12 or newer. If they are not on `PATH`, set
`VERILATOR`, `IVERILOG`, and `VVP`. No foundry files are needed.

```bash
make rtl
make compare
```

`make rtl` checks `src/opt/rtl/`, the synthesized RTL with a behavioral model in place of
each way's SRAM macro, in three ways:

- 373,510 requests (a random stress stream and six streams derived from agent traces) go
  through the RTL, and every response is compared with the Python reference model. The
  tables go to `temp/regen/all/sec4_opt_rtl_check/`, which `make compare` checks.
- The directed test in `src/opt/tb/` checks 19 responses, including same-set
  back-to-back requests.
- The random test in `src/opt/tb/` sends 200,000 requests and checks each response
  against a SystemVerilog reference model. Set `RAND_ARGS="+SEED=2"` for another seed.

Area, timing, and gate-level power require a foundry library that cannot be distributed.
`src/opt/synth/` lists the synthesis settings and results, `src/opt/power/results/` holds
the resulting energy model, and `experiments/07_opt_hw/sec4_opt_power/` applies it to
recorded traces.

## Level 3: live runs

The paper's runs used an NVIDIA H200 GPU. Reuse rates and savings depend on the model,
the host, and live web services, so expect the same trends rather than the same values.

1. Create the SGLang server environment from `envs/sglang_server.txt` as a conda
   environment named `kvflow_sglang`, or set `SERVER_ENV` to the name you used.
2. Create the serving environment from `envs/serving_conda_explicit.txt` or
   `envs/serving.txt`, and set `TWINHASH_SERVING_PYTHON` to its interpreter. It runs the
   response proxy, the τ-bench probe, and vLLM with LMCache for the KV-fetch points.
3. Create the harness environments from `envs/agentbench.txt`, `envs/aflow.txt`,
   `envs/lats.txt`, and `envs/llmcompiler.txt`. Put the AgentBench one at
   `third_party/AgentBench/.venv`, or set `AGENTBENCH_PYTHON` to its interpreter.
4. Run `make harnesses`.
5. Use a launcher. Each one starts Qwen3-14B on SGLang with the settings from §V of the
   paper: radix prefix caching, a static memory fraction of 0.75, and a page size of 1.
   `run_abmcts_cells.sh` and `run_aflow_cells.sh` instead expect a server on port 8010:
   start it with `MODEL=Qwen/Qwen3-14B SERVED_MODEL=qwen3-14b MEM_FRACTION=0.75 bash
   third_party/AgentBench/scripts/start_official_backend.sh B2_SGLang`.

| Launcher | Runs |
|---|---|
| `experiments/02_reuse_e2e/run/run_e9_t0_matrix.sh`, `run_e9_t0_matrix_joint.sh`, `run_e9_math_budget_campaign.sh` | ReAct, Reflexion, LATS and LLMCompiler matrix |
| `experiments/02_reuse_e2e/run/run_e9_t0_matrix_streaming.sh` | The same matrix with streaming responses |
| `experiments/02_reuse_e2e/run/run_abmcts_cells.sh`, `run_abmcts_cap2.sh` | AB-MCTS paired and capped runs |
| `experiments/02_reuse_e2e/run/run_aflow_cells.sh`, `run_aflow_cap_campaign.sh` | AFlow paired and capped runs |
| `experiments/02_reuse_e2e/run/run_tau_e2e_pairs.sh` | τ-bench paired runs |
| `experiments/02_reuse_e2e/run/run_swe_main_chain.sh` | mini-SWE 15-instance set |
| `experiments/02_reuse_e2e/run/run_unified_matrix_campaign.sh` | Characterization matrix and energy pairs |
| `experiments/02_reuse_e2e/runtime_checks/run_live_llmcompiler.sh` | LLMCompiler paired runs under the current runtime |
| `experiments/03_kv_fetch/run/` | KV-fetch anchors on vLLM and LMCache |
| `experiments/01_characterization/fig02_hard_dag/run/` | Fig. 2 quality sweeps |
| `src/integration/swe/` | mini-SWE in containers |

MATH cells call the WolframAlpha Full Results API (`api.wolframalpha.com/v2/query`). The
repository does not ship a key. Get your own AppID at https://developer.wolframalpha.com
and export it as `WOLFRAM_ALPHA_APPID`. A free non-commercial AppID has a monthly call
limit, so the MATH launchers stop at a call budget (`WOLFRAM_BUDGET_CAP`).

After the move to this layout, `run_e9_t0_matrix.sh`, `run_abmcts_cells.sh`,
`run_live_llmcompiler.sh` and `run_tau_e2e_pairs.sh` were run end to end on a short slice
(HotpotQA, and one τ-bench retail task). The other launchers were checked for syntax only. Each one writes under `results/raw/`. Run one at a time, because they
share the same ports. WebShop cells are not part of the paper and are skipped
when no WebShop checkout is present.

The response proxy is configured through environment variables. `T0_CACHE=on` enables
reuse. `T0_LIVELOCK_HIT_MAX` and `T0_LIVELOCK_WINDOW_S` set the serving cap, as described
in the [design guide](../design/oit_and_guards.md).
