# Known differences

This page lists where the code, the recorded data, and the paper do not line up exactly.

## The runtime is newer than the recorded runs

The end-to-end runs were recorded with an earlier runtime. `src/oit/` implements the
validity rules as the paper describes them: per-resource epochs, tool versions, task
scope, sampled audits, and response session scope. A new live run may therefore differ
from a recorded run, on top of normal run-to-run variation.

Two offline checks compare the old and new rules on recorded runs.

| Check | Data in `results/processed/runtime_checks/` | Result |
|---|---|---|
| HotpotQA tool decisions | `replay_equivalence.csv` | 1,691 of 1,695 decisions agree. The other 4 are hits only the old rule served |
| τ-bench memoization keys | `tau_memo_epoch_check.csv` | Stale hits go from 2 to 0 |

`experiments/02_reuse_e2e/runtime_checks/run_live_llmcompiler.sh` repeats one cell live.

The recorded runs also predate response session scope, which the current proxy enforces
through `X-TwinHash-Session`. In six AFlow HumanEval arms, the proxy process carried
responses over from an earlier arm, at most 35.2% of an arm's hits.
`sec6e_guard_ablation/guard_ablation.csv` lists them.

## Results with no offline regeneration

| Data | Reason |
|---|---|
| `fig02_hard_dag/` | Live runs with a served model |
| `fig10_reuse_rate/fig10*.csv`, `fig12_reduction/fig12*.csv` | Per-panel values reconciled by hand. See below |
| `fig10_reuse_rate/inputs/`, `fig12_reduction/inputs/` | Inputs to the panel files |
| `sec6_scope/tool_layer_time_saving.csv`, `total_time_saving.csv`, `total_energy_saving.csv` | Frozen inputs to `amdahl_single_traj.csv`, taken before the τ baseline rerun described below |
| `sec4_opt_lookup/python_probe_breakdown.csv` | Timing measurement on the original host |
| `sec4_opt_rtl_check/` | Produced by `make rtl`, not `make regen` |
| `runtime_checks/replay_equivalence.csv` | Needs the original runtime's native build and a GPU |
| `runtime_checks/tau_memo_epoch_check.csv` | Needs `tau_bench` and `litellm` from the serving environment. Run it by hand, no GPU needed |

The CPU, GPU, and power measurements behind `sec4_opt_lookup/key_numbers_summary.csv` are
recorded in `results/raw/rev1/g4_hw_opt/`. Their probes are in
`experiments/07_opt_hw/sec4_opt_lookup/run/` and `native/`.

## Values that change between regenerations

- `sec6e_validity/audit_impact/audit_impact.csv` and
  `sec6e_validity/web_wikipedia/partA_policies.csv`: a few rows are Monte Carlo estimates
  whose draws follow Python's randomized string hash, so they move slightly on every run.
  Closed-form rows do not change. `compare_csv.py` reports these two files as `VARIES` when
  every cell stays within 15%.
- Wall-clock columns such as `runtime_ms` and `wall_s` change on every run.
  `compare_csv.py` skips them.

## τ-bench paired runs

The τ-bench total-saving cells are drawn as 0, because the live pairs diverge in trajectory
length. The `note` column keeps the measured values, and the drawn value does not depend on
them.

The first baseline repetition of each domain ran a second time in a later capture. Its
`results.csv` under `results/raw/tau_e2e_pairs/` holds two rows, and its `energy.csv` holds
only the later run. The tables read the last row, so the notes changed from 15.9/16.1% to
4.1/2.3% on airline and from 13.1/13.3% to 17.8/18.7% on retail. `sec6_scope/` still carries
the earlier text.

## Fig. 6

The τ-bench lookup bars replay each tool's reads with write events left out, so a write
never invalidates a read. `fig06_tool_determinism/tool_determinism_writes_removed.csv` holds
these values. `tool_determinism_spectrum.csv` keeps writes in the stream, which is how the
rest of the evaluation replays τ-bench.

| Replay of the τ-bench lookup tools | Verified reuse | Mismatched hits |
|---|---|---|
| Writes removed, as drawn | 88.2% (87.95% with `docstore_search`) | 24 of 10,608 reads |
| Writes kept | 80.7% | 0 |

## Fig. 10 and Fig. 12 panels

The per-panel files give each cell a `status`.

| Status | Meaning |
|---|---|
| `matches_table` | Equals the table in the same directory, which `make regen` recomputes |
| `not_drawn` | Zero or not shown in the figure |
| `corrected` | Recomputed under the revised validity rules. `note` gives the reason |
| `remeasured` | Measured again with the corrected key |
| `differs_from_table` | Taken from a different subset of runs than the table. `source` names it when known |
| `no_table_source` | No matching computation was found in the recorded runs |

Cells that could not be traced to a computation on the recorded runs:

| Figure | Cell | Value |
|---|---|---|
| Fig. 10(a) | LATS MATH, saved bytes | 41 |
| Fig. 10(b) | AB-MCTS K=2: HotpotQA, MATH, HumanEval | 68, 58, 56 |
| Fig. 10(b) | AB-MCTS K=1: HotpotQA, MATH, HumanEval | 33, 20, 19 |
| Fig. 12(a) | AB-MCTS HotpotQA | 61 |
| Fig. 12(a) | AFlow MATH | 7.6 |
| Fig. 12(b) | AFlow MATH | 8.5 |

The text value "quality loss from 0.25 to 0.04" at K=2 on AB-MCTS MATH has the same status:
the recorded K=2 runs give 0.85 to 0.767, a loss of 0.083. The upper end of "83-88%" for
per-resource epochs on τ-bench has no matching table: `tau_db/x1_s0_paper_check.csv` gives
82.9% on airline and 84.7% on retail.

These values come from runs whose repetitions differ from the recorded set. The campaigns
vary between repetitions, because agent trajectories and live web results are not
deterministic.

Fig. 5 counts the first two completed repetitions of the AB-MCTS and AFlow cells. Those
campaigns collected more repetitions later, and `m2.py` ignores them on purpose.

## Fig. 11

`results/processed/fig11_ttft_speedup/fig11_points.csv` gives the source of every point.

| Points | Source |
|---|---|
| 0.5B, 8B, 14B | Recorded in `results/raw/` |
| 1.7B, 4B, 27B, 32B, 30B-A3B, 35B-A3B | Measured on a separate machine, raw records not included |
| 70B, 405B | Modeled as 5.61 × (N/32)^0.34, anchored on the 32B point (`fit_e5.py`) |

`e5.py` is an older, separate scaling model. It gives 11.66× at 70B and 42.82× at 405B,
and the figure does not use it. Both of its output tables stay in the same directory.

## Numbers read directly from recorded runs

These paper values have no table in `results/processed/`.

| Value | File under `results/raw/` |
|---|---|
| Placement energy saving, 3.3% to 59.2% | `figs_paper/data/e7_cag_pressure_saving.csv` |
| KV fetch speedup, 1.8-6.0×, and disk 0.86-1.3× | `b2_tier_latency/` |
| 869 µJ and 95 µJ per database read | `figs_paper/data/e3_cost_per_event.csv` |
| 1,836 J for a web tool call: 6.12 s at an assumed 300 W | `figs_paper/data/e3_cost_per_event.csv` |

## Implementation choices

- The paper uses BLAKE2b for keys and fingerprints. The evaluated response proxy keys on
  SHA-256 instead. A hit still requires the full digest to match.
- The serving cap K is a count within a time window: 25 hits per minute by default, and
  K=2 with a one-hour window in the capped runs.
- KV-prefix reuse in the recorded runs is the reuse already in SGLang and LMCache. The
  fingerprint check on promotion is a design rule that those runs did not exercise.

## OPT hardware

`src/opt/rtl/` is the synthesized RTL with one change: each way's SRAM macro is replaced by
a behavioral model with the same ports and timing. The RTL check and both testbenches run
on that model.

Area, timing, and gate-level power come from synthesis against a foundry library, which is
under NDA. `src/opt/synth/README.md` lists the settings and results (0.34 mm², 2.25 ns,
56.4 mW), and `src/opt/power/results/` holds the energy model (3.83 mW idle). The synthesis
reports themselves are not distributed.
