# TwinHash

Source code and data for:

> **TwinHash: Two-Sided Object Identity Management for Time- and Energy-Efficient Agentic Workflows.**
> Sangbu Yun, Jung Gyu Min, Jin Hyun, Jeonghwan Ahn, and Youngjoo Lee.
> IEEE International Symposium on High-Performance Computer Architecture (HPCA), 2027.
> [Paper (PDF)](docs/twinhash_hpca2027.pdf) · [arXiv:2611.09254](https://arxiv.org/abs/2611.09254) · [Artifact archive (Zenodo)](https://doi.org/10.5281/zenodo.24808839)

Agent frameworks repeat work: the same tool calls, the same model responses, and the
same KV prefixes. TwinHash identifies these objects by two hashes, one over the request
and one over the output. A software table (OIT) records what exists. A hardware table
(OPT) records where its bytes live, so an object stays reusable after it leaves the fast
tier. Reuse guards decide when serving a stored object is safe.

## Repository layout

```
src/oit/            OIT runtime, state epochs, tool policies, response proxy
src/opt/            OPT reference models, RTL, testbenches, power flow
src/integration/    Probes and patches that attach TwinHash to agent frameworks
experiments/        One script per paper item, grouped by topic
results/processed/  The values the paper was drawn from
results/raw/        Per-run records, archived on Zenodo (see results/README.md)
figs/               Figures as published
docs/               The paper as published (twinhash_hpca2027.pdf)
docs/design/        How the paper's concepts map to the code
docs/artifact/      Guide for reproducing the results
envs/               Pinned Python environments
third_party/        Script that fetches upstream harnesses at pinned commits
temp/               Scratch space
```

## Quick start

No GPU or model is needed for these steps.

```bash
make setup       # create .venv from envs/core.txt
make harnesses   # fetch upstream harnesses and apply patches
make test        # run the test suite

# Unpack the raw records into results/raw/ (see results/README.md), then:
make regen       # recompute results into temp/regen/all
make compare     # compare them with results/processed

make rtl         # OPT RTL checks, about 20 s; needs Verilator and Icarus Verilog
```

See the [artifact guide](docs/artifact/README.md) for expected results and for live runs.

## From the paper to the code

Scripts are under `experiments/`, and data is under `results/processed/`.

| Paper item | Script | Data | Regeneration |
|---|---|---|---|
| Fig. 2 | `01_characterization/fig02_hard_dag/run/` | `fig02_hard_dag/` | Live |
| Fig. 3 | `01_characterization/fig03_latency_breakdown/` | `fig03_latency_breakdown/` | Offline |
| Fig. 4 | `01_characterization/fig04_call_counts/` | `fig04_call_counts/` | Offline |
| Fig. 5 | `01_characterization/fig05_duplicates/` | `fig05_duplicates/` | Offline |
| Fig. 6 | `01_characterization/fig06_tool_determinism/` | `fig06_tool_determinism/` | Offline |
| Fig. 7 | `01_characterization/fig07_memory_pressure/` | `fig07_memory_pressure/` | Offline |
| Table I | `01_characterization/table1_benchmarks/` | `table1_benchmarks/` | Offline |
| Fig. 9 | `06_oit_scaling/fig09_oit_entries/` | `fig09_oit_entries/` | Offline |
| Fig. 10 | `02_reuse_e2e/fig10_reuse_rate/` | `fig10_reuse_rate/` | Tables offline, panels recorded |
| Fig. 11 | `03_kv_fetch/` | `fig11_ttft_speedup/` | Offline, some points recorded elsewhere |
| Fig. 12 | `02_reuse_e2e/fig12_reduction/` | `fig12_reduction/` | Tables offline, panels recorded |
| Fig. 13 | `02_reuse_e2e/fig13_answer_quality/` | `fig13_answer_quality/` | Offline |
| Fig. 14 | `04_placement/fig14_placement_gain/` | `fig14_placement_gain/` | Offline |
| Fig. 15 | `05_validity_drift/fig15_drift/` | `fig15_drift/` | Offline |
| §IV-C, §IV-E: lookup comparison | `07_opt_hw/sec4_opt_lookup/` | `sec4_opt_lookup/` | Offline from recorded measurements |
| §IV-E: OPT power on traces | `07_opt_hw/sec4_opt_power/` | `sec4_opt_power/` | Offline |
| §IV-E: RTL against reference model | `04_placement/rtl_check/` | `sec4_opt_rtl_check/` | `make rtl`. Needs Verilator and Icarus Verilog |
| §VI: scope and overhead | `02_reuse_e2e/scope/` | `sec6_scope/` | Offline |
| §VI-E: guard ablation | `05_validity_drift/sec6e_guard_ablation/` | `sec6e_guard_ablation/` | Offline |
| §VI-E: validity studies | `05_validity_drift/sec6e_validity/` | `sec6e_validity/` | Offline |
| §VII: multi-node estimate | `06_oit_scaling/sec7_multinode/` | `sec7_multinode/` | Offline |

Figures 1 and 8 are diagrams, and Table II compares related work. None has data.

## Documentation

- [Design guide](docs/design/README.md)
- [Artifact guide](docs/artifact/README.md)
- [Known differences](docs/artifact/known_differences.md)
- [Experiments](experiments/README.md)
- [Source tree](src/README.md)
- [Results](results/README.md)

## License

MIT, see [LICENSE](LICENSE). The harnesses that `make harnesses` fetches into
`third_party/` keep their own licenses. The patches in `src/integration/patches/` apply to
them. The MIT license does not cover the paper in `docs/twinhash_hpca2027.pdf`.

## Citation

```bibtex
@inproceedings{yun2027twinhash,
  author    = {Sangbu Yun and Jung Gyu Min and Jin Hyun and Jeonghwan Ahn and Youngjoo Lee},
  title     = {{TwinHash}: Two-Sided Object Identity Management for Time- and Energy-Efficient Agentic Workflows},
  booktitle = {IEEE International Symposium on High-Performance Computer Architecture (HPCA)},
  year      = {2027}
}
```

The arXiv version:

```bibtex
@misc{yun2026twinhash,
  author        = {Sangbu Yun and Jung Gyu Min and Jin Hyun and Jeonghwan Ahn and Youngjoo Lee},
  title         = {{TwinHash}: Two-Sided Object Identity Management for Time- and Energy-Efficient Agentic Workflows},
  year          = {2026},
  eprint        = {2611.09254},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/2611.09254}
}
```
