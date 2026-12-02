# Experiments

Each group has a `run_offline.sh` that recomputes its results from recorded data.
It starts no server, loads no model, and uses no GPU. `run_all.sh` runs every group.

| Group | Paper items |
|---|---|
| `01_characterization/` | Figs. 2-7, Table I |
| `02_reuse_e2e/` | Figs. 10, 12, 13, reuse scope and overhead, runtime checks |
| `03_kv_fetch/` | Fig. 11 |
| `04_placement/` | Fig. 14, RTL against reference model |
| `05_validity_drift/` | Fig. 15, guard ablation, validity studies |
| `06_oit_scaling/` | Fig. 9, multi-node estimate |
| `07_opt_hw/` | Lookup comparison, OPT power on traces |
| `common/` | Shared paths, data loaders, the placement model, and the CSV comparison tool |

## Conventions

- All paths come from `common/paths.py`, relative to the repository root. Scripts work
  from any directory.
- `TWINHASH_PROCESSED`, `TWINHASH_RAW`, and `TWINHASH_THIRD_PARTY` redirect those directories.
- `run/` directories hold live launchers. They need a GPU, a model, and network access.
  `run_offline.sh` never calls them.

## Running one group

```bash
PYTHON=.venv/bin/python bash experiments/run_all.sh 03_kv_fetch
.venv/bin/python experiments/common/compare_csv.py results/processed temp/regen/all
```
