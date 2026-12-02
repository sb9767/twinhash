# Object placement table (OPT)

The OPT records where each object's bytes live. It is indexed by the output
fingerprint, so an identity survives demotion to a lower tier.

## Parameters in the paper

| Parameter | Value |
|---|---|
| Organization | 2,048 entries, 8-way, 256 sets |
| Set index | Low 8 bits of the fingerprint |
| Entry | 261 bits: fingerprint 128, state 2, tier 3, address 64, size 40, reference count 16, version 8 |
| Storage | 67.5 KB SRAM |
| Replacement | Tree-PLRU among entries with zero references |
| Technology | 28 nm, 0.8 V, 444 MHz, 0.34 mm² |
| Lookup and update | One cycle, at most 2.25 ns |
| Power | 3.83-56.4 mW |

## States

The paper describes three residency states. The table encodes `invalid`, `filling`
and `resident`. An identity-only object is an OIT entry whose fingerprint has no
resident OPT entry.

| State | Reads |
|---|---|
| Resident | Served by a memory fetch from the recorded tier |
| Filling | Blocked until the copy completes |
| Identity-only | Fall back to re-execution |

## Operations

`LOOKUP`, `FILL_START`, `FILL_COMMIT`, `INSERT`, `PROMOTE`, `DEMOTE`, `EVICT`,
`REF_INC`, `REF_DEC`, `VER_BUMP`. Each returns a 376-bit packed response one cycle
after the command.

## Code

| Path | Contents |
|---|---|
| `src/opt/model/opt_model.py` | Request semantics and stimulus writer for the power flow |
| `src/opt/model/x7_opt_golden_model.py` | Independent golden model for the RTL equivalence check |
| `src/opt/power/` | Power flow, energy model, and its results |
| `src/opt/rtl/`, `src/opt/tb/`, `src/opt/synth/` | RTL with a behavioral way memory, testbenches, and synthesis settings and results |
| `experiments/04_placement/rtl_check/` | RTL against golden model over 373,510 operations |
| `experiments/07_opt_hw/` | Lookup comparison and power on recorded traces |

## Checks

```bash
# RTL against the golden model (needs verilator; iverilog for the optional slice)
PYTHON=.venv/bin/python bash experiments/04_placement/rtl_check/x7_run_all.sh

# Power on recorded agent traces, from the energy model
PYTHON=.venv/bin/python bash experiments/07_opt_hw/run_offline.sh
```

Re-deriving the energy model itself requires a standard-cell library, a gate-level
simulator and a power analysis tool, which are not distributed. See
`src/opt/power/Makefile` for the inputs it expects.
