# Synthesis

The area, timing, and power of the OPT in §IV-E come from Synopsys Design Compiler in
topographical mode with a 28 nm foundry library. The library, the SRAM macro, and the
scripts that name them are under NDA, so this directory holds the settings and the
results only.

## Settings

| Setting | Value |
|---|---|
| Design | `../rtl/opt_placement_table.sv` |
| Memories | 8 two-port SRAM macros, one per way, in place of `opt_placement_table_rf2_way` |
| Corner | TT, 0.8 V, 25 °C |
| Constraints | [`constraints.sdc`](constraints.sdc): 2.25 ns clock (444 MHz), ideal clock, 0.1 ns input and output delay |
| Compile | `compile_ultra -spg -no_autoungroup`, then `compile_ultra -incremental -only_design_rule -spg` |
| Switching activity | Default activity, no SAIF |

## Results

| Result | Value |
|---|---|
| Worst negative slack at 2.25 ns | 0.00 ns |
| Response latency | 1 cycle, 2.25 ns |
| Total cell area, including the 8 SRAM macros | 0.3365 mm² (0.34 mm² in the paper) |
| Power with default activity | 56.4 mW |
| Idle power with simulated activity | 3.83 mW, see `../power/results/summary.md` |

The default activity assumes that every SRAM is written on every cycle, so 56.4 mW is an
upper bound. `../power/` simulates the mapped netlist to get per-request energies.

To synthesize with another library, replace `opt_placement_table_rf2_way` with a memory of
256 rows of at least 261 bits that has one synchronous read port and one write port.
