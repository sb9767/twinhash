# OPT

Reference models, power flow, and hardware design of the object placement table. The
[design guide](../../docs/design/opt.md) describes the table itself.

| Directory | Contents |
|---|---|
| `model/` | Python models of the request semantics |
| `power/` | Power flow, energy model, and results |
| `rtl/` | RTL of the synthesized design (444 MHz) with a behavioral way memory |
| `tb/` | Directed test and reference-model random test |
| `synth/` | Synthesis settings, constraints, and results |

The foundry memory macro and standard-cell library are under NDA and are not distributed.
In the synthesized design each way is an SRAM macro. `rtl/opt_placement_table_rf2_way.sv`
is a behavioral model with the same ports and timing. The rest of the RTL is unchanged.

```bash
make -C src/opt/tb run        # directed test, Icarus Verilog
make -C src/opt/tb rand-run   # 200,000 random requests against a reference model, Verilator
```
