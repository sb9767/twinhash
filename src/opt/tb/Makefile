# RTL regressions for the OPT. Both use the behavioral way memory in ../rtl/.
#
#   make run                 directed test (Icarus Verilog)
#   make rand-run            reference-model random test (Verilator)
#   make rand-run RAND_ARGS="+SEED=2 +NUM_OPS=200000 +NSETS=1 +POOL=10"
#
# Override IVERILOG, VVP or VERILATOR to use binaries outside PATH.
SHELL := /bin/bash

IVERILOG  ?= iverilog
VVP       ?= vvp
VERILATOR ?= verilator
RAND_ARGS ?= +SEED=1 +NUM_OPS=200000

RTL      := ../rtl/opt_placement_table_rf2_way.sv ../rtl/opt_placement_table.sv
BUILD    := ../../../temp/opt_tb

.PHONY: all run rand-run clean
all: run rand-run

run:
	@mkdir -p $(BUILD)/directed
	$(IVERILOG) -g2012 -s tb_opt_placement_table -o $(BUILD)/directed/sim.vvp \
		$(RTL) tb_opt_placement_table.sv
	$(VVP) $(BUILD)/directed/sim.vvp | tee $(BUILD)/directed/sim.log
	@grep -q '^PASS' $(BUILD)/directed/sim.log

rand-run:
	@mkdir -p $(BUILD)/rand
	$(VERILATOR) --binary -j 0 -Wno-fatal --timing -Wno-WIDTH \
		--top-module tb_opt_placement_table_rand -Mdir $(BUILD)/rand/obj \
		-o sim $(RTL) tb_opt_placement_table_rand.sv > $(BUILD)/rand/build.log
	$(BUILD)/rand/obj/sim $(RAND_ARGS) | tee $(BUILD)/rand/sim.log
	@grep -q '^PASS:' $(BUILD)/rand/sim.log

clean:
	rm -rf $(BUILD)
