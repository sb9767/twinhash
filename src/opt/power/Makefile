SHELL := /bin/bash

# Activity-based power of the mapped OPT netlist (default clock 2.25 ns).
#   gen_micro.py stimulus -> VCS netlist simulation recording toggles (SAIF)
#   -> PrimeTime PX per scenario -> summarize.py (per-request energy table)
# `make rtl-check` replays every stimulus file on the RTL first.
#
# Foundry-NDA inputs are never named here. Set these before running the
# gate-level targets (none of them have defaults on purpose):
#   CELL_MODELS       standard-cell Verilog models
#   MACRO_MODEL       Verilog model of the SRAM macro
#   OPT_LIBS          .db files for PrimeTime: standard cells and SRAM macro
#   RUN_DIR           synthesis run holding results/opt_placement_table.mapped.{v,sdc}
#   OPT_RTL_DIR       directory holding opt_placement_table*.sv

ROOT          := $(abspath ..)
OPT_RTL_DIR   ?= $(ROOT)/rtl
CLK_PS        ?= 2250
N             ?= 4096
SEED          ?= 1
STIM          ?= stim
OUT           ?= out
SCENARIOS     ?= idle lookup_hit lookup_miss insert_free fill_start_free \
                 fill_commit insert_victim insert_fail promote demote evict \
                 ref_inc ref_dec ver_bump err idle_busy pair_lookup_refinc \
                 pair_refinc_refdec pair_lookup_lookup mixed sparse chain

NETLIST     := $(RUN_DIR)/results/opt_placement_table.mapped.v
RTL_SRCS    := $(OPT_RTL_DIR)/opt_placement_table_rf2_way.sv $(OPT_RTL_DIR)/opt_placement_table.sv
TB          := $(abspath tb_opt_power.sv)
STIM_ABS    := $(abspath $(STIM))

VCS := vcs -full64 -sverilog -timescale=1ns/1ps -top tb_opt_power -Mdir=csrc -o sim_out

SIM_LOGS := $(foreach s,$(SCENARIOS),$(OUT)/$(s)/sim.log)

.PHONY: all stim rtl-check sim pt summary clean check-pdk-root
all: summary

check-pdk-root:
	@test -n "$(CELL_MODELS)" -a -n "$(MACRO_MODEL)" -a -n "$(OPT_LIBS)" -a -n "$(RUN_DIR)" || { echo "Set CELL_MODELS, MACRO_MODEL, OPT_LIBS and RUN_DIR. They point at NDA-restricted files that are not part of this repo." >&2; exit 1; }

stim: $(STIM)/.done
$(STIM)/.done: gen_micro.py ../model/opt_model.py
	python3 gen_micro.py --out $(STIM) --n $(N) --seed $(SEED) $(SCENARIOS)
	touch $@

# RTL with the behavioral RF2 fallback.
rtl_build/sim_out: $(TB) $(RTL_SRCS)
	mkdir -p rtl_build
	cd rtl_build && $(VCS) $(RTL_SRCS) $(TB) > compile.log 2>&1

rtl-check: rtl_build/sim_out $(STIM)/.done
	@for s in $(SCENARIOS); do \
	  (cd rtl_build && ./sim_out +OPS=$(STIM_ABS)/$$s.ops +NO_SAIF +CLK_PS=$(CLK_PS) > $$s.log 2>&1); \
	  grep -q '^PASS:' rtl_build/$$s.log || { echo "RTL check FAILED: $$s"; tail -5 rtl_build/$$s.log; exit 1; }; \
	  echo "RTL check PASS: $$s"; \
	done

# Mapped netlist: zero-delay cell models plus the generated RF2 model.
net_build/sim_out: check-pdk-root $(TB) $(NETLIST)
	mkdir -p net_build
	cd net_build && $(VCS) +define+functional +nospecify +notimingcheck \
		+define+no_mem_message $(CELL_MODELS) $(MACRO_MODEL) $(NETLIST) $(TB) \
		> compile.log 2>&1

sim: $(SIM_LOGS)
$(OUT)/%/sim.log: $(STIM)/.done net_build/sim_out
	mkdir -p $(OUT)/$*
	cd $(OUT)/$* && $(abspath net_build/sim_out) +OPS=$(STIM_ABS)/$*.ops \
		+SAIF=$*.saif +CLK_PS=$(CLK_PS) > sim.log.tmp 2>&1
	@grep -q '^PASS:' $(OUT)/$*/sim.log.tmp || { echo "netlist sim FAILED: $*" >&2; exit 1; }
	@! grep -qi 'timing violation' $(OUT)/$*/sim.log.tmp || { echo "RF2 model timing violation: $*" >&2; exit 1; }
	mv $(OUT)/$*/sim.log.tmp $@

pt: $(OUT)/pt.done
$(OUT)/pt.done: $(SIM_LOGS) pt_power.tcl
	cd $(OUT) && PWR_RUN_DIR=$(RUN_DIR) PWR_OUT=. \
		PWR_SCENARIOS="$(SCENARIOS)" OPT_LIBS="$(OPT_LIBS)" \
		pt_shell -f $(abspath pt_power.tcl) \
		< /dev/null > pt.log 2>&1
	@grep -q '^PT-POWER-DONE' $(OUT)/pt.log || { echo "PrimeTime failed, see $(OUT)/pt.log" >&2; exit 1; }
	touch $@

summary: $(OUT)/pt.done
	python3 summarize.py --out $(OUT) --stim $(STIM) --clk-ps $(CLK_PS) $(SCENARIOS)

clean:
	rm -rf rtl_build net_build $(STIM) $(OUT)
