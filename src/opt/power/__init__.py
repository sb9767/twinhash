"""Activity-based power characterization for the OPT (opt_placement_table).

gen_micro.py builds per-operation stimulus for tb_opt_power.sv; the mapped
netlist is then simulated (VCS) and its toggles power-analyzed (PrimeTime
PX) by the Makefile; summarize.py turns the per-scenario reports into
results/opt_energy_model.json and results/summary.md. opt_power_calc.py
then estimates power from request counts using only that JSON (no EDA
tools needed). See results/summary.md for the measured numbers.
"""
