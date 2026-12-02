"""Reference (golden) models of the OPT placement-table semantics.

Two independent implementations are kept side by side (see each module's
docstring for how and why they differ):
  opt_model.py           -- used by opt.power's activity-based power flow
                             (writes tb_opt_power.sv stimulus + predicted
                             responses).
  x7_opt_golden_model.py  -- used by the RTL-trace validation flow
                             (experiments/04_placement/rtl_check), which
                             feeds it real recorded-trace op streams and
                             compares its predictions against the RTL.
"""
