# PrimeTime PX: activity-based power of the mapped OPT netlist, one set of
# reports per scenario.  Called by the Makefile; the environment carries
#   PWR_RUN_DIR    synthesis run with results/opt_placement_table.mapped.{v,sdc}
#   PWR_OUT        output directory; scenario s reads $PWR_OUT/s/s.saif
#   PWR_SCENARIOS  scenario names
#   OPT_LIBS       space-separated .db files: standard cells and the SRAM
#                  macro, at the corner of the run (NDA-restricted, not part
#                  of this repo)
# The SDC carries DC topographical per-net load/resistance estimates, so net
# switching power includes estimated wire capacitance without a SPEF.

proc pwr_die {msg} {
  puts stderr "PT-POWER-ERROR: $msg"
  exit 1
}

foreach v {PWR_RUN_DIR PWR_OUT PWR_SCENARIOS OPT_LIBS} {
  if {![info exists ::env($v)]} { pwr_die "missing environment variable $v" }
}
set root        [file normalize [file join [file dirname [info script]] ..]]
set run_dir     [file normalize $::env(PWR_RUN_DIR)]
set out_dir     [file normalize $::env(PWR_OUT)]
set scenarios   $::env(PWR_SCENARIOS)
set libs $::env(OPT_LIBS)
set netlist [file join $run_dir results opt_placement_table.mapped.v]
set sdc     [file join $run_dir results opt_placement_table.mapped.sdc]
foreach f [concat $libs [list $netlist $sdc]] {
  if {![file exists $f]} { pwr_die "missing input $f" }
}

set_app_var link_path [concat * $libs]
set_app_var power_enable_analysis true
set_app_var power_analysis_mode averaged

read_verilog $netlist
current_design opt_placement_table
if {![link_design]} { pwr_die "link_design failed" }
read_sdc $sdc

foreach s $scenarios {
  set d [file join $out_dir $s]
  set saif [file join $d $s.saif]
  if {![file exists $saif]} { pwr_die "missing $saif" }
  reset_switching_activity
  read_saif -strip_path tb_opt_power/dut $saif
  update_power
  redirect [file join $d annotation.rpt] { report_switching_activity }
  redirect [file join $d power.rpt] { report_power }
  redirect [file join $d power_hier.rpt] { report_power -hierarchy -levels 1 }
  puts "PT-POWER-SCENARIO $s"
}
puts "PT-POWER-DONE"
exit
