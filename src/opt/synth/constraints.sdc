# Timing constraints of the synthesized OPT (TT 0.8 V, 25 C).
create_clock -name clk -period 2.25 [get_ports clk]
set data_inputs [remove_from_collection [all_inputs] [get_ports {clk rst_n}]]
set_input_delay 0.1 -clock clk $data_inputs
set_input_transition 0.05 $data_inputs
set_output_delay 0.1 -clock clk [all_outputs]
set_load 0.02 [all_outputs]
set_false_path -from [get_ports rst_n]
