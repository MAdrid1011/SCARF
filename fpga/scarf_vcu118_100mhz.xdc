# SCARF Virtex UltraScale+ (XCVU9P / VCU118) 100 MHz Timing & Memory Constraints
# Target clock: 100.0 MHz (10.000 ns period) — clean closure with wide margin.

create_clock -name sys_clk -period 10.000 [get_ports clock]
set_clock_uncertainty -setup 0.250 [get_clocks sys_clk]
set_clock_uncertainty -hold  0.100 [get_clocks sys_clk]

# Async / synchronous reset path (isolated by board reset synchronizer)
set_false_path -from [get_ports reset]

# AXI4-Lite slave & AXI4 master interface I/O budgets (2.0 ns @ 100 MHz)
set_input_delay  -clock sys_clk -max 2.000 [remove_from_collection [all_inputs] [get_ports {clock reset}]]
set_input_delay  -clock sys_clk -min 0.200 [remove_from_collection [all_inputs] [get_ports {clock reset}]]
set_output_delay -clock sys_clk -max 2.000 [all_outputs]
set_output_delay -clock sys_clk -min 0.000 [all_outputs]

# Board LEDs are non-critical asynchronous status indicators
set_false_path -to [get_ports {io_ledBusy io_ledDone io_ledHeartbeat io_ledStage*}]

# Force on-chip SyncReadMem arrays into UltraScale+ BRAM36 / URAM288 (zero LUTRAM/FF bloat!)
set_property RAM_STYLE ULTRA [get_cells -hier -filter {NAME =~ *featureBuf*Memory_reg* || NAME =~ *weightBuf*Memory_reg*}]
set_property RAM_STYLE BLOCK [get_cells -hier -filter {NAME =~ *tileBuf*Memory_reg* || NAME =~ *tileFeatMem*Memory_reg* || NAME =~ *descMem*Memory_reg* || NAME =~ *outBeatMem*Memory_reg*}]
