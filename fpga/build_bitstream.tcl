# SCARF Non-Project Batch Vivado Flow — Virtex UltraScale+ (XCVU9P / VCU118) @ 100 MHz
# Synthesizes ScarfFpgaTop (compact 16x16 MMCU + 112 KB BRAM/URAM + AXI4-Lite/AXI4),
# implements (opt/place/phys_opt/route), verifies 100 MHz WNS >= 0.000 ns, and generates .bit.

set part      [expr {[info exists ::env(FPGA_PART)] ? $::env(FPGA_PART) : "xcvu9p-flga2104-2L-e"}]
set top       "ScarfFpgaTop"
set rtl_dir   [file normalize $::env(FPGA_RTL_DIR)]
set out_dir   [file normalize $::env(FPGA_OUT_DIR)]
set xdc_file  [file normalize $::env(FPGA_XDC)]
set jobs      [expr {[info exists ::env(FPGA_JOBS)] ? int($::env(FPGA_JOBS)) : 16}]

file mkdir $out_dir
set_param general.maxThreads $jobs

puts "\[SCARF-FPGA\] Part=$part Top=$top Jobs=$jobs Out=$out_dir"

# 1. Read all split Chisel SystemVerilog modules
set sv_files [lsort [glob -nocomplain [file join $rtl_dir *.sv]]]
if {[llength $sv_files] == 0} {
    puts "ERROR: No .sv files found in $rtl_dir"
    exit 1
}
read_verilog -sv $sv_files
read_xdc $xdc_file

# 2. Out-of-context or top-level synthesis (BRAM/URAM + DSP48E2 inference)
synth_design -top $top -part $part -flatten_hierarchy rebuilt -directive RuntimeOptimized
report_utilization -file [file join $out_dir util_synth.rpt]
report_timing_summary -delay_type max -max_paths 20 -file [file join $out_dir timing_synth.rpt]

# 3. Implementation (Fast RuntimeOptimized flow targeting clean 100 MHz closure)
opt_design   -directive RuntimeOptimized
place_design -directive RuntimeOptimized
phys_opt_design
route_design -directive RuntimeOptimized

# 4. Exhaustive Sign-Off Reports
report_utilization    -hierarchical -file [file join $out_dir util_impl.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -check_timing_verbose -max_paths 50 \
                      -file [file join $out_dir timing_impl.rpt]
report_power          -file [file join $out_dir power_impl.rpt]

# Verify 100 MHz timing closure before bitstream generation
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
puts "\[SCARF-FPGA\] Post-Route Timing: WNS=${wns} ns  WHS=${whs} ns"
if {$wns < 0.0 || $whs < 0.0} {
    puts "ERROR: Timing failed at 100 MHz (WNS=$wns, WHS=$whs)"
    exit 2
}

# Allow unconstrained pin placement for standalone IP evaluation bitstream
set_property SEVERITY {Warning} [get_drc_checks NSTD-1]
set_property SEVERITY {Warning} [get_drc_checks UCIO-1]
write_checkpoint -force [file join $out_dir ${top}_routed.dcp]
write_bitstream  -force [file join $out_dir ${top}_100mhz.bit]

puts "\[SCARF-FPGA\] Bitstream ready: [file join $out_dir ${top}_100mhz.bit]"
exit 0
