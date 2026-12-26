# =============================================================================
# build_vcu118_soc.tcl — Complete SCARF Virtex UltraScale+ (VCU118) SoC Flow
# =============================================================================
# Builds a complete, board-ready VCU118 (xcvu9p-flga2104-2L-e) SoC:
#   - xdma_0         : PCIe Gen3 x8 DMA (~7 GB/s H2C image in / C2H 3DGS out)
#                      + BAR0 AXI4-Lite CSR control + MSI-X frame-done IRQ
#   - ddr4_0         : On-board 2.5 GB DDR4-2400 MIG (300 MHz UI, 19.2 GB/s)
#                      + synchronous MMCM clock output for SCARF core (150 MHz)
#   - scarf_accel_0  : Full-scale 48x48 MMCU + 448 KB BRAM + 32-entry FSDR +
#                      SAES + pipelined GGUPE (AXI4-Lite CSR + 256-bit AXI4)
#   - smc_mem        : AXI SmartConnect (XDMA + SCARF -> DDR4, 2 GB shared map)
#   - smc_ctrl       : AXI SmartConnect (XDMA BAR0 + JTAG-to-AXI -> SCARF + UART)
#   - axi_uartlite_0 : VCU118 USB-UART (rs232_uart, 115200 baud)
#   - jtag_axi_0     : USB-JTAG AXI4-Lite master (tethered bring-up without PCIe)
#   - led_8bits      : 8 physical VCU118 status LEDs (0 unconstrained pins!)
#
# Usage:
#   FPGA_MHZ=150 FPGA_JOBS=16 vivado -mode batch -source fpga/build_vcu118_soc.tcl
#   FPGA_VALIDATE_ONLY=1 vivado -mode batch -source fpga/build_vcu118_soc.tcl
# =============================================================================

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize [file join $script_dir ".."]]
set rtl_dir    [expr {[info exists ::env(FPGA_RTL_DIR)] ? [file normalize $::env(FPGA_RTL_DIR)] : [file join $repo_root "chisel" "generated_fpga"]}]
set out_dir    [expr {[info exists ::env(FPGA_OUT_DIR)] ? [file normalize $::env(FPGA_OUT_DIR)] : [file join $script_dir "build"]}]
set core_mhz   [expr {[info exists ::env(FPGA_MHZ)]     ? int($::env(FPGA_MHZ)) : 150}]
set jobs       [expr {[info exists ::env(FPGA_JOBS)]    ? int($::env(FPGA_JOBS)) : 16}]
set validate_only [expr {[info exists ::env(FPGA_VALIDATE_ONLY)] ? int($::env(FPGA_VALIDATE_ONLY)) : 0}]

set proj_name  "scarf_vcu118_soc"
set proj_dir   [file join $out_dir $proj_name]
set rpt_dir    [file join $out_dir "reports"]
set part       "xcvu9p-flga2104-2L-e"
set board      "xilinx.com:vcu118:part0:2.4"

file mkdir $out_dir
file mkdir $rpt_dir
set_param general.maxThreads $jobs

puts "\[SCARF-SOC\] Board=$board Part=$part CoreClk=${core_mhz}MHz Jobs=$jobs Out=$out_dir"

# 1. Create clean Vivado project targeting VCU118
create_project -force $proj_name $proj_dir -part $part
set_property board_part $board [current_project]
set_property target_language Verilog [current_project]

# 2. Add SCARF SystemVerilog RTL + Verilog-2001 AXI4/AXI4-Lite SoC wrapper
set sv_files [lsort [glob -nocomplain [file join $rtl_dir "*.sv"]]]
if {[llength $sv_files] == 0} {
    puts "ERROR: No .sv files found in $rtl_dir"
    exit 1
}
set wrapper_v [file join $script_dir "rtl" "scarf_fpga_soc_wrapper.v"]
add_files -norecurse $sv_files
add_files -norecurse $wrapper_v
set_property file_type SystemVerilog [get_files -filter {NAME =~ "*.sv"}]
set_property file_type Verilog       [get_files $wrapper_v]
add_files -fileset constrs_1 -norecurse [file join $script_dir "vcu118_soc.xdc"]
update_compile_order -fileset sources_1

# 3. Build Complete VCU118 Block Design
set bd_name "scarf_vcu118_soc_bd"
create_bd_design $bd_name

# ── 3a. On-Board DDR4 SDRAM C1 (2.5 GB, 64-bit @ 2400 MT/s, 300 MHz UI + core_mhz) ──
set ddr4_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:ddr4:2.2 ddr4_0]
apply_bd_automation -rule xilinx.com:bd_rule:board -config { \
    Board_Interface {ddr4_sdram_c1_083 ( DDR4 SDRAM C1 (083) ) } \
    Manual_Source {Auto} \
} [get_bd_intf_pins ddr4_0/C0_DDR4]
apply_bd_automation -rule xilinx.com:bd_rule:board -config { \
    Board_Interface {default_250mhz_clk1 ( 250 MHz System differential clock1 ) } \
    Manual_Source {Auto} \
} [get_bd_intf_pins ddr4_0/C0_SYS_CLK]
apply_bd_automation -rule xilinx.com:bd_rule:board -config { \
    Board_Interface {reset ( FPGA Reset ) } \
    Manual_Source {New External Port (ACTIVE_HIGH)} \
} [get_bd_pins ddr4_0/sys_rst]
set_property -dict [list \
    CONFIG.C0.DDR4_AxiDataWidth {512} \
    CONFIG.ADDN_UI_CLKOUT1_FREQ_HZ $core_mhz \
] $ddr4_0

# ── 3b. PCIe Gen3 x8 XDMA (Host Image H2C / 3DGS C2H DMA + BAR0 CSR + MSI-X) ──
set xdma_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:xdma:4.2 xdma_0]
set_property -dict [list \
    CONFIG.PCIE_BOARD_INTERFACE {pci_express_x8} \
    CONFIG.SYS_RST_N_BOARD_INTERFACE {pcie_perstn} \
    CONFIG.pl_link_cap_max_link_width {X8} \
    CONFIG.pl_link_cap_max_link_speed {8.0_GT/s} \
    CONFIG.axi_data_width {256_bit} \
    CONFIG.axisten_freq {250} \
    CONFIG.axilite_master_en {true} \
    CONFIG.axilite_master_scale {Kilobytes} \
    CONFIG.axilite_master_size {128} \
    CONFIG.xdma_rnum_chnl {2} \
    CONFIG.xdma_wnum_chnl {2} \
    CONFIG.xdma_num_usr_irq {1} \
    CONFIG.cfg_mgmt_if {false} \
] $xdma_0

# Connect PCIe physical lanes, reset, and 100 MHz GTY differential refclk via board rules
apply_bd_automation -rule xilinx.com:bd_rule:board -config { \
    Board_Interface {pci_express_x8 ( PCI Express ) } \
    Manual_Source {Auto} \
} [get_bd_intf_pins xdma_0/pcie_mgt]
apply_bd_automation -rule xilinx.com:bd_rule:board -config { \
    Board_Interface {pcie_perstn ( PCI Express ) } \
    Manual_Source {New External Port (ACTIVE_LOW)} \
} [get_bd_pins xdma_0/sys_rst_n]

set pcie_clk_buf [create_bd_cell -type ip -vlnv xilinx.com:ip:util_ds_buf:2.2 pcie_clk_buf]
set_property -dict [list CONFIG.C_BUF_TYPE {IBUFDSGTE}] $pcie_clk_buf
apply_bd_automation -rule xilinx.com:bd_rule:board -config { \
    Board_Interface {pcie_refclk ( PCI Express ) } \
    Manual_Source {Auto} \
} [get_bd_intf_pins pcie_clk_buf/CLK_IN_D]
connect_bd_net [get_bd_pins pcie_clk_buf/IBUF_DS_ODIV2] [get_bd_pins xdma_0/sys_clk]
connect_bd_net [get_bd_pins pcie_clk_buf/IBUF_OUT]      [get_bd_pins xdma_0/sys_clk_gt]

# ── 3c. SCARF Full-Scale 48x48 Accelerator Core (Module Reference) ──
set scarf_accel_0 [create_bd_cell -type module -reference scarf_fpga_soc_wrapper scarf_accel_0]

# ── 3d. Tethered Bring-up & Telemetry Peripherals (JTAG-to-AXI + USB-UART) ──
set jtag_axi_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:jtag_axi:1.2 jtag_axi_0]
set_property -dict [list CONFIG.PROTOCOL {2}] $jtag_axi_0 ;# AXI4-Lite

set axi_uartlite_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_uartlite:2.0 axi_uartlite_0]
set_property -dict [list \
    CONFIG.UARTLITE_BOARD_INTERFACE {rs232_uart} \
    CONFIG.C_BAUDRATE {115200} \
] $axi_uartlite_0
apply_bd_automation -rule xilinx.com:bd_rule:board -config { \
    Board_Interface {rs232_uart ( UART ) } \
    Manual_Source {Auto} \
} [get_bd_intf_pins axi_uartlite_0/UART]

# ── 3e. Reset Controllers (300 MHz DDR4 domain + core_mhz SCARF domain) ──
set rst_ddr4_300m [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ddr4_300m]
set rst_scarf     [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_scarf]

connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk]          [get_bd_pins rst_ddr4_300m/slowest_sync_clk]
connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk_sync_rst] [get_bd_pins rst_ddr4_300m/ext_reset_in]
connect_bd_net [get_bd_pins rst_ddr4_300m/peripheral_aresetn] [get_bd_pins ddr4_0/c0_ddr4_aresetn]

connect_bd_net [get_bd_pins ddr4_0/addn_ui_clkout1]         [get_bd_pins rst_scarf/slowest_sync_clk]
connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk_sync_rst] [get_bd_pins rst_scarf/ext_reset_in]
# Note: per Xilinx PG150, ddr4_0/c0_ddr4_ui_clk_sync_rst already guards MMCM lock;
# leave rst_scarf/dcm_locked tied high (c0_init_calib_complete drives physical LED[5]).

# ── 3f. High-Bandwidth Memory Crossbar (XDMA + SCARF -> DDR4 MIG) ──
set smc_mem [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_mem]
set_property -dict [list \
    CONFIG.NUM_SI {2} \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_CLKS {3} \
] $smc_mem

connect_bd_net [get_bd_pins ddr4_0/c0_ddr4_ui_clk]          [get_bd_pins smc_mem/aclk]
connect_bd_net [get_bd_pins xdma_0/axi_aclk]                [get_bd_pins smc_mem/aclk1]
connect_bd_net [get_bd_pins ddr4_0/addn_ui_clkout1]         [get_bd_pins smc_mem/aclk2]
connect_bd_net [get_bd_pins rst_ddr4_300m/interconnect_aresetn] [get_bd_pins smc_mem/aresetn]

connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI]        [get_bd_intf_pins smc_mem/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins scarf_accel_0/M_AXI] [get_bd_intf_pins smc_mem/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_mem/M00_AXI]     [get_bd_intf_pins ddr4_0/C0_DDR4_S_AXI]

# ── 3g. Control & Debug Bus (XDMA BAR0 + JTAG-to-AXI -> SCARF CSR + UART) ──
set smc_ctrl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_ctrl]
set_property -dict [list \
    CONFIG.NUM_SI {2} \
    CONFIG.NUM_MI {2} \
    CONFIG.NUM_CLKS {2} \
] $smc_ctrl

connect_bd_net [get_bd_pins ddr4_0/addn_ui_clkout1]         [get_bd_pins smc_ctrl/aclk]
connect_bd_net [get_bd_pins xdma_0/axi_aclk]                [get_bd_pins smc_ctrl/aclk1]
connect_bd_net [get_bd_pins rst_scarf/interconnect_aresetn] [get_bd_pins smc_ctrl/aresetn]

connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI_LITE]        [get_bd_intf_pins smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins jtag_axi_0/M_AXI]         [get_bd_intf_pins smc_ctrl/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M00_AXI]         [get_bd_intf_pins scarf_accel_0/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M01_AXI]         [get_bd_intf_pins axi_uartlite_0/S_AXI]

# ── 3h. Clocks, Resets, MSI-X Interrupt & Physical 8-LED Status Bus ──
connect_bd_net [get_bd_pins ddr4_0/addn_ui_clkout1]         [get_bd_pins scarf_accel_0/aclk]
connect_bd_net [get_bd_pins rst_scarf/peripheral_aresetn]   [get_bd_pins scarf_accel_0/aresetn]
connect_bd_net [get_bd_pins ddr4_0/addn_ui_clkout1]         [get_bd_pins jtag_axi_0/aclk]
connect_bd_net [get_bd_pins rst_scarf/peripheral_aresetn]   [get_bd_pins jtag_axi_0/aresetn]
connect_bd_net [get_bd_pins ddr4_0/addn_ui_clkout1]         [get_bd_pins axi_uartlite_0/s_axi_aclk]
connect_bd_net [get_bd_pins rst_scarf/peripheral_aresetn]   [get_bd_pins axi_uartlite_0/s_axi_aresetn]

# MSI-X completion interrupt from SCARF -> XDMA
connect_bd_net [get_bd_pins scarf_accel_0/irq_done] [get_bd_pins xdma_0/usr_irq_req]

# Physical VCU118 8-bit LED bus
set led_concat [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 led_concat]
set_property -dict [list \
    CONFIG.NUM_PORTS {7} \
    CONFIG.IN0_WIDTH {1} \
    CONFIG.IN1_WIDTH {1} \
    CONFIG.IN2_WIDTH {1} \
    CONFIG.IN3_WIDTH {2} \
    CONFIG.IN4_WIDTH {1} \
    CONFIG.IN5_WIDTH {1} \
    CONFIG.IN6_WIDTH {1} \
] $led_concat
connect_bd_net [get_bd_pins scarf_accel_0/led_busy]        [get_bd_pins led_concat/In0]
connect_bd_net [get_bd_pins scarf_accel_0/led_done]        [get_bd_pins led_concat/In1]
connect_bd_net [get_bd_pins scarf_accel_0/led_heartbeat]   [get_bd_pins led_concat/In2]
connect_bd_net [get_bd_pins scarf_accel_0/led_stage]       [get_bd_pins led_concat/In3]
connect_bd_net [get_bd_pins ddr4_0/c0_init_calib_complete] [get_bd_pins led_concat/In4]
connect_bd_net [get_bd_pins xdma_0/user_lnk_up]            [get_bd_pins led_concat/In5]
connect_bd_net [get_bd_pins rst_scarf/peripheral_aresetn]  [get_bd_pins led_concat/In6]

set led_port [create_bd_port -dir O -from 7 -to 0 led_8bits]
connect_bd_net [get_bd_pins led_concat/dout] $led_port

# ── 3i. Clean Unified Address Map (Identical Physical DDR4 Addresses for Host & SCARF!) ──
assign_bd_address -offset 0x00000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces xdma_0/M_AXI]        [get_bd_addr_segs ddr4_0/C0_DDR4_MEMORY_MAP/C0_DDR4_ADDRESS_BLOCK] -force
assign_bd_address -offset 0x00000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces scarf_accel_0/M_AXI] [get_bd_addr_segs ddr4_0/C0_DDR4_MEMORY_MAP/C0_DDR4_ADDRESS_BLOCK] -force

assign_bd_address -offset 0x00000000 -range 0x00010000 -target_address_space [get_bd_addr_spaces xdma_0/M_AXI_LITE]   [get_bd_addr_segs scarf_accel_0/S_AXI_LITE/reg0] -force
assign_bd_address -offset 0x00010000 -range 0x00010000 -target_address_space [get_bd_addr_spaces xdma_0/M_AXI_LITE]   [get_bd_addr_segs axi_uartlite_0/S_AXI/Reg]      -force
assign_bd_address -offset 0x00000000 -range 0x00010000 -target_address_space [get_bd_addr_spaces jtag_axi_0/Data]     [get_bd_addr_segs scarf_accel_0/S_AXI_LITE/reg0] -force
assign_bd_address -offset 0x00010000 -range 0x00010000 -target_address_space [get_bd_addr_spaces jtag_axi_0/Data]     [get_bd_addr_segs axi_uartlite_0/S_AXI/Reg]      -force

# Validate & Save Block Design
validate_bd_design
save_bd_design
puts "\[SCARF-SOC\] Block Design validated cleanly!"

# Export PDF/SVG/Tcl diagram & address map summary
write_bd_tcl -force [file join $out_dir "${bd_name}_exported.tcl"]

if {$validate_only} {
    puts "\[SCARF-SOC\] FPGA_VALIDATE_ONLY=1 -> stopping after clean BD validation."
    close_project
    exit 0
}

# 4. Generate Top-Level HDL Wrapper & Output Products (OOC-per-IP for parallel synthesis!)
set bd_file [get_files "${bd_name}.bd"]
set_property synth_checkpoint_mode Hierarchical $bd_file
generate_target all $bd_file
create_ip_run [get_files $bd_file]
set top_v [make_wrapper -files $bd_file -top]
add_files -norecurse $top_v
set_property top "${bd_name}_wrapper" [current_fileset]
update_compile_order -fileset sources_1

# 5. Configure Synthesis & Implementation Runs for Clean Zero-Violation 150 MHz Closure
set_property strategy "Flow_PerfOptimized_high" [get_runs synth_1]
set_property strategy "Performance_ExplorePostRoutePhysOpt" [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]

# Keep per-PE local control registers (clearAccP_reg) un-merged across 48x48 MMCU
# and replicate row-broadcast nets (aInR_reg, stripeIdx_reg) to fanout <= 24!
set scarf_ooc_run [get_runs -quiet "*scarf_accel_0*synth_1"]
if {[llength $scarf_ooc_run] > 0} {
    set_property STEPS.SYNTH_DESIGN.ARGS.KEEP_EQUIVALENT_REGISTERS true $scarf_ooc_run
    set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-fanout_limit 24} -objects $scarf_ooc_run
    puts "\[SCARF-SOC\] Configured $scarf_ooc_run: -keep_equivalent_registers -fanout_limit 24"
}

puts "\[SCARF-SOC\] Launching parallel Synthesis ($jobs jobs)..."
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%" || [string match "*ERROR*" [get_property STATUS [get_runs synth_1]]]} {
    puts "ERROR: Synthesis failed! Status=[get_property STATUS [get_runs synth_1]]"
    exit 2
}
puts "\[SCARF-SOC\] Synthesis complete: [get_property STATUS [get_runs synth_1]]"

# 6. Implementation + Post-Route PhysOpt + Real VCU118 Bitstream
puts "\[SCARF-SOC\] Launching Implementation + Bitstream ($jobs jobs)..."
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%" || [string match "*ERROR*" [get_property STATUS [get_runs impl_1]]]} {
    puts "ERROR: Implementation/Bitstream failed! Status=[get_property STATUS [get_runs impl_1]]"
    exit 3
}
puts "\[SCARF-SOC\] Implementation & Bitstream complete: [get_property STATUS [get_runs impl_1]]"

# 7. Open Routed Design & Emit Exhaustive Sign-Off Reports
open_run impl_1
report_utilization    -file [file join $rpt_dir "soc_util.rpt"]
report_utilization    -hierarchical -hierarchical_depth 3 -file [file join $rpt_dir "soc_util_hier.rpt"]
report_timing_summary -delay_type min_max -report_unconstrained -check_timing_verbose -max_paths 50 \
                      -file [file join $rpt_dir "soc_timing.rpt"]
report_clocks         -file [file join $rpt_dir "soc_clocks.rpt"]
report_power          -file [file join $rpt_dir "soc_power.rpt"]
report_drc            -file [file join $rpt_dir "soc_drc.rpt"]

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
set tns [get_property STATS.TNS [get_runs impl_1]]
set ths [get_property STATS.THS [get_runs impl_1]]
puts "\[SCARF-SOC\] SIGN-OFF TIMING: WNS=${wns} ns  TNS=${tns} ns  WHS=${whs} ns  THS=${ths} ns"

# Copy final bitstream to clean top-level output path
set bit_src [file join $proj_dir "${proj_name}.runs" "impl_1" "${bd_name}_wrapper.bit"]
set bit_dst [file join $out_dir "scarf_vcu118_soc_${core_mhz}mhz.bit"]
file copy -force $bit_src $bit_dst
puts "\[SCARF-SOC\] BITSTREAM READY: $bit_dst"

if {$wns < 0.0 || $whs < 0.0} {
    puts "WARNING: Timing violation detected (WNS=$wns, WHS=$whs) — inspect $rpt_dir/soc_timing.rpt"
    close_project
    exit 4
}

close_project
exit 0
