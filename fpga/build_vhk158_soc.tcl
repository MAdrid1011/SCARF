# =============================================================================
# build_vhk158_soc.tcl — Complete SCARF Versal HBM (EK-VHK158) 100 MHz SoC Flow
# =============================================================================
# Builds a complete, SD-bootable EK-VHK158 (xcvh1582-vsva3697-2MP-e-S) SoC:
#   - versal_cips_0  : Dual ARM Cortex-A72 + PMC (SD1 Versal SD, GEM0 GbE,
#                      UART0 USB-C, OSPI, PL0_REF_CLK @ FPGA_MHZ, pl_ps_irq0)
#   - axi_noc_0      : Hard AXI NoC -> 16 GB DDR4-3200 RDIMM (25.6 GB/s).
#                      In default `ddr4` mode (verified end-to-end on live ES1
#                      VHK158 silicon), SCARF M_AXI attaches directly to
#                      axi_noc_0/S06_AXI mapped to the dedicated DDR4 High
#                      Window (0x08_0000_0000..0x08_7FFF_FFFF, M_AXI_BASE_HI=0x010).
#   - axi_noc_hbm    : Optional (`FPGA_MEM_TARGET=hbm`, production silicon)
#                      dedicated HBM2e Stack 0 (2 GB @ 0x40_0000_0000,
#                      M_AXI_BASE_HI=0x080) with single-hop 256-bit HBM00_AXI.
#   - scarf_accel_0  : Full-scale 48x48 MMCU + 448 KB SRAM + 32-entry FSDR +
#                      SAES + pipelined GGUPE + AXI4 4 KB boundary splitter
#                      (AXI4-Lite CSR @ 0xA400_0000 + 256-bit AXI4 Master)
#   - smc_ctrl       : AXI SmartConnect (A72 M_AXI_FPD -> SCARF AXI4-Lite CSR)
#   - led_4bits      : 4 physical VHK158 status LEDs (BK26/BK25/BJ27/BJ26)
#
# Usage:
#   FPGA_MHZ=100 FPGA_JOBS=16 vivado -mode batch -source fpga/build_vhk158_soc.tcl
#   FPGA_MEM_TARGET=hbm FPGA_MHZ=100 vivado -mode batch -source fpga/build_vhk158_soc.tcl
#   FPGA_VALIDATE_ONLY=1 vivado -mode batch -source fpga/build_vhk158_soc.tcl
# =============================================================================

set script_dir    [file dirname [file normalize [info script]]]
set repo_root     [file normalize [file join $script_dir ".."]]
set rtl_dir       [expr {[info exists ::env(FPGA_RTL_DIR)]       ? [file normalize $::env(FPGA_RTL_DIR)] : [file join $repo_root "chisel" "generated_fpga"]}]
set out_dir       [expr {[info exists ::env(FPGA_OUT_DIR)]       ? [file normalize $::env(FPGA_OUT_DIR)] : [file join $script_dir "build_vhk158"]}]
set core_mhz      [expr {[info exists ::env(FPGA_MHZ)]           ? int($::env(FPGA_MHZ)) : 100}]
set jobs          [expr {[info exists ::env(FPGA_JOBS)]          ? int($::env(FPGA_JOBS)) : 16}]
set validate_only [expr {[info exists ::env(FPGA_VALIDATE_ONLY)] ? int($::env(FPGA_VALIDATE_ONLY)) : 0}]
set mem_target    [expr {[info exists ::env(FPGA_MEM_TARGET)]    ? [string tolower $::env(FPGA_MEM_TARGET)] : "ddr4"}]

if {$mem_target ne "ddr4" && $mem_target ne "hbm"} {
    puts "ERROR: FPGA_MEM_TARGET must be 'ddr4' or 'hbm' (got '$mem_target')"
    exit 1
}

set proj_name  "scarf_vhk158_soc"
set proj_dir   [file join $out_dir $proj_name]
set rpt_dir    [file join $out_dir "reports"]
set part       "xcvh1582-vsva3697-2MP-e-S"
set board      "xilinx.com:vhk158:part0:1.2"

file mkdir $out_dir
file mkdir $rpt_dir
set_param general.maxThreads $jobs

puts "\[SCARF-VHK158\] Board=$board Part=$part CoreClk=${core_mhz}MHz Mem=$mem_target Jobs=$jobs Out=$out_dir"

# 1. Create clean Vivado project targeting VHK158
create_project -force $proj_name $proj_dir -part $part
set_property board_part $board [current_project]
set_property target_language Verilog [current_project]

# 2. Add SCARF SystemVerilog RTL + VHK158 Verilog-2001 AXI4/AXI4-Lite SoC wrapper (with 4 KB splitter)
set sv_files [lsort [glob -nocomplain [file join $rtl_dir "*.sv"]]]
if {[llength $sv_files] == 0} {
    puts "ERROR: No .sv files found in $rtl_dir"
    exit 1
}
set wrapper_v [file join $script_dir "rtl" "scarf_vhk158_soc_wrapper.v"]
add_files -norecurse $sv_files
add_files -norecurse $wrapper_v
set_property file_type SystemVerilog [get_files -filter {NAME =~ "*.sv"}]
set_property file_type Verilog       [get_files $wrapper_v]
add_files -fileset constrs_1 -norecurse [file join $script_dir "vhk158_soc.xdc"]
update_compile_order -fileset sources_1

# 3. Build Complete VHK158 Block Design
set bd_name "scarf_vhk158_soc_bd"
create_bd_design $bd_name

# ── 3a. Versal CIPS (ARM Cortex-A72 + PMC: SD1, GEM0, UART0, OSPI, PL0_CLK) ──
set cips [create_bd_cell -type ip -vlnv xilinx.com:ip:versal_cips:* versal_cips_0]
apply_board_connection -board_interface "ps_pmc_fixed_io" -ip_intf "versal_cips_0/FIXED_IO" -diagram $bd_name

set_property -dict [list \
    CONFIG.CLOCK_MODE {Custom} \
    CONFIG.DDR_MEMORY_MODE {Custom} \
    CONFIG.PS_PMC_CONFIG [list \
        CLOCK_MODE Custom \
        DDR_MEMORY_MODE Custom \
        PMC_USE_PMC_NOC_AXI0 1 \
        PS_NUM_FABRIC_RESETS 1 \
        PS_USE_FPD_CCI_NOC 1 \
        PS_USE_NOC_LPD_AXI0 1 \
        PS_USE_M_AXI_FPD 1 \
        PS_USE_PMCPL_CLK0 1 \
        PMC_CRP_PL0_REF_CTRL_FREQMHZ $core_mhz \
        PS_IRQ_USAGE {{CH0 1} {CH1 0} {CH2 0} {CH3 0} {CH4 0} {CH5 0} {CH6 0} {CH7 0} {CH8 0} {CH9 0} {CH10 0} {CH11 0} {CH12 0} {CH13 0} {CH14 0} {CH15 0}} \
        PS_GEN_IPI0_ENABLE 1 PS_GEN_IPI0_MASTER A72 \
        PS_GEN_IPI1_ENABLE 1 PS_GEN_IPI1_MASTER A72 \
        PS_GEN_IPI2_ENABLE 1 PS_GEN_IPI2_MASTER A72 \
        PS_GEN_IPI3_ENABLE 1 PS_GEN_IPI3_MASTER A72 \
        PS_GEN_IPI4_ENABLE 1 PS_GEN_IPI4_MASTER A72 \
        PS_GEN_IPI5_ENABLE 1 PS_GEN_IPI5_MASTER A72 \
        PS_GEN_IPI6_ENABLE 1 PS_GEN_IPI6_MASTER A72 \
    ] \
] $cips

# ── 3b. Primary AXI NoC -> 16 GB DDR4-3200 RDIMM (DIMM0) ──
set noc_ddr [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_noc:* axi_noc_0]
apply_board_connection -board_interface "ddr4_dimm0"         -ip_intf "axi_noc_0/CH0_DDR4_0" -diagram $bd_name
apply_board_connection -board_interface "ddr4_dimm0_sma_clk" -ip_intf "axi_noc_0/sys_clk0"   -diagram $bd_name

if {$mem_target eq "ddr4"} {
    set_property -dict [list \
        CONFIG.NUM_SI {7} \
        CONFIG.NUM_MI {0} \
        CONFIG.NUM_NMI {0} \
        CONFIG.NUM_CLKS {7} \
        CONFIG.NUM_MCP {4} \
        CONFIG.MC_CHAN_REGION1 {DDR_LOW1} \
    ] $noc_ddr

    set_property -dict [list CONFIG.CATEGORY {ps_pmc} CONFIG.CONNECTIONS {MC_2 {read_bw {200} write_bw {200} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S00_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_rpu} CONFIG.CONNECTIONS {MC_3 {read_bw {200} write_bw {200} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S01_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_cci} CONFIG.CONNECTIONS {MC_3 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S02_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_cci} CONFIG.CONNECTIONS {MC_2 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S03_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_cci} CONFIG.CONNECTIONS {MC_0 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S04_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_cci} CONFIG.CONNECTIONS {MC_1 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S05_AXI]
    set_property -dict [list CONFIG.CATEGORY {pl}     CONFIG.CONNECTIONS {MC_0 {read_bw {3200} write_bw {3200} read_avg_burst {16} write_avg_burst {16}}}] [get_bd_intf_pins axi_noc_0/S06_AXI]

    set_property -dict [list CONFIG.ASSOCIATED_BUSIF {S06_AXI}] [get_bd_pins axi_noc_0/aclk6]
    connect_bd_net [get_bd_pins versal_cips_0/pl0_ref_clk] [get_bd_pins axi_noc_0/aclk6]
} else {
    set_property -dict [list \
        CONFIG.NUM_SI {6} \
        CONFIG.NUM_MI {0} \
        CONFIG.NUM_NMI {1} \
        CONFIG.NUM_CLKS {6} \
        CONFIG.NUM_MCP {4} \
        CONFIG.MC_CHAN_REGION1 {DDR_LOW1} \
    ] $noc_ddr

    set_property -dict [list CONFIG.CATEGORY {ps_pmc} CONFIG.CONNECTIONS {MC_2 {read_bw {200} write_bw {200} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S00_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_rpu} CONFIG.CONNECTIONS {MC_3 {read_bw {200} write_bw {200} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S01_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_cci} CONFIG.CONNECTIONS {MC_3 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}} M00_INI {read_bw {1000} write_bw {1000}}}] [get_bd_intf_pins axi_noc_0/S02_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_cci} CONFIG.CONNECTIONS {MC_2 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S03_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_cci} CONFIG.CONNECTIONS {MC_0 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S04_AXI]
    set_property -dict [list CONFIG.CATEGORY {ps_cci} CONFIG.CONNECTIONS {MC_1 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}}}] [get_bd_intf_pins axi_noc_0/S05_AXI]
}

set_property -dict [list CONFIG.ASSOCIATED_BUSIF {S00_AXI}] [get_bd_pins axi_noc_0/aclk0]
set_property -dict [list CONFIG.ASSOCIATED_BUSIF {S01_AXI}] [get_bd_pins axi_noc_0/aclk1]
set_property -dict [list CONFIG.ASSOCIATED_BUSIF {S02_AXI}] [get_bd_pins axi_noc_0/aclk2]
set_property -dict [list CONFIG.ASSOCIATED_BUSIF {S03_AXI}] [get_bd_pins axi_noc_0/aclk3]
set_property -dict [list CONFIG.ASSOCIATED_BUSIF {S04_AXI}] [get_bd_pins axi_noc_0/aclk4]
set_property -dict [list CONFIG.ASSOCIATED_BUSIF {S05_AXI}] [get_bd_pins axi_noc_0/aclk5]

connect_bd_intf_net [get_bd_intf_pins versal_cips_0/PMC_NOC_AXI_0] [get_bd_intf_pins axi_noc_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins versal_cips_0/LPD_AXI_NOC_0] [get_bd_intf_pins axi_noc_0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins versal_cips_0/FPD_CCI_NOC_0] [get_bd_intf_pins axi_noc_0/S02_AXI]
connect_bd_intf_net [get_bd_intf_pins versal_cips_0/FPD_CCI_NOC_1] [get_bd_intf_pins axi_noc_0/S03_AXI]
connect_bd_intf_net [get_bd_intf_pins versal_cips_0/FPD_CCI_NOC_2] [get_bd_intf_pins axi_noc_0/S04_AXI]
connect_bd_intf_net [get_bd_intf_pins versal_cips_0/FPD_CCI_NOC_3] [get_bd_intf_pins axi_noc_0/S05_AXI]

connect_bd_net [get_bd_pins versal_cips_0/pmc_axi_noc_axi0_clk]  [get_bd_pins axi_noc_0/aclk0]
connect_bd_net [get_bd_pins versal_cips_0/lpd_axi_noc_clk]       [get_bd_pins axi_noc_0/aclk1]
connect_bd_net [get_bd_pins versal_cips_0/fpd_cci_noc_axi0_clk]  [get_bd_pins axi_noc_0/aclk2]
connect_bd_net [get_bd_pins versal_cips_0/fpd_cci_noc_axi1_clk]  [get_bd_pins axi_noc_0/aclk3]
connect_bd_net [get_bd_pins versal_cips_0/fpd_cci_noc_axi2_clk]  [get_bd_pins axi_noc_0/aclk4]
connect_bd_net [get_bd_pins versal_cips_0/fpd_cci_noc_axi3_clk]  [get_bd_pins axi_noc_0/aclk5]

# ── 3c. SCARF Full-Scale 48x48 Accelerator Core (Module Reference) ──
set scarf_accel_0 [create_bd_cell -type module -reference scarf_vhk158_soc_wrapper scarf_accel_0]

if {$mem_target eq "ddr4"} {
    # Verified DDR4 High Window: 0x08_0000_0000..0x08_7FFF_FFFF (9'h010 << 31)
    set_property -dict [list CONFIG.M_AXI_BASE_HI {0x010}] $scarf_accel_0
    connect_bd_intf_net [get_bd_intf_pins scarf_accel_0/M_AXI] [get_bd_intf_pins axi_noc_0/S06_AXI]
} else {
    # Dedicated HBM2e AXI NoC (2 GB @ 0x40_0000_0000, production silicon)
    set noc_hbm [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_noc:* axi_noc_hbm]
    set_property -dict [list \
        CONFIG.HBM_NUM_CHNL {1} \
        CONFIG.HBM_REF_CLK_SELECTION {Internal} \
        CONFIG.NUM_SI {0} \
        CONFIG.NUM_MI {0} \
        CONFIG.NUM_NSI {1} \
        CONFIG.NUM_HBM_BLI {1} \
        CONFIG.NUM_CLKS {1} \
    ] $noc_hbm

    set_property -dict [list \
        CONFIG.CONNECTIONS {HBM0_PORT0 {read_bw {3200} write_bw {3200} read_avg_burst {16} write_avg_burst {16}} HBM0_PORT2 {read_bw {3200} write_bw {3200} read_avg_burst {16} write_avg_burst {16}}} \
    ] [get_bd_intf_pins axi_noc_hbm/HBM00_AXI]

    set_property -dict [list \
        CONFIG.CONNECTIONS {HBM0_PORT1 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}} HBM0_PORT3 {read_bw {1000} write_bw {1000} read_avg_burst {4} write_avg_burst {4}}} \
    ] [get_bd_intf_pins axi_noc_hbm/S00_INI]

    set_property -dict [list CONFIG.ASSOCIATED_BUSIF {HBM00_AXI}] [get_bd_pins axi_noc_hbm/aclk0]
    connect_bd_intf_net [get_bd_intf_pins axi_noc_0/M00_INI] [get_bd_intf_pins axi_noc_hbm/S00_INI]
    connect_bd_net      [get_bd_pins versal_cips_0/pl0_ref_clk] [get_bd_pins axi_noc_hbm/aclk0]

    set_property -dict [list CONFIG.M_AXI_BASE_HI {0x080}] $scarf_accel_0
    connect_bd_intf_net [get_bd_intf_pins scarf_accel_0/M_AXI] [get_bd_intf_pins axi_noc_hbm/HBM00_AXI]
}

# ── 3d. Reset Controller (SCARF PL Clock Domain) ──
set rst_scarf [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_scarf]
connect_bd_net [get_bd_pins versal_cips_0/pl0_ref_clk] [get_bd_pins rst_scarf/slowest_sync_clk]
connect_bd_net [get_bd_pins versal_cips_0/pl0_resetn]  [get_bd_pins rst_scarf/ext_reset_in]

# ── 3e. Control Plane (A72 M_AXI_FPD -> SCARF AXI4-Lite CSRs @ 0xA400_0000) ──
set smc_ctrl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_ctrl]
set_property -dict [list \
    CONFIG.NUM_SI {1} \
    CONFIG.NUM_MI {1} \
    CONFIG.NUM_CLKS {1} \
] $smc_ctrl

connect_bd_net [get_bd_pins versal_cips_0/pl0_ref_clk]      [get_bd_pins versal_cips_0/m_axi_fpd_aclk]
connect_bd_net [get_bd_pins versal_cips_0/pl0_ref_clk]      [get_bd_pins smc_ctrl/aclk]
connect_bd_net [get_bd_pins rst_scarf/interconnect_aresetn] [get_bd_pins smc_ctrl/aresetn]
connect_bd_net [get_bd_pins versal_cips_0/pl0_ref_clk]      [get_bd_pins scarf_accel_0/aclk]
connect_bd_net [get_bd_pins rst_scarf/peripheral_aresetn]   [get_bd_pins scarf_accel_0/aresetn]

connect_bd_intf_net [get_bd_intf_pins versal_cips_0/M_AXI_FPD] [get_bd_intf_pins smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M00_AXI]        [get_bd_intf_pins scarf_accel_0/S_AXI_LITE]

# Completion interrupt SCARF -> CIPS A72 GIC (pl_ps_irq0)
set irq_pins [get_bd_pins -quiet versal_cips_0/*irq*]
if {[llength $irq_pins] > 0} {
    connect_bd_net [get_bd_pins scarf_accel_0/irq_done] [lindex $irq_pins 0]
}

# ── 3f. Physical VHK158 4-bit LED Status Bus (BK26/BK25/BJ27/BJ26) ──
set led_concat [create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconcat:1.0 led_concat]
set_property -dict [list \
    CONFIG.NUM_PORTS {4} \
    CONFIG.IN0_WIDTH {1} \
    CONFIG.IN1_WIDTH {1} \
    CONFIG.IN2_WIDTH {1} \
    CONFIG.IN3_WIDTH {1} \
] $led_concat
connect_bd_net [get_bd_pins scarf_accel_0/led_busy]       [get_bd_pins led_concat/In0]
connect_bd_net [get_bd_pins scarf_accel_0/led_done]       [get_bd_pins led_concat/In1]
connect_bd_net [get_bd_pins scarf_accel_0/led_heartbeat]  [get_bd_pins led_concat/In2]
connect_bd_net [get_bd_pins rst_scarf/peripheral_aresetn] [get_bd_pins led_concat/In3]

set led_port [create_bd_port -dir O -from 3 -to 0 led_4bits]
connect_bd_net [get_bd_pins led_concat/dout] $led_port

# ── 3g. Unified Address Map Assignment ──
assign_bd_address
set fpd_csr_seg [get_bd_addr_segs -quiet versal_cips_0/M_AXI_FPD/*scarf_accel_0*]
if {[llength $fpd_csr_seg] > 0} {
    set_property offset 0xA4000000 $fpd_csr_seg
    set_property range  64K        $fpd_csr_seg
}

validate_bd_design
save_bd_design
puts "\[SCARF-VHK158\] Block Design validated cleanly ($mem_target mode)!"

puts "\[SCARF-VHK158\] Address Map:"
foreach seg [get_bd_addr_segs -hier -filter {USAGE == memory || USAGE == register}] {
    puts "  $seg -> offset=[get_property OFFSET $seg] range=[get_property RANGE $seg]"
}

write_bd_tcl -force [file join $out_dir "${bd_name}_exported.tcl"]

if {$validate_only} {
    puts "\[SCARF-VHK158\] FPGA_VALIDATE_ONLY=1 -> stopping after clean BD validation."
    close_project
    exit 0
}

# 4. Generate Top-Level HDL Wrapper & Output Products (OOC-per-IP)
set bd_file [get_files "${bd_name}.bd"]
set_property synth_checkpoint_mode Hierarchical $bd_file
generate_target all $bd_file
create_ip_run [get_files $bd_file]
set top_v [make_wrapper -files $bd_file -top]
add_files -norecurse $top_v
set_property top "${bd_name}_wrapper" [current_fileset]
update_compile_order -fileset sources_1

# 5. Performance-Tuned Synthesis & Implementation Strategies
set_property strategy "Flow_PerfOptimized_high" [get_runs synth_1]
set_property strategy "Performance_ExplorePostRoutePhysOpt" [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]

set scarf_ooc_run [get_runs -quiet "*scarf_accel_0*synth_1"]
if {[llength $scarf_ooc_run] > 0} {
    set_property STEPS.SYNTH_DESIGN.ARGS.KEEP_EQUIVALENT_REGISTERS true $scarf_ooc_run
    set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-fanout_limit 24} -objects $scarf_ooc_run
    puts "\[SCARF-VHK158\] Configured $scarf_ooc_run: -keep_equivalent_registers -fanout_limit 24"
}

puts "\[SCARF-VHK158\] Launching parallel Synthesis ($jobs jobs)..."
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%" || [string match "*ERROR*" [get_property STATUS [get_runs synth_1]]]} {
    puts "ERROR: Synthesis failed! Status=[get_property STATUS [get_runs synth_1]]"
    exit 2
}
puts "\[SCARF-VHK158\] Synthesis complete: [get_property STATUS [get_runs synth_1]]"

# 6. Implementation + Post-Route PhysOpt + Real Versal PDI (Device Image)
puts "\[SCARF-VHK158\] Launching Implementation + write_device_image ($jobs jobs)..."
launch_runs impl_1 -to_step write_device_image -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%" || [string match "*ERROR*" [get_property STATUS [get_runs impl_1]]]} {
    puts "ERROR: Implementation/PDI failed! Status=[get_property STATUS [get_runs impl_1]]"
    exit 3
}
puts "\[SCARF-VHK158\] Implementation & PDI complete: [get_property STATUS [get_runs impl_1]]"

# 7. Open Routed Design, Emit Sign-Off Reports, Export PDI & XSA
open_run impl_1
report_utilization    -file [file join $rpt_dir "soc_util_${mem_target}.rpt"]
report_utilization    -hierarchical -hierarchical_depth 3 -file [file join $rpt_dir "soc_util_hier_${mem_target}.rpt"]
report_timing_summary -delay_type min_max -report_unconstrained -check_timing_verbose -max_paths 50 \
                      -file [file join $rpt_dir "soc_timing_${mem_target}.rpt"]
report_clocks         -file [file join $rpt_dir "soc_clocks_${mem_target}.rpt"]
report_power          -file [file join $rpt_dir "soc_power_${mem_target}.rpt"]
report_drc            -file [file join $rpt_dir "soc_drc_${mem_target}.rpt"]

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
set tns [get_property STATS.TNS [get_runs impl_1]]
set ths [get_property STATS.THS [get_runs impl_1]]
puts "\[SCARF-VHK158\] SIGN-OFF TIMING: WNS=${wns} ns  TNS=${tns} ns  WHS=${whs} ns  THS=${ths} ns"

set pdi_src [file join $proj_dir "${proj_name}.runs" "impl_1" "${bd_name}_wrapper.pdi"]
set pdi_dst [file join $out_dir "scarf_vhk158_soc_${core_mhz}mhz_${mem_target}.pdi"]
file copy -force $pdi_src $pdi_dst
puts "\[SCARF-VHK158\] PDI READY: $pdi_dst"

set xsa_dst [file join $out_dir "scarf_vhk158_soc_${core_mhz}mhz_${mem_target}.xsa"]
write_hw_platform -fixed -include_bit -force -file $xsa_dst
puts "\[SCARF-VHK158\] XSA READY: $xsa_dst"

if {$wns < 0.0 || $whs < 0.0} {
    puts "WARNING: Timing violation detected (WNS=$wns, WHS=$whs) — inspect $rpt_dir/soc_timing_${mem_target}.rpt"
    close_project
    exit 4
}

close_project
exit 0
