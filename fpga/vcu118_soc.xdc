# =============================================================================
# vcu118_soc.xdc — Physical Pin, Timing & Bitstream Constraints for SCARF VCU118 SoC
# Board: AMD/Xilinx Virtex UltraScale+ VCU118 (xcvu9p-flga2104-2L-e, Rev 2.4)
# =============================================================================
# Note: PCIe Gen3 x8 (pci_express_x8, pcie_refclk, pcie_perstn), DDR4 SDRAM C1
# (ddr4_sdram_c1_083, default_250mhz_clk1, reset), and USB-UART (rs232_uart)
# physical pin LOCs and I/O standards are automatically constrained by the
# official VCU118 board package (xilinx.com:vcu118:part0:2.4).

# -----------------------------------------------------------------------------
# VCU118 Physical User LEDs (led_8bits[7:0], Bank 68, LVCMOS12)
#   [0] scarf_busy     [1] scarf_done    [2] scarf_heartbeat  [4:3] activeStage
#   [5] ddr4_calib_ok  [6] pcie_lnk_up   [7] scarf_rst_n (clocks/reset ready)
# -----------------------------------------------------------------------------
set_property -dict {PACKAGE_PIN AT32 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {led_8bits[0]}]
set_property -dict {PACKAGE_PIN AV34 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {led_8bits[1]}]
set_property -dict {PACKAGE_PIN AY30 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {led_8bits[2]}]
set_property -dict {PACKAGE_PIN BB32 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {led_8bits[3]}]
set_property -dict {PACKAGE_PIN BF32 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {led_8bits[4]}]
set_property -dict {PACKAGE_PIN AU37 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {led_8bits[5]}]
set_property -dict {PACKAGE_PIN AV36 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {led_8bits[6]}]
set_property -dict {PACKAGE_PIN BA37 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {led_8bits[7]}]

# Non-critical asynchronous board LED indicators
set_false_path -to [get_ports {led_8bits[*]}]

# Level-high completion interrupt crossing from SCARF clock domain -> XDMA MSI-X
set_false_path -from [get_pins -quiet -hier -filter {NAME =~ *u_scarf_fpga_top/io_ledDone_REG_reg/C}] \
               -to   [get_pins -quiet -hier -filter {NAME =~ *xdma_0*usr_irq*}]

# Bound broadcast fanout on MMCU row inputs and LSH stripe selector during phys_opt
set_property -quiet MAX_FANOUT 16 [get_nets -quiet -of_objects [get_pins -quiet -hier -filter {NAME =~ *mmcu/rows_*/aInR_reg*/Q}]]
set_property -quiet MAX_FANOUT 16 [get_nets -quiet -of_objects [get_pins -quiet -hier -filter {NAME =~ *fsdr/hasher/stripeIdx_reg*/Q}]]

# -----------------------------------------------------------------------------
# Configuration & Bitstream Settings for VCU118 (BPI / QSPI / JTAG)
# -----------------------------------------------------------------------------
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property CONFIG_VOLTAGE 1.8 [current_design]
set_property CFGBVS GND [current_design]
