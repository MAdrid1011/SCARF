# =============================================================================
# vhk158_soc.xdc — Physical Pin & Performance Constraints for SCARF VHK158 SoC
# Board: AMD/Xilinx Versal HBM VHK158 (xcvh1582-vsva3697-2MP-e-S, Rev 1.2)
# =============================================================================
# Note: CIPS PS/PMC Fixed IO (A72, GEM0, SD1, UART0, OSPI) and DDR4 DIMM0
# physical pins and I/O standards are automatically constrained by the official
# VHK158 board package (xilinx.com:vhk158:part0:1.2).

# -----------------------------------------------------------------------------
# VHK158 Physical User LEDs (gpio_led[3:0], Bank 706, LVCMOS15)
#   [0] scarf_busy     (BK26)
#   [1] scarf_done     (BK25)
#   [2] scarf_heartbeat(BJ27)
#   [3] scarf_rst_ok   (BJ26, high once PL clock & reset are released)
# -----------------------------------------------------------------------------
set_property -dict {PACKAGE_PIN BK26 IOSTANDARD LVCMOS15} [get_ports {led_4bits[0]}]
set_property -dict {PACKAGE_PIN BK25 IOSTANDARD LVCMOS15} [get_ports {led_4bits[1]}]
set_property -dict {PACKAGE_PIN BJ27 IOSTANDARD LVCMOS15} [get_ports {led_4bits[2]}]
set_property -dict {PACKAGE_PIN BJ26 IOSTANDARD LVCMOS15} [get_ports {led_4bits[3]}]

# Non-critical asynchronous board LED indicators
set_false_path -to [get_ports {led_4bits[*]}]

# Bound broadcast fanout on MMCU row inputs and LSH stripe selector during phys_opt
set_property -quiet MAX_FANOUT 16 [get_nets -quiet -of_objects [get_pins -quiet -hier -filter {NAME =~ *mmcu/rows_*/aInR_reg*/Q}]]
set_property -quiet MAX_FANOUT 16 [get_nets -quiet -of_objects [get_pins -quiet -hier -filter {NAME =~ *fsdr/hasher/stripeIdx_reg*/Q}]]
