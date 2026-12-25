# Full-Chip ScarfTop Bottom-Up Aggregation & Exhaustive 1 GHz Sign-Off
source [file join $::env(SCARF_SYNTH_ROOT) tcl common.tcl]

set top_out    [file normalize $::env(TOP_OUT)]
set target_mhz [expr {double($::env(SCARF_MHZ))}]
set cores      [expr {int($::env(TOP_CORES))}]

file mkdir $top_out
cd $top_out
file delete -force work
file mkdir work
define_design_lib WORK -path work
set_host_options -max_cores $cores

# Read all pre-mapped bottom-up partition DDCs
set child_refs {}
foreach pair [split [string trim $::env(CHILD_DDCS)]] {
    lassign [split $pair "="] cname cddc
    read_ddc $cddc
    lappend child_refs $cname
}

set top_svs [split [string trim $::env(TOP_SVS)]]
if {![analyze -format sverilog -define SYNTHESIS $top_svs]} {
    puts "ERROR_ANALYZE_TOP"
    exit 2
}
if {![elaborate ScarfTop]} {
    puts "ERROR_ELAB_TOP"
    exit 3
}
current_design ScarfTop
if {![link]} {
    puts "ERROR_LINK_TOP"
    exit 4
}

# Lock already-closed sub-blocks so top-level maps only interconnect & glue logic quickly
foreach cname $child_refs {
    set ccells [get_cells -quiet -filter "ref_name == $cname"]
    if {[sizeof_collection $ccells] > 0} {
        set_dont_touch $ccells
        puts "SCARF_TOP_LOCK $cname count=[sizeof_collection $ccells]"
    }
}

# Fast top-level glue mapping over 2.48M already-mapped dont_touch sub-block cells
# (Dandelion-2026 strategy: avoids re-analyzing locked hierarchies for 30+ min while
# performing full-chip static timing analysis, hold repair, and exhaustive sign-off!)
apply_scarf_constraints $target_mhz
if {![compile -map_effort medium -area_effort none]} {
    puts "ERROR_COMPILE_TOP"
    exit 5
}

fix_hold_buffers 10

set gtech [sizeof_collection [get_cells -hierarchical -quiet -filter {ref_name =~ GTECH_*}]]
set sram256    [sizeof_collection [get_cells -hierarchical -quiet -filter {ref_name == TSDN28HPCPA256X64M4FW}]]
set sram_sp2k  [sizeof_collection [get_cells -hierarchical -quiet -filter {ref_name == TS1N28HPCPL2SVTB2048X64M4MWBASO}]]
set sram_sp4k  [sizeof_collection [get_cells -hierarchical -quiet -filter {ref_name == TS1N28HPCPL2SVTB4096X64M4MWBASO}]]
puts "SCARF_TOP_AUDIT gtech=$gtech sram256=$sram256 sram_sp2k=$sram_sp2k sram_sp4k=$sram_sp4k"

report_scarf_exhaustive $top_out
write -format ddc -hierarchy -output [file join $top_out ScarfTop_mapped.ddc]
write -format verilog -hierarchy -output [file join $top_out ScarfTop_mapped.v]

set max_viols [sizeof_collection [get_timing_paths -delay_type max -slack_lesser_than 0.0 -max_paths 100000]]
set min_viols [sizeof_collection [get_timing_paths -delay_type min -slack_lesser_than 0.0 -max_paths 100000]]
puts "SCARF_TOP_DONE setup_viols=$max_viols hold_viols=$min_viols"
exit 0
