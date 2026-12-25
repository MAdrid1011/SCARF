# Synthesize one standalone SCARF module (optionally linking pre-mapped child DDCs)
source [file join $::env(SCARF_SYNTH_ROOT) tcl common.tcl]

set mod_name $::env(MOD_NAME)
set mod_out  [file normalize $::env(MOD_OUT)]
set target_mhz [expr {double($::env(SCARF_MHZ))}]
set cores [expr {int($::env(MOD_CORES))}]

file mkdir $mod_out
cd $mod_out
file delete -force work
file mkdir work
define_design_lib WORK -path work
set_host_options -max_cores $cores

# Read pre-mapped child DDCs if provided (bottom-up hierarchical reuse)
set child_refs {}
if {[info exists ::env(CHILD_DDCS)] && $::env(CHILD_DDCS) ne ""} {
    foreach pair [split [string trim $::env(CHILD_DDCS)]] {
        lassign [split $pair "="] cname cddc
        read_ddc $cddc
        lappend child_refs $cname
    }
}

set sv_files [split [string trim $::env(MOD_SVS)]]
if {![analyze -format sverilog -define SYNTHESIS $sv_files]} {
    puts "ERROR_ANALYZE $mod_name"
    exit 2
}
if {![elaborate $mod_name]} {
    puts "ERROR_ELABORATE $mod_name"
    exit 3
}
current_design $mod_name
if {![link]} {
    puts "ERROR_LINK $mod_name"
    exit 4
}

# Lock pre-mapped child blocks so compile runs super fast without remapping arrays
set locked_total 0
foreach cname $child_refs {
    set ccells [get_cells -hierarchical -quiet -filter "ref_name == $cname"]
    set cnt [sizeof_collection $ccells]
    if {$cnt > 0} {
        set_dont_touch $ccells
        set locked_total [expr {$locked_total + $cnt}]
        puts "SCARF_REUSE_CHILD $mod_name $cname count=$cnt"
    }
}

# Pass 1: for large array wrappers (>= 8 locked children, e.g. MMCU x48 / GGUArray x32),
# map only glue logic over locked DDCs (Dandelion-2026 fast assembly strategy), with automatic
# incremental push if ANY setup violation exists; leaf/small modules run full compile_ultra.
if {$locked_total >= 8} {
    apply_scarf_constraints $target_mhz
    if {![compile -map_effort medium -area_effort none]} {
        puts "ERROR_COMPILE $mod_name"
        exit 5
    }
} else {
    apply_scarf_constraints [expr {$target_mhz * 1.03}]
    if {![compile_ultra -no_autoungroup -timing_high_effort_script]} {
        puts "ERROR_COMPILE $mod_name"
        exit 5
    }
    apply_scarf_constraints $target_mhz
}

# Re-evaluate at exact target frequency; if ANY negative slack exists, run incremental timing push
set viols [get_timing_paths -delay_type max -slack_lesser_than 0.0 -max_paths 1]
if {[sizeof_collection $viols] > 0} {
    puts "SCARF_RETRY_SETUP $mod_name"
    apply_scarf_constraints [expr {$target_mhz * 1.05}]
    group_path -name core_clk -critical_range 0.25
    compile_ultra -incremental -no_autoungroup -timing_high_effort_script
    apply_scarf_constraints $target_mhz
}

# Repair any hold violations cleanly with BUFFD1
fix_hold_buffers 10

# Exhaustive sign-off reports (captures ALL violators even -0.001 ns)
report_scarf_exhaustive $mod_out

# Namespace internal sub-designs (excluding top & reused children) to prevent link collisions
set others [remove_from_collection [get_designs *] [current_design]]
foreach_in_collection d $others {
    set dname [get_object_name $d]
    if {[lsearch -exact $child_refs $dname] < 0 && ![string match "*__*" $dname]} {
        rename_design $dname ${mod_name}__${dname}
    }
}
current_design $mod_name

write -format ddc -hierarchy -output [file join $mod_out mapped.ddc]
write -format verilog -hierarchy -output [file join $mod_out mapped.v]

set max_viols [sizeof_collection [get_timing_paths -delay_type max -slack_lesser_than 0.0 -max_paths 100000]]
set min_viols [sizeof_collection [get_timing_paths -delay_type min -slack_lesser_than 0.0 -max_paths 100000]]
puts "SCARF_MOD_DONE $mod_name setup_viols=$max_viols hold_viols=$min_viols"
exit 0
