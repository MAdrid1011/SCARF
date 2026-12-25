# Common TSMC 28 nm HPC+ Synopsys Design Compiler setup for SCARF
set synth_root [file normalize $::env(SCARF_SYNTH_ROOT)]
set out_root   [file normalize $::env(SCARF_SYNTH_OUT)]

set std_setup "/opt/eda/pdk/TSMC28/logic/tcbn28hpcplusbwp40p140_180b/AN61001_20180509/TSMCHOME/digital/Front_End/timing_power_noise/NLDM/tcbn28hpcplusbwp40p140_180a/tcbn28hpcplusbwp40p140ssg0p81v125c.db"
set std_hold  "/opt/eda/pdk/TSMC28/logic/tcbn28hpcplusbwp40p140_180b/AN61001_20180509/TSMCHOME/digital/Front_End/timing_power_noise/NLDM/tcbn28hpcplusbwp40p140_180a/tcbn28hpcplusbwp40p140ffg0p99vm40c.db"

set sram_dir  [file join $synth_root build lib]
set sram_setup [list \
    [file join $sram_dir dp256x64_ssg0p81v125c.db] \
    [file join $sram_dir dp1024x64_ssg0p81v125c.db] \
    [file join $sram_dir sp2048x64_ssg0p81v125c.db] \
    [file join $sram_dir sp4096x64_ssg0p81v125c.db]]
set sram_hold [list \
    [file join $sram_dir dp256x64_ffg0p99vm40c.db] \
    [file join $sram_dir dp1024x64_ffg0p99vm40c.db] \
    [file join $sram_dir sp2048x64_ffg0p99vm40c.db] \
    [file join $sram_dir sp4096x64_ffg0p99vm40c.db]]

set setup_libs [list $std_setup]
set hold_libs  [list $std_hold]
if {[info exists ::env(SCARF_EXTRA_SETUP_DBS)] && $::env(SCARF_EXTRA_SETUP_DBS) ne ""} {
    set setup_libs [concat $setup_libs [split [string trim $::env(SCARF_EXTRA_SETUP_DBS)]]]
    set hold_libs  [concat $hold_libs  [split [string trim $::env(SCARF_EXTRA_HOLD_DBS)]]]
}

set_app_var target_library $setup_libs
set_app_var link_library   [concat "*" $setup_libs $sram_setup $hold_libs $sram_hold]
set_app_var hdlin_enable_presto_for_vhdl false
set_app_var verilogout_no_tri true

foreach mx $setup_libs mn $hold_libs {
    set_min_library $mx -min_version $mn
}
foreach mx $sram_setup mn $sram_hold {
    set_min_library $mx -min_version $mn
}

proc apply_scarf_constraints {mhz} {
    set period [expr {1000.0 / double($mhz)}]
    set clocks [get_ports -quiet {clock clk}]
    if {[sizeof_collection $clocks] == 0} {
        create_clock -name core_clk -period $period
        set data_in [all_inputs]
    } else {
        create_clock -name core_clk -period $period $clocks
        set data_in [remove_from_collection [all_inputs] $clocks]
    }
    set resets [get_ports -quiet {reset}]
    if {[sizeof_collection $resets] > 0} {
        set data_in [remove_from_collection $data_in $resets]
        set_ideal_network $resets
        set_false_path -from $resets
    }
    set_clock_uncertainty -setup 0.05 [get_clocks core_clk]
    set_clock_uncertainty -hold  0.02 [get_clocks core_clk]
    if {[sizeof_collection $data_in] > 0} {
        set_input_delay  -max 0.12 -clock core_clk $data_in
        set_input_delay  -min 0.04 -clock core_clk $data_in
        set_input_transition 0.05 $data_in
    }
    if {[sizeof_collection [all_outputs]] > 0} {
        set_output_delay -max 0.12 -clock core_clk [all_outputs]
        set_output_delay -min 0.00 -clock core_clk [all_outputs]
        set_load 0.005 [all_outputs]
    }
    set_fix_hold [get_clocks core_clk]
    set del_cells [get_lib_cells -quiet */*DEL*]
    if {[sizeof_collection $del_cells] > 0} {
        set_dont_use $del_cells
    }
    set_cost_priority -delay
}

proc fix_hold_buffers {{max_rounds 10}} {
    set hold_buf [get_lib_cells -quiet tcbn28hpcplusbwp40p140ssg0p81v125c/BUFFD1BWP40P140]
    if {[sizeof_collection $hold_buf] != 1} {return 0}
    for {set r 0} {$r < $max_rounds} {incr r} {
        set hpaths [get_timing_paths -delay_type min -slack_lesser_than 0.0 -max_paths 100000]
        set cnt [sizeof_collection $hpaths]
        if {$cnt == 0} {return 1}
        array unset eps
        foreach_in_collection p $hpaths {
            set ep [get_object_name [get_attribute $p endpoint]]
            set eps($ep) 1
        }
        set ins 0
        foreach ep [array names eps] {
            set pin [get_pins -quiet [list $ep]]
            if {[sizeof_collection $pin] == 0} {
                set pin [get_ports -quiet [list $ep]]
            }
            if {[sizeof_collection $pin] == 1} {
                insert_buffer $pin $hold_buf
                incr ins
            }
        }
        if {$ins == 0} {break}
    }
    set rem [get_timing_paths -delay_type min -slack_lesser_than 0.0 -max_paths 1]
    return [expr {[sizeof_collection $rem] == 0}]
}

proc report_scarf_exhaustive {out_dir} {
    file mkdir $out_dir
    # Capture ALL violating paths (even -0.001 ns!) rather than sampling top 10
    report_timing -delay_type max -slack_lesser_than 0.0 -max_paths 100000 -nworst 20 -significant_digits 4 -nosplit \
        > [file join $out_dir setup_all_violators.rpt]
    report_timing -delay_type max -max_paths 50 -nworst 5 -significant_digits 4 -nosplit \
        > [file join $out_dir setup_top50.rpt]
    report_timing -delay_type min -slack_lesser_than 0.0 -max_paths 100000 -nworst 20 -significant_digits 4 -nosplit \
        > [file join $out_dir hold_all_violators.rpt]
    report_constraint -all_violators -significant_digits 4 \
        > [file join $out_dir all_violators.rpt]
    report_qor \
        > [file join $out_dir qor.rpt]
    report_area -hierarchy -nosplit \
        > [file join $out_dir area.rpt]
    report_power -hierarchy -nosplit \
        > [file join $out_dir power.rpt]
}
