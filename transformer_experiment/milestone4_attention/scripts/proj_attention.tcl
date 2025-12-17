# Auto-generated Vitis HLS TCL script for Attention Head

# Create project
open_project -reset proj_attention

# Add source files
add_files ../hls/src/attention.cpp
add_files ../hls/src/attention.h

# Add testbench
add_files -tb ../hls/tb/attention_tb.cpp

# Set top function
set_top attention

# Create solution
open_solution -reset solution1

# Set target device and clock
set_part {xck26-sfvc784-2LV-c}
create_clock -period 10 -name default

# Flow configuration
config_compile -enable_auto_rewind=true

# Run C simulation
if {0 == 1 || 1 == 0} {
    csim_design -clean
}

# Run synthesis (if not C-sim only)
if {0 == 0} {
    csynth_design
}

# Exit HLS
exit
