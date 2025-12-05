# Vitis HLS build script for pipelined 32×32 matmul

# Create new project
open_project proj_matmul_pipelined_32x32 -reset

# Add source files
add_files ../hls/src/matmul.cpp
add_files ../hls/src/matmul.h

# Add testbench
add_files -tb ../hls/tb/matmul_tb.cpp

# Set top function
set_top matmul

# Create solution with KR260 target
open_solution "solution1" -flow_target vivado -reset

# Part: AMD Xilinx Kria KR260 (xck26-sfvc784-2LV-c)
# Alternative: PYNQ-Z1 (xc7z020clg400-1)
set_part {xck26-sfvc784-2LV-c}

# Clock period: 10ns = 100 MHz target
create_clock -period 10 -name default

# Run C simulation
if { $::env(RUN_CSIM) == "1" } {
    csim_design -clean
}

# Run synthesis
if { $::env(RUN_SYNTH) == "1" } {
    csynth_design
    
    # Export reports
    #export_design -format ip_catalog
}

exit
