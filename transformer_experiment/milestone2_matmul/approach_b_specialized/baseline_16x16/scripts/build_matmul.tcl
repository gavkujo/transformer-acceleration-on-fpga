#!/usr/bin/tclsh

# Vitis HLS TCL Script for Baseline 16x16 INT8 MatMul
# Milestone 2: Controlled Compute Primitive (MatMul)
# Target: AMD Xilinx Kria KR260 (xck26-sfvc784-2LV-c)

# Project settings
set proj_name "matmul_baseline_16x16"
set top_func "matmul"
set part "xck26-sfvc784-2LV-c"
# Alternative for PYNQ-Z1: set part "xc7z020clg400-1"
set clk_period 10

# Create project
puts "=========================================="
puts "Creating project: $proj_name"
puts "=========================================="
open_project -reset $proj_name

# Add design files
add_files ../hls/src/matmul.cpp
add_files ../hls/src/matmul.h

# Add testbench files
add_files -tb ../hls/tb/matmul_tb.cpp

# Set top function
set_top $top_func

# Create solution
open_solution -reset "solution1" -flow_target vivado

# Set target device
set_part $part

# Set clock period (100 MHz = 10ns)
create_clock -period $clk_period -name default

# C Simulation
puts "=========================================="
puts "Running C Simulation..."
puts "=========================================="
csim_design

# C Synthesis
puts "=========================================="
puts "Running C Synthesis..."
puts "=========================================="
csynth_design

# Cosimulation (optional, can be slow for larger designs)
# Uncomment to run RTL cosimulation
#puts "=========================================="
#puts "Running Cosimulation..."
#puts "=========================================="
#cosim_design -trace_level all

# Export RTL (optional, uncomment to export IP)
#puts "=========================================="
#puts "Exporting RTL..."
#puts "=========================================="
#export_design -format ip_catalog

puts "=========================================="
puts "Build Complete!"
puts ""
puts "Reports location:"
puts "  $proj_name/solution1/syn/report/"
puts ""
puts "Key reports to check:"
puts "  - matmul_csynth.rpt  (Resource usage, timing)"
puts "  - csynth.rpt         (Detailed performance)"
puts "=========================================="

exit
