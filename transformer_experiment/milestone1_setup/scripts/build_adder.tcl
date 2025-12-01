#!/usr/bin/tclsh

# Vitis HLS TCL Script for Adder
# Milestone 1: Environment Setup Verification
# Target: AMD Xilinx Kria KV260/KR260 (xck26-sfvc784-2LV-c)

# Project settings
set proj_name "adder_proj"
set top_func "adder"
set part "xck26-sfvc784-2LV-c"
# Alternative for PYNQ-Z1: set part "xc7z020clg400-1"
set clk_period 10

# Create project
open_project -reset $proj_name

# Add design files
add_files ../hls/adder/src/adder.cpp
add_files ../hls/adder/src/adder.h

# Add testbench files
add_files -tb ../hls/adder/tb/adder_tb.cpp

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

# Cosimulation (optional, comment out if not needed)
#puts "=========================================="
#puts "Running Cosimulation..."
#puts "=========================================="
#cosim_design -trace_level all

# Export RTL (optional, uncomment to export)
#puts "=========================================="
#puts "Exporting RTL..."
#puts "=========================================="
#export_design -format ip_catalog

puts "=========================================="
puts "Build Complete!"
puts "Check reports in: $proj_name/solution1/syn/report/"
puts "=========================================="

exit
