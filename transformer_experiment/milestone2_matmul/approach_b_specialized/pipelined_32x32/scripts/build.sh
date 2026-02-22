#!/bin/bash
#
# Build script for Pipelined 32×32 Matmul
# ---------------------------------------
# 
# Runs Vitis HLS synthesis and analysis
# 
# Usage:
#   ./build.sh              # Full C sim + synthesis
#   ./build.sh -csim        # C simulation only
#   ./build.sh -synth       # Synthesis only
#

cd "$(dirname "$0")"

# Default: run both
RUN_CSIM=1
RUN_SYNTH=1

# Parse arguments
if [ "$1" == "-csim" ]; then
    RUN_SYNTH=0
elif [ "$1" == "-synth" ]; then
    RUN_CSIM=0
fi

# Generate TCL script on-the-fly
cat > build_matmul.tcl << 'EOF'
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
EOF

# Export environment variables for TCL
export RUN_CSIM
export RUN_SYNTH

echo "========================================"
echo "  Building Pipelined 32×32 Matmul"
echo "========================================"
echo "C Simulation: $RUN_CSIM"
echo "Synthesis:    $RUN_SYNTH"
echo ""

# Run Vitis HLS
vitis_hls -f build_matmul.tcl

# Check results
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "  Build Complete"
    echo "========================================"
    
    if [ $RUN_SYNTH -eq 1 ]; then
        echo ""
        echo "Synthesis reports available at:"
        echo "  proj_matmul_pipelined_32x32/solution1/syn/report/"
        echo ""
        echo "Key files:"
        echo "  - matmul_csynth.rpt : Full synthesis report"
        echo "  - matmul_csynth.xml : Machine-readable metrics"
    fi
else
    echo ""
    echo "========================================"
    echo "  Build FAILED"
    echo "========================================"
    exit 1
fi
