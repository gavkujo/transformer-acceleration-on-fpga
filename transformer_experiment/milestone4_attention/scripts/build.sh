#!/bin/bash

# Build script for Attention Head
# Supports C simulation and synthesis

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_NAME="proj_attention"
SOLUTION_NAME="solution1"

# Target device (AMD Xilinx Kria KR260)
DEVICE="xck26-sfvc784-2LV-c"
CLOCK_PERIOD="10"  # 100 MHz

# Source files
TOP_FUNCTION="attention"
SRC_DIR="../hls/src"
TB_DIR="../hls/tb"

echo "========================================"
echo "  Attention Head Build"
echo "========================================"
echo "Project: $PROJECT_NAME"
echo "Device: $DEVICE"
echo "Clock: $CLOCK_PERIOD ns (100 MHz)"
echo ""

# Parse command line options
CSIM=0
SYNTH_ONLY=0

if [[ "$1" == "-csim" ]]; then
    CSIM=1
    echo "Mode: C simulation only"
elif [[ "$1" == "-synth" ]]; then
    SYNTH_ONLY=1
    echo "Mode: Synthesis only (skipping C simulation)"
else
    echo "Mode: Full build (C sim + synthesis)"
fi
echo ""

# Generate TCL script
TCL_SCRIPT="${PROJECT_NAME}.tcl"
echo "Generating TCL script: $TCL_SCRIPT"

cat > $TCL_SCRIPT << EOF
# Auto-generated Vitis HLS TCL script for Attention Head

# Create project
open_project -reset $PROJECT_NAME

# Add source files
add_files $SRC_DIR/attention.cpp
add_files $SRC_DIR/attention.h

# Add testbench
add_files -tb $TB_DIR/attention_tb.cpp

# Set top function
set_top $TOP_FUNCTION

# Create solution
open_solution -reset $SOLUTION_NAME

# Set target device and clock
set_part {$DEVICE}
create_clock -period $CLOCK_PERIOD -name default

# Flow configuration
config_compile -enable_auto_rewind=true

# Run C simulation
if {$CSIM == 1 || $SYNTH_ONLY == 0} {
    csim_design -clean
}

# Run synthesis (if not C-sim only)
if {$CSIM == 0} {
    csynth_design
}

# Exit HLS
exit
EOF

# Run Vitis HLS
echo "Running Vitis HLS..."
echo ""
vitis_hls -f $TCL_SCRIPT

echo ""
echo "========================================"
echo "  Build Complete"
echo "========================================"
echo ""

if [[ $CSIM == 1 ]]; then
    echo "C simulation results:"
    echo "  $PROJECT_NAME/$SOLUTION_NAME/csim/report/"
else
    echo "Synthesis reports available at:"
    echo "  $PROJECT_NAME/$SOLUTION_NAME/syn/report/"
    echo ""
    echo "Key files:"
    echo "  - attention_csynth.rpt : Full synthesis report"
    echo "  - attention_csynth.xml : Machine-readable metrics"
fi
echo ""
