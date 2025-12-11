#!/bin/bash

# Build script for Tiled 64x64 MatMul with Tile Caching
# Generates Vitis HLS project and runs synthesis

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_NAME="proj_matmul_tiled_64x64_cached"
SOLUTION_NAME="solution1"

# Target device (AMD Xilinx Kria KR260)
DEVICE="xck26-sfvc784-2LV-c"
CLOCK_PERIOD="10"  # 100 MHz

# Source files
TOP_FUNCTION="matmul"
SRC_DIR="../hls/src"
TB_DIR="../hls/tb"

echo "========================================"
echo "  Tiled 64x64 MatMul (Cached) Build"
echo "========================================"
echo "Project: $PROJECT_NAME"
echo "Device: $DEVICE"
echo "Clock: $CLOCK_PERIOD ns (100 MHz)"
echo ""

# Parse command line options
SYNTH_ONLY=0
if [[ "$1" == "-synth" ]]; then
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
# Auto-generated Vitis HLS TCL script

# Create project
open_project -reset $PROJECT_NAME

# Add source files
add_files $SRC_DIR/matmul.cpp
add_files $SRC_DIR/matmul.h

# Add testbench
add_files -tb $TB_DIR/matmul_tb.cpp

# Set top function
set_top $TOP_FUNCTION

# Create solution
open_solution -reset $SOLUTION_NAME

# Set target device and clock
set_part {$DEVICE}
create_clock -period $CLOCK_PERIOD -name default

# Flow configuration
config_compile -enable_auto_rewind=true

# Run C simulation (if not synthesis-only)
if {$SYNTH_ONLY == 0} {
    csim_design -clean
}

# Run synthesis
csynth_design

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
echo "Synthesis reports available at:"
echo "  $PROJECT_NAME/$SOLUTION_NAME/syn/report/"
echo ""
echo "Key files:"
echo "  - matmul_csynth.rpt : Full synthesis report"
echo "  - matmul_csynth.xml : Machine-readable metrics"
echo ""
