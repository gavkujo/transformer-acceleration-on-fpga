#!/bin/bash

# Debug Multi-Head Build Script

set -e

PROJECT_NAME="proj_multihead_debug"
TOP_FUNCTION="multihead_attention_head0_only"
PART="xck26-sfvc784-2LV-c"
CLOCK_PERIOD="10"

SRC_DIR="../hls/src"
TB_DIR="../hls/tb"

echo "========================================"
echo "  Multi-Head Debug Build (Head 0 Only)"
echo "========================================"
echo "Project: $PROJECT_NAME"
echo ""

# Generate TCL script
TCL_FILE="${PROJECT_NAME}.tcl"
echo "Generating TCL script: $TCL_FILE"

cat > $TCL_FILE << EOF
# Multi-Head Debug HLS Script

open_project -reset $PROJECT_NAME

# Add source files  
add_files $SRC_DIR/multihead_attention.h
add_files $SRC_DIR/multihead_attention.cpp 
add_files $SRC_DIR/multihead_attention_debug.cpp

# Add testbench
add_files -tb $TB_DIR/multihead_debug_tb.cpp

set_top $TOP_FUNCTION

open_solution -reset solution1
set_part $PART
create_clock -period $CLOCK_PERIOD -name default

config_compile -enable_auto_rewind=true

csim_design -clean
exit
EOF

# Run Vitis HLS
echo "Running Vitis HLS..."
vitis_hls -f $TCL_FILE

echo ""
echo "✓ Debug build complete"