#!/bin/bash
# Milestone 7: INT4 Block-Sparse Attention Build Script
#
# Usage:
#   ./build_int4.sh           — csim only  (default)
#   ./build_int4.sh -csim     — csim only
#   ./build_int4.sh -synth    — synthesis only
#   ./build_int4.sh -all      — csim + synthesis

set -e

PROJECT="proj_int4_sparse"
TOP="int4_sparse_attention"
PART="xck26-sfvc784-2LV-c"
CLOCK="10"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M7_ROOT="$(dirname "$SCRIPT_DIR")"
SRC_DIR="$M7_ROOT/hls/src"
TB_DIR="$M7_ROOT/hls/tb"

CSIM=false; SYNTH=false

while [[ $# -gt 0 ]]; do
    case $1 in
        -csim)  CSIM=true;  shift ;;
        -synth) SYNTH=true; shift ;;
        -all)   CSIM=true; SYNTH=true; shift ;;
        *) echo "Usage: $0 [-csim] [-synth] [-all]"; exit 1 ;;
    esac
done

if [[ "$CSIM" == false && "$SYNTH" == false ]]; then CSIM=true; fi

echo "========================================"
echo "  Milestone 7: INT4 Block-Sparse Attn"
echo "  WINDOW_SIZE=8  D_MODEL=32  HEADS=4"
echo "========================================"

# ── Step 1: Generate test vectors if not already present ─────────────────────
VECTORS="$M7_ROOT/models/test_vectors_int4/output_golden_int4.dat"
if [[ ! -f "$VECTORS" ]]; then
    echo "[1/2] Generating INT4 test vectors..."
    python3 "$M7_ROOT/models/generate_int4_vectors.py"
    echo "✓ Test vectors ready"
else
    echo "[1/2] Test vectors already exist — skipping generation"
fi

# ── Step 2: Run Vitis HLS ─────────────────────────────────────────────────────
echo "[2/2] Running Vitis HLS..."

TCL="$M7_ROOT/$PROJECT.tcl"
cat > "$TCL" << EOF
open_project -reset $PROJECT
add_files $SRC_DIR/int4_sparse_attention.cpp
add_files $SRC_DIR/int4_sparse_attention.h
add_files -tb $TB_DIR/int4_sparse_attention_tb.cpp
set_top $TOP
open_solution -reset solution1
set_part $PART
create_clock -period $CLOCK -name default
config_compile -enable_auto_rewind=true
EOF

[[ "$CSIM"  == true ]] && echo "csim_design -clean" >> "$TCL"
[[ "$SYNTH" == true ]] && echo "csynth_design"      >> "$TCL"

echo "exit" >> "$TCL"

cd "$M7_ROOT"
vitis_hls -f "$TCL" 2>&1 | tee vitis_hls.log

# ── Parse results ─────────────────────────────────────────────────────────────
if [[ "$CSIM" == true ]]; then
    if grep -q "CSim done" vitis_hls.log 2>/dev/null; then
        echo ""
        echo "✓ CSim completed"
        grep -E "PASS|FAIL|error|Error|MAX|Mismatch" vitis_hls.log | tail -20
    fi
fi

if [[ "$SYNTH" == true ]]; then
    RPT="$M7_ROOT/${PROJECT}/solution1/syn/report/int4_sparse_attention_csynth.rpt"
    if [[ -f "$RPT" ]]; then
        echo ""
        echo "=== Synthesis Results ==="
        grep -A 3 "Timing"              "$RPT" | head -6
        grep -A 8 "== Utilization"      "$RPT" | head -12
        grep -A 3 "=== Latency"         "$RPT" | head -6
    fi
fi
