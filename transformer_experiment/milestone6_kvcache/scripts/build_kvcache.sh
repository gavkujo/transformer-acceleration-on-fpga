#!/bin/bash
# Milestone 6: KV Cache Attention Build Script

set -e

PROJECT="proj_kvcache_attention"
TOP="kv_cache_attention"
PART="xck26-sfvc784-2LV-c"
CLOCK="10"

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hls/src"
TB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/hls/tb"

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
echo "  Milestone 6: KV Cache Attention"
echo "========================================"

TCL="${PROJECT}.tcl"
cat > "$TCL" << EOF
open_project -reset $PROJECT
add_files $SRC_DIR/kv_cache_attention.cpp
add_files $SRC_DIR/kv_cache_attention.h
add_files -tb $TB_DIR/kv_cache_attention_tb.cpp
set_top $TOP
open_solution -reset solution1
set_part $PART
create_clock -period $CLOCK -name default
config_compile -enable_auto_rewind=true
EOF

[[ "$CSIM"  == true ]] && echo "csim_design -clean" >> "$TCL"
[[ "$SYNTH" == true ]] && echo "csynth_design"      >> "$TCL"

echo "exit" >> "$TCL"

vitis_hls -f "$TCL" 2>&1 | tee vitis_hls.log

echo ""
echo "========================================"
echo "  Build Complete"
echo "========================================"

if [[ "$SYNTH" == true ]]; then
    RPT="${PROJECT}/solution1/syn/report/${TOP}_csynth.rpt"
    if [[ -f "$RPT" ]]; then
        echo ""
        echo "--- Latency (per token call) ---"
        grep -A 8 "^\+ Latency" "$RPT" | head -10
        echo ""
        echo "--- Utilization ---"
        grep -A 10 "^\* Summary:" "$RPT" | head -12
        echo ""
        echo "--- Fmax ---"
        grep "Estimated Fmax" vitis_hls.log | tail -1
    fi
fi
