#!/bin/bash
# ============================================================================
# Milestone 8: Full Build Script
# ============================================================================
# Steps:
#   1. Re-synthesise M7 HLS IP (if needed)
#   2. Export IP to ip_repo/
#   3. Generate INT4 model weights
#   4. Run Vivado block design → bitstream
#   5. Print deployment instructions
#
# Usage:
#   bash build_m8_vivado.sh              # full build (HLS + Vivado + weights)
#   bash build_m8_vivado.sh --hls-only  # only re-export HLS
#   bash build_m8_vivado.sh --no-vivado # skip Vivado (HLS + weights only)
#   bash build_m8_vivado.sh --weights   # only regenerate weights
#
# Requirements:
#   Vitis HLS 2024.2 + Vivado 2024.2 + Python 3.10+ + PyTorch

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M8_ROOT="$(dirname "$SCRIPT_DIR")"
M7_ROOT="$(dirname "$M8_ROOT")/milestone7_optimization"
IP_REPO="$M8_ROOT/ip_repo"

HLS_ONLY=false
NO_VIVADO=false
WEIGHTS_ONLY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --hls-only)   HLS_ONLY=true;   NO_VIVADO=true; shift ;;
        --no-vivado)  NO_VIVADO=true;  shift ;;
        --weights)    WEIGHTS_ONLY=true; NO_VIVADO=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "============================================================"
echo "  Milestone 8: KR260 Deployment Build"
echo "============================================================"
echo "  M7 source : $M7_ROOT"
echo "  IP repo   : $IP_REPO"
echo "  M8 root   : $M8_ROOT"
echo ""

# ── Step 0: Generate model weights ───────────────────────────────────────────
if [[ ! -f "$M8_ROOT/models/weights/embed_table.npy" ]] || [[ "$WEIGHTS_ONLY" == true ]]; then
    echo "[STEP] Generating INT4 model weights..."
    python3 "$M8_ROOT/models/initialize_weights.py"
    echo "✓ Weights ready"
else
    echo "[SKIP] Weights already exist"
fi

[[ "$WEIGHTS_ONLY" == true ]] && { echo "Done (weights only)."; exit 0; }

# ── Step 1: Re-synthesise M7 HLS IP ─────────────────────────────────────────
echo ""
echo "[STEP] Synthesising M7 HLS IP..."
SYNTH_TCL="$M7_ROOT/proj_int4_sparse.tcl"

if [[ ! -f "$SYNTH_TCL" ]]; then
    cat > "$SYNTH_TCL" << TCL_EOF
open_project -reset proj_int4_sparse
add_files $M7_ROOT/hls/src/int4_sparse_attention.cpp
add_files $M7_ROOT/hls/src/int4_sparse_attention.h
add_files -tb $M7_ROOT/hls/tb/int4_sparse_attention_tb.cpp
set_top int4_sparse_attention
open_solution -reset solution1
set_part xck26-sfvc784-2LV-c
create_clock -period 10 -name default
config_compile -enable_auto_rewind=true
csynth_design
exit
TCL_EOF
fi

cd "$M7_ROOT"
vitis_hls -f "$SYNTH_TCL" 2>&1 | tee vitis_hls_synth.log | grep -E "INFO.*csynth|ERROR|WARNING.*Timing|Finished|Fmax"
echo "✓ HLS synthesis complete"

# ── Step 2: Export IP ─────────────────────────────────────────────────────────
echo ""
echo "[STEP] Exporting HLS IP to ip_repo..."
mkdir -p "$IP_REPO"

EXPORT_TCL="$M7_ROOT/export_ip.tcl"
cat > "$EXPORT_TCL" << TCL_EOF
open_project proj_int4_sparse
open_solution solution1
export_design -rtl verilog -format ip_catalog -output $IP_REPO
exit
TCL_EOF

cd "$M7_ROOT"
vitis_hls -f "$EXPORT_TCL" 2>&1 | tee vitis_hls_export.log | grep -E "INFO.*export|ERROR|Finished"
echo "✓ IP exported to $IP_REPO"

# Verify export succeeded
IP_ZIP=$(find "$IP_REPO" -name "*.zip" 2>/dev/null | head -1)
if [[ -n "$IP_ZIP" ]]; then
    echo "  IP archive: $IP_ZIP"
    # Unzip if needed
    unzip -o "$IP_ZIP" -d "$IP_REPO/int4_sparse_attention_v1_0/" > /dev/null 2>&1 || true
elif [[ -d "$IP_REPO/int4_sparse_attention_v1_0" ]]; then
    echo "  IP directory found: $IP_REPO/int4_sparse_attention_v1_0"
else
    echo "WARNING: IP export may have failed — check $M7_ROOT/vitis_hls_export.log"
fi

[[ "$HLS_ONLY" == true ]] && { echo "Done (HLS only)."; exit 0; }
[[ "$NO_VIVADO" == true ]] && { echo "Done (skipping Vivado)."; exit 0; }

# ── Step 3: Run Vivado block design ───────────────────────────────────────────
echo ""
echo "[STEP] Running Vivado block design..."
echo "  This will take 20–40 minutes."
echo ""

VIVADO_TCL="$M8_ROOT/vivado/create_block_design.tcl"
LOG="$M8_ROOT/vivado/vivado_build.log"

vivado -mode batch -source "$VIVADO_TCL" 2>&1 | tee "$LOG" | \
    grep -E "INFO.*Launch|INFO.*Finished|INFO.*Bitstream|ERROR|CRITICAL|complete"

if [[ -f "$M8_ROOT/host/transformer_kr260.bit" ]]; then
    echo ""
    echo "✓ Build SUCCESSFUL"
    echo "  Bitstream : $M8_ROOT/host/transformer_kr260.bit"
    echo "  HWH       : $M8_ROOT/host/transformer_kr260.hwh"
else
    echo ""
    echo "✗ Bitstream not found — check $LOG"
    exit 1
fi

# ── Step 4: Print deployment instructions ────────────────────────────────────
echo ""
echo "============================================================"
echo "  DEPLOYMENT INSTRUCTIONS"
echo "============================================================"
echo ""
echo "  1. Transfer to KR260 (replace <BOARD_IP>):"
echo ""
echo "     TARGET=xilinx@<BOARD_IP>"
echo "     scp $M8_ROOT/host/transformer_kr260.bit \$TARGET:~/transformer/"
echo "     scp $M8_ROOT/host/transformer_kr260.hwh \$TARGET:~/transformer/"
echo "     scp $M8_ROOT/host/*.py                  \$TARGET:~/transformer/"
echo "     scp -r $M8_ROOT/models/weights/         \$TARGET:~/transformer/"
echo ""
echo "  2. SSH into board:"
echo "     ssh \$TARGET"
echo "     cd ~/transformer"
echo ""
echo "  3. Install PYNQ (if not already done):"
echo "     pip install pynq --no-build-isolation"
echo ""
echo "  4. Run demo:"
echo "     python character_lm_demo.py --bitstream transformer_kr260.bit"
echo ""
echo "  5. Benchmark:"
echo "     python character_lm_demo.py --bitstream transformer_kr260.bit --bench"
echo ""
echo "  Tip: run without --bitstream first to verify software mode works."
echo "============================================================"
