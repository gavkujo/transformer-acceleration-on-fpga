/*
 * charlm_matmul.cpp — BRAM-resident weight INT8 matmul IP
 * =========================================================
 * Implements  Y = X @ W.T  where W lives permanently in on-chip BRAM
 * after a one-time DDR load at startup.
 *
 * AXI interface:
 *   gmem0 — shared by X (COMPUTE) and W_load (LOAD); physical port reused.
 *   gmem1 — Y output (COMPUTE only).
 *   control — AXI-Lite (ap_ctrl, mode, X addr, W_load addr, Y addr).
 *
 * BRAM budget: D_OUT*D_MODEL INT8 = 65536 bytes per instance (256x256).
 * XCK26 carries ~648 KB BRAM total; supports up to 8 instances.
 */

#include "charlm_matmul.h"
#include <hls_math.h>

void charlm_matmul(
    const ap_int<8> X[D_MODEL],
    const ap_int<8> W_load[D_MODEL * D_OUT],
    ap_int<8>       Y[D_OUT],
    int             mode)
{
#pragma HLS INTERFACE m_axi     port=X      offset=slave bundle=gmem0 max_read_burst_length=256
#pragma HLS INTERFACE m_axi     port=W_load offset=slave bundle=gmem0 max_read_burst_length=256
#pragma HLS INTERFACE m_axi     port=Y      offset=slave bundle=gmem1 max_write_burst_length=256
// Explicitly bind all address registers AND the mode scalar into the same
// s_axilite bundle=control so they share one physical AXI-Lite port.
// Without these, HLS 2024 creates a separate s_axi_control_r port for the
// m_axi address registers, leaving the BD connection incomplete.
#pragma HLS INTERFACE s_axilite port=X      bundle=control
#pragma HLS INTERFACE s_axilite port=W_load bundle=control
#pragma HLS INTERFACE s_axilite port=Y      bundle=control
#pragma HLS INTERFACE s_axilite port=mode   bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    // Static BRAM — persists across ap_start invocations.
    // Each Vivado IP instance gets its own independent BRAM block.
    static ap_int<8> W_bram[D_OUT * D_MODEL];
#pragma HLS BIND_STORAGE variable=W_bram type=RAM_2P impl=BRAM
#pragma HLS ARRAY_PARTITION variable=W_bram cyclic factor=8 dim=1

    if (mode == MATMUL_MODE_LOAD) {
        // ── Load W from DDR into BRAM (once at init, never per token) ─────────
        for (int i = 0; i < D_OUT * D_MODEL; i++) {
#pragma HLS PIPELINE II=1
            W_bram[i] = W_load[i];
        }
    } else {
        // ── Compute Y = X @ W_bram.T (W stays in BRAM, zero DDR cost) ────────
        ap_int<8> X_local[D_MODEL];
#pragma HLS ARRAY_PARTITION variable=X_local cyclic factor=8 dim=1

        for (int i = 0; i < D_MODEL; i++) {
#pragma HLS PIPELINE II=1
            X_local[i] = X[i];
        }

        for (int o = 0; o < D_OUT; o++) {
#pragma HLS PIPELINE II=1
            int acc = 0;
            for (int i = 0; i < D_MODEL; i++) {
#pragma HLS UNROLL factor=8
                acc += (int)X_local[i] * (int)W_bram[o * D_MODEL + i];
            }
            float scaled = (float)acc * MATMUL_SCALE;
            if (scaled >  127.0f) scaled =  127.0f;
            if (scaled < -128.0f) scaled = -128.0f;
            Y[o] = (ap_int<8>)(int)scaled;
        }
    }
}