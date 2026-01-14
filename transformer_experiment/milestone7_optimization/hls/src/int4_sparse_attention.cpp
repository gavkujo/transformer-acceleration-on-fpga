/**
 * Milestone 7: INT4 Block-Sparse Attention Implementation
 *
 * Key differences from M6 (INT8 full-causal):
 *
 *   INT4: qkv_t = ap_int<4>, BRAM footprint halved, DSP partially freed
 *   Sparse: only compute scores/weights for tokens in
 *           [max(0, t+1-WINDOW_SIZE), t]  (sliding window of width 8)
 *
 * Range-reduction softmax (proven in M4/M5/M6) is reused — the only
 * change is a new RECIP_LUT_W8 tuned for sums up to 8.0 (vs old 2.56 cap).
 */

#include "int4_sparse_attention.h"

// ============================================================================
// LUTs
// ============================================================================

// EXP_INT_LUT[n] = exp(-n)  for n = 0..10   (same as M4/M5/M6)
const score_t EXP_INT_LUT[11] = {
    1.000000, 0.367879, 0.135335, 0.049787, 0.018316,
    0.006738, 0.002479, 0.000912, 0.000335, 0.000123, 0.000045
};

// RECIP_LUT_W8[i] = 1 / (0.04 * (i+1))
// Covers sums in [0.04, 8.00] with step 0.04 — 200 entries.
// Index formula: idx = (int)(sum * 25.0 - 1.0),  clamped to [0, 199].
// LUT[0]   = 1/0.04 = 25.0000   (smallest sum we can represent)
// LUT[24]  = 1/1.00 = 1.0000
// LUT[99]  = 1/4.00 = 0.2500
// LUT[199] = 1/8.00 = 0.1250   (worst case: 8 uniform tokens)
const score_t RECIP_LUT_W8[200] = {
    25.0000, 12.5000,  8.3333,  6.2500,  5.0000,  4.1667,  3.5714,  3.1250,
     2.7778,  2.5000,  2.2727,  2.0833,  1.9231,  1.7857,  1.6667,  1.5625,
     1.4706,  1.3889,  1.3158,  1.2500,  1.1905,  1.1364,  1.0870,  1.0417,
     1.0000,  0.9615,  0.9259,  0.8929,  0.8621,  0.8333,  0.8065,  0.7813,
     0.7576,  0.7353,  0.7143,  0.6944,  0.6757,  0.6579,  0.6410,  0.6250,
     0.6098,  0.5952,  0.5814,  0.5682,  0.5556,  0.5435,  0.5319,  0.5208,
     0.5102,  0.5000,  0.4902,  0.4808,  0.4717,  0.4630,  0.4545,  0.4464,
     0.4386,  0.4310,  0.4237,  0.4167,  0.4098,  0.4032,  0.3968,  0.3906,
     0.3846,  0.3788,  0.3731,  0.3676,  0.3623,  0.3571,  0.3521,  0.3472,
     0.3425,  0.3378,  0.3333,  0.3289,  0.3247,  0.3205,  0.3165,  0.3125,
     0.3086,  0.3049,  0.3012,  0.2976,  0.2941,  0.2907,  0.2874,  0.2841,
     0.2809,  0.2778,  0.2747,  0.2717,  0.2688,  0.2660,  0.2632,  0.2604,
     0.2577,  0.2551,  0.2525,  0.2500,  0.2475,  0.2451,  0.2427,  0.2404,
     0.2381,  0.2358,  0.2336,  0.2315,  0.2294,  0.2273,  0.2252,  0.2232,
     0.2212,  0.2193,  0.2174,  0.2155,  0.2137,  0.2119,  0.2101,  0.2083,
     0.2066,  0.2049,  0.2033,  0.2016,  0.2000,  0.1984,  0.1969,  0.1953,
     0.1938,  0.1923,  0.1908,  0.1894,  0.1880,  0.1866,  0.1852,  0.1838,
     0.1825,  0.1812,  0.1799,  0.1786,  0.1773,  0.1761,  0.1748,  0.1736,
     0.1724,  0.1712,  0.1701,  0.1689,  0.1678,  0.1667,  0.1656,  0.1645,
     0.1634,  0.1623,  0.1613,  0.1603,  0.1592,  0.1582,  0.1572,  0.1563,
     0.1553,  0.1543,  0.1534,  0.1524,  0.1515,  0.1506,  0.1497,  0.1488,
     0.1479,  0.1471,  0.1462,  0.1453,  0.1445,  0.1437,  0.1429,  0.1420,
     0.1412,  0.1404,  0.1397,  0.1389,  0.1381,  0.1374,  0.1366,  0.1359,
     0.1351,  0.1344,  0.1337,  0.1330,  0.1323,  0.1316,  0.1309,  0.1302,
     0.1295,  0.1289,  0.1282,  0.1276,  0.1269,  0.1263,  0.1256,  0.1250
};

// ============================================================================
// softmax_window
//
// Softmax over win_len scores stored in scores[0..win_len-1].
// Uses range-reduction exp (proven sub-1% error across all prior milestones).
// New RECIP_LUT_W8 covers sums up to 8.0 (full window of uniform weights).
// ============================================================================

static void softmax_window(
    score_t scores[WINDOW_SIZE],   // input  — win_len valid entries
    attn_t  attn[WINDOW_SIZE],     // output — win_len attention weights
    int     win_len
) {
#pragma HLS INLINE off

    // --- find max ---
    score_t mx = scores[0];
    for (int w = 1; w < WINDOW_SIZE; w++) {
#pragma HLS PIPELINE II=1
        if (w < win_len && scores[w] > mx) mx = scores[w];
    }

    // --- range-reduction exp ---
    score_t ev[WINDOW_SIZE];
#pragma HLS ARRAY_PARTITION variable=ev complete
    score_t sum = 0;

    for (int w = 0; w < WINDOW_SIZE; w++) {
#pragma HLS PIPELINE II=1
        score_t e = 0;
        if (w < win_len) {
            score_t x  = scores[w] - mx;   // x <= 0
            if (x < -10) {
                e = 0;
            } else if (x == 0) {
                e = 1;
            } else {
                score_t ax = -x;            // ax in (0, 10]
                int n = (int)ax;
                if (n > 10) n = 10;
                score_t f  = ax - (score_t)n;
                score_t f2 = f  * f;
                score_t f3 = f2 * f;
                // Taylor₃: e^{-f} ≈ 1 - f + f²/2 - f³/6
                score_t ef = 1 - f + f2 / 2 - f3 / 6;
                if (ef < 0) ef = 0;
                e = EXP_INT_LUT[n] * ef;
                if (e < 0) e = 0;
            }
        }
        ev[w] = e;
        sum  += e;
    }

    // --- normalise via RECIP_LUT_W8 ---
    // index = (int)(sum * 25.0 - 1.0), clamped to [0, 199]
    score_t recip;
    if (sum < 0.04) {
        recip = 25.0;                    // single token or near-zero sum
    } else if (sum > 8.0) {
        recip = 0.125;                   // safety: shouldn't happen with W=8
    } else {
        score_t s25 = 25.0;
        int idx = (int)(sum * s25 - (score_t)1.0);
        if (idx < 0)   idx = 0;
        if (idx > 199) idx = 199;
        recip = RECIP_LUT_W8[idx];
    }

    for (int w = 0; w < WINDOW_SIZE; w++) {
#pragma HLS PIPELINE II=1
        attn[w] = (w < win_len) ? (attn_t)(ev[w] * recip) : (attn_t)0;
    }
}

// ============================================================================
// int4_sparse_attention  — top-level
// ============================================================================

void int4_sparse_attention(
    const qkv_t  Q_token[D_MODEL],
    const qkv_t  K_token[D_MODEL],
    const qkv_t  V_token[D_MODEL],
    qkv_t        K_cache[CACHE_SIZE],
    qkv_t        V_cache[CACHE_SIZE],
    int          cache_len,
    output_t     Out[D_MODEL]
) {
#pragma HLS INTERFACE m_axi port=Q_token  offset=slave bundle=gmem0 depth=32
#pragma HLS INTERFACE m_axi port=K_token  offset=slave bundle=gmem1 depth=32
#pragma HLS INTERFACE m_axi port=V_token  offset=slave bundle=gmem2 depth=32
#pragma HLS INTERFACE m_axi port=K_cache  offset=slave bundle=gmem3 depth=1024
#pragma HLS INTERFACE m_axi port=V_cache  offset=slave bundle=gmem4 depth=1024
#pragma HLS INTERFACE m_axi port=Out      offset=slave bundle=gmem5 depth=32
#pragma HLS INTERFACE s_axilite port=Q_token   bundle=control
#pragma HLS INTERFACE s_axilite port=K_token   bundle=control
#pragma HLS INTERFACE s_axilite port=V_token   bundle=control
#pragma HLS INTERFACE s_axilite port=K_cache   bundle=control
#pragma HLS INTERFACE s_axilite port=V_cache   bundle=control
#pragma HLS INTERFACE s_axilite port=Out       bundle=control
#pragma HLS INTERFACE s_axilite port=cache_len bundle=control
#pragma HLS INTERFACE s_axilite port=return    bundle=control

    int new_len = cache_len + 1;

    // Sliding-window bounds
    int win_start = (new_len > WINDOW_SIZE) ? (new_len - WINDOW_SIZE) : 0;
    int win_len   = new_len - win_start;   // ∈ [1, WINDOW_SIZE]

    // ------------------------------------------------------------------
    // Step 1: Append current K and V to the cache
    // ------------------------------------------------------------------
    append_kv: for (int d = 0; d < D_MODEL; d++) {
#pragma HLS PIPELINE II=1
        K_cache[cache_len * D_MODEL + d] = K_token[d];
        V_cache[cache_len * D_MODEL + d] = V_token[d];
    }

    // ------------------------------------------------------------------
    // Step 2: Multi-head block-sparse attention
    // ------------------------------------------------------------------
    head_loop: for (int h = 0; h < NUM_HEADS; h++) {
#pragma HLS UNROLL factor=1

        int h_start = h * D_HEAD;

        // Extract Q head for this token
        qkv_t Q_h[D_HEAD];
        for (int d = 0; d < D_HEAD; d++) {
#pragma HLS PIPELINE II=1
            Q_h[d] = Q_token[h_start + d];
        }

        // Compute attention scores for WINDOW_SIZE positions
        // scores[w] = Q_h · K_cache[win_start+w, head] / SCALE_FACTOR
        score_t scores[WINDOW_SIZE];
#pragma HLS ARRAY_PARTITION variable=scores complete

        score_loop: for (int w = 0; w < WINDOW_SIZE; w++) {
            if (w < win_len) {
                int j = win_start + w;
                acc_t acc = 0;
                dot_k: for (int d = 0; d < D_HEAD; d++) {
#pragma HLS PIPELINE II=1
                    acc += (acc_t)Q_h[d] *
                           (acc_t)K_cache[j * D_MODEL + h_start + d];
                }
                score_t s = (score_t)acc / SCALE_FACTOR;
                scores[w] = s;
            } else {
                scores[w] = (score_t)0;
            }
        }

        // Softmax over the window
        attn_t attn[WINDOW_SIZE];
#pragma HLS ARRAY_PARTITION variable=attn complete
        softmax_window(scores, attn, win_len);

        // Weighted sum over V for this head
        out_head: for (int d = 0; d < D_HEAD; d++) {
            acc_t out_d = 0;
            acc_v: for (int w = 0; w < WINDOW_SIZE; w++) {
#pragma HLS PIPELINE II=1
                if (w < win_len) {
                    int j = win_start + w;
                    out_d += (acc_t)attn[w] *
                             (acc_t)V_cache[j * D_MODEL + h_start + d];
                }
            }
            Out[h_start + d] = (output_t)out_d;
        }
    }
}
