/**
 * Milestone 6: Multi-Head KV Cache Attention
 *
 * Autoregressive single-token attention:
 *   1. Append K_token, V_token to on-chip cache at position cache_len
 *   2. new_len = cache_len + 1
 *   3. For each head: Q[1,D_HEAD] × K_cache[new_len, D_HEAD]ᵀ → scores[new_len]
 *                     softmax(scores) → attn[new_len]
 *                     attn × V_cache[new_len, D_HEAD] → out[D_HEAD]
 *   4. Concatenate 4 head outputs → Out[D_MODEL]
 *
 * Complexity per token: O(t × D_HEAD × NUM_HEADS) vs O(SEQ² × D_HEAD) batch
 */

#include "kv_cache_attention.h"

// ============================================================================
// Range-reduction exp LUT  (identical to M4/M5 — proven 0.26% error)
// ============================================================================

const score_t EXP_INT_LUT[11] = {
    1.000000, 0.367879, 0.135335, 0.049787, 0.018316,
    0.006738, 0.002479, 0.000912, 0.000335, 0.000123, 0.000045
};

const score_t RECIP_LUT[256] = {
    100.0000, 50.0000, 33.3333, 25.0000, 20.0000, 16.6667, 14.2857, 12.5000,
    11.1111, 10.0000, 9.0909, 8.3333, 7.6923, 7.1429, 6.6667, 6.2500,
    5.8824, 5.5556, 5.2632, 5.0000, 4.7619, 4.5455, 4.3478, 4.1667,
    4.0000, 3.8462, 3.7037, 3.5714, 3.4483, 3.3333, 3.2258, 3.1250,
    3.0303, 2.9412, 2.8571, 2.7778, 2.7027, 2.6316, 2.5641, 2.5000,
    2.4390, 2.3810, 2.3256, 2.2727, 2.2222, 2.1739, 2.1277, 2.0833,
    2.0408, 2.0000, 1.9608, 1.9231, 1.8868, 1.8519, 1.8182, 1.7857,
    1.7544, 1.7241, 1.6949, 1.6667, 1.6393, 1.6129, 1.5873, 1.5625,
    1.5385, 1.5152, 1.4925, 1.4706, 1.4493, 1.4286, 1.4085, 1.3889,
    1.3699, 1.3514, 1.3333, 1.3158, 1.2987, 1.2821, 1.2658, 1.2500,
    1.2346, 1.2195, 1.2048, 1.1905, 1.1765, 1.1628, 1.1494, 1.1364,
    1.1236, 1.1111, 1.0989, 1.0870, 1.0753, 1.0638, 1.0526, 1.0417,
    1.0309, 1.0204, 1.0101, 1.0000, 0.9901, 0.9804, 0.9709, 0.9615,
    0.9524, 0.9434, 0.9346, 0.9259, 0.9174, 0.9091, 0.9009, 0.8929,
    0.8850, 0.8772, 0.8696, 0.8621, 0.8547, 0.8475, 0.8403, 0.8333,
    0.8264, 0.8197, 0.8130, 0.8065, 0.8000, 0.7937, 0.7874, 0.7813,
    0.7752, 0.7692, 0.7634, 0.7576, 0.7519, 0.7463, 0.7407, 0.7353,
    0.7299, 0.7246, 0.7194, 0.7143, 0.7092, 0.7042, 0.6993, 0.6944,
    0.6897, 0.6849, 0.6803, 0.6757, 0.6711, 0.6667, 0.6623, 0.6579,
    0.6536, 0.6494, 0.6452, 0.6410, 0.6369, 0.6329, 0.6289, 0.6250,
    0.6211, 0.6173, 0.6135, 0.6098, 0.6061, 0.6024, 0.5988, 0.5952,
    0.5917, 0.5882, 0.5848, 0.5814, 0.5780, 0.5747, 0.5714, 0.5682,
    0.5650, 0.5618, 0.5587, 0.5556, 0.5525, 0.5495, 0.5464, 0.5435,
    0.5405, 0.5376, 0.5348, 0.5319, 0.5291, 0.5263, 0.5236, 0.5208,
    0.5181, 0.5155, 0.5128, 0.5102, 0.5076, 0.5051, 0.5025, 0.5000,
    0.4975, 0.4950, 0.4926, 0.4902, 0.4878, 0.4854, 0.4831, 0.4808,
    0.4785, 0.4762, 0.4739, 0.4717, 0.4695, 0.4673, 0.4651, 0.4630,
    0.4608, 0.4587, 0.4566, 0.4545, 0.4525, 0.4505, 0.4484, 0.4464,
    0.4444, 0.4425, 0.4405, 0.4386, 0.4367, 0.4348, 0.4329, 0.4310,
    0.4292, 0.4274, 0.4255, 0.4237, 0.4219, 0.4202, 0.4184, 0.4167,
    0.4149, 0.4132, 0.4115, 0.4098, 0.4082, 0.4065, 0.4049, 0.4032,
    0.4016, 0.4000, 0.3984, 0.3968, 0.3953, 0.3937, 0.3922, 0.3906
};

// ============================================================================
// Softmax over a variable-length row (length = new_len ≤ MAX_SEQ_LEN)
// Uses same range-reduction exp as M4/M5.
// ============================================================================

static void softmax_variable(
    score_t scores[MAX_SEQ_LEN],
    attn_t  attn[MAX_SEQ_LEN],
    int     new_len
) {
#pragma HLS INLINE off

    // Find max over valid entries
    score_t mx = scores[0];
    for (int j = 1; j < MAX_SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
        if (j < new_len && scores[j] > mx) mx = scores[j];
    }

    // Compute exp with range reduction
    score_t ev[MAX_SEQ_LEN];
#pragma HLS ARRAY_PARTITION variable=ev complete
    score_t sum = 0;

    for (int j = 0; j < MAX_SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
        score_t e = 0;
        if (j < new_len) {
            score_t x = scores[j] - mx;
            if (x < -10) {
                e = 0;
            } else if (x == 0) {
                e = 1;
            } else {
                score_t ax = -x;
                int n = (int)ax; if (n > 10) n = 10;
                score_t f  = ax - (score_t)n;
                score_t f2 = f * f;
                score_t f3 = f2 * f;
                score_t ef = 1 - f + f2 / 2 - f3 / 6;
                if (ef < 0) ef = 0;
                e = EXP_INT_LUT[n] * ef;
                if (e < 0) e = 0;
            }
        }
        ev[j] = e;
        sum  += e;
    }

    // Normalise
    score_t recip;
    if      (sum < 0.01) recip = 100.0;
    else if (sum > 32.0) recip = 0.03125;
    else {
        score_t s100 = 100.0;
        int idx = (int)(sum * s100 - (score_t)1.0);
        if (idx < 0)   idx = 0;
        if (idx > 255) idx = 255;
        recip = RECIP_LUT[idx];
    }

    for (int j = 0; j < MAX_SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
        attn[j] = (j < new_len) ? (attn_t)(ev[j] * recip) : (attn_t)0;
    }
}

// ============================================================================
// Top-Level
// ============================================================================

void kv_cache_attention(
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
#pragma HLS INTERFACE s_axilite port=Q_token  bundle=control
#pragma HLS INTERFACE s_axilite port=K_token  bundle=control
#pragma HLS INTERFACE s_axilite port=V_token  bundle=control
#pragma HLS INTERFACE s_axilite port=K_cache  bundle=control
#pragma HLS INTERFACE s_axilite port=V_cache  bundle=control
#pragma HLS INTERFACE s_axilite port=Out      bundle=control
#pragma HLS INTERFACE s_axilite port=cache_len bundle=control
#pragma HLS INTERFACE s_axilite port=return   bundle=control

    int new_len = cache_len + 1;   // after we append this token

    // ------------------------------------------------------------------
    // Step 1: Append current K and V tokens to the cache
    // ------------------------------------------------------------------
    append_kv: for (int d = 0; d < D_MODEL; d++) {
#pragma HLS PIPELINE II=1
        K_cache[cache_len * D_MODEL + d] = K_token[d];
        V_cache[cache_len * D_MODEL + d] = V_token[d];
    }

    // ------------------------------------------------------------------
    // Step 2: Multi-head attention — one query token vs full cache
    // ------------------------------------------------------------------
    head_loop: for (int h = 0; h < NUM_HEADS; h++) {
#pragma HLS UNROLL factor=1

        int h_start = h * D_HEAD;

        // Extract Q head for current token  (D_HEAD values)
        qkv_t Q_h[D_HEAD];
        for (int d = 0; d < D_HEAD; d++) {
#pragma HLS PIPELINE II=1
            Q_h[d] = Q_token[h_start + d];
        }

        // Compute scores: Q_h · K_cache[j, h_start:h_start+D_HEAD] / scale
        score_t scores[MAX_SEQ_LEN];
#pragma HLS ARRAY_PARTITION variable=scores complete

        score_loop: for (int j = 0; j < MAX_SEQ_LEN; j++) {
            acc_t acc = 0;
            if (j < new_len) {
                for (int d = 0; d < D_HEAD; d++) {
#pragma HLS PIPELINE II=1
                    acc += (acc_t)Q_h[d] * (acc_t)K_cache[j * D_MODEL + h_start + d];
                }
                score_t s = (score_t)acc / SCALE_FACTOR;
                scores[j] = s;
            } else {
                scores[j] = (score_t)0;
            }
        }

        // Softmax over new_len entries
        attn_t attn[MAX_SEQ_LEN];
#pragma HLS ARRAY_PARTITION variable=attn complete
        softmax_variable(scores, attn, new_len);

        // Weighted sum of V cache: Out_h = attn · V_cache[:, h*D_HEAD:(h+1)*D_HEAD]
        out_dim: for (int d = 0; d < D_HEAD; d++) {
            output_t acc = 0;
            v_sum: for (int j = 0; j < MAX_SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
                if (j < new_len) {
                    acc += (output_t)attn[j] * (output_t)V_cache[j * D_MODEL + h_start + d];
                }
            }
            Out[h_start + d] = acc;
        }
    }
}
