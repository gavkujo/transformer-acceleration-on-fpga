#include "charlm_attention.h"
#include <hls_math.h>

// ----------------------------------------------------------------------------
// LUTs for softmax
// ----------------------------------------------------------------------------

static const score_t EXP_INT_LUT[11] = {
    1.000000f, 0.367879f, 0.135335f, 0.049787f, 0.018316f,
    0.006738f, 0.002479f, 0.000912f, 0.000335f, 0.000123f, 0.000045f
};

static const score_t RECIP_LUT[256] = {
    4.000000f, 2.000000f, 1.333333f, 1.000000f, 0.800000f, 0.666667f, 0.571429f, 0.500000f,
    0.444444f, 0.400000f, 0.363636f, 0.333333f, 0.307692f, 0.285714f, 0.266667f, 0.250000f,
    0.235294f, 0.222222f, 0.210526f, 0.200000f, 0.190476f, 0.181818f, 0.173913f, 0.166667f,
    0.160000f, 0.153846f, 0.148148f, 0.142857f, 0.137931f, 0.133333f, 0.129032f, 0.125000f,
    0.121212f, 0.117647f, 0.114286f, 0.111111f, 0.108108f, 0.105263f, 0.102564f, 0.100000f,
    0.097561f, 0.095238f, 0.093023f, 0.090909f, 0.088889f, 0.086957f, 0.085106f, 0.083333f,
    0.081633f, 0.080000f, 0.078431f, 0.076923f, 0.075472f, 0.074074f, 0.072727f, 0.071429f,
    0.070175f, 0.068966f, 0.067797f, 0.066667f, 0.065574f, 0.064516f, 0.063492f, 0.062500f,
    0.061538f, 0.060606f, 0.059701f, 0.058824f, 0.057971f, 0.057143f, 0.056338f, 0.055556f,
    0.054795f, 0.054054f, 0.053333f, 0.052632f, 0.051948f, 0.051282f, 0.050633f, 0.050000f,
    0.049383f, 0.048780f, 0.048193f, 0.047619f, 0.047059f, 0.046512f, 0.045977f, 0.045455f,
    0.044944f, 0.044444f, 0.043956f, 0.043478f, 0.043011f, 0.042553f, 0.042105f, 0.041667f,
    0.041237f, 0.040816f, 0.040404f, 0.040000f, 0.039604f, 0.039216f, 0.038835f, 0.038462f,
    0.038095f, 0.037736f, 0.037383f, 0.037037f, 0.036697f, 0.036364f, 0.036036f, 0.035714f,
    0.035398f, 0.035088f, 0.034783f, 0.034483f, 0.034188f, 0.033898f, 0.033613f, 0.033333f,
    0.033058f, 0.032787f, 0.032520f, 0.032258f, 0.032000f, 0.031746f, 0.031496f, 0.031250f,
    0.031008f, 0.030769f, 0.030534f, 0.030303f, 0.030075f, 0.029851f, 0.029630f, 0.029412f,
    0.029197f, 0.028986f, 0.028777f, 0.028571f, 0.028369f, 0.028169f, 0.027972f, 0.027778f,
    0.027586f, 0.027397f, 0.027211f, 0.027027f, 0.026846f, 0.026667f, 0.026490f, 0.026316f,
    0.026144f, 0.025974f, 0.025806f, 0.025641f, 0.025478f, 0.025316f, 0.025157f, 0.025000f,
    0.024845f, 0.024691f, 0.024540f, 0.024390f, 0.024242f, 0.024096f, 0.023952f, 0.023810f,
    0.023669f, 0.023529f, 0.023392f, 0.023256f, 0.023121f, 0.022989f, 0.022857f, 0.022727f,
    0.022599f, 0.022472f, 0.022346f, 0.022222f, 0.022099f, 0.021978f, 0.021858f, 0.021739f,
    0.021622f, 0.021505f, 0.021390f, 0.021277f, 0.021164f, 0.021053f, 0.020942f, 0.020833f,
    0.020725f, 0.020619f, 0.020513f, 0.020408f, 0.020305f, 0.020202f, 0.020101f, 0.020000f,
    0.019900f, 0.019802f, 0.019704f, 0.019608f, 0.019512f, 0.019417f, 0.019324f, 0.019231f,
    0.019139f, 0.019048f, 0.018957f, 0.018868f, 0.018779f, 0.018692f, 0.018605f, 0.018519f,
    0.018433f, 0.018349f, 0.018265f, 0.018182f, 0.018100f, 0.018018f, 0.017937f, 0.017857f,
    0.017778f, 0.017699f, 0.017621f, 0.017544f, 0.017467f, 0.017391f, 0.017316f, 0.017241f,
    0.017167f, 0.017094f, 0.017021f, 0.016949f, 0.016878f, 0.016807f, 0.016736f, 0.016667f,
    0.016598f, 0.016529f, 0.016461f, 0.016393f, 0.016327f, 0.016260f, 0.016194f, 0.016129f,
    0.016064f, 0.016000f, 0.015936f, 0.015873f, 0.015810f, 0.015748f, 0.015686f, 0.015625f
};

// ----------------------------------------------------------------------------
// Softmax for a window of scores (len <= WINDOW_SIZE)
// ----------------------------------------------------------------------------
static void softmax_window(
    const score_t scores[WINDOW_SIZE],
    attn_t        attn[WINDOW_SIZE],
    int           len)
{
#pragma HLS INLINE off

    score_t exp_vals[WINDOW_SIZE];
    #pragma HLS ARRAY_PARTITION variable=exp_vals complete

    // Find maximum
    score_t max_val = scores[0];
    for (int i = 1; i < len; i++) {
        #pragma HLS PIPELINE II=1
        if (scores[i] > max_val) max_val = scores[i];
    }

    // Compute exp(score - max) using range reduction
    score_t sum = 0;
    for (int i = 0; i < len; i++) {
        #pragma HLS PIPELINE II=1
        score_t x = scores[i] - max_val;   // x <= 0

        score_t e;
        if (x < -10) {
            e = 0;
        } else if (x == 0) {
            e = 1;
        } else {
            score_t ax = -x;                // ax in (0, 10]
            int n = (int)ax;
            if (n > 10) n = 10;
            score_t f = ax - (score_t)n;     // fractional part
            score_t f2 = f * f;
            score_t f3 = f2 * f;
            score_t ef = 1 - f + f2 / 2 - f3 / 6;
            if (ef < 0) ef = 0;
            e = EXP_INT_LUT[n] * ef;
            if (e < 0) e = 0;
        }
        exp_vals[i] = e;
        sum += e;
    }

    // Normalise using reciprocal LUT
    score_t recip;
    if (sum < (score_t)0.25) {
        recip = (score_t)4.0;
    } else if (sum > (score_t)WINDOW_SIZE) {
        recip = (score_t)1 / (score_t)WINDOW_SIZE;
    } else {
        // idx = floor(sum * 4) - 1   (since step = 0.25)
        int idx = (int)(sum * (score_t)4) - 1;
        if (idx < 0) idx = 0;
        if (idx > 255) idx = 255;
        recip = RECIP_LUT[idx];
    }

    for (int i = 0; i < len; i++) {
        #pragma HLS PIPELINE II=1
        attn[i] = exp_vals[i] * recip;
    }
    for (int i = len; i < WINDOW_SIZE; i++) {
        attn[i] = 0;
    }
}

// ----------------------------------------------------------------------------
// Top‑level attention step
// ----------------------------------------------------------------------------
void charlm_attention(
    const qkv_t  Q_token[D_MODEL],
    const qkv_t  K_token[D_MODEL],
    const qkv_t  V_token[D_MODEL],
    qkv_t        K_cache[CACHE_SIZE],
    qkv_t        V_cache[CACHE_SIZE],
    int          cache_len,
    output_t     Out[D_MODEL])
{
#pragma HLS INTERFACE m_axi port=Q_token   offset=slave bundle=gmem0
#pragma HLS INTERFACE m_axi port=K_token   offset=slave bundle=gmem1
#pragma HLS INTERFACE m_axi port=V_token   offset=slave bundle=gmem2
#pragma HLS INTERFACE m_axi port=K_cache   offset=slave bundle=gmem3
#pragma HLS INTERFACE m_axi port=V_cache   offset=slave bundle=gmem4
#pragma HLS INTERFACE m_axi port=Out       offset=slave bundle=gmem5
#pragma HLS INTERFACE s_axilite port=cache_len bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    int write_idx = cache_len % WINDOW_SIZE;

    // Append current K/V to cache
    for (int i = 0; i < D_MODEL; i++) {
#pragma HLS PIPELINE II=1
        K_cache[write_idx * D_MODEL + i] = K_token[i];
        V_cache[write_idx * D_MODEL + i] = V_token[i];
    }

    // Number of tokens currently in cache
    int stored = (cache_len + 1 < WINDOW_SIZE) ? (cache_len + 1) : WINDOW_SIZE;

    // Determine index of oldest token in window
    int start_idx;
    if (cache_len + 1 <= WINDOW_SIZE) {
        start_idx = 0;
    } else {
        start_idx = (write_idx + 1) % WINDOW_SIZE;
    }

    // Per-head buffers
    qkv_t   Q_h[D_HEAD];
    score_t scores[WINDOW_SIZE];
    attn_t  attn[WINDOW_SIZE];
#pragma HLS ARRAY_PARTITION variable=Q_h   complete
#pragma HLS ARRAY_PARTITION variable=scores complete
#pragma HLS ARRAY_PARTITION variable=attn  complete

    output_t Out_h[N_HEADS][D_HEAD];
#pragma HLS ARRAY_PARTITION variable=Out_h complete dim=1

    // Process each head
    for (int h = 0; h < N_HEADS; h++) {
#pragma HLS UNROLL

        int h_offset = h * D_HEAD;

        // Extract Q head
        for (int d = 0; d < D_HEAD; d++) {
#pragma HLS PIPELINE II=1
            Q_h[d] = Q_token[h_offset + d];
        }

        // Compute scores for all tokens in the window
        for (int w = 0; w < stored; w++) {
#pragma HLS PIPELINE II=1
            int phys_idx = (start_idx + w) % WINDOW_SIZE;
            acc_t dot = 0;
            for (int d = 0; d < D_HEAD; d++) {
#pragma HLS UNROLL
                dot += (acc_t)Q_h[d] * (acc_t)K_cache[phys_idx * D_MODEL + h_offset + d];
            }
            scores[w] = dot / SCALE_FACTOR;
        }

        // Softmax over the window
        softmax_window(scores, attn, stored);

        // Weighted sum of V
        for (int d = 0; d < D_HEAD; d++) {
#pragma HLS PIPELINE II=1
            acc_t acc = 0;
            for (int w = 0; w < stored; w++) {
                int phys_idx = (start_idx + w) % WINDOW_SIZE;
                acc += (acc_t)attn[w] * (acc_t)V_cache[phys_idx * D_MODEL + h_offset + d];
            }
            Out_h[h][d] = acc;
        }
    }

    // Concatenate heads into output
    for (int h = 0; h < N_HEADS; h++) {
        for (int d = 0; d < D_HEAD; d++) {
#pragma HLS PIPELINE II=1
            Out[h * D_HEAD + d] = Out_h[h][d];
        }
    }
}