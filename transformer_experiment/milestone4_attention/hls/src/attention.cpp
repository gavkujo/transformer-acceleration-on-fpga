/**
 * Single Attention Head - Implementation
 * 
 * Implements scaled dot-product attention:
 * Attention(Q, K, V) = softmax(Q × K^T / sqrt(d_k)) × V
 * 
 * For tiny config: 16 tokens × 32 dimensions
 */

#include "attention.h"
#include <hls_math.h>

// ============================================================================
// Helper: Compute Q × K^T (Attention Scores)
// ============================================================================

void compute_scores(
    const qkv_t* Q,      // [SEQ_LEN, D_MODEL] = [16, 32]
    const qkv_t* K,      // [SEQ_LEN, D_MODEL] = [16, 32]
    score_t* Scores      // [SEQ_LEN, SEQ_LEN] = [16, 16]
) {
#pragma HLS INLINE off
    
    // Q × K^T: For each query token, compute dot product with all key tokens
    score_row: for (int i = 0; i < SEQ_LEN; i++) {
        score_col: for (int j = 0; j < SEQ_LEN; j++) {
            
            acc_t acc = 0;
            
            // Dot product: Q[i,:] · K[j,:]
            dot_product: for (int k = 0; k < D_MODEL; k++) {
#pragma HLS PIPELINE II=1
                qkv_t q_val = Q[i * D_MODEL + k];
                qkv_t k_val = K[j * D_MODEL + k];
                acc += q_val * k_val;
            }
            
            // Scale by 1/sqrt(d_k) and convert to fixed-point
            // Using integer division for simplicity: acc / SCALE_FACTOR
            Scores[i * SEQ_LEN + j] = (score_t)(acc) / SCALE_FACTOR;
        }
    }
}

// ============================================================================
// Helper: Softmax (2D - row-wise) with Reciprocal LUT Optimization
// ============================================================================

// Reciprocal LUT for fast division (1/x for x ∈ [0.01, 32])
// Covers typical range of sum_exp after softmax
// 256 entries with 0.125 spacing: idx = sum_exp * 8
const score_t RECIPROCAL_LUT[256] = {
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

void softmax_2d(
    const score_t* Scores,    // [SEQ_LEN, SEQ_LEN]
    attn_t* Attention         // [SEQ_LEN, SEQ_LEN]
) {
#pragma HLS INLINE off
    
    // Apply softmax to each row independently
    softmax_row: for (int i = 0; i < SEQ_LEN; i++) {
        
        // Step 1: Find max value in row (for numerical stability)
        score_t max_val = Scores[i * SEQ_LEN];
        find_max: for (int j = 1; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            score_t val = Scores[i * SEQ_LEN + j];
            if (val > max_val) {
                max_val = val;
            }
        }
        
        // Step 2: Compute exp(x - max) for each element
        score_t exp_vals[SEQ_LEN];
#pragma HLS ARRAY_PARTITION variable=exp_vals complete
        
        score_t sum_exp = 0;
        compute_exp: for (int j = 0; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            score_t val = Scores[i * SEQ_LEN + j];
            score_t shifted = val - max_val;
            
            // Use hls::expf for exp() - approximate for now
            // For simplicity, use linear approximation: e^x ≈ 1 + x (for small x)
            // Better: use hls::exp or lookup table
            score_t exp_approx;
            if (shifted < -10) {
                exp_approx = 0.0001;  // Very small
            } else if (shifted > 10) {
                exp_approx = 1000;    // Very large (shouldn't happen after max subtraction)
            } else {
                // Simple approximation: e^x ≈ 1 + x + x^2/2
                exp_approx = 1 + shifted + (shifted * shifted) / 2;
                if (exp_approx < 0) exp_approx = 0.0001;
            }
            
            exp_vals[j] = exp_approx;
            sum_exp += exp_approx;
        }
        
        // Step 3: Normalize using reciprocal LUT (faster than division)
        // Map sum_exp ∈ [0.01, 32] to LUT index [0, 255]
        score_t recip;
        if (sum_exp < 0.01) {
            recip = 100.0;  // Clamp very small sums
        } else if (sum_exp > 32.0) {
            recip = 0.03125;  // 1/32 for large sums
        } else {
            // LUT mapping: LUT[i] = 1/(0.01*(i+1))
            // For sum_exp = x, we need i = 100*x - 1
            score_t scale_factor = 100.0;
            score_t offset = 1.0;
            int idx = (int)(sum_exp * scale_factor - offset);
            if (idx < 0) idx = 0;
            if (idx > 255) idx = 255;
            recip = RECIPROCAL_LUT[idx];
        }
        
        normalize: for (int j = 0; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            Attention[i * SEQ_LEN + j] = exp_vals[j] * recip;  // Multiply instead of divide
        }
    }
}

// ============================================================================
// Helper: Attention × V (Apply Attention Weights)
// ============================================================================

void apply_attention(
    const attn_t* Attention,  // [SEQ_LEN, SEQ_LEN] = [16, 16]
    const qkv_t* V,           // [SEQ_LEN, D_MODEL] = [16, 32]
    output_t* Out             // [SEQ_LEN, D_MODEL] = [16, 32]
) {
#pragma HLS INLINE off
    
    // For each output position
    out_row: for (int i = 0; i < SEQ_LEN; i++) {
        out_col: for (int j = 0; j < D_MODEL; j++) {
            
            output_t acc = 0;
            
            // Weighted sum: Out[i,j] = Σ(k) Attention[i,k] * V[k,j]
            weighted_sum: for (int k = 0; k < SEQ_LEN; k++) {
#pragma HLS PIPELINE II=1
                attn_t attn_weight = Attention[i * SEQ_LEN + k];
                qkv_t v_val = V[k * D_MODEL + j];
                acc += attn_weight * v_val;
            }
            
            Out[i * D_MODEL + j] = acc;
        }
    }
}

// ============================================================================
// Top-Level: Attention Function
// ============================================================================

void attention(
    const qkv_t* Q,      // [SEQ_LEN, D_MODEL] = [32, 32]
    const qkv_t* K,      // [SEQ_LEN, D_MODEL] = [32, 32]
    const qkv_t* V,      // [SEQ_LEN, D_MODEL] = [32, 32]
    output_t* Out        // [SEQ_LEN, D_MODEL] = [32, 32]
) {
    // AXI interfaces
#pragma HLS INTERFACE m_axi port=Q offset=slave bundle=gmem0 depth=1024
#pragma HLS INTERFACE m_axi port=K offset=slave bundle=gmem1 depth=1024
#pragma HLS INTERFACE m_axi port=V offset=slave bundle=gmem2 depth=1024
#pragma HLS INTERFACE m_axi port=Out offset=slave bundle=gmem3 depth=1024
    
    // Control interface
#pragma HLS INTERFACE s_axilite port=Q bundle=control
#pragma HLS INTERFACE s_axilite port=K bundle=control
#pragma HLS INTERFACE s_axilite port=V bundle=control
#pragma HLS INTERFACE s_axilite port=Out bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    
    // Local buffers for intermediate results
    score_t Scores[SCORE_SIZE];     // [32, 32] = 1024 elements
    attn_t Attention[SCORE_SIZE];   // [32, 32] = 1024 elements
    
    // Pipeline stages:
    // 1. Compute attention scores: Q × K^T
    compute_scores(Q, K, Scores);
    
    // 2. Apply softmax row-wise
    softmax_2d(Scores, Attention);
    
    // 3. Apply attention weights: Attention × V
    apply_attention(Attention, V, Out);
}
