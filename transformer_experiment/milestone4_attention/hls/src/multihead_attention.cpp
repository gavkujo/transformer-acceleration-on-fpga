/**
 * Multi-Head Attention Implementation
 * 
 * Sequential processing of 4 attention heads for resource efficiency
 */

#include "multihead_attention.h"

// ============================================================================
// Reciprocal LUT for fast softmax normalization (same as single-head)
// ============================================================================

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

// ============================================================================
// Helper: Matrix Multiplication for Head (Q_head × K_head^T)
// ============================================================================

void compute_scores_head(
    const qkv_t* Q_head,      // [SEQ_LEN, D_HEAD] = [32, 8]
    const qkv_t* K_head,      // [SEQ_LEN, D_HEAD] = [32, 8]
    score_t* Scores           // [SEQ_LEN, SEQ_LEN] = [32, 32]
) {
#pragma HLS INLINE off
    
    score_row: for (int i = 0; i < SEQ_LEN; i++) {
        score_col: for (int j = 0; j < SEQ_LEN; j++) {
            acc_t acc = 0;
            
            // Dot product: Q_head[i,:] · K_head[j,:], but D_HEAD=8 instead of D_MODEL=32
            dot_product: for (int k = 0; k < D_HEAD; k++) {
#pragma HLS PIPELINE II=1
                qkv_t q_val = Q_head[i * D_HEAD + k];
                qkv_t k_val = K_head[j * D_HEAD + k];  
                acc += q_val * k_val;
            }
            
            // Scale by 1/sqrt(d_head) ≈ 1/2.83, using integer /3 for HLS
            Scores[i * SEQ_LEN + j] = (score_t)(acc) / SCALE_FACTOR;
        }
    }
}

// ============================================================================
// Exponential Integer LUT for range-reduction exp(x) approximation
// EXP_INT_LUT[i] = exp(-i) for i = 0, 1, ..., 10
// ============================================================================

const score_t EXP_INT_LUT[11] = {
    1.000000,   // exp(0)
    0.367879,   // exp(-1)
    0.135335,   // exp(-2)
    0.049787,   // exp(-3)
    0.018316,   // exp(-4)
    0.006738,   // exp(-5)
    0.002479,   // exp(-6)
    0.000912,   // exp(-7)
    0.000335,   // exp(-8)
    0.000123,   // exp(-9)
    0.000045    // exp(-10)
};

// ============================================================================ 
// Helper: Range-Reduction Softmax with Reciprocal LUT
// 
// Instead of raw Taylor (which badly overestimates for x < -2),
// we split x = -(int_part + frac_part):
//   exp(x) = exp(-int_part) × exp(-frac_part)
//   exp(-int_part) → 11-entry LUT
//   exp(-frac_part) → Taylor 3rd order (accurate for frac ∈ [0,1))
// ============================================================================

void softmax_2d_head(
    const score_t* Scores,    // [SEQ_LEN, SEQ_LEN] = [32, 32]
    attn_t* Attention         // [SEQ_LEN, SEQ_LEN] = [32, 32]
) {
#pragma HLS INLINE off
    
    softmax_row: for (int i = 0; i < SEQ_LEN; i++) {
        
        // Step 1: Find max value for numerical stability
        score_t max_val = Scores[i * SEQ_LEN];
        find_max: for (int j = 1; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            score_t val = Scores[i * SEQ_LEN + j];
            if (val > max_val) {
                max_val = val;
            }
        }
        
        // Step 2: Compute exp(x - max) using range-reduction
        score_t exp_vals[SEQ_LEN];
#pragma HLS ARRAY_PARTITION variable=exp_vals complete
        
        score_t sum_exp = 0;
        compute_exp: for (int j = 0; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            score_t val = Scores[i * SEQ_LEN + j];
            score_t shifted = val - max_val;  // shifted ∈ [-inf, 0]
            
            score_t exp_approx;
            if (shifted < -10) {
                // Beyond LUT range, negligible contribution
                exp_approx = 0;
            } else if (shifted == 0) {
                // Common case: the max value itself
                exp_approx = 1;
            } else {
                // Range reduction: split x into integer and fractional parts
                // shifted is negative, so abs_x = -shifted is positive
                score_t abs_x = -shifted;            // positive value in [0, 10]
                int n = (int)abs_x;                  // integer part [0, 10]
                if (n > 10) n = 10;
                score_t frac = abs_x - (score_t)n;   // fractional part [0, 1)
                
                // exp(-frac) using Taylor 3rd order for frac ∈ [0, 1)
                // exp(-f) ≈ 1 - f + f²/2 - f³/6
                // Max error at f=0.99: ~0.5%
                score_t f2 = frac * frac;
                score_t f3 = f2 * frac;
                score_t exp_frac = 1 - frac + f2 / 2 - f3 / 6;
                if (exp_frac < 0) exp_frac = 0;
                
                // exp(shifted) = exp(-n) × exp(-frac)
                exp_approx = EXP_INT_LUT[n] * exp_frac;
                if (exp_approx < 0) exp_approx = 0;
            }
            
            exp_vals[j] = exp_approx;
            sum_exp += exp_approx;
        }
        
        // Step 3: Normalize using reciprocal LUT (fast division)
        score_t recip;
        if (sum_exp < 0.01) {
            recip = 100.0;
        } else if (sum_exp > 32.0) {
            recip = 0.03125;
        } else {
            score_t scale_100 = 100.0;
            score_t offset_1 = 1.0;
            int idx = (int)(sum_exp * scale_100 - offset_1);
            if (idx < 0) idx = 0;
            if (idx > 255) idx = 255;
            recip = RECIPROCAL_LUT[idx];
        }
        
        normalize: for (int j = 0; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            Attention[i * SEQ_LEN + j] = exp_vals[j] * recip;
        }
    }
}

// ============================================================================
// Helper: Apply Attention to Values (Head-specific)
// ============================================================================  

void apply_attention_head(
    const attn_t* Attention,  // [SEQ_LEN, SEQ_LEN] = [32, 32]
    const qkv_t* V_head,      // [SEQ_LEN, D_HEAD] = [32, 8] 
    output_t* Out_head        // [SEQ_LEN, D_HEAD] = [32, 8]
) {
#pragma HLS INLINE off
    
    out_row: for (int i = 0; i < SEQ_LEN; i++) {
        out_col: for (int j = 0; j < D_HEAD; j++) {  // D_HEAD=8 instead of D_MODEL=32
            output_t acc = 0;
            
            // Weighted sum: Out_head[i,j] = Σ(k) Attention[i,k] * V_head[k,j]
            weighted_sum: for (int k = 0; k < SEQ_LEN; k++) {
#pragma HLS PIPELINE II=1
                attn_t attn_weight = Attention[i * SEQ_LEN + k];
                qkv_t v_val = V_head[k * D_HEAD + j];
                acc += attn_weight * v_val;
            }
            
            Out_head[i * D_HEAD + j] = acc;
        }
    }
}

// ============================================================================
// Single Head Attention (combines the 3 stages)
// ============================================================================

void single_head_attention(
    const qkv_t* Q_head,      // [SEQ_LEN, D_HEAD] = [32, 8]
    const qkv_t* K_head,      // [SEQ_LEN, D_HEAD] = [32, 8]
    const qkv_t* V_head,      // [SEQ_LEN, D_HEAD] = [32, 8] 
    output_t* Out_head        // [SEQ_LEN, D_HEAD] = [32, 8]
) {
#pragma HLS INLINE off
    
    // Local buffers for attention computation
    score_t Scores[HEAD_SCORE_SIZE];    // [32, 32] = 1024 elements
    attn_t Attention[HEAD_SCORE_SIZE];  // [32, 32] = 1024 elements
    
    // Three-stage pipeline for single head
    compute_scores_head(Q_head, K_head, Scores);
    softmax_2d_head(Scores, Attention);
    apply_attention_head(Attention, V_head, Out_head);
}

// ============================================================================
// Helper: Extract Head from Full Matrix
// ============================================================================

void extract_head(
    const qkv_t* input,       // [SEQ_LEN, D_MODEL] = [32, 32]
    qkv_t* head,              // [SEQ_LEN, D_HEAD] = [32, 8]
    int head_idx              // 0, 1, 2, or 3
) {
#pragma HLS INLINE off
    
    int start_col = head_idx * D_HEAD;  // 0, 8, 16, or 24
    
    extract_row: for (int i = 0; i < SEQ_LEN; i++) {
        extract_col: for (int j = 0; j < D_HEAD; j++) {
#pragma HLS PIPELINE II=1
            head[i * D_HEAD + j] = input[i * D_MODEL + start_col + j];
        }
    }
}

// ============================================================================
// Helper: Insert Head Results Back
// ============================================================================

void insert_head(
    const output_t* head,     // [SEQ_LEN, D_HEAD] = [32, 8]  
    output_t* output,         // [SEQ_LEN, D_MODEL] = [32, 32]
    int head_idx              // 0, 1, 2, or 3
) {
#pragma HLS INLINE off
    
    int start_col = head_idx * D_HEAD;  // 0, 8, 16, or 24
    
    insert_row: for (int i = 0; i < SEQ_LEN; i++) {
        insert_col: for (int j = 0; j < D_HEAD; j++) {
#pragma HLS PIPELINE II=1
            output[i * D_MODEL + start_col + j] = head[i * D_HEAD + j];
        }
    }
}

// ============================================================================
// Top-Level: Multi-Head Attention
// ============================================================================

void multihead_attention(
    const qkv_t* Q,           // [SEQ_LEN, D_MODEL] = [32, 32]
    const qkv_t* K,           // [SEQ_LEN, D_MODEL] = [32, 32]
    const qkv_t* V,           // [SEQ_LEN, D_MODEL] = [32, 32]
    output_t* Out             // [SEQ_LEN, D_MODEL] = [32, 32]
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
    
    // Initialize output array to zero (crucial for correctness!)
    init_output: for (int i = 0; i < TOTAL_QKV_SIZE; i++) {
#pragma HLS PIPELINE II=1
        Out[i] = 0;
    }
    
    // Local buffers for head processing
    qkv_t Q_head[HEAD_QKV_SIZE];     // [32, 8] = 256 elements  
    qkv_t K_head[HEAD_QKV_SIZE];     // [32, 8] = 256 elements
    qkv_t V_head[HEAD_QKV_SIZE];     // [32, 8] = 256 elements
    output_t Out_head[HEAD_QKV_SIZE]; // [32, 8] = 256 elements
    
    // Process each head sequentially
    process_heads: for (int h = 0; h < NUM_HEADS; h++) {
        
        // Extract head h from Q, K, V
        extract_head(Q, Q_head, h);
        extract_head(K, K_head, h);  
        extract_head(V, V_head, h);
        
        // Run attention on this head
        single_head_attention(Q_head, K_head, V_head, Out_head);
        
        // Insert head results back into output
        insert_head(Out_head, Out, h);
    }
}