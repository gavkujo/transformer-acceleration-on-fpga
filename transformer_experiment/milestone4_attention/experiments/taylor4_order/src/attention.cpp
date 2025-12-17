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
// Helper: Softmax (2D - row-wise)
// ============================================================================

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
                // 4th order Taylor: e^x ≈ 1 + x + x²/2 + x³/6 + x⁴/24
                score_t x2 = shifted * shifted;
                score_t x3 = x2 * shifted;
                score_t x4 = x2 * x2;
                exp_approx = 1 + shifted + x2 / 2 + x3 / 6 + x4 / 24;
                if (exp_approx < 0) exp_approx = 0.0001;
            }
            
            exp_vals[j] = exp_approx;
            sum_exp += exp_approx;
        }
        
        // Step 3: Normalize by sum
        normalize: for (int j = 0; j < SEQ_LEN; j++) {
#pragma HLS PIPELINE II=1
            Attention[i * SEQ_LEN + j] = exp_vals[j] / sum_exp;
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
    const qkv_t* Q,      // [SEQ_LEN, D_MODEL] = [16, 32]
    const qkv_t* K,      // [SEQ_LEN, D_MODEL] = [16, 32]
    const qkv_t* V,      // [SEQ_LEN, D_MODEL] = [16, 32]
    output_t* Out        // [SEQ_LEN, D_MODEL] = [16, 32]
) {
    // AXI interfaces
#pragma HLS INTERFACE m_axi port=Q offset=slave bundle=gmem0 depth=512
#pragma HLS INTERFACE m_axi port=K offset=slave bundle=gmem1 depth=512
#pragma HLS INTERFACE m_axi port=V offset=slave bundle=gmem2 depth=512
#pragma HLS INTERFACE m_axi port=Out offset=slave bundle=gmem3 depth=512
    
    // Control interface
#pragma HLS INTERFACE s_axilite port=Q bundle=control
#pragma HLS INTERFACE s_axilite port=K bundle=control
#pragma HLS INTERFACE s_axilite port=V bundle=control
#pragma HLS INTERFACE s_axilite port=Out bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    
    // Local buffers for intermediate results
    score_t Scores[SCORE_SIZE];     // [16, 16] = 256 elements
    attn_t Attention[SCORE_SIZE];   // [16, 16] = 256 elements
    
    // Pipeline stages:
    // 1. Compute attention scores: Q × K^T
    compute_scores(Q, K, Scores);
    
    // 2. Apply softmax row-wise
    softmax_2d(Scores, Attention);
    
    // 3. Apply attention weights: Attention × V
    apply_attention(Attention, V, Out);
}
