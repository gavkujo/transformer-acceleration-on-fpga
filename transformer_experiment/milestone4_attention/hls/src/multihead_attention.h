/**
 * Multi-Head Attention Implementation  
 * 
 * Implements multi-head attention with 4 heads:
 * - Input: Q, K, V [32, 32] 
 * - Split into 4 heads of dimension 8 each
 * - Process each head sequentially (resource efficient)
 * - Concatenate outputs back to [32, 32]
 */

#ifndef MULTIHEAD_ATTENTION_H
#define MULTIHEAD_ATTENTION_H

#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_math.h>

// ============================================================================
// Multi-Head Configuration Parameters
// ============================================================================

#define SEQ_LEN 32        // Sequence length (number of tokens)
#define D_MODEL 32        // Model dimension (embedding size) 
#define NUM_HEADS 4       // Number of attention heads
#define D_HEAD 8          // Dimension per head (D_MODEL / NUM_HEADS)
#define SCALE_FACTOR 3    // sqrt(D_HEAD) = sqrt(8) ≈ 2.83, using 3

// Matrix sizes
#define TOTAL_QKV_SIZE (SEQ_LEN * D_MODEL)     // 32 * 32 = 1024
#define HEAD_QKV_SIZE (SEQ_LEN * D_HEAD)       // 32 * 8 = 256  
#define HEAD_SCORE_SIZE (SEQ_LEN * SEQ_LEN)    // 32 * 32 = 1024 (same for all heads)

// ============================================================================
// Data Types - WIDENED for multi-head to prevent overflow
// ============================================================================
// Overflow analysis for D_HEAD=8, INT8 inputs:
//   Dot product max: 8 × 64 × 64 = 32,768 → needs 16 integer bits
//   After /3 scale: 10,923 → needs 14 integer bits
//   Softmax shifted: [-10, 0] range → fine with 16 integer bits
//   Attn × V output: sum of 32 × [0,1] × [-64,63] = max ±64 → needs 8 integer bits

typedef ap_int<8> qkv_t;              // Q, K, V input data (INT8)
typedef ap_fixed<32, 18> acc_t;       // Accumulator: holds dot products up to ±131K
typedef ap_fixed<28, 16> score_t;     // Scores: holds scaled values up to ±32K
typedef ap_fixed<16, 2> attn_t;       // Attention weights: [0, 1] after softmax 
typedef ap_fixed<20, 10> output_t;    // Final output: weighted sum in ±512 range

// ============================================================================
// Function Declarations
// ============================================================================

/**
 * Single-head attention (reused 4 times)
 * Q_head, K_head, V_head: [SEQ_LEN, D_HEAD] = [32, 8]
 * Out_head: [SEQ_LEN, D_HEAD] = [32, 8] 
 */
void single_head_attention(
    const qkv_t* Q_head,     // [32, 8]
    const qkv_t* K_head,     // [32, 8] 
    const qkv_t* V_head,     // [32, 8]
    output_t* Out_head       // [32, 8]
);

/**
 * Extract head from full matrix
 * Extract columns [head_idx*D_HEAD : (head_idx+1)*D_HEAD] from input matrix
 */
void extract_head(
    const qkv_t* input,      // [SEQ_LEN, D_MODEL] = [32, 32]
    qkv_t* head,             // [SEQ_LEN, D_HEAD] = [32, 8] 
    int head_idx             // 0, 1, 2, or 3
);

/**
 * Insert head results back into full matrix  
 */
void insert_head(
    const output_t* head,    // [SEQ_LEN, D_HEAD] = [32, 8]
    output_t* output,        // [SEQ_LEN, D_MODEL] = [32, 32]
    int head_idx             // 0, 1, 2, or 3 
);

/**
 * Top-level multi-head attention function
 */
void multihead_attention(
    const qkv_t* Q,          // [SEQ_LEN, D_MODEL] = [32, 32]
    const qkv_t* K,          // [SEQ_LEN, D_MODEL] = [32, 32] 
    const qkv_t* V,          // [SEQ_LEN, D_MODEL] = [32, 32]
    output_t* Out            // [SEQ_LEN, D_MODEL] = [32, 32]
);

#endif // MULTIHEAD_ATTENTION_H