/**
 * Single Attention Head - Header
 * 
 * Implements: Attention(Q, K, V) = softmax(Q × K^T / sqrt(d_k)) × V
 * 
 * Scaled configuration:
 * - SEQ_LEN: 32 tokens (doubled from 16)
 * - D_MODEL: 32 dimensions
 * - Scale factor: sqrt(32) ≈ 5.66 (we'll use 6 for simplicity)
 */

#ifndef ATTENTION_H
#define ATTENTION_H

#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_math.h>

// ============================================================================
// Configuration Parameters
// ============================================================================

#define SEQ_LEN 32        // Sequence length (number of tokens) - SCALED UP
#define D_MODEL 32        // Model dimension (embedding size)
#define SCALE_FACTOR 6    // sqrt(D_MODEL) ≈ 5.66, rounded to 6

// ============================================================================
// Data Types
// ============================================================================

// Input: INT8 for Q, K, V matrices (quantized)
typedef ap_int<8> qkv_t;

// Intermediate: Fixed-point for matmul results and softmax
// ap_fixed<W, I>: W total bits, I integer bits
typedef ap_fixed<32, 16> score_t;    // Attention scores (Q×K^T)
typedef ap_fixed<32, 16> attn_t;     // Attention weights (post-softmax)
typedef ap_fixed<32, 16> output_t;   // Output values

// Accumulator for matmul
typedef ap_int<32> acc_t;

// ============================================================================
// Matrix Dimensions
// ============================================================================

// Q: [SEQ_LEN, D_MODEL]
// K: [SEQ_LEN, D_MODEL]  
// V: [SEQ_LEN, D_MODEL]
// Scores: [SEQ_LEN, SEQ_LEN] = Q × K^T
// Attention: [SEQ_LEN, SEQ_LEN] = softmax(Scores)
// Output: [SEQ_LEN, D_MODEL] = Attention × V

#define TOTAL_QKV_SIZE (SEQ_LEN * D_MODEL)
#define SCORE_SIZE (SEQ_LEN * SEQ_LEN)

// ============================================================================
// Function Declarations
// ============================================================================

/**
 * Top-level attention function
 */
void attention(
    const qkv_t* Q,      // [SEQ_LEN, D_MODEL]
    const qkv_t* K,      // [SEQ_LEN, D_MODEL]
    const qkv_t* V,      // [SEQ_LEN, D_MODEL]
    output_t* Out        // [SEQ_LEN, D_MODEL]
);

/**
 * Q × K^T matmul: Compute attention scores
 * Q: [SEQ_LEN, D_MODEL]
 * K^T: [D_MODEL, SEQ_LEN] (K transposed)
 * Result: [SEQ_LEN, SEQ_LEN]
 */
void compute_scores(
    const qkv_t* Q,
    const qkv_t* K,
    score_t* Scores
);

/**
 * Softmax over each row of scores
 * Input: [SEQ_LEN, SEQ_LEN]
 * Output: [SEQ_LEN, SEQ_LEN]
 */
void softmax_2d(
    const score_t* Scores,
    attn_t* Attention
);

/**
 * Attention × V matmul: Compute final output
 * Attention: [SEQ_LEN, SEQ_LEN]
 * V: [SEQ_LEN, D_MODEL]
 * Result: [SEQ_LEN, D_MODEL]
 */
void apply_attention(
    const attn_t* Attention,
    const qkv_t* V,
    output_t* Out
);

#endif // ATTENTION_H
