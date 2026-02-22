/**
 * Milestone 7: INT4 + Block-Sparse Attention
 *
 * Two optimizations over M6 (INT8 full-causal KV cache):
 *
 *  1. INT4 QUANTIZATION
 *     qkv_t: ap_int<8> → ap_int<4>  (range [-8, 7])
 *     BRAM savings: K/V cache halfed (512 bytes each vs 1 KB in M6)
 *     DSP savings:  4-bit multiplier fits in LUT or ½-DSP slice
 *     Max |dot product|: 8 loads × 8 × 8 = 512  → acc_t needs 10 integer bits
 *     Max |score|: 512 / 3 ≈ 171                → score_t needs 8 integer bits
 *
 *  2. BLOCK-SPARSE (SLIDING-WINDOW) ATTENTION
 *     Token t attends ONLY to tokens in [max(0, t-W+1), t] where W = WINDOW_SIZE = 8
 *     Compute: O(W × D_HEAD × NUM_HEADS) per token, constant regardless of context length
 *     vs M6:  O(t  × D_HEAD × NUM_HEADS) per token, grows with sequence length
 *     For t = 31: 8× fewer dot products than M6's full-causal attention
 *
 * Architecture: identical port map to M6 (drop-in replacement with narrower types).
 */

#ifndef INT4_SPARSE_ATTENTION_H
#define INT4_SPARSE_ATTENTION_H

#include <ap_int.h>
#include <ap_fixed.h>

// ============================================================================
// Configuration
// ============================================================================

#define MAX_SEQ_LEN   32     // maximum cached tokens
#define D_MODEL       32     // embedding dimension
#define NUM_HEADS      4     // parallel attention heads
#define D_HEAD         8     // D_MODEL / NUM_HEADS
#define SCALE_FACTOR   3     // ≈ sqrt(D_HEAD)  (same as M4/M5/M6)
#define WINDOW_SIZE    8     // block-sparse window width (W)

// Derived
#define CACHE_SIZE    (MAX_SEQ_LEN * D_MODEL)   // 1024 cache slots per K and V

// ============================================================================
// Types
// ============================================================================

// INT4  — narrowed from M6's INT8 (-64..63) to (-8..7)
typedef ap_int<4>          qkv_t;

// Accumulator: max |acc| = D_HEAD × 8 × 8 = 512 → needs ≥10 integer bits
typedef ap_fixed<20, 12>   acc_t;

// Score = acc / SCALE_FACTOR: max 512/3 ≈ 171 → needs ≥8 integer bits
typedef ap_fixed<20, 10>   score_t;

// Softmax output: always in [0, 1] — keep same width as M4/M5/M6
typedef ap_fixed<16,  2>   attn_t;

// Attention output per dimension: sum_{j} attn[j]*V[j] ∈ [-8, 8] → 5 integer bits
typedef ap_fixed<16,  6>   output_t;

// ============================================================================
// Top-Level Function
//
//  Called ONCE PER TOKEN during autoregressive generation.
//  Attends over a sliding window of the most recent WINDOW_SIZE tokens
//  (block-sparse causal mask).
//
//  Ports:
//    Q_token  [D_MODEL]              — INT4 query for the current token
//    K_token  [D_MODEL]              — INT4 key   for the current token  → appended to cache
//    V_token  [D_MODEL]              — INT4 value for the current token  → appended to cache
//    K_cache  [MAX_SEQ_LEN×D_MODEL]  — persistent K cache (BRAM, 512 bytes)
//    V_cache  [MAX_SEQ_LEN×D_MODEL]  — persistent V cache (BRAM, 512 bytes)
//    cache_len                       — tokens ALREADY in cache before this call
//    Out      [D_MODEL]              — attention output for current token
// ============================================================================

void int4_sparse_attention(
    const qkv_t   Q_token[D_MODEL],
    const qkv_t   K_token[D_MODEL],
    const qkv_t   V_token[D_MODEL],
    qkv_t         K_cache[CACHE_SIZE],
    qkv_t         V_cache[CACHE_SIZE],
    int           cache_len,
    output_t      Out[D_MODEL]
);

#endif // INT4_SPARSE_ATTENTION_H
