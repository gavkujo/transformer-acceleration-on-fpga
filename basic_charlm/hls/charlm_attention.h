#ifndef CHARLM_ATTENTION_H
#define CHARLM_ATTENTION_H

#include <ap_int.h>
#include <ap_fixed.h>

// Model dimensions
#define D_MODEL     256
#define N_HEADS     8
#define D_HEAD      32
#define WINDOW_SIZE 64          // Number of past tokens each token attends to
#define SCALE_FACTOR 6           // Approx sqrt(D_HEAD) = 5.66 → 6

// Cache size = window * model dimension
#define CACHE_SIZE (WINDOW_SIZE * D_MODEL)

// Data types
typedef ap_int<8>                 qkv_t;      // Q, K, V are INT8
typedef ap_fixed<32,16>            acc_t;      // Accumulator (dot product)
typedef ap_fixed<16,8>             score_t;    // Attention scores (before softmax)
typedef ap_fixed<16,2>             attn_t;     // Attention weights (after softmax)
typedef ap_fixed<16,8>             output_t;   // Final output (8 integer bits, range -128..127)

// Top-level function (auto-regressive step)
void charlm_attention(
    const qkv_t  Q_token[D_MODEL],
    const qkv_t  K_token[D_MODEL],
    const qkv_t  V_token[D_MODEL],
    qkv_t        K_cache[CACHE_SIZE],   // circular buffer
    qkv_t        V_cache[CACHE_SIZE],   // circular buffer
    int          cache_len,              // total tokens seen so far
    output_t     Out[D_MODEL]
);

#endif