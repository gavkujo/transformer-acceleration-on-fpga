/**
 * Milestone 6: Multi-Head Attention with On-Chip KV Cache
 *
 * Key difference from M4/M5:
 *   M4/M5 → process a FULL [SEQ_LEN, D_MODEL] Q/K/V matrix at once (batch mode)
 *   M6    → process ONE token at a time (autoregressive mode)
 *             - append new K[t], V[t] to on-chip BRAM cache
 *             - current query Q[t] attends over all cached tokens 0..t
 *             - output is [D_MODEL] for just the current token
 *
 * This is how real transformer INFERENCE works (GPT generation, etc.).
 * BRAM budget: 2 × MAX_SEQ_LEN × D_MODEL × 8 bits = 2 × 32 × 32 = 2 KB → trivial
 */

#ifndef KV_CACHE_ATTENTION_H
#define KV_CACHE_ATTENTION_H

#include <ap_int.h>
#include <ap_fixed.h>

// ============================================================================
// Configuration
// ============================================================================

#define MAX_SEQ_LEN  32      // maximum tokens we can cache
#define D_MODEL      32      // embedding dimension
#define NUM_HEADS     4      // attention heads
#define D_HEAD        8      // D_MODEL / NUM_HEADS
#define SCALE_FACTOR  3      // ≈ sqrt(D_HEAD) = sqrt(8)

// Derived
#define CACHE_SIZE   (MAX_SEQ_LEN * D_MODEL)   // 1024 — K and V cache each

// ============================================================================
// Types  (same widened types proven correct in M4/M5)
// ============================================================================

typedef ap_int<8>          qkv_t;
typedef ap_fixed<32, 18>   acc_t;
typedef ap_fixed<28, 16>   score_t;
typedef ap_fixed<16,  2>   attn_t;
typedef ap_fixed<20, 10>   output_t;

// ============================================================================
// Top-Level Function
//
//  Called ONCE PER NEW TOKEN during autoregressive generation.
//  The caller maintains cache_len externally and increments it after each call.
//
//  Ports:
//    Q_token  [D_MODEL]              — query for the current token
//    K_token  [D_MODEL]              — key   for the current token  (written to cache)
//    V_token  [D_MODEL]              — value for the current token  (written to cache)
//    K_cache  [MAX_SEQ_LEN×D_MODEL]  — persistent K cache (read + appended)
//    V_cache  [MAX_SEQ_LEN×D_MODEL]  — persistent V cache (read + appended)
//    cache_len                       — number of tokens ALREADY in cache before this call
//    Out      [D_MODEL]              — attention output for current token
// ============================================================================

void kv_cache_attention(
    const qkv_t   Q_token[D_MODEL],
    const qkv_t   K_token[D_MODEL],
    const qkv_t   V_token[D_MODEL],
    qkv_t         K_cache[CACHE_SIZE],
    qkv_t         V_cache[CACHE_SIZE],
    int           cache_len,
    output_t      Out[D_MODEL]
);

#endif // KV_CACHE_ATTENTION_H
