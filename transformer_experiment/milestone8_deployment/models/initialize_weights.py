#!/usr/bin/env python3
"""
Milestone 8: Transformer Weight Initializer

Generates deterministic INT4 weights for the tiny character-level LM.

Architecture (1 transformer layer, no real training):
  Vocab:    64 chars (ASCII 0x20–0x5F: space, A-Z, digits, punctuation)
  D_MODEL:  32
  HEADS:    4  (D_HEAD = 8)
  FFN_DIM:  64
  WINDOW:   8  (block-sparse, matches M7)

Weights (all INT4, stored as int8 numpy arrays):
  embed_table  [64, 32]   — token embedding lookup
  WQ           [32, 32]   — query projection
  WK           [32, 32]   — key projection
  WV           [32, 32]   — value projection
  WO           [32, 32]   — output projection (post-attention)
  W1           [32, 64]   — FFN expand
  W2           [64, 32]   — FFN contract
  lm_head      [32, 64]   — vocabulary projection

"Training" strategy:
  We craft WO, W1, W2, lm_head to implement a simple bigram-like bias:
  - After seeing token t, the model prefers characters that commonly follow it
  - This gives vaguely language-like output without real training
  - The embedding + WQ/WK/WV are random but controlled (seed 42)

Usage:
  python initialize_weights.py
  → saves weights/ directory in the same folder
"""

import os
import numpy as np

VOCAB_SIZE = 64
D_MODEL    = 32
FFN_DIM    = 64
SEED       = 42

# ── Vocabulary ────────────────────────────────────────────────────────────────
# ASCII 0x20–0x5F: ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\]^_'
VOCAB_OFFSET = 0x20
VOCAB_CHARS  = [chr(VOCAB_OFFSET + i) for i in range(VOCAB_SIZE)]
print("Vocabulary:", "".join(VOCAB_CHARS))

def char_to_id(c):
    v = ord(c) - VOCAB_OFFSET
    return max(0, min(VOCAB_SIZE - 1, v))

def id_to_char(i):
    return VOCAB_CHARS[i]

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)

def rand_int4(shape):
    """Uniform random INT4 in [-8, 7]."""
    return rng.integers(-8, 8, size=shape, dtype=np.int8)

# ── Random weights (embedding + projections) ─────────────────────────────────
embed_table = rand_int4((VOCAB_SIZE, D_MODEL))
WQ  = rand_int4((D_MODEL, D_MODEL))
WK  = rand_int4((D_MODEL, D_MODEL))
WV  = rand_int4((D_MODEL, D_MODEL))
WO  = rand_int4((D_MODEL, D_MODEL))
W1  = rand_int4((D_MODEL, FFN_DIM))
W2  = rand_int4((FFN_DIM, D_MODEL))

# ── LM head: craft bigram-like biases ─────────────────────────────────────────
# Base: small random  [32, 64]
lm_head = rand_int4((D_MODEL, VOCAB_SIZE))

# Bigram bias: for each character c, boost the 3-4 most likely followers
# (hand-coded, based on simple English statistics)
bigram_boost = {
    ' ':  ['T', 'A', 'I', 'S', 'W'],    # space → common word starters
    'T':  ['H', 'O', 'R', 'E', 'I'],
    'H':  ['E', 'I', 'A', 'O', 'R'],
    'E':  [' ', 'R', 'S', 'D', 'N'],
    'A':  ['N', 'R', 'L', 'T', 'S'],
    'I':  ['N', 'S', 'T', 'F', 'G'],
    'S':  ['T', 'E', ' ', 'I', 'O'],
    'F':  ['P', 'O', 'R', 'G', 'A'],    # F→P for FPGA
    'P':  ['G', 'R', 'L', 'A', 'O'],    # P→G for FPGA
    'G':  ['A', 'E', 'I', 'O', 'R'],
}

# Encode bigram bias into lm_head rows (via the embedding dimension)
# We find a "representative" embedding dimension for each character
# then bias the output dimension corresponding to likely followers
for ctx_char, next_chars in bigram_boost.items():
    ctx_id   = char_to_id(ctx_char)
    emb_vec  = embed_table[ctx_id].astype(np.float32)
    emb_norm = np.linalg.norm(emb_vec)
    if emb_norm < 1e-6:
        continue
    emb_unit = emb_vec / emb_norm
    for nc in next_chars:
        nc_id = char_to_id(nc)
        # Boost: add +7 in direction of ctx embedding to the nc output column
        lm_head[:, nc_id] = np.clip(
            lm_head[:, nc_id].astype(np.float32) + 3.0 * emb_unit, -8, 7
        ).astype(np.int8)

# ── Save all weights ──────────────────────────────────────────────────────────
weights = {
    "embed_table": embed_table,
    "WQ": WQ, "WK": WK, "WV": WV, "WO": WO,
    "W1": W1, "W2": W2,
    "lm_head": lm_head,
}

for name, arr in weights.items():
    path = os.path.join(OUT_DIR, f"{name}.npy")
    np.save(path, arr)
    print(f"  {name:12s} {str(arr.shape):12s}  int4  → {path}")

# ── Also save vocab mapping ───────────────────────────────────────────────────
np.save(os.path.join(OUT_DIR, "vocab.npy"),
        np.array([ord(c) for c in VOCAB_CHARS], dtype=np.int32))

print(f"\n✓ {len(weights)+1} weight files saved to {OUT_DIR}")
print(f"  Total parameters: "
      f"{sum(a.size for a in weights.values())} INT4 values")
print(f"  DRAM footprint:   "
      f"{sum(a.nbytes for a in weights.values())} bytes "
      f"({sum(a.nbytes for a in weights.values())/1024:.1f} KB)")

# ── Smoke-test: forward pass on one character ─────────────────────────────────
def int4_matmul(a, b):
    """INT4 matmul returning float for testing."""
    return a.astype(np.float32) @ b.astype(np.float32)

x_test = embed_table[char_to_id('F')].astype(np.float32)
q_test = int4_matmul(x_test.reshape(1, -1), WQ).flatten()
print(f"\nSmoke test — embed('F') shape={x_test.shape} range=[{x_test.min():.0f},{x_test.max():.0f}]")
print(f"  Q_test[:4] = {q_test[:4]}")
print(f"  (values should be non-trivial floats — indicates projections are working)")
