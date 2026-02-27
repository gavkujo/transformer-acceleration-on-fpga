"""
export_weights.py
=================
Exports all model weights (float32 and INT8-quantised) for:
  1. FPGA driver (../weights/<name>_int8.npy + <name>_scale.npy)
  2. HLS testbench vectors (../hls/test_vectors/)

Run AFTER train.py and quantize.py:
    python train.py        # → ../weights/fp16.pth
    python quantize.py     # → ../weights/*_int8.npy + *_scale.npy
    python export_weights.py  # → ../hls/test_vectors/*

HLS IP dimensions (charlm_attention.h):
    D_MODEL=256, N_HEADS=8, D_HEAD=32, WINDOW_SIZE=64

PS/PL split at inference time:
    PL (FPGA)  : charlm_attention (Q,K,V INT8 → attn_out fp16 fixed-point)
    PS (ARM)   : embed lookup, WQ/WK/WV proj, WO proj, FFN, LM head
"""

import torch
import numpy as np
import os
import sentencepiece as spm
from model import CharTransformerLM

# ── Config (must match train.py and hls/charlm_attention.h) ──────────────────
D_MODEL = 256
N_HEADS = 8
D_HEAD  = D_MODEL // N_HEADS   # 32
FFN_DIM = 512
MAX_SEQ = 64
BPE_MODEL_PATH = '../data/bpe_spm.model'
WEIGHTS_DIR    = '../weights'
TV_DIR         = '../hls/test_vectors'

# ── Load model ────────────────────────────────────────────────────────────────
sp = spm.SentencePieceProcessor(model_file=BPE_MODEL_PATH)
VOCAB_SIZE = sp.get_piece_size()

model = CharTransformerLM(VOCAB_SIZE, D_MODEL, N_HEADS, FFN_DIM, MAX_SEQ)
model.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, 'fp16.pth'), map_location='cpu'))
model.eval()

# ── Helper ────────────────────────────────────────────────────────────────────
def load_q(name):
    """Load pre-quantised INT8 weight + scale saved by quantize.py."""
    w_q  = np.load(f'{WEIGHTS_DIR}/{name}_int8.npy')
    scale = float(np.load(f'{WEIGHTS_DIR}/{name}_scale.npy').flat[0])
    return w_q, scale   # float ≈ w_q * scale

def q_to_float(name):
    w_q, scale = load_q(name)
    return w_q.astype(np.float32) * scale

# ── Verify quantize.py has been run ──────────────────────────────────────────
required = ['embed_table', 'WQ', 'WK', 'WV', 'WO', 'W1', 'W2', 'lm_head']
missing  = [n for n in required if not os.path.exists(f'{WEIGHTS_DIR}/{n}_int8.npy')]
if missing:
    print(f"ERROR: Missing quantised weights: {missing}")
    print("  Run: python quantize.py")
    exit(1)

print("All INT8 weight files found.")

# ── Print weight shapes and scale summary ────────────────────────────────────
print("\n=== Weight summary ===")
for name in required:
    w_q, scale = load_q(name)
    print(f"  {name:15s} shape={w_q.shape}  int8 range=[{w_q.min()}, {w_q.max()}]  scale={scale:.5f}")

# ── Generate HLS test vectors ─────────────────────────────────────────────────
# Feed a short BPE-encoded prompt through the model and dump:
#   - Q_token / K_token / V_token INT8 vectors for token 0 (charlm_attention input)
#   - Expected attention output (numpy float reference)
# These files are consumed by hls/test_vectors/testbench_charlm.cpp
os.makedirs(TV_DIR, exist_ok=True)

PROMPT = "HELLO WORLD"
prompt_ids = sp.encode(PROMPT.upper())[:3]  # first 3 tokens
print(f"\nGenerating test vectors for prompt: {repr(PROMPT)} -> ids {prompt_ids}")

embed_w = q_to_float('embed_table')   # [VOCAB_SIZE, D_MODEL]
WQ_f    = q_to_float('WQ')            # [D_MODEL, D_MODEL]
WK_f    = q_to_float('WK')
WV_f    = q_to_float('WV')

# For the first token, compute Q/K/V projections
token_id = prompt_ids[0]
x = embed_w[token_id]                  # [D_MODEL] float32

Q_f = x @ WQ_f.T                      # [D_MODEL]
K_f = x @ WK_f.T
V_f = x @ WV_f.T

# Clamp to INT8 using per-token dynamic range
def clamp_int8(v):
    mx = np.abs(v).max()
    scale = mx / 127.0 if mx > 0 else 1.0
    return np.clip(np.round(v / scale), -128, 127).astype(np.int8), scale

Q_int8, Qs = clamp_int8(Q_f)
K_int8, Ks = clamp_int8(K_f)
V_int8, Vs = clamp_int8(V_f)

np.save(f'{TV_DIR}/Q_token.npy', Q_int8)
np.save(f'{TV_DIR}/K_token.npy', K_int8)
np.save(f'{TV_DIR}/V_token.npy', V_int8)
np.save(f'{TV_DIR}/Q_scale.npy', np.array([Qs], dtype=np.float32))
np.save(f'{TV_DIR}/K_scale.npy', np.array([Ks], dtype=np.float32))
np.save(f'{TV_DIR}/V_scale.npy', np.array([Vs], dtype=np.float32))

# Also save as flat binary C arrays (for testbench_charlm.cpp)
Q_int8.tofile(f'{TV_DIR}/Q_token.bin')
K_int8.tofile(f'{TV_DIR}/K_token.bin')
V_int8.tofile(f'{TV_DIR}/V_token.bin')

print(f"  Q_token INT8 range: [{Q_int8.min()}, {Q_int8.max()}]  scale={Qs:.5f}")
print(f"  K_token INT8 range: [{K_int8.min()}, {K_int8.max()}]  scale={Ks:.5f}")
print(f"  V_token INT8 range: [{V_int8.min()}, {V_int8.max()}]  scale={Vs:.5f}")

# ── Software reference attention (1 token, no cache) ─────────────────────────
# Mirrors charlm_attention.cpp logic in numpy for testbench comparison
print("\nComputing software-reference attention output...")

SCALE_FACTOR = 6   # matches charlm_attention.h

def exp_rr(x):
    """Range-reduction exp matching HLS EXP_INT_LUT + Taylor3."""
    if x < -10: return 0.0
    if x >= 0:  return 1.0
    ax = -x
    n  = min(int(ax), 10)
    f  = ax - n
    ef = 1 - f + f*f/2 - f*f*f/6
    lut = [1.0,0.367879,0.135335,0.049787,0.018316,
           0.006738,0.002479,0.000912,0.000335,0.000123,0.000045]
    return lut[n] * max(0.0, ef)

# With 1 token in cache: trivially attn[0]=1, out = V_h
Q_ = Q_int8.astype(np.float32)
K_ = K_int8.astype(np.float32)
V_ = V_int8.astype(np.float32)
Out_ref = np.zeros(D_MODEL, dtype=np.float32)

for h in range(N_HEADS):
    hd = h * D_HEAD
    Q_h = Q_[hd:hd+D_HEAD]
    dot = np.dot(Q_h, K_[hd:hd+D_HEAD]) / SCALE_FACTOR
    e   = exp_rr(0.0 - 0.0)   # max-subtracted score = 0 → exp = 1
    attn_w = 1.0               # only 1 token
    # V weighted sum
    Out_ref[hd:hd+D_HEAD] = attn_w * V_[hd:hd+D_HEAD]

np.save(f'{TV_DIR}/Out_ref.npy', Out_ref.astype(np.float32))
Out_ref.astype(np.float32).tofile(f'{TV_DIR}/Out_ref.bin')
print(f"  Out_ref range: [{Out_ref.min():.3f}, {Out_ref.max():.3f}]")

print(f"\nTest vectors saved to {TV_DIR}/")
print("  Q_token.{npy,bin}, K_token.{npy,bin}, V_token.{npy,bin}")
print("  Out_ref.{npy,bin}")
print("\nexport_weights.py complete.")

