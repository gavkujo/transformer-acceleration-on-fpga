#!/usr/bin/env python3
"""
Milestone 7: Generate INT4 test vectors for block-sparse attention.

Quantisation:
  Same seed as M4/M5/M6 (torch.manual_seed(42)) but outputs clamped to
  INT4 range [-8, 7] instead of INT8 [-64, 63].

Block-sparse causal mask:
  Token t attends ONLY to tokens in [max(0, t+1-W), t]  where W = WINDOW_SIZE = 8.
  Outside the window → effectively masked to −∞ before softmax.

Reference attention formula (float precision):
  For each step t:
    new_len   = t + 1
    win_start = max(0, new_len - W)
    win_len   = new_len - win_start
    For each head h:
      scores[w] = dot(Q[t, hd:hd+D], K[win_start+w, hd:hd+D]) / SCALE
      attn       = softmax(scores[:win_len])
      out[hd:hd+D] = sum_w attn[w] * V[win_start+w, hd:hd+D]

Output files (in test_vectors_int4/):
  Q_32x32_int4.dat          — 1024 whitespace-separated integers in [-8, 7]
  K_32x32_int4.dat
  V_32x32_int4.dat
  output_golden_int4.dat    — 1024 floats (one per line)
"""

import os
import torch
import torch.nn.functional as F

# ── Config ──────────────────────────────────────────────────────────────────
SEQ_LEN     = 32
D_MODEL     = 32
NUM_HEADS   = 4
D_HEAD      = D_MODEL // NUM_HEADS   # 8
SCALE       = 3                       # integer scale factor (≈√8), matches HLS
WINDOW_SIZE = 8                       # sliding-window width
SEED        = 42

OUT_DIR = os.path.join(os.path.dirname(__file__), "test_vectors_int4")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Generate random INT8 matrices, then clamp to INT4 ───────────────────────
torch.manual_seed(SEED)

# randint generates in [low, high) so use [-64, 64) then clamp to [-8, 7]
Q_raw = torch.randint(-64, 64, (SEQ_LEN, D_MODEL))
K_raw = torch.randint(-64, 64, (SEQ_LEN, D_MODEL))
V_raw = torch.randint(-64, 64, (SEQ_LEN, D_MODEL))

Q = Q_raw.clamp(-8, 7).to(torch.int8)
K = K_raw.clamp(-8, 7).to(torch.int8)
V = V_raw.clamp(-8, 7).to(torch.int8)

print(f"INT4 range check — Q min={Q.min().item()}  max={Q.max().item()}")
print(f"INT4 range check — K min={K.min().item()}  max={K.max().item()}")
print(f"INT4 range check — V min={V.min().item()}  max={V.max().item()}")

# ── Save Q, K, V ────────────────────────────────────────────────────────────
def save_int_matrix(path, mat):
    """Write matrix as whitespace-separated integers (one row per line)."""
    with open(path, "w") as f:
        for row in mat:
            f.write("  ".join(str(int(v)) for v in row) + "\n")

save_int_matrix(os.path.join(OUT_DIR, "Q_32x32_int4.dat"), Q)
save_int_matrix(os.path.join(OUT_DIR, "K_32x32_int4.dat"), K)
save_int_matrix(os.path.join(OUT_DIR, "V_32x32_int4.dat"), V)
print(f"✓ Saved Q, K, V  ({SEQ_LEN}×{D_MODEL} INT4) to {OUT_DIR}")

# ── Compute block-sparse causal attention (float reference) ─────────────────
Q_f = Q.float()   # [32, 32]
K_f = K.float()
V_f = V.float()

Out_golden = torch.zeros(SEQ_LEN, D_MODEL, dtype=torch.float32)

for t in range(SEQ_LEN):
    new_len   = t + 1
    win_start = max(0, new_len - WINDOW_SIZE)
    win_len   = new_len - win_start       # in [1, WINDOW_SIZE]

    for h in range(NUM_HEADS):
        hd = h * D_HEAD

        q_h = Q_f[t, hd : hd + D_HEAD]             # [D_HEAD]
        K_w = K_f[win_start:win_start + win_len,    # [win_len, D_HEAD]
                  hd : hd + D_HEAD]
        V_w = V_f[win_start:win_start + win_len,    # [win_len, D_HEAD]
                  hd : hd + D_HEAD]

        # Scores: [win_len]  — float division by SCALE (same as HLS fixed-point /3)
        scores = (K_w @ q_h) / float(SCALE)         # [win_len]

        # Softmax over the window
        attn = F.softmax(scores, dim=0)             # [win_len]

        # Weighted sum of V: [D_HEAD]
        out_h = attn @ V_w                           # [D_HEAD]

        Out_golden[t, hd : hd + D_HEAD] = out_h

# ── Spot-check ───────────────────────────────────────────────────────────────
print(f"\nSpot checks (t=0, window=[0,0]):")
print(f"  Q[0,:8]  = {Q[0, :8].tolist()}")
print(f"  scores   = {((K_f[0, :D_HEAD] @ Q_f[0, :D_HEAD]) / SCALE).item():.4f}  → attn = [1.0]")
print(f"  Out[0,:4]= {Out_golden[0, :4].tolist()}")

print(f"\nSpot checks (t=8, window=[1,8]):")
print(f"  Out[8,:4]= {Out_golden[8, :4].tolist()}")

print(f"\nSpot checks (t=31, window=[24,31]):")
print(f"  Out[31,:4]= {Out_golden[31, :4].tolist()}")

# ── Save golden output ───────────────────────────────────────────────────────
golden_path = os.path.join(OUT_DIR, "output_golden_int4.dat")
with open(golden_path, "w") as f:
    for row in Out_golden:
        for val in row:
            f.write(f"{val.item():.8f}\n")

print(f"\n✓ Saved golden reference ({SEQ_LEN}×{D_MODEL}) to {golden_path}")

# ── Sanity: verify softmax energy for last token ─────────────────────────────
t = 31
new_len   = t + 1
win_start = max(0, new_len - WINDOW_SIZE)
win_len   = new_len - win_start
print(f"\nSanity: t={t}, win=[{win_start},{t}], win_len={win_len}")
for h in range(NUM_HEADS):
    hd = h * D_HEAD
    scores = (K_f[win_start:win_start+win_len, hd:hd+D_HEAD] @ Q_f[t, hd:hd+D_HEAD]) / SCALE
    attn   = F.softmax(scores, dim=0)
    print(f"  head={h}: score_range=[{scores.min():.2f}, {scores.max():.2f}]  "
          f"attn_sum={attn.sum().item():.6f}  "
          f"max_attn={attn.max().item():.4f}")

print("\nDone — test vectors ready for Vitis HLS csim.")
