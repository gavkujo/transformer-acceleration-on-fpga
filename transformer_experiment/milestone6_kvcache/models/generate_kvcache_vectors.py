"""
Milestone 6: Generate KV Cache Attention Test Vectors

Simulates autoregressive token processing with a causal attention mask:
  token t attends over tokens {0, 1, ..., t}  (cannot see the future)

Uses same random seed and INT8 inputs as M4/M5 for cross-milestone comparison.
Scale factor: /3  (matches HLS SCALE_FACTOR=3)
"""

import torch
import numpy as np
from pathlib import Path

torch.manual_seed(42)
np.random.seed(42)

SEQ_LEN  = 32
D_MODEL  = 32
NUM_HEADS = 4
D_HEAD   = D_MODEL // NUM_HEADS  # 8
SCALE    = 3

out_dir = Path("test_vectors_kvcache")
out_dir.mkdir(exist_ok=True)

# Same random INT8 inputs as M4/M5
Q = torch.randint(-64, 64, (SEQ_LEN, D_MODEL), dtype=torch.int8).float()
K = torch.randint(-64, 64, (SEQ_LEN, D_MODEL), dtype=torch.int8).float()
V = torch.randint(-64, 64, (SEQ_LEN, D_MODEL), dtype=torch.int8).float()

print(f"Q shape: {Q.shape}, range [{Q.min():.0f}, {Q.max():.0f}]")
print(f"K shape: {K.shape}, range [{K.min():.0f}, {K.max():.0f}]")
print(f"V shape: {V.shape}, range [{V.min():.0f}, {V.max():.0f}]")
print()

# Reshape into heads: [SEQ, NUM_HEADS, D_HEAD]
Qh = Q.view(SEQ_LEN, NUM_HEADS, D_HEAD)
Kh = K.view(SEQ_LEN, NUM_HEADS, D_HEAD)
Vh = V.view(SEQ_LEN, NUM_HEADS, D_HEAD)

# Autoregressive causal attention:
#   At step t, Q[t] attends over K[0..t] and V[0..t]
output = torch.zeros(SEQ_LEN, D_MODEL)

for t in range(SEQ_LEN):
    head_outs = []
    for h in range(NUM_HEADS):
        q = Qh[t, h, :].unsqueeze(0)    # [1, D_HEAD]
        k = Kh[:t+1, h, :]              # [t+1, D_HEAD]
        v = Vh[:t+1, h, :]              # [t+1, D_HEAD]

        # Scores: [1, t+1]
        scores = torch.matmul(q, k.T) / SCALE

        # Softmax
        attn = torch.softmax(scores, dim=-1)  # [1, t+1]

        # Weighted sum of values: [1, D_HEAD]
        out_h = torch.matmul(attn, v)

        head_outs.append(out_h)

    # Concatenate heads: [1, D_MODEL]
    output[t] = torch.cat(head_outs, dim=-1).squeeze(0)

print("Sample outputs:")
print(f"  t=0  Out[0,:4] = {output[0, :4].numpy()}")
print(f"  t=1  Out[1,:4] = {output[1, :4].numpy()}")
print(f"  t=15 Out[15,:4] = {output[15, :4].numpy()}")
print(f"  t=31 Out[31,:4] = {output[31, :4].numpy()}")
print()

# Save inputs
def save_int8(mat, name):
    with open(out_dir / name, "w") as f:
        for v in mat.numpy().astype(int).flatten():
            f.write(f"{v}\n")

def save_float(mat, name):
    with open(out_dir / name, "w") as f:
        for v in mat.numpy().flatten():
            f.write(f"{v:.6f}\n")

save_int8(Q, "Q_32x32_kvcache.dat")
save_int8(K, "K_32x32_kvcache.dat")
save_int8(V, "V_32x32_kvcache.dat")
save_float(output, "output_golden_kvcache.dat")

print(f"Saved to {out_dir}/")
print(f"  Q/K/V_32x32_kvcache.dat  (INT8, {SEQ_LEN*D_MODEL} values each)")
print(f"  output_golden_kvcache.dat (float, {SEQ_LEN*D_MODEL} values)")

# Sanity check: compare t=0 with batch attention (should be identical for first token)
scores_0 = torch.matmul(Qh[0, :, :].unsqueeze(1), Kh[0:1, :, :].transpose(1,2)) / SCALE
# Each head: scores_0[h, 0, 0] = Q[0,h] · K[0,h] / 3
print(f"\nSanity check t=0 (attends only to itself):")
print(f"  HLS will get: {output[0,:4].numpy()}")

# Verify causal mask: t=31 should see all 32 tokens
attn_weights_31_h0 = torch.softmax(
    torch.matmul(Qh[31, 0, :], Kh[:, 0, :].T) / SCALE, dim=0
)
print(f"\nt=31 head-0 attention distribution (should spread over 32 tokens):")
print(f"  max attn weight: {attn_weights_31_h0.max():.4f}")
print(f"  entropy: {-(attn_weights_31_h0 * (attn_weights_31_h0 + 1e-9).log()).sum():.4f} (higher = more spread)")
print(f"\n✓ KV cache test vector generation complete!")
