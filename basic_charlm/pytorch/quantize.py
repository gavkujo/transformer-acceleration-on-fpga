"""
Quantise all model weights to INT8 and save alongside float32 scales.
Weights exported here are consumed by export_weights.py and driver.py.

Naming convention:
  ../weights/<name>.npy          — float32  (raw from training)
  ../weights/<name>_int8.npy     — int8     (quantised)
  ../weights/<name>_scale.npy    — float32  (1-element, dequant scale: float = int8 * scale)
"""

D_MODEL = 256   # must match hls/charlm_attention.h
N_HEADS = 8
FFN_DIM = 512
MAX_SEQ = 64

import torch
import numpy as np
from model import CharTransformerLM
import sentencepiece as spm
import os

BPE_MODEL_PATH = '../data/bpe_spm.model'
sp = spm.SentencePieceProcessor(model_file=BPE_MODEL_PATH)
VOCAB_SIZE = sp.get_piece_size()

model = CharTransformerLM(VOCAB_SIZE, D_MODEL, N_HEADS, FFN_DIM, MAX_SEQ)
model.load_state_dict(torch.load('../weights/fp16.pth', map_location='cpu'))
model.eval()

def quantize_tensor(t: torch.Tensor):
    """Symmetric per-tensor INT8 quantisation.
    Returns (int8_tensor, scale) where float ≈ int8 * scale.
    """
    max_abs = t.abs().max().item()
    if max_abs == 0:
        scale = 1.0
    else:
        scale = max_abs / 127.0
    t_q = torch.clamp((t / scale).round(), -128, 127).to(torch.int8)
    return t_q, scale

os.makedirs('../weights', exist_ok=True)

# ── Extract all layer weights ─────────────────────────────────────────────────
attn      = model.transformer.layers[0].self_attn
in_proj   = attn.in_proj_weight.detach().cpu()  # [3*D_MODEL, D_MODEL]
WQ = in_proj[:D_MODEL, :]           # [256, 256]
WK = in_proj[D_MODEL:2*D_MODEL, :]  # [256, 256]
WV = in_proj[2*D_MODEL:, :]         # [256, 256]
WO = attn.out_proj.weight.detach().cpu()                         # [256, 256]
W1 = model.transformer.layers[0].linear1.weight.detach().cpu()  # [512, 256]
W2 = model.transformer.layers[0].linear2.weight.detach().cpu()  # [256, 512]
lm_head   = model.lm_head.weight.detach().cpu()                  # [VOCAB_SIZE, 256]
embed_w   = model.embed.weight.detach().cpu()                    # [VOCAB_SIZE, 256]

# ── Quantise and save each weight ────────────────────────────────────────────
weights = {
    'embed_table': embed_w,
    'WQ':          WQ,
    'WK':          WK,
    'WV':          WV,
    'WO':          WO,
    'W1':          W1,
    'W2':          W2,
    'lm_head':     lm_head,
}

for name, w in weights.items():
    w_q, scale = quantize_tensor(w)
    np.save(f'../weights/{name}_int8.npy',  w_q.numpy())
    np.save(f'../weights/{name}_scale.npy', np.array([scale], dtype=np.float32))
    print(f'{name:15s}  shape={tuple(w.shape)}  scale={scale:.6f}  '
          f'int8 range=[{w_q.min().item()}, {w_q.max().item()}]')

print("\nAll weights quantised → ../weights/<name>_int8.npy + <name>_scale.npy")
